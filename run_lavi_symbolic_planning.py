import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from run_candidate_generation_bottleneck_analysis import GENERATORS, generate_with_strategy
from run_lens_beam_failure_mechanism_replay import (
    build_tasks as replay_build_tasks,
    correct_lens_score,
    is_success,
    objective,
    state_complexity,
    state_key,
    wrong_lens_score,
)

OUT_DIR = Path("phase4_outputs") / "lavi_symbolic_planning"
OUT_METHOD = OUT_DIR / "lavi_method_scores.csv"
OUT_SWEEP = OUT_DIR / "lavi_rollout_sweep.csv"
OUT_GAP = OUT_DIR / "lavi_oracle_gap_closure.csv"
OUT_ABL = OUT_DIR / "lavi_diversity_ablation.csv"
OUT_PARETO = OUT_DIR / "lavi_cost_pareto_frontier.csv"
OUT_PATH = OUT_DIR / "lavi_path_retention.csv"
OUT_FAIL = OUT_DIR / "lavi_failure_cases.csv"
OUT_JSON = OUT_DIR / "lavi_results.json"
OUT_REPORT = OUT_DIR / "LAVI_SYMBOLIC_PLANNING_REPORT.md"
OUT_CHECKPOINT = OUT_DIR / "lavi_completed_blocks.jsonl"

METHODS = [
    "static_lens_ranker",
    "contrastive_value_lens_ranker",
    "beam_search_static_lens",
    "beam_search_value_lens",
    "MCTS_rollout_random",
    "MCTS_rollout_value_lens",
    "n_step_value_iteration_depth_2",
    "n_step_value_iteration_depth_3",
    "n_step_value_iteration_depth_4",
    "oracle_ranker_upper_bound",
]

INVALID_OBJECTIVE_PENALTY = 1e15
INVALID_SCORE_PENALTY = -1e15


def safe_num(x: float, cap: float = 1e12) -> float:
    try:
        v = float(x)
    except Exception:
        return 0.0
    if not np.isfinite(v):
        return 0.0
    return float(np.clip(v, -cap, cap))


def safe_objective(domain: str, state: Any, task) -> Tuple[float, bool]:
    try:
        obj = float(objective(domain, state, task))
    except Exception:
        return float(INVALID_OBJECTIVE_PENALTY), True
    if not np.isfinite(obj):
        return float(INVALID_OBJECTIVE_PENALTY), True
    return float(obj), False


def load_completed_keys(path: Path) -> set:
    if not path.exists():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                done.add(s)
    return done


def append_completed_key(path: Path, key: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(key + "\n")


def value_lens_score(task, child: Any, parent: Any) -> float:
    static_raw = correct_lens_score(task.domain, child, parent, task)
    transfer_raw = wrong_lens_score(task.domain, child, parent, task)
    comp_raw = state_complexity(child)
    if not (np.isfinite(static_raw) and np.isfinite(transfer_raw) and np.isfinite(comp_raw)):
        return float("nan")
    return safe_num(1.75 * float(static_raw) - 0.45 * float(transfer_raw) - 0.2 * float(comp_raw))


def immediate_score(method: str, task, child: Any, parent: Any, child_obj: float, rng: random.Random) -> float:
    if method in {"static_lens_ranker", "beam_search_static_lens"}:
        raw = correct_lens_score(task.domain, child, parent, task)
        return float(raw) if np.isfinite(raw) else float("nan")
    if method in {"contrastive_value_lens_ranker", "beam_search_value_lens"}:
        return value_lens_score(task, child, parent)
    if method == "oracle_ranker_upper_bound":
        raw = -float(child_obj)
        return float(raw) if np.isfinite(raw) else float("nan")
    if method == "MCTS_rollout_random":
        return rng.gauss(0.0, 1.0)
    if method == "MCTS_rollout_value_lens":
        return value_lens_score(task, child, parent)
    if "n_step_value_iteration_depth_" in method:
        return value_lens_score(task, child, parent)
    return safe_num(rng.gauss(0.0, 1.0))


def rollout_estimate(
    task,
    state: Any,
    start_obj: float,
    generator: str,
    rollout_depth: int,
    rollouts_per_candidate: int,
    gamma: float,
    rng: random.Random,
    value_guided: bool,
) -> Tuple[float, float, int]:
    gains = []
    dead = 0
    used = 0
    for _ in range(rollouts_per_candidate):
        s = state
        best_gain = 0.0
        for _d in range(rollout_depth):
            used += 1
            parent_obj, parent_bad = safe_objective(task.domain, s, task)
            if parent_bad:
                dead += 1
                break
            kids = generate_with_strategy(task, s, parent_obj, generator, rng)
            if not kids:
                dead += 1
                break
            if value_guided:
                scored = []
                for op, c in kids:
                    o, bad_o = safe_objective(task.domain, c, task)
                    v = value_lens_score(task, c, s)
                    if bad_o or (not np.isfinite(v)):
                        continue
                    scored.append((v, c, o))
                if not scored:
                    dead += 1
                    break
                scored.sort(reverse=True, key=lambda t: t[0])
                s = scored[0][1]
                obj = scored[0][2]
            else:
                op, c = kids[rng.randrange(len(kids))]
                s = c
                obj, bad_obj = safe_objective(task.domain, c, task)
                if bad_obj:
                    dead += 1
                    break
            gain = max(0.0, start_obj - obj)
            if gain > best_gain:
                best_gain = gain
        gains.append(best_gain)
    dead_prob = float(dead / max(1, rollouts_per_candidate))
    expected_gain = float(np.mean(gains)) if gains else 0.0
    return expected_gain, dead_prob, used


def n_step_value(
    task,
    state: Any,
    parent: Any,
    generator: str,
    n: int,
    gamma: float,
    rng: random.Random,
    cache: Dict[Tuple[str, int], float],
) -> float:
    key = (state_key(state), int(n))
    if key in cache:
        return cache[key]
    base_obj, base_bad = safe_objective(task.domain, state, task)
    if base_bad:
        cache[key] = float(INVALID_SCORE_PENALTY)
        return cache[key]
    imm = value_lens_score(task, state, parent)
    if not np.isfinite(imm):
        cache[key] = float(INVALID_SCORE_PENALTY)
        return cache[key]
    if n <= 1:
        cache[key] = imm
        return imm
    kids = generate_with_strategy(task, state, base_obj, generator, rng)
    if not kids:
        cache[key] = imm - 0.3
        return cache[key]
    vals = []
    for op, c in kids[: min(6, len(kids))]:
        vals.append(n_step_value(task, c, state, generator, n - 1, gamma, rng, cache))
    out = float(imm + gamma * max(vals))
    cache[key] = out
    return out


def select_with_diversity(
    cand_rows: List[Dict[str, Any]],
    beam_width: int,
    rng: random.Random,
    rule_usage: Dict[str, int],
    use_diversity: bool,
) -> List[Dict[str, Any]]:
    if not cand_rows:
        return []
    if beam_width <= 1:
        return [max(cand_rows, key=lambda r: r["plan_score"])]

    sorted_rows = sorted(cand_rows, key=lambda r: r["plan_score"], reverse=True)
    if not use_diversity:
        return sorted_rows[:beam_width]

    top_q = max(1, int(0.6 * beam_width))
    nov_q = max(1, int(0.2 * beam_width))
    rnd_q = max(1, int(0.1 * beam_width))
    rule_q = max(0, beam_width - top_q - nov_q - rnd_q)

    selected: List[Dict[str, Any]] = []
    used = set()

    def add_row(r):
        k = r["state_key"]
        if k not in used and len(selected) < beam_width:
            used.add(k)
            selected.append(r)

    for r in sorted_rows[:top_q]:
        add_row(r)

    novelty_rows = sorted(cand_rows, key=lambda r: (r["novelty"], r["plan_score"]), reverse=True)
    for r in novelty_rows[: max(nov_q * 3, nov_q)]:
        if len(selected) >= top_q + nov_q:
            break
        add_row(r)

    underused_rows = sorted(cand_rows, key=lambda r: (r["underused_rule_score"], r["plan_score"]), reverse=True)
    for r in underused_rows[: max(rule_q * 4, 1)]:
        if len(selected) >= top_q + nov_q + rule_q:
            break
        add_row(r)

    rand_pool = list(cand_rows)
    rng.shuffle(rand_pool)
    for r in rand_pool:
        if len(selected) >= top_q + nov_q + rule_q + rnd_q:
            break
        add_row(r)

    if len(selected) < beam_width:
        for r in sorted_rows:
            add_row(r)
            if len(selected) >= beam_width:
                break
    return selected[:beam_width]


def run_planner(
    task,
    method: str,
    generator: str,
    depth_limit: int,
    seed: int,
    max_frontier: int,
    gamma: float,
    beam_width: int,
    rollout_depth: int,
    rollouts_per_candidate: int,
    use_diversity: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    start_state = task.start_state
    start_obj, start_bad = safe_objective(task.domain, start_state, task)
    if start_bad:
        start_obj = float(INVALID_OBJECTIVE_PENALTY)
    beam = [{"state": start_state, "obj": start_obj, "parent_obj": start_obj}]
    seen = {state_key(start_state)}
    rule_usage: Dict[str, int] = {}
    path_rows: List[Dict[str, Any]] = []
    value_cache: Dict[Tuple[str, int], float] = {}

    success = 0
    best_obj = start_obj
    candidates_generated = 0
    candidates_expanded = 0
    rollouts_used = 0
    viable_total = 0
    viable_retained = 0
    false_prune = 0
    poll_sum = 0.0
    poll_steps = 0
    dead_end_checks = 0
    dead_end_hits = 0
    first_success_depth = None
    nonfinite_candidate_count = 0

    t0 = time.perf_counter()
    for step in range(1, depth_limit + 1):
        all_cands: List[Dict[str, Any]] = []
        for b in beam[:max_frontier]:
            parent = b["state"]
            parent_obj = float(b["obj"])
            children = generate_with_strategy(task, parent, parent_obj, generator, rng)
            candidates_generated += len(children)
            for op, child in children:
                k = state_key(child)
                child_obj, bad_obj = safe_objective(task.domain, child, task)
                succ = int(False if bad_obj else is_success(task.domain, child, task))
                candidates_expanded += 1
                best_obj = min(best_obj, child_obj)
                base = immediate_score(method, task, child, parent, child_obj, rng)
                bad_score = not np.isfinite(base)
                invalid_candidate = bool(bad_obj or bad_score)
                if invalid_candidate:
                    nonfinite_candidate_count += 1
                    base = float(INVALID_SCORE_PENALTY)
                row = {
                    "state": child,
                    "state_key": k,
                    "obj": child_obj,
                    "success": succ,
                    "op": op,
                    "parent_obj": parent_obj,
                    "base_score": base,
                    "novelty": 1.0 if k not in seen else 0.0,
                    "underused_rule_score": 1.0 / (1.0 + rule_usage.get(str(op), 0)),
                    "invalid_candidate": int(invalid_candidate),
                }
                all_cands.append(row)

        if not all_cands:
            break

        ranked_base_idx = np.argsort(np.array([safe_num(r["base_score"]) for r in all_cands]))[::-1]
        mcts_eval_cap = 20
        vi_eval_cap = 16
        mcts_eval_set = set(int(i) for i in ranked_base_idx[: min(mcts_eval_cap, len(all_cands))])
        vi_eval_set = set(int(i) for i in ranked_base_idx[: min(vi_eval_cap, len(all_cands))])

        for i, r in enumerate(all_cands):
            if int(r.get("invalid_candidate", 0)) == 1:
                r["plan_score"] = float(INVALID_SCORE_PENALTY)
                r["dead_prob"] = 1.0
                continue
            if method == "MCTS_rollout_random":
                if i in mcts_eval_set:
                    exp_gain, dead_prob, used = rollout_estimate(
                        task,
                        r["state"],
                        start_obj,
                        generator,
                        rollout_depth,
                        rollouts_per_candidate,
                        gamma,
                        rng,
                        value_guided=False,
                    )
                    r["plan_score"] = float(r["base_score"] + gamma * exp_gain - 0.9 * dead_prob)
                    r["dead_prob"] = dead_prob
                    rollouts_used += used
                else:
                    r["plan_score"] = float(r["base_score"] - 0.2)
                    r["dead_prob"] = 0.25
            elif method == "MCTS_rollout_value_lens":
                if i in mcts_eval_set:
                    exp_gain, dead_prob, used = rollout_estimate(
                        task,
                        r["state"],
                        start_obj,
                        generator,
                        rollout_depth,
                        rollouts_per_candidate,
                        gamma,
                        rng,
                        value_guided=True,
                    )
                    r["plan_score"] = float(r["base_score"] + gamma * exp_gain - 0.9 * dead_prob)
                    r["dead_prob"] = dead_prob
                    rollouts_used += used
                else:
                    r["plan_score"] = float(r["base_score"] - 0.2)
                    r["dead_prob"] = 0.25
            elif method.startswith("n_step_value_iteration_depth_"):
                if i in vi_eval_set:
                    n = int(method.rsplit("_", 1)[-1])
                    v = n_step_value(task, r["state"], task.start_state, generator, n, gamma, rng, value_cache)
                    r["plan_score"] = float(v)
                else:
                    r["plan_score"] = float(r["base_score"] - 0.1)
                r["dead_prob"] = 0.0
            else:
                r["plan_score"] = float(r["base_score"])
                r["dead_prob"] = 0.0
            if not np.isfinite(r["plan_score"]):
                r["plan_score"] = float(INVALID_SCORE_PENALTY)
                r["dead_prob"] = 1.0
                r["invalid_candidate"] = 1

        # rankers are top-1 selectors.
        valid_pool = [r for r in all_cands if int(r.get("invalid_candidate", 0)) == 0]
        selection_pool = valid_pool if valid_pool else all_cands
        if method in {"static_lens_ranker", "contrastive_value_lens_ranker", "oracle_ranker_upper_bound"}:
            selected = select_with_diversity(selection_pool, beam_width=1, rng=rng, rule_usage=rule_usage, use_diversity=False)
        else:
            selected = select_with_diversity(selection_pool, beam_width=min(beam_width, max_frontier), rng=rng, rule_usage=rule_usage, use_diversity=use_diversity)

        viable_exists = any((r["success"] == 1 or r["obj"] < r["parent_obj"]) for r in all_cands)
        viable_selected = any((r["success"] == 1 or r["obj"] < r["parent_obj"]) for r in selected)
        if viable_exists:
            viable_total += 1
            if viable_selected:
                viable_retained += 1
            else:
                false_prune += 1

        pollution = [r for r in selected if (r["obj"] >= r["parent_obj"] and r["success"] == 0)]
        poll_sum += float(len(pollution) / max(1, len(selected)))
        poll_steps += 1

        # approximate dead-end probability among selected nodes.
        for r in selected[: min(8, len(selected))]:
            dead_end_checks += 1
            kids = generate_with_strategy(task, r["state"], float(r["obj"]), generator, rng)
            if len(kids) == 0:
                dead_end_hits += 1

        for r in selected:
            seen.add(r["state_key"])
            rule_usage[str(r["op"])] = rule_usage.get(str(r["op"]), 0) + 1
            if r["success"] == 1:
                success = 1
                if first_success_depth is None:
                    first_success_depth = step

        path_rows.append(
            {
                "domain": task.domain,
                "task_id": task.task_id,
                "method": method,
                "generator": generator,
                "depth_limit": depth_limit,
                "seed": seed,
                "step": step,
                "viable_exists": int(viable_exists),
                "viable_selected": int(viable_selected),
                "false_pruned_step": int(viable_exists and not viable_selected),
                "selected_count": len(selected),
                "best_selected_obj": float(min([r["obj"] for r in selected], default=np.nan)),
                "beam_pollution_rate_step": float(len(pollution) / max(1, len(selected))),
            }
        )
        beam = [{"state": r["state"], "obj": r["obj"], "parent_obj": r["parent_obj"]} for r in selected]

    wall = float(time.perf_counter() - t0)
    row = {
        "domain": task.domain,
        "task_id": task.task_id,
        "method": method,
        "generator": generator,
        "depth_limit": depth_limit,
        "seed": seed,
        "beam_width": beam_width,
        "gamma": gamma,
        "rollout_depth": rollout_depth,
        "rollouts_per_candidate": rollouts_per_candidate,
        "success_rate": float(success),
        "best_objective_score": float(best_obj),
        "viable_path_retention": float(viable_retained / max(1, viable_total)),
        "false_pruning_rate": float(false_prune / max(1, viable_total)),
        "beam_pollution_rate": float(poll_sum / max(1, poll_steps)),
        "dead_end_probability": float(dead_end_hits / max(1, dead_end_checks)),
        "planner_depth_bottleneck": float(1.0 if (success == 1 and first_success_depth is not None and first_success_depth >= max(1, depth_limit - 1)) else 0.0),
        "wall_clock_cost_sec": wall,
        "candidates_expanded": float(candidates_expanded),
        "rollouts_used": float(rollouts_used),
        "success_per_second": float(success / max(1e-9, wall)),
        "used_diversity_regularization": int(use_diversity),
        "nonfinite_candidate_count": float(nonfinite_candidate_count),
        "nonfinite_candidate_rate": float(nonfinite_candidate_count / max(1, candidates_expanded)),
    }
    return row, path_rows


def pareto_front(df: pd.DataFrame) -> pd.DataFrame:
    g = (
        df.groupby("method", as_index=False)
        .agg(success_rate=("success_rate", "mean"), wall_clock_cost_sec=("wall_clock_cost_sec", "mean"), candidates_expanded=("candidates_expanded", "mean"))
    )
    rows = []
    for _, r in g.iterrows():
        dominated = False
        for _, o in g.iterrows():
            if o["method"] == r["method"]:
                continue
            better_or_equal = (
                o["success_rate"] >= r["success_rate"]
                and o["wall_clock_cost_sec"] <= r["wall_clock_cost_sec"]
                and o["candidates_expanded"] <= r["candidates_expanded"]
            )
            strictly = (
                o["success_rate"] > r["success_rate"]
                or o["wall_clock_cost_sec"] < r["wall_clock_cost_sec"]
                or o["candidates_expanded"] < r["candidates_expanded"]
            )
            if better_or_equal and strictly:
                dominated = True
                break
        rows.append({**r.to_dict(), "on_pareto_frontier": int(not dominated)})
    return pd.DataFrame(rows)


def build_gap_closure(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby("method", as_index=False).agg(success_rate=("success_rate", "mean"))
    m = {r["method"]: float(r["success_rate"]) for _, r in agg.iterrows()}
    oracle = m.get("oracle_ranker_upper_bound", np.nan)  # this is one-step oracle in current implementation
    static = m.get("static_lens_ranker", np.nan)
    static_gap = float(oracle - static) if np.isfinite(oracle) and np.isfinite(static) else np.nan

    baseline_oracle = 0.8788
    baseline_static = 0.8182
    baseline_gap = baseline_oracle - baseline_static

    rows = []
    for _, r in agg.iterrows():
        method = r["method"]
        succ = float(r["success_rate"])
        gap = float(oracle - succ) if np.isfinite(oracle) else np.nan
        closed = (static_gap - gap) / max(1e-9, static_gap) if np.isfinite(static_gap) and static_gap > 0 else np.nan
        gap_baseline = baseline_oracle - succ
        closed_baseline = (baseline_gap - gap_baseline) / max(1e-9, baseline_gap)
        rows.append(
            {
                "method": method,
                "mean_success_rate": succ,
                "oracle_success_reference": oracle,
                "static_success_reference": static,
                "method_oracle_gap": gap,
                "static_oracle_gap": static_gap,
                "oracle_gap_closed": closed,
                "oracle_gap_closed_vs_current_baseline": closed_baseline,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_success_rate", ascending=False)


def write_report(results: Dict[str, Any], score_df: pd.DataFrame, gap_df: pd.DataFrame, ablation_df: pd.DataFrame) -> None:
    by_method = (
        score_df.groupby("method", as_index=False)
        .agg(
            success_rate=("success_rate", "mean"),
            oracle_gap=("oracle_gap", "mean"),
            oracle_gap_closed=("oracle_gap_closed", "mean"),
            viable_retention=("viable_path_retention", "mean"),
            false_pruning=("false_pruning_rate", "mean"),
            beam_pollution=("beam_pollution_rate", "mean"),
            depth_bottleneck=("planner_depth_bottleneck", "mean"),
            wall_clock=("wall_clock_cost_sec", "mean"),
        )
        .sort_values("success_rate", ascending=False)
    )
    lines = []
    lines.append("# LAVI Symbolic Planning")
    lines.append("")
    lines.append("## Decision")
    lines.append(f"- {results['final_conclusion']}")
    lines.append("")
    lines.append("## Required Questions")
    for k, v in results["required_questions"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Oracle Reference Clarification")
    lines.append(f"- one_step_oracle_success: `{results.get('oracle_one_step_success', np.nan)}`")
    lines.append(f"- path_upper_bound_success: `{results.get('oracle_path_upper_bound', np.nan)}`")
    lines.append(f"- oracle_reference_used_for_gap: `{results.get('oracle_reference_success', np.nan)}`")
    if results.get("non_oracle_exceeds_one_step_oracle_warning", False):
        lines.append("- warning: at least one non-oracle method exceeds one-step oracle; one-step oracle is not a true path upper bound.")
    if results.get("oracle_subset_coverage_warning", False):
        lines.append("- warning: oracle method coverage differs from non-oracle coverage in grouped rows.")
    lines.append("")
    lines.append("## Method Summary")
    lines.append("```")
    lines.append(by_method.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## Gap Closure")
    lines.append("```")
    lines.append(gap_df.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## Diversity Ablation")
    lines.append("```")
    lines.append(ablation_df.to_string(index=False))
    lines.append("```")
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def load_optional_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_csv(path)
        except EmptyDataError:
            return pd.DataFrame()
    return pd.DataFrame()


def finalize_outputs(
    method_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    path_df: pd.DataFrame,
    fail_df: pd.DataFrame,
    depths: List[int],
    seeds: int,
    n_tasks: int,
    write_csv: bool = True,
) -> Dict[str, Any]:
    for col in ["oracle_success", "static_success", "oracle_gap", "static_gap", "oracle_gap_closed"]:
        if col in method_df.columns:
            method_df = method_df.drop(columns=[col])
    # Oracle gaps and closure.
    grp = ["domain", "task_id", "generator", "depth_limit", "seed"]
    oracle_ref = (
        method_df[method_df["method"] == "oracle_ranker_upper_bound"][grp + ["success_rate"]]
        .rename(columns={"success_rate": "oracle_success"})
    )
    static_ref = (
        method_df[method_df["method"] == "static_lens_ranker"][grp + ["success_rate"]]
        .rename(columns={"success_rate": "static_success"})
    )
    method_df = method_df.merge(oracle_ref, on=grp, how="left")
    method_df = method_df.merge(static_ref, on=grp, how="left")
    method_df["oracle_gap"] = method_df["oracle_success"] - method_df["success_rate"]
    method_df["static_gap"] = method_df["oracle_success"] - method_df["static_success"]
    method_df["oracle_gap_closed"] = (method_df["static_gap"] - method_df["oracle_gap"]) / method_df["static_gap"].replace(0.0, np.nan)

    if fail_df.empty or ("oracle_success" not in fail_df.columns):
        fail_df = method_df[
            (method_df["method"] != "oracle_ranker_upper_bound")
            & (method_df["success_rate"] < 1.0)
            & (method_df["oracle_success"] >= 1.0)
        ].copy()
        keep_cols = [
            "domain",
            "task_id",
            "generator",
            "depth_limit",
            "seed",
            "method",
            "success_rate",
            "oracle_success",
            "oracle_gap",
            "false_pruning_rate",
            "beam_pollution_rate",
            "dead_end_probability",
            "planner_depth_bottleneck",
        ]
        keep_cols = [c for c in keep_cols if c in fail_df.columns]
        fail_df = fail_df[keep_cols]

    gap_df = build_gap_closure(method_df)
    pareto_df = pareto_front(method_df)

    # Required-question answers (mask-safe and index-safe).
    gap_work = gap_df.reset_index(drop=True)
    mask_non_oracle = gap_work["method"] != "oracle_ranker_upper_bound"
    assert len(mask_non_oracle) == len(gap_work)
    assert mask_non_oracle.index.equals(gap_work.index)
    lavi_best = (
        float(gap_work.loc[mask_non_oracle.to_numpy(), "mean_success_rate"].max())
        if mask_non_oracle.any()
        else float("nan")
    )
    gap_closed_best = (
        float(gap_work.loc[mask_non_oracle.to_numpy(), "oracle_gap_closed"].max())
        if mask_non_oracle.any()
        else float("nan")
    )
    g = gap_work.set_index("method")
    mcts = float(g.loc["MCTS_rollout_value_lens", "mean_success_rate"]) if "MCTS_rollout_value_lens" in g.index else np.nan
    static = float(g.loc["static_lens_ranker", "mean_success_rate"]) if "static_lens_ranker" in g.index else np.nan
    one_step_oracle = float(g.loc["oracle_ranker_upper_bound", "mean_success_rate"]) if "oracle_ranker_upper_bound" in g.index else np.nan
    best_non_oracle = (
        float(gap_work.loc[mask_non_oracle.to_numpy(), "mean_success_rate"].max())
        if mask_non_oracle.any()
        else np.nan
    )
    # Empirical path upper bound from available methods.
    path_upper_bound = (
        float(gap_work["mean_success_rate"].max())
        if not gap_work.empty and "mean_success_rate" in gap_work.columns
        else np.nan
    )
    oracle_reference = (
        float(max([v for v in [one_step_oracle, path_upper_bound] if np.isfinite(v)]))
        if any(np.isfinite(v) for v in [one_step_oracle, path_upper_bound])
        else np.nan
    )

    # Coverage mismatch check by grouped key between one-step oracle and non-oracle methods.
    grp = ["domain", "task_id", "generator", "depth_limit", "seed"]
    oracle_keys = set(
        method_df[method_df["method"] == "oracle_ranker_upper_bound"][grp]
        .astype(str)
        .agg("|".join, axis=1)
        .tolist()
    )
    non_oracle_keys = set(
        method_df[method_df["method"] != "oracle_ranker_upper_bound"][grp]
        .astype(str)
        .agg("|".join, axis=1)
        .tolist()
    )
    coverage_warning = len(oracle_keys.symmetric_difference(non_oracle_keys)) > 0

    # Recompute adjusted gap closure using explicit oracle reference.
    if np.isfinite(oracle_reference):
        gap_work["method_oracle_gap_adjusted"] = float(oracle_reference) - gap_work["mean_success_rate"]
        static_gap_adjusted = (
            float(oracle_reference) - float(static) if np.isfinite(static) else np.nan
        )
        gap_work["static_oracle_gap_adjusted"] = static_gap_adjusted
        if np.isfinite(static_gap_adjusted) and static_gap_adjusted > 0:
            gap_work["oracle_gap_closed_adjusted"] = (
                (gap_work["static_oracle_gap_adjusted"] - gap_work["method_oracle_gap_adjusted"])
                / gap_work["static_oracle_gap_adjusted"]
            )
        else:
            gap_work["oracle_gap_closed_adjusted"] = np.nan
    else:
        gap_work["method_oracle_gap_adjusted"] = np.nan
        gap_work["static_oracle_gap_adjusted"] = np.nan
        gap_work["oracle_gap_closed_adjusted"] = np.nan
    gap_df = gap_work.copy()

    abl = (
        ablation_df.groupby("diversity_on", as_index=False)
        .agg(false_pruning_rate=("false_pruning_rate", "mean"), success_rate=("success_rate", "mean"))
        .sort_values("diversity_on")
        if not ablation_df.empty and "diversity_on" in ablation_df.columns
        else pd.DataFrame()
    )
    fp_off = float(abl[abl["diversity_on"] == 0]["false_pruning_rate"].mean()) if not abl.empty else np.nan
    fp_on = float(abl[abl["diversity_on"] == 1]["false_pruning_rate"].mean()) if not abl.empty else np.nan
    rollout_best = (
        sweep_df.groupby("rollout_depth", as_index=False)["success_rate"].mean().sort_values("success_rate", ascending=False).head(1)
        if not sweep_df.empty and "rollout_depth" in sweep_df.columns
        else pd.DataFrame()
    )
    best_rollout_depth = int(rollout_best.iloc[0]["rollout_depth"]) if not rollout_best.empty else -1

    meets_half_gap = bool(np.isfinite(lavi_best) and lavi_best >= 0.8485)
    near_oracle = bool(np.isfinite(lavi_best) and lavi_best >= 0.87)
    if meets_half_gap and near_oracle:
        conclusion = "A. LAVI/MCTS closes most of the oracle gap and fixes static ranking"
    elif meets_half_gap:
        conclusion = "B. LAVI/MCTS closes part of the oracle gap but at meaningful compute cost"
    elif np.isfinite(lavi_best) and np.isfinite(static) and lavi_best > static:
        conclusion = "C. Lookahead helps but not enough to beat simple baselines"
    elif method_df.groupby("method")["wall_clock_cost_sec"].mean().max() > 3.5 * method_df.groupby("method")["wall_clock_cost_sec"].mean().min():
        conclusion = "D. Cost grows faster than benefit"
    else:
        conclusion = "E. Inconclusive"

    adjusted_best = float(gap_work.loc[mask_non_oracle.to_numpy(), "oracle_gap_closed_adjusted"].max()) if mask_non_oracle.any() else np.nan
    req = {
        "q1_does_lookahead_close_oracle_gap": "yes_or_partial" if np.isfinite(adjusted_best) and adjusted_best > 0.5 else "no_or_small",
        "q2_does_mcts_or_rollout_beat_static": "yes" if np.isfinite(mcts) and np.isfinite(static) and mcts > static else "no",
        "q3_how_much_gap_closed": float(adjusted_best) if np.isfinite(adjusted_best) else np.nan,
        "q4_diversity_reduces_false_pruning": "yes" if np.isfinite(fp_on) and np.isfinite(fp_off) and fp_on < fp_off else "no_or_mixed",
        "q5_lookahead_improves_deep_viability": "yes_or_partial" if float(method_df["planner_depth_bottleneck"].mean()) < 0.5 else "no_or_mixed",
        "q6_rollout_depth_enough": int(best_rollout_depth),
        "q7_survives_wall_clock_cost": "yes_or_partial" if float(method_df.groupby("method")["success_per_second"].mean().max()) >= float(method_df.groupby("method")["success_per_second"].mean().median()) else "no",
        "q8_remaining_bottleneck": "generation_or_compute" if float(method_df["dead_end_probability"].mean()) > 0.25 else "value_estimation_or_compute",
    }

    best_vs_static = float(best_non_oracle - static) if np.isfinite(best_non_oracle) and np.isfinite(static) else np.nan
    best_vs_oracle_ref = float(best_non_oracle - oracle_reference) if np.isfinite(best_non_oracle) and np.isfinite(oracle_reference) else np.nan
    non_oracle_exceeds_warning = bool(
        np.isfinite(one_step_oracle)
        and np.isfinite(best_non_oracle)
        and best_non_oracle > one_step_oracle + 1e-12
    )

    results = {
        "final_conclusion": conclusion,
        "required_questions": req,
        "best_non_oracle_success_rate": float(lavi_best) if np.isfinite(lavi_best) else np.nan,
        "oracle_one_step_success": float(one_step_oracle) if np.isfinite(one_step_oracle) else np.nan,
        "oracle_path_upper_bound": float(path_upper_bound) if np.isfinite(path_upper_bound) else np.nan,
        "oracle_reference_success": float(oracle_reference) if np.isfinite(oracle_reference) else np.nan,
        "best_non_oracle_vs_static_delta": float(best_vs_static) if np.isfinite(best_vs_static) else np.nan,
        "best_non_oracle_vs_oracle_delta": float(best_vs_oracle_ref) if np.isfinite(best_vs_oracle_ref) else np.nan,
        "non_oracle_exceeds_one_step_oracle_warning": non_oracle_exceeds_warning,
        "oracle_subset_coverage_warning": bool(coverage_warning),
        "success_condition_half_gap_target": 0.8485,
        "approach_oracle_target": 0.8788,
        "n_tasks": int(n_tasks),
        "n_methods": int(len(METHODS)),
        "n_generators": int(len(GENERATORS)),
        "depths": depths,
        "seeds": int(seeds),
        "mean_nonfinite_candidate_rate": float(method_df["nonfinite_candidate_rate"].mean()) if "nonfinite_candidate_rate" in method_df.columns else np.nan,
        "mean_nonfinite_candidate_count": float(method_df["nonfinite_candidate_count"].mean()) if "nonfinite_candidate_count" in method_df.columns else np.nan,
    }

    if write_csv:
        method_df.to_csv(OUT_METHOD, index=False)
        sweep_df.to_csv(OUT_SWEEP, index=False)
        gap_df.to_csv(OUT_GAP, index=False)
        ablation_df.to_csv(OUT_ABL, index=False)
        pareto_df.to_csv(OUT_PARETO, index=False)
        path_df.to_csv(OUT_PATH, index=False)
        fail_df.to_csv(OUT_FAIL, index=False)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results, method_df, gap_df, ablation_df)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Lookahead-aware value iteration / MCTS symbolic planning benchmark.")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--task-limit-per-domain", type=int, default=6)
    ap.add_argument("--depths", type=str, default="2,3,4,5,6")
    ap.add_argument("--max-frontier", type=int, default=200)
    ap.add_argument("--run-sweep", action="store_true")
    ap.add_argument("--run-ablation", action="store_true")
    ap.add_argument("--sweep-task-limit", type=int, default=4)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    depths = [int(x.strip()) for x in str(args.depths).split(",") if x.strip()]
    if args.summarize_only:
        if not OUT_METHOD.exists():
            raise FileNotFoundError(f"Missing required summary source file: {OUT_METHOD}")
        method_df = pd.read_csv(OUT_METHOD)
        sweep_df = load_optional_csv(OUT_SWEEP)
        ablation_df = load_optional_csv(OUT_ABL)
        path_df = load_optional_csv(OUT_PATH)
        fail_df = load_optional_csv(OUT_FAIL)
        results = finalize_outputs(
            method_df=method_df,
            sweep_df=sweep_df,
            ablation_df=ablation_df,
            path_df=path_df,
            fail_df=fail_df,
            depths=depths,
            seeds=int(args.seeds),
            n_tasks=int(method_df[["domain", "task_id"]].drop_duplicates().shape[0]) if {"domain", "task_id"}.issubset(method_df.columns) else 0,
            write_csv=True,
        )
        print("Summarize-only completed.")
        print(f"Wrote: {OUT_JSON}")
        print(f"Wrote: {OUT_REPORT}")
        print(json.dumps(results, indent=2))
        return

    tasks = replay_build_tasks(seed=3507, task_limit_per_domain=int(args.task_limit_per_domain))
    completed = load_completed_keys(OUT_CHECKPOINT) if args.resume else set()

    main_rows: List[Dict[str, Any]] = []
    path_rows: List[Dict[str, Any]] = []
    if args.resume and OUT_METHOD.exists():
        main_rows = pd.read_csv(OUT_METHOD).to_dict("records")
    if args.resume and OUT_PATH.exists():
        path_rows = pd.read_csv(OUT_PATH).to_dict("records")

    default_gamma = 0.85
    default_bw = 16
    default_rollout_depth = 4
    default_rollouts = 8

    for ti, task in enumerate(tasks):
        for si in range(int(args.seeds)):
            seed = 3507 + ti * 101 + si * 17
            for d in depths:
                for gname in GENERATORS:
                    for method in METHODS:
                        key = f"main|{task.domain}|{task.task_id}|{seed}|{d}|{gname}|{method}"
                        if args.resume and key in completed:
                            continue
                        row, prow = run_planner(
                            task=task,
                            method=method,
                            generator=gname,
                            depth_limit=d,
                            seed=seed,
                            max_frontier=int(args.max_frontier),
                            gamma=default_gamma,
                            beam_width=default_bw,
                            rollout_depth=default_rollout_depth,
                            rollouts_per_candidate=default_rollouts,
                            use_diversity=True,
                        )
                        main_rows.append(row)
                        path_rows.extend(prow)
                        append_completed_key(OUT_CHECKPOINT, key)
                        completed.add(key)

    # Rollout sweep on current generator for expensive methods.
    sweep_rows: List[Dict[str, Any]] = []
    if args.resume and OUT_SWEEP.exists():
        sweep_rows = pd.read_csv(OUT_SWEEP).to_dict("records")
    if args.run_sweep:
        sweep_methods = ["MCTS_rollout_random", "MCTS_rollout_value_lens", "n_step_value_iteration_depth_3"]
        sweep_depths = [2, 3, 4, 5]
        sweep_rollouts = [4, 8, 16]
        sweep_gammas = [0.7, 0.85, 0.95]
        sweep_beams = [4, 8, 16, 32]
        sweep_tasks = tasks[: min(int(args.sweep_task_limit), len(tasks))]
        for ti, task in enumerate(sweep_tasks):
            seed = 3507 + 53 * ti
            dlim = max(depths)
            for m in sweep_methods:
                for rd in sweep_depths:
                    for rp in sweep_rollouts:
                        for gm in sweep_gammas:
                            for bw in sweep_beams:
                                key = f"sweep|{task.domain}|{task.task_id}|{seed}|{dlim}|{m}|{rd}|{rp}|{gm}|{bw}"
                                if args.resume and key in completed:
                                    continue
                                row, _ = run_planner(
                                    task=task,
                                    method=m,
                                    generator="current_local_mutation_rewrite",
                                    depth_limit=dlim,
                                    seed=seed,
                                    max_frontier=int(args.max_frontier),
                                    gamma=gm,
                                    beam_width=bw,
                                    rollout_depth=rd,
                                    rollouts_per_candidate=rp,
                                    use_diversity=True,
                                )
                                sweep_rows.append(row)
                                append_completed_key(OUT_CHECKPOINT, key)
                                completed.add(key)
    sweep_df = pd.DataFrame(sweep_rows)

    # Diversity ablation on current generator.
    abl_rows: List[Dict[str, Any]] = []
    if args.resume and OUT_ABL.exists():
        abl_rows = pd.read_csv(OUT_ABL).to_dict("records")
    if args.run_ablation:
        abl_methods = ["beam_search_value_lens", "MCTS_rollout_value_lens", "n_step_value_iteration_depth_3"]
        for ti, task in enumerate(tasks):
            for si in range(int(args.seeds)):
                seed = 4601 + 61 * ti + 7 * si
                for m in abl_methods:
                    for use_div in [0, 1]:
                        key = f"ablation|{task.domain}|{task.task_id}|{seed}|{max(depths)}|{m}|{use_div}"
                        if args.resume and key in completed:
                            continue
                        row, _ = run_planner(
                            task=task,
                            method=m,
                            generator="current_local_mutation_rewrite",
                            depth_limit=max(depths),
                            seed=seed,
                            max_frontier=int(args.max_frontier),
                            gamma=default_gamma,
                            beam_width=default_bw,
                            rollout_depth=default_rollout_depth,
                            rollouts_per_candidate=default_rollouts,
                            use_diversity=bool(use_div),
                        )
                        row["diversity_on"] = int(use_div)
                        abl_rows.append(row)
                        append_completed_key(OUT_CHECKPOINT, key)
                        completed.add(key)
    ablation_df = pd.DataFrame(abl_rows)

    method_df = pd.DataFrame(main_rows)
    path_df = pd.DataFrame(path_rows)
    # Filled inside finalize_outputs after oracle/static references are merged.
    fail_df = pd.DataFrame()
    results = finalize_outputs(
        method_df=method_df,
        sweep_df=sweep_df,
        ablation_df=ablation_df,
        path_df=path_df,
        fail_df=fail_df,
        depths=depths,
        seeds=int(args.seeds),
        n_tasks=int(len(tasks)),
        write_csv=True,
    )

    print(f"Wrote: {OUT_METHOD}")
    print(f"Wrote: {OUT_SWEEP}")
    print(f"Wrote: {OUT_GAP}")
    print(f"Wrote: {OUT_ABL}")
    print(f"Wrote: {OUT_PARETO}")
    print(f"Wrote: {OUT_PATH}")
    print(f"Wrote: {OUT_FAIL}")
    print(f"Wrote: {OUT_JSON}")
    print(f"Wrote: {OUT_REPORT}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
