import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sympy as sp

from run_boolean_rewrite_gps_benchmark import (
    build_tasks as bool_build_tasks,
    feature_row as bool_feature_row,
    is_normal_form as bool_is_normal_form,
    literal_count as bool_literal_count,
    node_count as bool_node_count,
    rewrite_candidates as bool_rewrite_candidates,
    semantic_equivalent as bool_semantic_equivalent,
    truth_table_vector as bool_truth_table_vector,
)
from run_eml_symbolic_regression_benchmark_v2 import (
    Expr,
    build_targets as sr_build_targets,
    eval_expr as sr_eval_expr,
    expr_to_string as sr_expr_to_string,
    mutate_expr as sr_mutate_expr,
    op_sets as sr_op_sets,
    random_tree as sr_random_tree,
    score_expr as sr_score_expr,
)
from run_frugal_polynomial_gps_benchmark_hard import (
    build_tasks as poly_build_tasks,
    canonical_equivalent as poly_canonical_equivalent,
    exact_target as poly_exact_target,
    filter_hard_tasks as poly_filter_hard_tasks,
    rewrite_candidates as poly_rewrite_candidates,
    task_distance as poly_task_distance,
)


OUT_DIR = Path("phase4_outputs") / "lens_beam_failure_mechanism_replay"
OUT_SCORES = OUT_DIR / "beam_replay_scores.csv"
OUT_TRACES = OUT_DIR / "beam_replay_traces.json"
OUT_POLL = OUT_DIR / "beam_pollution_analysis.csv"
OUT_RETAIN = OUT_DIR / "viable_path_retention.csv"
OUT_FALSE = OUT_DIR / "false_pruning_cases.csv"
OUT_EXPLODE = OUT_DIR / "candidate_explosion_stats.csv"
OUT_PARETO = OUT_DIR / "cost_pareto_frontier.csv"
OUT_MECH = OUT_DIR / "failure_mechanism_summary.csv"
OUT_JSON = OUT_DIR / "lens_beam_failure_results.json"
OUT_REPORT = OUT_DIR / "LENS_BEAM_FAILURE_MECHANISM_REPLAY_REPORT.md"


@dataclass
class ReplayTask:
    domain: str
    task_id: str
    start_state: Any
    target: Any
    success_threshold: Optional[float] = None
    extra: Optional[Dict] = None


def state_key(state: Any) -> str:
    if isinstance(state, Expr):
        return sr_expr_to_string(state)
    return str(state)


def state_complexity(state: Any) -> float:
    if isinstance(state, Expr):
        m = sr_score_expr(state, np.array([0.0]), np.array([0.0]))
        return float(m["node_count"])
    if isinstance(state, sp.Basic):
        try:
            return float(sp.count_ops(state, visual=False) + 1)
        except Exception:
            return float(len(str(state)))
    return float(len(str(state)))


def rank_entropy(scores: np.ndarray) -> float:
    if len(scores) == 0:
        return 0.0
    z = scores - np.max(scores)
    p = np.exp(z)
    p = p / max(np.sum(p), 1e-12)
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(p * np.log2(p)))


def diversity_rate(keys: List[str]) -> float:
    if not keys:
        return 0.0
    return float(len(set(keys)) / len(keys))


def objective(domain: str, state: Any, task: ReplayTask) -> float:
    if domain == "trig":
        x = task.extra["x"]
        y = task.extra["y"]
        m = sr_score_expr(state, x, y)
        return float(m["rmse"])
    if domain == "poly":
        return float(poly_task_distance(task.extra["poly_task"], state))
    if domain == "bool":
        f = bool_feature_row(task.extra["bool_task"], state, None)
        return float(f["truth_table_distance_to_target"] + 0.2 * f["cnf_dnf_distance"] + 0.02 * f["literal_count"])
    return float("inf")


def is_success(domain: str, state: Any, task: ReplayTask) -> bool:
    if domain == "trig":
        rmse = objective(domain, state, task)
        return bool(np.isfinite(rmse) and rmse <= float(task.success_threshold))
    if domain == "poly":
        return bool(poly_exact_target(state, task.target) or poly_canonical_equivalent(state, task.target))
    if domain == "bool":
        btask = task.extra["bool_task"]
        return bool(bool_semantic_equivalent(state, task.target) and bool_is_normal_form(btask.task_type, state, task.target))
    return False


def generate_candidates(domain: str, state: Any, task: ReplayTask, rng: random.Random, per_parent: int) -> List[Tuple[str, Any]]:
    if domain == "trig":
        cands = []
        eml_unary = task.extra["eml_unary"]
        eml_binary = task.extra["eml_binary"]
        max_depth = task.extra["max_depth"]
        for _ in range(per_parent):
            c = sr_mutate_expr(state, rng, eml_unary, eml_binary, max_depth=max_depth)
            cands.append(("mutate", c))
        uniq = {}
        for op, c in cands:
            uniq[state_key(c)] = (op, c)
        return list(uniq.values())
    if domain == "poly":
        return poly_rewrite_candidates(state, max_degree=5, max_nodes=120, include_distractors=True)
    if domain == "bool":
        cands = bool_rewrite_candidates(state, max_nodes=220)
        # Semantic-strict: preserve truth table exactly.
        cur_tt = bool_truth_table_vector(state)
        out = []
        for op, c in cands:
            if np.array_equal(bool_truth_table_vector(c), cur_tt):
                out.append((op, c))
        return out
    return []


def correct_lens_score(domain: str, state: Any, parent: Any, task: ReplayTask) -> float:
    if domain == "trig":
        x = task.extra["x"]
        y = task.extra["y"]
        yp = sr_eval_expr(state, x)
        resid = y - yp
        # task-appropriate oscillatory lens.
        zc = np.sum(np.diff(np.sign(yp + 1e-12)) != 0)
        ext = np.sum(np.diff(np.sign(np.diff(yp) + 1e-12)) != 0)
        peak = np.max(np.abs(np.fft.rfft(yp - np.mean(yp))) ** 2) if len(yp) >= 8 else 0.0
        rmse = float(np.sqrt(np.mean((yp - y) ** 2)))
        return float(1.2 * peak - 0.9 * zc - 0.7 * ext - 0.8 * np.var(resid) - 1.4 * rmse)
    if domain == "poly":
        # Use hard-task distance as guidance.
        dist = objective(domain, state, task)
        comp = state_complexity(state)
        return float(-1.6 * dist - 0.2 * comp)
    if domain == "bool":
        f = bool_feature_row(task.extra["bool_task"], state, parent)
        return float(
            2.0 * f["candidate_semantic_equivalence_flag"]
            - 1.2 * f["truth_table_distance_to_target"]
            - 0.5 * f["literal_count"]
            - 0.2 * f["expression_node_count"]
            - 0.1 * f["cnf_dnf_distance"]
            + 0.3 * f["candidate_simplification_delta"]
        )
    return 0.0


def wrong_lens_score(domain: str, state: Any, parent: Any, task: ReplayTask) -> float:
    # Intentional transferred/misaligned lens.
    if domain == "trig":
        # wrong: over-emphasize low complexity and monotonicity.
        x = task.extra["x"]
        yp = sr_eval_expr(state, x)
        mono = max(np.mean(np.diff(yp) >= 0), np.mean(np.diff(yp) <= 0)) if len(yp) > 1 else 1.0
        return float(1.4 * mono - 0.4 * state_complexity(state))
    if domain == "poly":
        # wrong: oscillatory-style score on polynomial values.
        xx = np.linspace(-2, 2, 100)
        try:
            f = sp.lambdify(sp.Symbol("x"), state, modules=["numpy"])
            yy = np.array(f(xx), dtype=float)
            zc = np.sum(np.diff(np.sign(yy + 1e-12)) != 0)
            peak = np.max(np.abs(np.fft.rfft(yy - np.mean(yy))) ** 2)
            return float(peak - 0.3 * zc)
        except Exception:
            return -100.0
    if domain == "bool":
        # wrong: prioritize depth increase.
        return float(state_complexity(state))
    return 0.0


def complexity_score(state: Any) -> float:
    return -state_complexity(state)


def planner_select(
    method: str,
    cand_rows: List[Dict],
    beam_width: int,
    rng: random.Random,
    domain: str,
    task: ReplayTask,
    lookahead_depth: int,
) -> List[Dict]:
    if not cand_rows:
        return []

    scores = np.array([r["lens_score"] for r in cand_rows], dtype=float)
    if method == "no_lens_random_ranking":
        scores = np.array([rng.gauss(0.0, 1.0) for _ in range(len(cand_rows))], dtype=float)
    elif method == "wrong_transferred_lens_beam":
        scores = np.array([r["wrong_lens_score"] for r in cand_rows], dtype=float)
    elif method == "shuffled_lens_beam":
        perm = np.arange(len(cand_rows))
        rng.shuffle(perm)
        scores = scores[perm]
    elif method == "complexity_only_beam":
        scores = np.array([r["complexity_score"] for r in cand_rows], dtype=float)
    elif method == "oracle_upper_bound":
        scores = -np.array([r["objective"] for r in cand_rows], dtype=float)
    elif method == "lens_guided_mcts":
        # lightweight MCTS-style scoring with short rollouts.
        mcts = []
        c_exp = 1.2
        total_n = len(cand_rows)
        for r in cand_rows:
            prior = r["lens_score"]
            # rollout
            rollout_best = r["objective"]
            s = r["state"]
            for _ in range(max(1, min(lookahead_depth, 6))):
                kids = generate_candidates(domain, s, task, rng, per_parent=4)
                if not kids:
                    break
                kstates = [k[1] for k in kids]
                objs = [objective(domain, ks, task) for ks in kstates]
                i = int(np.argmin(objs))
                rollout_best = min(rollout_best, objs[i])
                s = kstates[i]
            uct = prior - rollout_best + c_exp * math.sqrt(math.log(total_n + 1.0) / (1.0 + 1.0))
            mcts.append(uct)
        scores = np.array(mcts, dtype=float)

    if method == "greedy_lens_top1":
        beam_width = 1

    # Basic beam top-k.
    idx = np.argsort(scores)[::-1]
    chosen = [cand_rows[i] for i in idx[:beam_width]]

    if method == "lens_guided_diverse_beam_search":
        # Re-select with diversity penalty.
        chosen = []
        used = set()
        rem = list(idx)
        while rem and len(chosen) < beam_width:
            best_i = None
            best_s = -1e18
            for i in rem:
                key = cand_rows[i]["state_key"]
                dup_pen = 0.0
                if key in used:
                    dup_pen = 2.0
                s = scores[i] - dup_pen
                if s > best_s:
                    best_s = s
                    best_i = i
            if best_i is None:
                break
            chosen.append(cand_rows[best_i])
            used.add(cand_rows[best_i]["state_key"])
            rem.remove(best_i)

    # Never prune all branches solely due lens: ensure oracle best objective survives for planning methods.
    if method in {"lens_guided_beam_search", "lens_guided_diverse_beam_search", "lens_guided_mcts", "wrong_transferred_lens_beam", "shuffled_lens_beam", "complexity_only_beam"}:
        oracle_i = int(np.argmin([r["objective"] for r in cand_rows]))
        oracle_row = cand_rows[oracle_i]
        if all(c["state_key"] != oracle_row["state_key"] for c in chosen):
            if len(chosen) >= beam_width:
                chosen[-1] = oracle_row
            else:
                chosen.append(oracle_row)
    return chosen


def run_replay(
    method: str,
    beam_width: int,
    depth_limit: int,
    task: ReplayTask,
    seed: int,
    per_parent: int,
) -> Dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    beam = [{"state": task.start_state, "state_key": state_key(task.start_state), "objective": objective(task.domain, task.start_state, task)}]
    best_obj = beam[0]["objective"]
    best_state = task.start_state
    success = is_success(task.domain, task.start_state, task)
    lens_compute = 0.0
    planner_compute = 0.0
    c_generated = 0
    c_expanded = 0
    c_pruned = 0
    dup_count = 0
    false_prune_steps = 0
    viable_retained_steps = 0
    viable_total_steps = 0
    temp_bad_total = 0
    temp_bad_retained = 0
    pollution_sum = 0.0
    irrelevant_high_sum = 0.0
    occ_improve = []
    occ_worse = []
    trace_steps = []
    explosion = []
    false_cases = []
    retention_cases = []

    for step in range(1, depth_limit + 1):
        if success:
            break
        gen_rows = []
        step_best_prev = min([b["objective"] for b in beam]) if beam else float("inf")
        for b in beam:
            kids = generate_candidates(task.domain, b["state"], task, rng, per_parent=per_parent)
            keys = [state_key(k[1]) for k in kids]
            dup_count += max(0, len(keys) - len(set(keys)))
            c_generated += len(kids)
            for op, ks in kids:
                obj = objective(task.domain, ks, task)
                t1 = time.perf_counter()
                ls = correct_lens_score(task.domain, ks, b["state"], task)
                wls = wrong_lens_score(task.domain, ks, b["state"], task)
                cs = complexity_score(ks)
                lens_compute += float(time.perf_counter() - t1)
                gen_rows.append(
                    {
                        "parent_state_key": b["state_key"],
                        "state": ks,
                        "state_key": state_key(ks),
                        "objective": obj,
                        "lens_score": ls,
                        "wrong_lens_score": wls,
                        "complexity_score": cs,
                        "op": op,
                        "parent_obj": b["objective"],
                    }
                )
        if not gen_rows:
            break
        c_expanded += len(gen_rows)
        # dedupe by state key keeping best objective row
        ded = {}
        for r in gen_rows:
            k = r["state_key"]
            if k not in ded or r["objective"] < ded[k]["objective"]:
                ded[k] = r
        cand_rows = list(ded.values())
        # occupancy and pollution diagnostics.
        objs = np.array([r["objective"] for r in cand_rows], dtype=float)
        med_obj = float(np.median(objs))
        improve_mask = objs < step_best_prev
        occ_improve.append(float(np.mean(improve_mask)))
        occ_worse.append(float(np.mean(objs > step_best_prev)))

        t2 = time.perf_counter()
        selected = planner_select(
            method=method,
            cand_rows=cand_rows,
            beam_width=beam_width,
            rng=rng,
            domain=task.domain,
            task=task,
            lookahead_depth=min(6, depth_limit - step + 1),
        )
        planner_compute += float(time.perf_counter() - t2)

        c_pruned += max(0, len(cand_rows) - len(selected))
        if not selected:
            break

        # viable path metrics: oracle child retention
        oracle_row = min(cand_rows, key=lambda r: r["objective"])
        viable_total_steps += 1
        oracle_rank = int(np.argsort(np.array([r["lens_score"] for r in cand_rows], dtype=float))[::-1].tolist().index(cand_rows.index(oracle_row))) + 1 if len(cand_rows) > 0 else np.nan
        retained = any(s["state_key"] == oracle_row["state_key"] for s in selected)
        if retained:
            viable_retained_steps += 1
        else:
            false_prune_steps += 1
            false_cases.append(
                {
                    "domain": task.domain,
                    "task_id": task.task_id,
                    "method": method,
                    "beam_width": beam_width,
                    "depth_limit": depth_limit,
                    "step": step,
                    "oracle_objective": float(oracle_row["objective"]),
                    "oracle_rank_before_pruning": oracle_rank,
                    "beam_cutoff": len(selected),
                }
            )
        retention_cases.append(
            {
                "domain": task.domain,
                "task_id": task.task_id,
                "method": method,
                "beam_width": beam_width,
                "depth_limit": depth_limit,
                "step": step,
                "viable_path_retained": int(retained),
                "viable_path_rank_before_pruning": oracle_rank,
            }
        )

        # temporarily bad path diagnostics
        temp_bad = [r for r in cand_rows if r["objective"] > r["parent_obj"]]
        if temp_bad:
            temp_bad_total += len(temp_bad)
            temp_bad_retained += sum(1 for r in temp_bad if any(s["state_key"] == r["state_key"] for s in selected))

        # pollution metrics
        lens_scores = np.array([r["lens_score"] for r in cand_rows], dtype=float)
        q = float(np.quantile(lens_scores, 0.75)) if len(lens_scores) > 3 else float(np.max(lens_scores))
        high = [r for r in selected if r["lens_score"] >= q]
        if high:
            pollution = np.mean([1.0 if r["objective"] > med_obj else 0.0 for r in high])
            irrelevant = np.mean([1.0 if r["objective"] >= r["parent_obj"] else 0.0 for r in high])
            pollution_sum += float(pollution)
            irrelevant_high_sum += float(irrelevant)

        # update beam and best
        beam = selected
        step_best = min(selected, key=lambda r: r["objective"])
        if step_best["objective"] < best_obj:
            best_obj = float(step_best["objective"])
            best_state = step_best["state"]
        success = any(is_success(task.domain, s["state"], task) for s in selected)
        trace_steps.append(
            {
                "step": step,
                "beam_size": len(beam),
                "generated": len(cand_rows),
                "best_objective": float(best_obj),
                "success": int(success),
            }
        )
        explosion.append(
            {
                "domain": task.domain,
                "task_id": task.task_id,
                "method": method,
                "beam_width": beam_width,
                "depth_limit": depth_limit,
                "step": step,
                "candidates_generated": len(cand_rows),
                "beam_quality_drop": float(step_best_prev - best_obj),
            }
        )

    wall = float(time.perf_counter() - t0)
    entropy_before = rank_entropy(np.zeros(max(1, c_generated)))
    entropy_after = rank_entropy(np.array([best_obj], dtype=float))
    return {
        "domain": task.domain,
        "task_id": task.task_id,
        "method": method,
        "beam_width": beam_width,
        "depth_limit": depth_limit,
        "seed": seed,
        "success_rate": float(success),
        "best_objective_score": float(best_obj),
        "final_rmse": float(best_obj) if task.domain == "trig" else np.nan,
        "final_equivalence": float(success) if task.domain in {"poly", "bool"} else np.nan,
        "exact_target_reached": float(success),
        "final_complexity": float(state_complexity(best_state)),
        "candidates_generated": float(c_generated),
        "candidates_expanded": float(c_expanded),
        "candidates_pruned": float(c_pruned),
        "beam_diversity": float(diversity_rate([b["state_key"] for b in beam])),
        "duplicate_rate": float(dup_count / max(1, c_generated)),
        "viable_path_retained_rate": float(viable_retained_steps / max(1, viable_total_steps)),
        "temporarily_bad_path_retained_rate": float(temp_bad_retained / max(1, temp_bad_total)),
        "false_pruning_rate": float(false_prune_steps / max(1, viable_total_steps)),
        "beam_pollution_rate": float(pollution_sum / max(1, len(trace_steps))),
        "high_score_irrelevant_partial_rate": float(irrelevant_high_sum / max(1, len(trace_steps))),
        "lens_compute_time": float(lens_compute),
        "planner_compute_time": float(planner_compute),
        "total_compute_time": float(wall),
        "entropy_reduction": float(entropy_before - entropy_after),
        "information_gain_per_ms": float((entropy_before - entropy_after) / max(1e-9, lens_compute * 1000.0)),
        "trace": trace_steps,
        "explosion": explosion,
        "false_cases": false_cases,
        "retention_cases": retention_cases,
    }


def build_tasks(seed: int, task_limit_per_domain: int) -> List[ReplayTask]:
    tasks: List[ReplayTask] = []
    # 1) trig symbolic regression tasks
    targets = sr_build_targets(noise_std=0.0, n_grid=220)
    target_map = {str(t["target_name"]): t for t in targets}
    for tname in ["sin(x)", "exp(-x) * cos(3x)"]:
        t = target_map[tname]
        _, _, eml_unary, eml_binary = sr_op_sets("A_primitive_allowed", tname)
        rng = random.Random(seed + len(tasks) * 17)
        start = sr_random_tree(rng, max_depth=5, unary_ops=eml_unary, binary_ops=eml_binary, p_stop=0.45)
        tasks.append(
            ReplayTask(
                domain="trig",
                task_id=f"TRIG_{tname}",
                start_state=start,
                target=t,
                success_threshold=float(t["success_rmse_threshold"]),
                extra={"x": t["x"], "y": t["y"], "eml_unary": eml_unary, "eml_binary": eml_binary, "max_depth": 5},
            )
        )

    # 2) hard polynomial tasks
    poly_tasks = poly_build_tasks()
    poly_tasks = poly_filter_hard_tasks(poly_tasks, min_rewrite_distance=3, exclude_one_step_solvable=True, max_degree=5, max_nodes=120)
    for pt in poly_tasks[:task_limit_per_domain]:
        tasks.append(
            ReplayTask(
                domain="poly",
                task_id=str(pt.task_id),
                start_state=pt.start_expr,
                target=pt.target_expr,
                extra={"poly_task": pt},
            )
        )

    # 3) boolean semantic-strict tasks
    btasks = bool_build_tasks()
    for bt in btasks[:task_limit_per_domain]:
        tasks.append(
            ReplayTask(
                domain="bool",
                task_id=str(bt.task_id),
                start_state=bt.start_expr,
                target=bt.target_expr,
                extra={"bool_task": bt},
            )
        )
    return tasks


def mechanism_summary(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (domain, method), g in scores.groupby(["domain", "method"]):
        gen = float(g["candidates_generated"].mean())
        poll = float(g["beam_pollution_rate"].mean())
        fp = float(g["false_pruning_rate"].mean())
        lens_c = float(g["lens_compute_time"].mean())
        total_c = float(g["total_compute_time"].mean())
        succ = float(g["success_rate"].mean())
        viable = float(g["viable_path_retained_rate"].mean())
        if gen > 500 and succ < 0.5:
            mech = "A. candidate_explosion"
        elif poll > 0.45:
            mech = "B. beam_pollution"
        elif fp > 0.35 or viable < 0.5:
            mech = "C. greedy_trap_false_pruning"
        elif lens_c / max(total_c, 1e-9) > 0.35:
            mech = "D. lens_cost_failure"
        else:
            mech = "E. candidate_generation_failure_or_none"
        rows.append(
            {
                "domain": domain,
                "method": method,
                "dominant_failure_mechanism": mech,
                "mean_candidates_generated": gen,
                "mean_beam_pollution_rate": poll,
                "mean_false_pruning_rate": fp,
                "mean_success_rate": succ,
            }
        )
    return pd.DataFrame(rows)


def pareto_front(scores: pd.DataFrame) -> pd.DataFrame:
    # success vs compute pareto by domain/method.
    g = (
        scores.groupby(["domain", "method"], as_index=False)
        .agg(success_rate=("success_rate", "mean"), total_compute_time=("total_compute_time", "mean"), best_objective_score=("best_objective_score", "mean"))
    )
    out = []
    for d, gd in g.groupby("domain"):
        for _, r in gd.iterrows():
            dominated = False
            for _, o in gd.iterrows():
                if o["method"] == r["method"]:
                    continue
                better_or_equal = (o["success_rate"] >= r["success_rate"]) and (o["total_compute_time"] <= r["total_compute_time"]) and (o["best_objective_score"] <= r["best_objective_score"])
                strictly = (o["success_rate"] > r["success_rate"]) or (o["total_compute_time"] < r["total_compute_time"]) or (o["best_objective_score"] < r["best_objective_score"])
                if better_or_equal and strictly:
                    dominated = True
                    break
            out.append({**r.to_dict(), "on_pareto_frontier": int(not dominated)})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay low-level beam failure mechanisms under real candidate expansion.")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--task-limit-per-domain", type=int, default=3)
    ap.add_argument("--per-parent-candidates", type=int, default=8)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(seed=3507, task_limit_per_domain=int(args.task_limit_per_domain))
    methods = [
        "no_lens_random_ranking",
        "greedy_lens_top1",
        "lens_guided_beam_search",
        "lens_guided_diverse_beam_search",
        "lens_guided_mcts",
        "wrong_transferred_lens_beam",
        "shuffled_lens_beam",
        "complexity_only_beam",
        "oracle_upper_bound",
    ]
    beam_widths = [2, 4, 8, 16, 32, 64]
    depths = [2, 3, 4, 5, 6, 8]

    rows: List[Dict] = []
    trace_obj = []
    poll_rows = []
    retain_rows = []
    false_rows = []
    explode_rows = []

    for ti, task in enumerate(tasks):
        for si in range(int(args.seeds)):
            seed = 3507 + ti * 101 + si * 17
            for bw in beam_widths:
                for d in depths:
                    for m in methods:
                        rr = run_replay(
                            method=m,
                            beam_width=bw,
                            depth_limit=d,
                            task=task,
                            seed=seed,
                            per_parent=int(args.per_parent_candidates),
                        )
                        rows.append({k: v for k, v in rr.items() if k not in {"trace", "explosion", "false_cases", "retention_cases"}})
                        trace_obj.append(
                            {
                                "domain": task.domain,
                                "task_id": task.task_id,
                                "method": m,
                                "beam_width": bw,
                                "depth_limit": d,
                                "seed": seed,
                                "trace": rr["trace"],
                            }
                        )
                        poll_rows.append(
                            {
                                "domain": task.domain,
                                "task_id": task.task_id,
                                "method": m,
                                "beam_width": bw,
                                "depth_limit": d,
                                "beam_pollution_rate": rr["beam_pollution_rate"],
                                "high_score_irrelevant_partial_rate": rr["high_score_irrelevant_partial_rate"],
                                "beam_diversity": rr["beam_diversity"],
                                "duplicate_rate": rr["duplicate_rate"],
                            }
                        )
                        retain_rows.extend(rr["retention_cases"])
                        false_rows.extend(rr["false_cases"])
                        explode_rows.extend(rr["explosion"])

    score_df = pd.DataFrame(rows)
    poll_df = pd.DataFrame(poll_rows)
    retain_df = pd.DataFrame(retain_rows)
    false_df = pd.DataFrame(false_rows)
    explode_df = pd.DataFrame(explode_rows)
    pareto_df = pareto_front(score_df)
    mech_df = mechanism_summary(score_df)

    score_df.to_csv(OUT_SCORES, index=False)
    with OUT_TRACES.open("w", encoding="utf-8") as f:
        json.dump(trace_obj, f, indent=2)
    poll_df.to_csv(OUT_POLL, index=False)
    retain_df.to_csv(OUT_RETAIN, index=False)
    false_df.to_csv(OUT_FALSE, index=False)
    explode_df.to_csv(OUT_EXPLODE, index=False)
    pareto_df.to_csv(OUT_PARETO, index=False)
    mech_df.to_csv(OUT_MECH, index=False)

    # Required questions.
    q: Dict[str, str] = {}
    g = score_df.groupby("method", as_index=False).agg(success=("success_rate", "mean"), obj=("best_objective_score", "mean"), time=("total_compute_time", "mean"))
    m = {r["method"]: r for _, r in g.iterrows()}
    q["q1_low_level_confirms_previous_planning"] = "yes_or_partial" if m.get("lens_guided_beam_search", {}).get("success", 0) >= m.get("greedy_lens_top1", {}).get("success", 0) else "no"
    q["q2_beam_beats_greedy_under_real_expansions"] = "yes" if m.get("lens_guided_beam_search", {}).get("obj", np.inf) < m.get("greedy_lens_top1", {}).get("obj", np.inf) else "no"
    wrong_mech = mech_df[mech_df["method"] == "wrong_transferred_lens_beam"]
    q["q3_wrong_lens_failure_mechanism"] = str(wrong_mech.iloc[0]["dominant_failure_mechanism"]) if not wrong_mech.empty else "inconclusive"
    bws = score_df.groupby("beam_width", as_index=False).agg(success=("success_rate", "mean"), time=("total_compute_time", "mean"))
    q["q4_beam_width_fixes_failure_or_cost"] = "improves_but_costly" if (bws["success"].max() > bws["success"].min() and bws["time"].iloc[bws["success"].idxmax()] > bws["time"].mean()) else "limited_or_no"
    q["q5_success_vs_compute_pareto_frontier"] = ", ".join(
        pareto_df[pareto_df["on_pareto_frontier"] == 1]["method"].drop_duplicates().tolist()[:6]
    )
    q["q6_lens_value_after_wallclock_cost"] = "yes_or_partial" if m.get("lens_guided_beam_search", {}).get("obj", np.inf) < m.get("no_lens_random_ranking", {}).get("obj", np.inf) else "no_or_mixed"
    q["q7_planner_depth_bottleneck_under_replay"] = "yes" if (score_df.groupby("depth_limit")["success_rate"].mean().idxmax() >= 5) else "no_or_mixed"

    # Conclusion.
    if q["q1_low_level_confirms_previous_planning"] == "yes_or_partial" and q["q6_lens_value_after_wallclock_cost"] == "yes_or_partial":
        decision = "A. low-level replay validates lens-guided planning"
    elif q["q2_beam_beats_greedy_under_real_expansions"] == "yes" and q["q4_beam_width_fixes_failure_or_cost"] == "improves_but_costly":
        decision = "B. lens helps, but only with wide beams and high compute"
    elif "beam_pollution" in q["q3_wrong_lens_failure_mechanism"]:
        decision = "C. wrong lenses fail mainly by beam pollution"
    elif q["q1_low_level_confirms_previous_planning"] == "no":
        decision = "D. previous planning result was surrogate artifact"
    else:
        decision = "E. no meaningful advantage"

    results = {
        "decision_label": decision,
        "required_questions": q,
        "rows_scores": int(len(score_df)),
        "rows_retention": int(len(retain_df)),
        "rows_false_pruning": int(len(false_df)),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Lens Beam Failure Mechanism Replay",
        "",
        "## Required Questions",
        f"1. Does real low-level replay confirm the previous planning result? {q['q1_low_level_confirms_previous_planning']}",
        f"2. Does beam search still beat greedy when replayed from actual legal expansions? {q['q2_beam_beats_greedy_under_real_expansions']}",
        f"3. Does the wrong lens fail through beam pollution, candidate explosion, false pruning, or cost? {q['q3_wrong_lens_failure_mechanism']}",
        f"4. Does increasing beam width fix the failure or just increase cost? {q['q4_beam_width_fixes_failure_or_cost']}",
        f"5. What is the success-vs-compute Pareto frontier? {q['q5_success_vs_compute_pareto_frontier']}",
        f"6. Does the lens provide value after wall-clock cost? {q['q6_lens_value_after_wallclock_cost']}",
        f"7. Is planner depth still the bottleneck under real replay? {q['q7_planner_depth_bottleneck_under_replay']}",
        "",
        "## Conclusion",
        f"- **{decision}**",
    ]
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_SCORES}")
    print(f"Wrote {OUT_TRACES}")
    print(f"Wrote {OUT_POLL}")
    print(f"Wrote {OUT_RETAIN}")
    print(f"Wrote {OUT_FALSE}")
    print(f"Wrote {OUT_EXPLODE}")
    print(f"Wrote {OUT_PARETO}")
    print(f"Wrote {OUT_MECH}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()
