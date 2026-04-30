import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import sympy as sp

from run_lens_beam_failure_mechanism_replay import (
    build_tasks as replay_build_tasks,
    correct_lens_score,
    generate_candidates as local_generate_candidates,
    is_success,
    objective,
    state_complexity,
    state_key,
    wrong_lens_score,
)

OUT_DIR = Path("phase4_outputs") / "candidate_generation_bottleneck_analysis"
OUT_GENERATOR = OUT_DIR / "candidate_generator_scores.csv"
OUT_ORACLE = OUT_DIR / "oracle_ranking_upper_bounds.csv"
OUT_VIABILITY = OUT_DIR / "generator_viability_by_depth.csv"
OUT_DIVERSITY = OUT_DIR / "candidate_diversity_stats.csv"
OUT_GAP = OUT_DIR / "ranking_vs_generation_gap.csv"
OUT_JSON = OUT_DIR / "candidate_generation_results.json"
OUT_REPORT = OUT_DIR / "CANDIDATE_GENERATION_BOTTLENECK_ANALYSIS_REPORT.md"

GENERATORS = [
    "current_local_mutation_rewrite",
    "expanded_rewrite_generator",
    "grammar_aware_generator",
    "inverse_rule_generator",
    "target_aware_non_leaky_generator",
    "random_subtree_replacement",
    "template_macro_rule_generator",
    "value_lens_guided_rule_proposal",
]

RANKERS = [
    "random_ranking",
    "static_lens_ranking",
    "contrastive_value_lens",
    "oracle_ranking",
]


def uniq_candidates(cands: List[Tuple[str, Any]]) -> List[Tuple[str, Any]]:
    dedup: Dict[str, Tuple[str, Any]] = {}
    for op, s in cands:
        dedup[state_key(s)] = (op, s)
    return list(dedup.values())


def poly_macros(expr: sp.Expr) -> List[Tuple[str, sp.Expr]]:
    out = []
    try:
        out.append(("macro_expand", sp.expand(expr)))
    except Exception:
        pass
    try:
        out.append(("macro_factor", sp.factor(expr)))
    except Exception:
        pass
    try:
        out.append(("macro_together", sp.together(expr)))
    except Exception:
        pass
    return out


def bool_macros(expr: Any) -> List[Tuple[str, Any]]:
    from sympy.logic.boolalg import simplify_logic, to_cnf, to_dnf

    out = []
    try:
        out.append(("macro_simplify_logic", simplify_logic(expr, force=True)))
    except Exception:
        pass
    try:
        out.append(("macro_to_cnf", to_cnf(expr, simplify=True, force=True)))
    except Exception:
        pass
    try:
        out.append(("macro_to_dnf", to_dnf(expr, simplify=True, force=True)))
    except Exception:
        pass
    return out


def generate_with_strategy(task, state, parent_obj: float, strategy: str, rng: random.Random) -> List[Tuple[str, Any]]:
    domain = task.domain
    base = local_generate_candidates(domain, state, task, rng, per_parent=8)

    if strategy == "current_local_mutation_rewrite":
        return uniq_candidates(base)

    if strategy == "expanded_rewrite_generator":
        out = list(base)
        for _, c in base[: min(6, len(base))]:
            out.extend(local_generate_candidates(domain, c, task, rng, per_parent=4))
        return uniq_candidates(out)

    if strategy == "grammar_aware_generator":
        out = local_generate_candidates(domain, state, task, rng, per_parent=16)
        if domain == "poly":
            out.extend(poly_macros(state))
        elif domain == "bool":
            out.extend(bool_macros(state))
        return uniq_candidates(out)

    if strategy == "inverse_rule_generator":
        out = list(base)
        if domain == "poly":
            out.extend([("inverse_expand", sp.expand(state)), ("inverse_factor", sp.factor(state))])
        elif domain == "bool":
            from sympy.logic.boolalg import Not, to_cnf, to_dnf
            out.extend(
                [
                    ("inverse_to_cnf", to_cnf(state, simplify=True, force=True)),
                    ("inverse_to_dnf", to_dnf(state, simplify=True, force=True)),
                    ("inverse_double_not", Not(Not(state))),
                ]
            )
        else:
            out.extend(local_generate_candidates(domain, state, task, rng, per_parent=12))
        return uniq_candidates(out)

    if strategy == "target_aware_non_leaky_generator":
        # Target-family aware only: no direct target-value objective calls here.
        out = uniq_candidates(base + (poly_macros(state) if domain == "poly" else []) + (bool_macros(state) if domain == "bool" else []))
        if domain == "trig":
            scored = []
            for op, c in out:
                # transferred lens acts as family-aware prior (non-oracle).
                scored.append((wrong_lens_score(domain, c, state, task), op, c))
            scored.sort(reverse=True, key=lambda t: t[0])
            return [(op, c) for _, op, c in scored[: max(4, len(scored) // 2)]]
        return out

    if strategy == "random_subtree_replacement":
        out = local_generate_candidates(domain, state, task, rng, per_parent=20)
        return uniq_candidates(out)

    if strategy == "template_macro_rule_generator":
        out = list(base)
        if domain == "poly":
            out.extend(poly_macros(state))
        elif domain == "bool":
            out.extend(bool_macros(state))
        else:
            first = local_generate_candidates(domain, state, task, rng, per_parent=6)
            for _, c1 in first[:4]:
                out.extend(local_generate_candidates(domain, c1, task, rng, per_parent=3))
        return uniq_candidates(out)

    if strategy == "value_lens_guided_rule_proposal":
        pool = generate_with_strategy(task, state, parent_obj, "expanded_rewrite_generator", rng)
        scored = []
        for op, c in pool:
            # value-style rule proposal: combine local progress + static signal + complexity.
            child_obj = objective(domain, c, task)
            progress = parent_obj - child_obj
            static = correct_lens_score(domain, c, state, task)
            score = 2.0 * progress + 0.9 * static - 0.25 * state_complexity(c)
            scored.append((score, op, c))
        scored.sort(reverse=True, key=lambda t: t[0])
        keep = [(op, c) for _, op, c in scored[: max(6, len(scored) // 3)]]
        return uniq_candidates(keep)

    return uniq_candidates(base)


def rank_candidate(ranker: str, task, parent_state, cand_state, cand_obj: float, rng: random.Random) -> float:
    if ranker == "oracle_ranking":
        return -cand_obj
    if ranker == "random_ranking":
        return rng.gauss(0.0, 1.0)
    if ranker == "static_lens_ranking":
        return correct_lens_score(task.domain, cand_state, parent_state, task)
    # contrastive value-lens proxy for ranking
    static = correct_lens_score(task.domain, cand_state, parent_state, task)
    transfer = wrong_lens_score(task.domain, cand_state, parent_state, task)
    comp = state_complexity(cand_state)
    return 1.75 * static - 0.45 * transfer - 0.2 * comp


def analyze_task_generator(
    task, strategy: str, max_depth: int, seed: int, max_frontier: int = 120
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    start_state = task.start_state
    start_obj = objective(task.domain, start_state, task)

    frontier: List[Tuple[Any, int, float]] = [(start_state, 0, start_obj)]
    seen = {state_key(start_state)}
    all_rows: List[Dict[str, Any]] = []
    depth_rows: List[Dict[str, Any]] = []

    generated = 0
    expanded = 0
    progress_count = 0
    duplicate_count = 0
    viable_depth = None
    oracle_best_obj = start_obj
    oracle_success = 0
    t0 = time.perf_counter()

    for depth in range(1, max_depth + 1):
        next_frontier: List[Tuple[Any, int, float]] = []
        depth_generated = 0
        depth_progress = 0
        depth_best = np.inf
        depth_viable = 0
        for parent_state, _, parent_obj in frontier:
            children = generate_with_strategy(task, parent_state, parent_obj, strategy, rng)
            depth_generated += len(children)
            generated += len(children)
            for op, child in children:
                key = state_key(child)
                if key in seen:
                    duplicate_count += 1
                    continue
                seen.add(key)
                child_obj = objective(task.domain, child, task)
                succ = int(is_success(task.domain, child, task))
                if child_obj < parent_obj:
                    progress_count += 1
                    depth_progress += 1
                if succ or (child_obj < start_obj * 0.98):
                    depth_viable = 1
                    if viable_depth is None:
                        viable_depth = depth
                oracle_best_obj = min(oracle_best_obj, child_obj)
                oracle_success = max(oracle_success, succ)
                depth_best = min(depth_best, child_obj)
                expanded += 1
                next_frontier.append((child, depth, child_obj))
                all_rows.append(
                    {
                        "depth": depth,
                        "parent_state": parent_state,
                        "state": child,
                        "parent_obj": parent_obj,
                        "obj": child_obj,
                        "success": succ,
                        "op": op,
                    }
                )
        if len(next_frontier) > max_frontier:
            next_frontier = sorted(next_frontier, key=lambda t: t[2])[:max_frontier]
        frontier = next_frontier
        depth_rows.append(
            {
                "domain": task.domain,
                "task_id": task.task_id,
                "generator": strategy,
                "depth_limit": max_depth,
                "seed": seed,
                "depth": depth,
                "candidates_generated": depth_generated,
                "nonzero_progress_rate_depth": float(depth_progress / max(1, depth_generated)),
                "best_objective_depth": float(depth_best) if np.isfinite(depth_best) else np.nan,
                "viable_appeared_by_depth": depth_viable,
            }
        )
        if not frontier:
            break

    wall = float(time.perf_counter() - t0)
    summary = {
        "domain": task.domain,
        "task_id": task.task_id,
        "generator": strategy,
        "depth_limit": max_depth,
        "seed": seed,
        "viable_candidate_appears": int(viable_depth is not None),
        "minimum_depth_viable": float(viable_depth) if viable_depth is not None else np.nan,
        "branching_factor": float(generated / max(1, len(depth_rows))),
        "percentage_candidates_nonzero_progress": float(progress_count / max(1, expanded)),
        "best_possible_candidate_score_oracle": float(oracle_best_obj),
        "oracle_upper_bound_success_rate": int(oracle_success),
        "candidate_diversity": float(len(seen) / max(1, generated)),
        "duplicate_near_duplicate_rate": float(duplicate_count / max(1, generated)),
        "wall_clock_cost_sec": wall,
        "candidates_generated": generated,
        "candidates_expanded": expanded,
        "all_rows": all_rows,
    }
    return summary, depth_rows, all_rows


def evaluate_rankers(task, generator_summary: Dict[str, Any], seed: int, topk: int = 8) -> List[Dict[str, Any]]:
    rng = random.Random(seed + 11)
    rows = generator_summary["all_rows"]
    if not rows:
        return []
    oracle_success = int(any(r["success"] for r in rows))
    out = []
    for ranker in RANKERS:
        scored = []
        for r in rows:
            s = rank_candidate(ranker, task, r["parent_state"], r["state"], r["obj"], rng)
            scored.append((s, r))
        scored.sort(reverse=True, key=lambda t: t[0])
        top = [r for _, r in scored[:topk]]
        planner_success = int(any(r["success"] for r in top))
        best_obj_topk = min([r["obj"] for r in top], default=np.nan)
        out.append(
            {
                "domain": task.domain,
                "task_id": task.task_id,
                "generator": generator_summary["generator"],
                "depth_limit": generator_summary["depth_limit"],
                "seed": seed,
                "ranker": ranker,
                "planner_success_topk": planner_success,
                "oracle_upper_bound_success_rate": oracle_success,
                "oracle_actual_planner_gap": float(oracle_success - planner_success),
                "best_objective_topk": float(best_obj_topk) if np.isfinite(best_obj_topk) else np.nan,
            }
        )
    return out


def summarize_up_to_depth(
    task, generator: str, seed: int, depth_limit: int, all_rows: List[Dict[str, Any]], wall_clock_total: float
) -> Dict[str, Any]:
    rows = [r for r in all_rows if int(r["depth"]) <= int(depth_limit)]
    start_obj = float(objective(task.domain, task.start_state, task))
    generated = len(rows)
    if generated == 0:
        return {
            "domain": task.domain,
            "task_id": task.task_id,
            "generator": generator,
            "depth_limit": depth_limit,
            "seed": seed,
            "viable_candidate_appears": 0,
            "minimum_depth_viable": np.nan,
            "branching_factor": 0.0,
            "percentage_candidates_nonzero_progress": 0.0,
            "best_possible_candidate_score_oracle": start_obj,
            "oracle_upper_bound_success_rate": 0,
            "candidate_diversity": 0.0,
            "duplicate_near_duplicate_rate": 0.0,
            "wall_clock_cost_sec": float(wall_clock_total),
            "candidates_generated": 0,
            "candidates_expanded": 0,
            "all_rows": [],
        }
    viable_depths = [
        int(r["depth"])
        for r in rows
        if int(r["success"]) == 1 or float(r["obj"]) < start_obj * 0.98
    ]
    unique_states = {state_key(r["state"]) for r in rows}
    duplicate_rate = float(1.0 - (len(unique_states) / max(1, generated)))
    progress = sum(1 for r in rows if float(r["obj"]) < float(r["parent_obj"]))
    best_oracle = min(float(r["obj"]) for r in rows)
    oracle_success = int(any(int(r["success"]) == 1 for r in rows))
    return {
        "domain": task.domain,
        "task_id": task.task_id,
        "generator": generator,
        "depth_limit": depth_limit,
        "seed": seed,
        "viable_candidate_appears": int(len(viable_depths) > 0),
        "minimum_depth_viable": float(min(viable_depths)) if viable_depths else np.nan,
        "branching_factor": float(generated / max(1, depth_limit)),
        "percentage_candidates_nonzero_progress": float(progress / max(1, generated)),
        "best_possible_candidate_score_oracle": best_oracle,
        "oracle_upper_bound_success_rate": oracle_success,
        "candidate_diversity": float(len(unique_states) / max(1, generated)),
        "duplicate_near_duplicate_rate": duplicate_rate,
        "wall_clock_cost_sec": float(wall_clock_total),
        "candidates_generated": generated,
        "candidates_expanded": generated,
        "all_rows": rows,
    }


def evaluate_rankers_up_to_depth(
    task, generator_summary: Dict[str, Any], seed: int, depth_limit: int, topk: int = 8
) -> List[Dict[str, Any]]:
    rows = [r for r in generator_summary["all_rows"] if int(r["depth"]) <= int(depth_limit)]
    if not rows:
        return []
    tmp = dict(generator_summary)
    tmp["all_rows"] = rows
    tmp["depth_limit"] = depth_limit
    return evaluate_rankers(task, tmp, seed, topk=topk)


def aggregate_results(df_gen: pd.DataFrame, df_gap: pd.DataFrame) -> Dict[str, Any]:
    cur = df_gen[df_gen["generator"] == "current_local_mutation_rewrite"]
    oracle_on_current = float(cur["oracle_upper_bound_success_rate"].mean()) if not cur.empty else np.nan

    oracle_fail_rate = float(1.0 - oracle_on_current) if np.isfinite(oracle_on_current) else np.nan
    value_gap = df_gap[df_gap["ranker"] == "contrastive_value_lens"]["oracle_actual_planner_gap"].mean() if not df_gap.empty else np.nan
    static_gap = df_gap[df_gap["ranker"] == "static_lens_ranking"]["oracle_actual_planner_gap"].mean() if not df_gap.empty else np.nan
    depth_viable = df_gen["minimum_depth_viable"].dropna()
    high_depth_ratio = float((depth_viable >= 5).mean()) if not depth_viable.empty else np.nan
    noisy_ratio = float((df_gen["percentage_candidates_nonzero_progress"] < 0.15).mean()) if not df_gen.empty else np.nan

    diagnosis = "E. inconclusive"
    if np.isfinite(oracle_fail_rate) and oracle_fail_rate > 0.45:
        diagnosis = "A. candidate generation is the dominant bottleneck"
    elif np.isfinite(value_gap) and value_gap > 0.35:
        diagnosis = "B. ranking/value model is the dominant bottleneck"
    elif np.isfinite(high_depth_ratio) and high_depth_ratio > 0.5:
        diagnosis = "C. planner depth is the dominant bottleneck"
    elif (
        np.isfinite(oracle_fail_rate)
        and np.isfinite(high_depth_ratio)
        and oracle_fail_rate > 0.25
        and high_depth_ratio > 0.35
    ):
        diagnosis = "D. generator + planner depth jointly bottleneck"

    return {
        "oracle_success_with_current_generator": oracle_on_current,
        "oracle_failure_rate_with_current_generator": oracle_fail_rate,
        "value_lens_oracle_gap": float(value_gap) if np.isfinite(value_gap) else np.nan,
        "static_lens_oracle_gap": float(static_gap) if np.isfinite(static_gap) else np.nan,
        "high_depth_viability_ratio": high_depth_ratio,
        "low_progress_generator_ratio": noisy_ratio,
        "final_conclusion": diagnosis,
    }


def write_report(results: Dict[str, Any], df_gen: pd.DataFrame, df_gap: pd.DataFrame) -> None:
    by_gen = (
        df_gen.groupby("generator", as_index=False)
        .agg(
            oracle_success=("oracle_upper_bound_success_rate", "mean"),
            min_depth_viable=("minimum_depth_viable", "mean"),
            nonzero_progress=("percentage_candidates_nonzero_progress", "mean"),
            diversity=("candidate_diversity", "mean"),
            cost_sec=("wall_clock_cost_sec", "mean"),
        )
        .sort_values(["oracle_success", "min_depth_viable"], ascending=[False, True])
    )
    rank_table = (
        df_gap.groupby("ranker", as_index=False)
        .agg(
            planner_success=("planner_success_topk", "mean"),
            oracle_gap=("oracle_actual_planner_gap", "mean"),
        )
        .sort_values("planner_success", ascending=False)
    )

    lines = []
    lines.append("# Candidate Generation Bottleneck Analysis")
    lines.append("")
    lines.append("## Decision")
    lines.append(f"- {results['final_conclusion']}")
    lines.append("")
    lines.append("## Required Questions")
    lines.append(f"1. Main failure mode: `{results['final_conclusion']}`")
    lines.append(
        f"2. Oracle ranking on current generator succeeds at mean rate `{results['oracle_success_with_current_generator']:.3f}`."
        if np.isfinite(results["oracle_success_with_current_generator"])
        else "2. Oracle ranking on current generator: insufficient data."
    )
    best_gen = by_gen.head(1)
    if not best_gen.empty:
        lines.append(
            f"3. Better generator usefulness: top generator `{best_gen.iloc[0]['generator']}` reaches oracle success `{best_gen.iloc[0]['oracle_success']:.3f}`."
        )
        lines.append(
            f"4. Earliest viable candidates: `{best_gen.iloc[0]['generator']}` at mean depth `{best_gen.iloc[0]['min_depth_viable']:.2f}`."
        )
    lines.append("5. Macro/template depth impact is reflected in `template_macro_rule_generator` depth and oracle metrics.")
    lines.append("6. Branch absence vs bad ranking is quantified in `oracle_actual_planner_gap` and oracle success tables.")
    lines.append("")
    lines.append("## Generator Summary (mean)")
    lines.append("```")
    lines.append(by_gen.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## Ranking Summary On Shared Pools (mean)")
    lines.append("```")
    lines.append(rank_table.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Oracle failures imply candidate absence.")
    lines.append("- Large oracle-planner gaps imply ranking/value bottlenecks.")
    lines.append("- Late viable depth implies planner-depth bottleneck.")
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Candidate generation bottleneck analysis.")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--task-limit-per-domain", type=int, default=3)
    parser.add_argument("--depths", type=str, default="2,3,4,5,6")
    parser.add_argument("--max-frontier", type=int, default=120)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    tasks = replay_build_tasks(seed=3507, task_limit_per_domain=int(args.task_limit_per_domain))

    generator_rows: List[Dict[str, Any]] = []
    viability_rows: List[Dict[str, Any]] = []
    diversity_rows: List[Dict[str, Any]] = []
    oracle_rows: List[Dict[str, Any]] = []
    gap_rows: List[Dict[str, Any]] = []

    max_depth = max(depths) if depths else 1
    for ti, task in enumerate(tasks):
        for si in range(int(args.seeds)):
            seed = 3507 + 1009 * ti + 37 * si
            for generator in GENERATORS:
                full_summary, drows, _ = analyze_task_generator(
                    task,
                    generator,
                    max_depth,
                    seed,
                    max_frontier=int(args.max_frontier),
                )
                viability_rows.extend(drows)
                for depth_limit in depths:
                    summary = summarize_up_to_depth(
                        task,
                        generator,
                        seed,
                        depth_limit,
                        full_summary["all_rows"],
                        full_summary["wall_clock_cost_sec"],
                    )
                    all_rows = summary.pop("all_rows")
                    generator_rows.append(summary)
                    diversity_rows.append(
                        {
                            "domain": summary["domain"],
                            "task_id": summary["task_id"],
                            "generator": generator,
                            "depth_limit": depth_limit,
                            "seed": seed,
                            "candidate_diversity": summary["candidate_diversity"],
                            "duplicate_near_duplicate_rate": summary["duplicate_near_duplicate_rate"],
                            "branching_factor": summary["branching_factor"],
                        }
                    )
                    oracle_rows.append(
                        {
                            "domain": summary["domain"],
                            "task_id": summary["task_id"],
                            "generator": generator,
                            "depth_limit": depth_limit,
                            "seed": seed,
                            "oracle_upper_bound_success_rate": summary["oracle_upper_bound_success_rate"],
                            "best_possible_candidate_score_oracle": summary["best_possible_candidate_score_oracle"],
                            "minimum_depth_viable": summary["minimum_depth_viable"],
                        }
                    )
                    gap_source = dict(summary)
                    gap_source["all_rows"] = all_rows
                    gap_rows.extend(
                        evaluate_rankers_up_to_depth(
                            task,
                            gap_source,
                            seed,
                            depth_limit=depth_limit,
                        )
                    )

    df_gen = pd.DataFrame(generator_rows)
    df_oracle = pd.DataFrame(oracle_rows)
    df_viab = pd.DataFrame(viability_rows)
    df_div = pd.DataFrame(diversity_rows)
    df_gap = pd.DataFrame(gap_rows)

    if not df_gen.empty:
        df_gen["oracle_vs_actual_planner_gap"] = np.nan
        if not df_gap.empty:
            g = (
                df_gap[df_gap["ranker"] == "contrastive_value_lens"]
                .groupby(["domain", "task_id", "generator", "depth_limit", "seed"], as_index=False)["oracle_actual_planner_gap"]
                .mean()
                .rename(columns={"oracle_actual_planner_gap": "oracle_vs_actual_planner_gap"})
            )
            df_gen = df_gen.merge(
                g,
                on=["domain", "task_id", "generator", "depth_limit", "seed"],
                how="left",
                suffixes=("", "_new"),
            )
            if "oracle_vs_actual_planner_gap_new" in df_gen.columns:
                df_gen["oracle_vs_actual_planner_gap"] = df_gen["oracle_vs_actual_planner_gap_new"]
                df_gen = df_gen.drop(columns=["oracle_vs_actual_planner_gap_new"])

    df_gen.to_csv(OUT_GENERATOR, index=False)
    df_oracle.to_csv(OUT_ORACLE, index=False)
    df_viab.to_csv(OUT_VIABILITY, index=False)
    df_div.to_csv(OUT_DIVERSITY, index=False)
    df_gap.to_csv(OUT_GAP, index=False)

    results = aggregate_results(df_gen, df_gap) if not df_gen.empty else {"final_conclusion": "E. inconclusive"}
    results["n_tasks"] = int(len(tasks))
    results["n_generators"] = int(len(GENERATORS))
    results["n_rankers"] = int(len(RANKERS))
    results["depths"] = depths
    results["seeds"] = int(args.seeds)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results, df_gen, df_gap)

    print(f"Wrote: {OUT_GENERATOR}")
    print(f"Wrote: {OUT_ORACLE}")
    print(f"Wrote: {OUT_VIABILITY}")
    print(f"Wrote: {OUT_DIVERSITY}")
    print(f"Wrote: {OUT_GAP}")
    print(f"Wrote: {OUT_JSON}")
    print(f"Wrote: {OUT_REPORT}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
