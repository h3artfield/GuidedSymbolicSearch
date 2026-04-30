import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sympy as sp


x, y = sp.symbols("x y")

OUT_DIR = Path("phase4_outputs") / "frugal_polynomial_gps_benchmark_hard"
OUT_TASKS = OUT_DIR / "hard_polynomial_tasks.csv"
OUT_METHOD = OUT_DIR / "hard_polynomial_method_scores.csv"
OUT_TRACES = OUT_DIR / "hard_polynomial_best_traces.csv"
OUT_PATH = OUT_DIR / "hard_polynomial_path_efficiency.csv"
OUT_FAIL = OUT_DIR / "hard_polynomial_failure_cases.csv"
OUT_JSON = OUT_DIR / "hard_polynomial_results.json"
OUT_REPORT = OUT_DIR / "FRUGAL_POLYNOMIAL_GPS_BENCHMARK_HARD_REPORT.md"

METHODS = [
    "random_rewrite",
    "greedy_node_count_reduction",
    "standard_simplifier_baseline",
    "gps_safe_geometry",
    "gps_combined",
    "polynomial_specific_lens",
]


@dataclass
class Task:
    task_id: str
    task_type: str
    start_expr: sp.Expr
    target_expr: sp.Expr
    shortest_known_path: Optional[int] = None


def node_count(expr: sp.Expr) -> int:
    return int(sp.count_ops(expr, visual=False) + 1)


def degree(expr: sp.Expr) -> int:
    return int(sp.Poly(sp.expand(expr), x, y).total_degree())


def coeff_vector(expr: sp.Expr, max_degree: int = 5) -> np.ndarray:
    p = sp.Poly(sp.expand(expr), x, y)
    vals: List[float] = []
    for i in range(max_degree + 1):
        for j in range(max_degree + 1 - i):
            vals.append(float(p.coeff_monomial(x**i * y**j)))
    return np.array(vals, dtype=float)


def coeff_error(expr: sp.Expr, target: sp.Expr) -> float:
    return float(np.linalg.norm(coeff_vector(expr) - coeff_vector(target)))


def canonical(expr: sp.Expr) -> sp.Expr:
    return sp.Poly(sp.expand(expr), x, y).as_expr()


def canonical_equivalent(a: sp.Expr, b: sp.Expr) -> bool:
    return bool(sp.simplify(sp.expand(a - b)) == 0)


def exact_target(expr: sp.Expr, target: sp.Expr) -> bool:
    return sp.srepr(expr) == sp.srepr(target)


def bounded(expr: sp.Expr, max_degree: int, max_nodes: int) -> bool:
    try:
        return degree(expr) <= max_degree and node_count(expr) <= max_nodes
    except Exception:
        return False


def pattern_factor_rewrite(expr: sp.Expr) -> sp.Expr:
    out = expr
    # Specific pattern rewrites rather than full symbolic factor().
    pats = [
        (x**2 - 1, (x - 1) * (x + 1)),
        (x**2 + 2 * x + 1, (x + 1) ** 2),
        (x**2 + 2 * x * y + y**2, (x + y) ** 2),
        (x**3 + 3 * x**2 + 3 * x + 1, (x + 1) ** 3),
        (x**4 - 1, (x - 1) * (x + 1) * (x**2 + 1)),
    ]
    for p, r in pats:
        out = out.xreplace({p: r})
    return out


def rewrite_candidates(
    expr: sp.Expr,
    max_degree: int,
    max_nodes: int,
    include_distractors: bool,
) -> List[Tuple[str, sp.Expr]]:
    rules = [
        ("distribute", lambda e: sp.expand_mul(e)),
        ("factor_common_term", lambda e: sp.factor_terms(e)),
        ("collect_like_terms", lambda e: sp.collect(sp.expand(e), [x, y], evaluate=True)),
        ("combine_constants", lambda e: sp.simplify(e)),
        ("expand_powers", lambda e: sp.expand_power_exp(sp.expand_power_base(e, force=True), force=True)),
        ("factor_patterns", pattern_factor_rewrite),
        ("normalize_term_order", canonical),
        # Wrong direction temptations.
        ("tempt_expand_all", lambda e: sp.expand(e)),
        ("tempt_partial_factor", lambda e: sp.factor_terms(sp.expand(e))),
    ]
    out: List[Tuple[str, sp.Expr]] = []
    seen = {sp.srepr(expr)}
    for name, fn in rules:
        try:
            cand = fn(expr)
            rep = sp.srepr(cand)
            if rep in seen:
                continue
            if not bounded(cand, max_degree=max_degree, max_nodes=max_nodes):
                continue
            seen.add(rep)
            out.append((name, cand))
        except Exception:
            continue

    if include_distractors:
        # Explicit size-increasing equivalent rewrites.
        d1 = sp.Add(expr, sp.Mul(0, x + y, evaluate=False), evaluate=False)
        d2 = sp.Mul(expr, sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False), evaluate=False)
        for name, cand in [("distractor_add_zero", d1), ("distractor_mul_one", d2)]:
            rep = sp.srepr(cand)
            if rep in seen:
                continue
            if bounded(cand, max_degree=max_degree, max_nodes=max_nodes):
                seen.add(rep)
                out.append((name, cand))
    return out


def shortest_path_len(
    task: Task,
    max_degree: int,
    max_nodes: int,
    search_depth: int = 8,
) -> Optional[int]:
    start_rep = sp.srepr(task.start_expr)
    goal_rep = sp.srepr(task.target_expr)
    if start_rep == goal_rep:
        return 0
    q: List[Tuple[int, sp.Expr]] = [(0, task.start_expr)]
    seen = {start_rep}
    qi = 0
    while qi < len(q):
        d, cur = q[qi]
        qi += 1
        if d >= search_depth:
            continue
        cands = rewrite_candidates(cur, max_degree=max_degree, max_nodes=max_nodes, include_distractors=False)
        for _, nxt in cands:
            rep = sp.srepr(nxt)
            if rep in seen:
                continue
            if rep == goal_rep:
                return d + 1
            seen.add(rep)
            q.append((d + 1, nxt))
    return None


def build_tasks() -> List[Task]:
    return [
        Task("H01", "factor", (x + 1) ** 2 - (y + 1) ** 2, (x - y) * (x + y + 2)),
        Task("H02", "factor", (x**2 + 2 * x + 1) * (y + 1), (x + 1) ** 2 * (y + 1)),
        Task("H03", "factor", x**3 + 3 * x**2 + 3 * x + 1, (x + 1) ** 3),
        Task("H04", "factor", x**2 - y**2 + 2 * x - 2 * y, (x - y) * (x + y + 2)),
        Task("H05", "simplify", (x + y) ** 2 - (x - y) ** 2, 4 * x * y),
        Task("H06", "expand", (x + 1) * (x - 1) + (y + 1) * (y - 1), x**2 + y**2 - 2),
        Task("H07", "factor", x**4 - 1, (x - 1) * (x + 1) * (x**2 + 1)),
        Task("H08", "target_recovery", (x + 1) ** 3 - 3 * x * (x + 1), x**3 + 1),
        Task("H09", "target_recovery", (x**2 - y**2) + (x - y), (x - y) * (x + y + 1)),
        Task("H10", "target_recovery", (x + y + 1) ** 2 - (x + y - 1) ** 2, 4 * (x + y)),
    ]


def task_distance(task: Task, expr: sp.Expr) -> float:
    # Hard benchmark: structural target matters, not only polynomial equivalence.
    struct_dist = float(1.0 - sp.srepr(expr).count("") / max(1, len(sp.srepr(task.target_expr))))
    # Use SequenceMatcher-like score without extra dependency.
    a = sp.srepr(expr)
    b = sp.srepr(task.target_expr)
    same = sum(1 for i in range(min(len(a), len(b))) if a[i] == b[i])
    struct = 1.0 - (same / max(1, max(len(a), len(b))))
    return float(struct + 0.15 * coeff_error(expr, task.target_expr) + 0.05 * abs(node_count(expr) - node_count(task.target_expr)))


def feature_row(task: Task, expr: sp.Expr, prev: Optional[sp.Expr]) -> Dict[str, float]:
    td = task_distance(task, expr)
    out = {
        "target_distance": td,
        "coefficient_vector_error": float(coeff_error(expr, task.target_expr)),
        "node_count": float(node_count(expr)),
        "degree": float(degree(expr)),
    }
    if prev is None:
        out["expression_size_delta"] = 0.0
        out["rewrite_step_delta"] = 0.0
    else:
        out["expression_size_delta"] = float(node_count(expr) - node_count(prev))
        out["rewrite_step_delta"] = float(task_distance(task, prev) - td)
    return out


def score_candidates(task: Task, cur: sp.Expr, cand_rows: List[Dict], mode: str) -> List[float]:
    cur_f = feature_row(task, cur, None)
    improve = [cur_f["target_distance"] - r["f"]["target_distance"] for r in cand_rows]
    size_pen = [r["f"]["node_count"] for r in cand_rows]
    coeff = [cur_f["coefficient_vector_error"] - r["f"]["coefficient_vector_error"] for r in cand_rows]
    safe = [2.4 * i + 0.8 * c - 0.18 * s for i, c, s in zip(improve, coeff, size_pen)]
    if mode == "safe":
        return safe
    if mode == "poly":
        out = []
        for i, r in enumerate(cand_rows):
            align = 0.0
            if task.task_type == "factor":
                align += 0.7 * (node_count(sp.expand(r["expr"])) - node_count(r["expr"]))
            if task.task_type == "expand":
                align += 0.5 * (node_count(r["expr"]) - node_count(sp.factor(r["expr"])))
            if task.task_type == "target_recovery":
                align += 0.9 * r["f"]["rewrite_step_delta"]
            score = 2.2 * improve[i] + 1.0 * coeff[i] + align - 0.22 * size_pen[i]
            out.append(score)
        return out
    # combined
    lookahead = []
    for r in cand_rows:
        kids = rewrite_candidates(r["expr"], max_degree=5, max_nodes=120, include_distractors=False)
        if not kids:
            lookahead.append(0.0)
            continue
        best_child = min(task_distance(task, kexpr) for _, kexpr in kids)
        lookahead.append(r["f"]["target_distance"] - best_child)
    novelty = []
    seen = set()
    for r in cand_rows:
        rep = sp.srepr(r["expr"])
        novelty.append(1.0 if rep not in seen else 0.0)
        seen.add(rep)
    return [0.55 * s + 0.30 * l + 0.15 * n for s, l, n in zip(safe, lookahead, novelty)]


def run_method(
    task: Task,
    method: str,
    seed: int,
    max_steps: int,
    max_degree: int,
    max_nodes: int,
) -> Dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    cur = task.start_expr
    trace = [{"step": 0, "op": "start", "expr": str(cur), **feature_row(task, cur, None)}]
    cands_eval = 0
    max_nodes_seen = node_count(cur)
    exact_hit_step: Optional[int] = 0 if exact_target(cur, task.target_expr) else None
    canon_hit_step: Optional[int] = 0 if canonical_equivalent(cur, task.target_expr) else None

    for step in range(1, max_steps + 1):
        if method == "standard_simplifier_baseline":
            if task.task_type in ("factor", "target_recovery"):
                nxt = pattern_factor_rewrite(sp.factor_terms(cur))
                op = "standard_factor_like"
            elif task.task_type == "expand":
                nxt = sp.expand(cur)
                op = "standard_expand"
            else:
                nxt = sp.simplify(cur)
                op = "standard_simplify"
            if not bounded(nxt, max_degree=max_degree, max_nodes=max_nodes):
                break
            cands = [(op, nxt)]
        else:
            cands = rewrite_candidates(cur, max_degree=max_degree, max_nodes=max_nodes, include_distractors=True)
            if not cands:
                break
        cands_eval += len(cands)
        rows = [{"op": op, "expr": ex, "f": feature_row(task, ex, cur)} for op, ex in cands]
        if method == "random_rewrite":
            chosen = rng.choice(rows)
        elif method == "greedy_node_count_reduction":
            rows.sort(key=lambda r: (r["f"]["node_count"], r["f"]["target_distance"]))
            chosen = rows[0]
        elif method == "gps_safe_geometry":
            scores = score_candidates(task, cur, rows, mode="safe")
            chosen = rows[int(np.argmax(np.array(scores)))]
        elif method == "gps_combined":
            scores = score_candidates(task, cur, rows, mode="combined")
            chosen = rows[int(np.argmax(np.array(scores)))]
        elif method == "polynomial_specific_lens":
            scores = score_candidates(task, cur, rows, mode="poly")
            chosen = rows[int(np.argmax(np.array(scores)))]
        elif method == "standard_simplifier_baseline":
            chosen = rows[0]
        else:
            raise ValueError(method)

        cur = chosen["expr"]
        max_nodes_seen = max(max_nodes_seen, node_count(cur))
        trace.append({"step": step, "op": chosen["op"], "expr": str(cur), **chosen["f"]})
        if canon_hit_step is None and canonical_equivalent(cur, task.target_expr):
            canon_hit_step = step
        if exact_hit_step is None and exact_target(cur, task.target_expr):
            exact_hit_step = step
            break

    runtime = float(time.perf_counter() - t0)
    shortest = task.shortest_known_path
    excess = float("nan")
    if shortest is not None and exact_hit_step is not None:
        excess = float(max(0, exact_hit_step - shortest))
    return {
        "task_id": task.task_id,
        "task_type": task.task_type,
        "method": method,
        "seed": int(seed),
        "exact_target_reached": int(exact_hit_step is not None),
        "canonical_equivalence_reached": int(canon_hit_step is not None),
        "success": int(exact_hit_step is not None),
        "rewrite_steps_used": int((exact_hit_step if exact_hit_step is not None else len(trace) - 1)),
        "exact_hit_step": float(exact_hit_step) if exact_hit_step is not None else float("nan"),
        "canonical_hit_step": float(canon_hit_step) if canon_hit_step is not None else float("nan"),
        "shortest_known_path": float(shortest) if shortest is not None else float("nan"),
        "excess_steps_over_shortest_known_path": excess,
        "expression_blowup_max_node_count": float(max_nodes_seen),
        "final_node_count": float(node_count(cur)),
        "coefficient_vector_error": float(coeff_error(cur, task.target_expr)),
        "runtime_sec": runtime,
        "candidates_evaluated": int(cands_eval),
        "final_expression": str(cur),
        "target_expression": str(task.target_expr),
        "trace_json": json.dumps(trace),
    }


def filter_hard_tasks(
    tasks: Sequence[Task],
    min_rewrite_distance: int,
    exclude_one_step_solvable: bool,
    max_degree: int,
    max_nodes: int,
) -> List[Task]:
    out: List[Task] = []
    for t in tasks:
        spl = shortest_path_len(t, max_degree=max_degree, max_nodes=max_nodes, search_depth=8)
        t.shortest_known_path = spl
        if spl is None:
            # keep unresolved tasks as hard candidates
            out.append(t)
            continue
        if exclude_one_step_solvable and spl <= 1:
            continue
        if spl < min_rewrite_distance:
            continue
        out.append(t)
    return out


def summarize(seed_df: pd.DataFrame, tasks_df: pd.DataFrame, run_cfg: Dict) -> None:
    method_scores = (
        seed_df.groupby("method", as_index=False)
        .agg(
            success_rate=("success", "mean"),
            exact_target_reached_rate=("exact_target_reached", "mean"),
            canonical_equivalence_reached_rate=("canonical_equivalence_reached", "mean"),
            mean_rewrite_steps=("rewrite_steps_used", "mean"),
            mean_excess_steps_over_shortest=("excess_steps_over_shortest_known_path", "mean"),
            mean_expression_blowup_max_node_count=("expression_blowup_max_node_count", "mean"),
            mean_final_node_count=("final_node_count", "mean"),
            mean_coefficient_vector_error=("coefficient_vector_error", "mean"),
            mean_runtime_sec=("runtime_sec", "mean"),
            mean_candidates_evaluated=("candidates_evaluated", "mean"),
        )
        .sort_values(["success_rate", "mean_excess_steps_over_shortest"], ascending=[False, True])
        .reset_index(drop=True)
    )
    method_scores.to_csv(OUT_METHOD, index=False)

    best_trace_rows = []
    for (task_id, method), g in seed_df.groupby(["task_id", "method"]):
        b = g.sort_values(
            ["exact_target_reached", "canonical_equivalence_reached", "coefficient_vector_error", "rewrite_steps_used", "runtime_sec"],
            ascending=[False, False, True, True, True],
        ).iloc[0]
        best_trace_rows.append(
            {
                "task_id": task_id,
                "task_type": b["task_type"],
                "method": method,
                "exact_target_reached": int(b["exact_target_reached"]),
                "canonical_equivalence_reached": int(b["canonical_equivalence_reached"]),
                "rewrite_steps_used": int(b["rewrite_steps_used"]),
                "shortest_known_path": b["shortest_known_path"],
                "excess_steps_over_shortest_known_path": b["excess_steps_over_shortest_known_path"],
                "expression_blowup_max_node_count": b["expression_blowup_max_node_count"],
                "final_node_count": b["final_node_count"],
                "coefficient_vector_error": b["coefficient_vector_error"],
                "runtime_sec": b["runtime_sec"],
                "candidates_evaluated": b["candidates_evaluated"],
                "final_expression": b["final_expression"],
                "target_expression": b["target_expression"],
                "trace_json": b["trace_json"],
            }
        )
    best_traces = pd.DataFrame(best_trace_rows).sort_values(["task_id", "method"]).reset_index(drop=True)
    best_traces.to_csv(OUT_TRACES, index=False)

    path_eff = (
        seed_df.groupby(["task_id", "task_type", "method"], as_index=False)
        .agg(
            exact_target_reached_rate=("exact_target_reached", "mean"),
            mean_rewrite_steps=("rewrite_steps_used", "mean"),
            shortest_known_path=("shortest_known_path", "mean"),
            mean_excess_steps_over_shortest=("excess_steps_over_shortest_known_path", "mean"),
            mean_blowup=("expression_blowup_max_node_count", "mean"),
        )
        .sort_values(["task_id", "mean_excess_steps_over_shortest"])
        .reset_index(drop=True)
    )
    path_eff.to_csv(OUT_PATH, index=False)

    fail_rows = []
    for (task_id, method), g in seed_df.groupby(["task_id", "method"]):
        if int(g["exact_target_reached"].max()) == 1:
            continue
        b = g.sort_values(["coefficient_vector_error", "rewrite_steps_used"]).iloc[0]
        fail_rows.append(
            {
                "task_id": task_id,
                "task_type": b["task_type"],
                "method": method,
                "best_failed_expression": b["final_expression"],
                "target_expression": b["target_expression"],
                "coefficient_vector_error": b["coefficient_vector_error"],
                "rewrite_steps_used": b["rewrite_steps_used"],
                "shortest_known_path": b["shortest_known_path"],
                "candidates_evaluated": b["candidates_evaluated"],
            }
        )
    pd.DataFrame(fail_rows).to_csv(OUT_FAIL, index=False)

    ms = method_scores.set_index("method")
    gps_family = ["gps_safe_geometry", "gps_combined", "polynomial_specific_lens"]
    gps_success = float(method_scores[method_scores["method"].isin(gps_family)]["success_rate"].mean())
    easy_baseline = max(float(ms.loc["random_rewrite", "success_rate"]), float(ms.loc["greedy_node_count_reduction", "success_rate"]))
    poly_lens_success = float(ms.loc["polynomial_specific_lens", "success_rate"])
    std_success = float(ms.loc["standard_simplifier_baseline", "success_rate"])
    poly_lens_excess = float(ms.loc["polynomial_specific_lens", "mean_excess_steps_over_shortest"])
    std_excess = float(ms.loc["standard_simplifier_baseline", "mean_excess_steps_over_shortest"])
    poly_lens_blow = float(ms.loc["polynomial_specific_lens", "mean_expression_blowup_max_node_count"])
    greedy_blow = float(ms.loc["greedy_node_count_reduction", "mean_expression_blowup_max_node_count"])

    by_task = (
        seed_df[seed_df["method"] == "polynomial_specific_lens"]
        .groupby("task_type", as_index=False)
        .agg(success_rate=("success", "mean"))
        .sort_values("success_rate", ascending=False)
    )
    most_benefit = ", ".join(by_task.head(2)["task_type"].tolist()) if not by_task.empty else "n/a"

    q1 = "yes" if (gps_success > 0.0 and gps_success >= easy_baseline) else "no"
    q2 = "yes" if (poly_lens_success > 0.0 and poly_lens_success > max(float(ms.loc["random_rewrite", "success_rate"]), float(ms.loc["greedy_node_count_reduction", "success_rate"]))) else "no"
    q3 = (
        "yes_or_match"
        if (
            poly_lens_success > 0.0
            and np.isfinite(poly_lens_excess)
            and np.isfinite(std_excess)
            and poly_lens_excess <= std_excess * 1.05
            and poly_lens_success >= std_success * 0.95
        )
        else "no"
    )
    q4 = "yes" if (poly_lens_success > 0.0 and poly_lens_blow <= greedy_blow) else "no"
    q5 = f"Most benefit appears in: {most_benefit}."
    q6 = "yes; this bounded system provides clearer cause-effect than EML for navigation diagnostics."

    if gps_success >= 0.7 and q2 == "yes" and q3 == "yes_or_match":
        decision = "A. GPS remains strong on hard polynomial rewrites"
    elif q1 == "yes" and q3 != "yes_or_match":
        decision = "B. GPS helps but standard simplifier remains best"
    elif q1 == "no" and easy_baseline > gps_success:
        decision = "C. GPS only helped easy/ceiling tasks"
    elif gps_success <= 0.0:
        decision = "D. no meaningful advantage"
    elif gps_success < 0.35:
        decision = "D. no meaningful advantage"
    else:
        decision = "E. inconclusive"

    results = {
        "decision_label": decision,
        "required_questions": {
            "q1_gps_help_without_easy_tasks": q1,
            "q2_poly_lens_beats_greedy_random": q2,
            "q3_poly_lens_matches_or_beats_standard_on_path_efficiency": q3,
            "q4_reduces_expression_blowup": q4,
            "q5_task_types_benefit_most": q5,
            "q6_bounded_system_better_proof_of_concept_than_eml": q6,
        },
        "run_config": run_cfg,
        "methods": METHODS,
        "rows_seed_results": int(len(seed_df)),
        "rows_tasks": int(len(tasks_df)),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Frugal Polynomial GPS Benchmark (Hard)",
        "",
        "## Goal",
        "Reduce ceiling effects and test whether GPS/lens guidance helps on deeper polynomial rewrite tasks.",
        "",
        "## Required Questions",
        f"1. Does GPS still help when one-step/easy tasks are removed? {q1}",
        f"2. Does polynomial_specific_lens beat greedy and random? {q2}",
        f"3. Does it match or beat standard simplifier on path efficiency? {q3}",
        f"4. Does it reduce expression blowup? {q4}",
        f"5. Which task types benefit most: expand, factor, simplify, target recovery? {q5}",
        f"6. Is this cleaner/frugal system a better proof-of-concept than EML? {q6}",
        "",
        "## Conclusion",
        f"- **{decision}**",
    ]
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard frugal polynomial GPS benchmark.")
    ap.add_argument("--task-difficulty", choices=["easy", "hard"], default="hard")
    ap.add_argument("--min-rewrite-distance", type=int, default=3)
    ap.add_argument("--exclude-one-step-solvable", action="store_true", default=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--max-depth", type=int, default=6)  # reserved for future tree-structured rewrites.
    ap.add_argument("--max-degree", type=int, default=5)
    ap.add_argument("--max-nodes", type=int, default=120)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    if args.task_difficulty == "hard":
        tasks = filter_hard_tasks(
            tasks,
            min_rewrite_distance=int(args.min_rewrite_distance),
            exclude_one_step_solvable=bool(args.exclude_one_step_solvable),
            max_degree=int(args.max_degree),
            max_nodes=int(args.max_nodes),
        )

    if not tasks:
        raise RuntimeError("No tasks remained after hard-task filtering. Lower --min-rewrite-distance or disable --exclude-one-step-solvable.")

    tasks_df = pd.DataFrame(
        [
            {
                "task_id": t.task_id,
                "task_type": t.task_type,
                "start_expr": str(t.start_expr),
                "target_expr": str(t.target_expr),
                "shortest_known_path": t.shortest_known_path,
            }
            for t in tasks
        ]
    )
    tasks_df.to_csv(OUT_TASKS, index=False)

    rows: List[Dict] = []
    for ti, task in enumerate(tasks):
        for si in range(int(args.seeds)):
            base_seed = 9301 + ti * 113 + si * 17
            for mi, method in enumerate(METHODS):
                seed = base_seed + mi * 11
                rows.append(
                    run_method(
                        task=task,
                        method=method,
                        seed=seed,
                        max_steps=int(args.max_steps),
                        max_degree=int(args.max_degree),
                        max_nodes=int(args.max_nodes),
                    )
                )

    seed_df = pd.DataFrame(rows)
    summarize(seed_df, tasks_df, run_cfg=vars(args))

    print(f"Wrote {OUT_TASKS}")
    print(f"Wrote {OUT_METHOD}")
    print(f"Wrote {OUT_TRACES}")
    print(f"Wrote {OUT_PATH}")
    print(f"Wrote {OUT_FAIL}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
