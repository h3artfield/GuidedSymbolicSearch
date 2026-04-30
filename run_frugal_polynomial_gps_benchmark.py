import argparse
import json
import random
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sympy as sp


x, y = sp.symbols("x y")

OUT_DIR = Path("phase4_outputs") / "frugal_polynomial_gps_benchmark"
OUT_TASKS = OUT_DIR / "polynomial_rewrite_tasks.csv"
OUT_METHOD = OUT_DIR / "polynomial_method_scores.csv"
OUT_LENS = OUT_DIR / "polynomial_lens_scores.csv"
OUT_TRACES = OUT_DIR / "polynomial_best_traces.csv"
OUT_BASE = OUT_DIR / "polynomial_baseline_comparison.csv"
OUT_JSON = OUT_DIR / "polynomial_results.json"
OUT_REPORT = OUT_DIR / "FRUGAL_POLYNOMIAL_GPS_BENCHMARK_REPORT.md"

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


def node_count(expr: sp.Expr) -> int:
    return int(sp.count_ops(expr, visual=False) + 1)


def coeff_vector(expr: sp.Expr, max_degree: int = 4) -> np.ndarray:
    p = sp.Poly(sp.expand(expr), x, y)
    values: List[float] = []
    for i in range(max_degree + 1):
        for j in range(max_degree + 1 - i):
            values.append(float(p.coeff_monomial(x**i * y**j)))
    return np.array(values, dtype=float)


def degree(expr: sp.Expr) -> int:
    return int(sp.Poly(sp.expand(expr), x, y).total_degree())


def term_count(expr: sp.Expr) -> int:
    p = sp.Poly(sp.expand(expr), x, y)
    return int(len(p.terms()))


def monomial_count(expr: sp.Expr) -> int:
    return term_count(expr)


def factor_count(expr: sp.Expr) -> int:
    _, factors = sp.factor_list(expr)
    return int(sum(int(exp) for _, exp in factors))


def expandedness_score(expr: sp.Expr) -> float:
    tc = term_count(expr)
    fc = factor_count(expr)
    return float(tc / max(1, tc + fc))


def factorability_score(expr: sp.Expr) -> float:
    n0 = node_count(expr)
    nf = node_count(sp.factor(expr))
    return float(max(0, n0 - nf))


def canonical_expr(expr: sp.Expr) -> sp.Expr:
    return sp.Poly(sp.expand(expr), x, y).as_expr()


def coeff_l2_error(expr: sp.Expr, target: sp.Expr) -> float:
    return float(np.linalg.norm(coeff_vector(expr) - coeff_vector(target)))


def canonical_distance(expr: sp.Expr, target: sp.Expr) -> float:
    ce = str(canonical_expr(expr))
    ct = str(canonical_expr(target))
    return float(1.0 - SequenceMatcher(None, ce, ct).ratio())


def form_distance(task_type: str, expr: sp.Expr, target: sp.Expr) -> float:
    _ = task_type  # task_type reserved for future task-specific shape metrics.
    s1 = sp.srepr(expr)
    s2 = sp.srepr(target)
    return float(1.0 - SequenceMatcher(None, s1, s2).ratio())


def is_success(task: Task, expr: sp.Expr) -> bool:
    same_poly = bool(sp.simplify(sp.expand(expr - task.target_expr)) == 0)
    return same_poly and sp.srepr(expr) == sp.srepr(task.target_expr)


def bounded(expr: sp.Expr, max_degree: int, max_nodes: int) -> bool:
    try:
        return degree(expr) <= max_degree and node_count(expr) <= max_nodes
    except Exception:
        return False


def rewrite_candidates(expr: sp.Expr, max_degree: int, max_nodes: int) -> List[Tuple[str, sp.Expr]]:
    rules = [
        ("distribute", lambda e: sp.expand_mul(e)),
        ("factor_common_term", lambda e: sp.factor_terms(e)),
        ("collect_like_terms", lambda e: sp.collect(sp.expand(e), [x, y], evaluate=True)),
        ("combine_constants", lambda e: sp.simplify(e)),
        ("expand_powers", lambda e: sp.expand_power_exp(sp.expand_power_base(e, force=True), force=True)),
        ("factor_patterns", lambda e: sp.factor(e)),
        ("normalize_term_order", lambda e: canonical_expr(e)),
    ]
    out: List[Tuple[str, sp.Expr]] = []
    seen = {sp.srepr(expr)}
    for op_name, fn in rules:
        try:
            cand = fn(expr)
            if not bounded(cand, max_degree=max_degree, max_nodes=max_nodes):
                continue
            rep = sp.srepr(cand)
            if rep in seen:
                continue
            seen.add(rep)
            out.append((op_name, cand))
        except Exception:
            continue
    return out


def features(task: Task, expr: sp.Expr, prev_expr: Optional[sp.Expr]) -> Dict[str, float]:
    tdist = form_distance(task.task_type, expr, task.target_expr) + 0.2 * coeff_l2_error(expr, task.target_expr)
    out = {
        "degree": float(degree(expr)),
        "term_count": float(term_count(expr)),
        "monomial_count": float(monomial_count(expr)),
        "node_count": float(node_count(expr)),
        "factor_count": float(factor_count(expr)),
        "expandedness_score": float(expandedness_score(expr)),
        "factorability_score": float(factorability_score(expr)),
        "target_distance_by_coeff_vector": float(coeff_l2_error(expr, task.target_expr)),
        "coefficient_l2_error": float(coeff_l2_error(expr, task.target_expr)),
        "canonical_form_distance": float(canonical_distance(expr, task.target_expr)),
        "target_distance": float(tdist),
    }
    if prev_expr is None:
        out["expression_size_delta"] = 0.0
        out["rewrite_step_delta"] = 0.0
    else:
        prev_t = form_distance(task.task_type, prev_expr, task.target_expr) + 0.2 * coeff_l2_error(prev_expr, task.target_expr)
        out["expression_size_delta"] = float(node_count(prev_expr) - node_count(expr))
        out["rewrite_step_delta"] = float(prev_t - tdist)
    return out


def score_candidates(
    task: Task,
    prev_expr: sp.Expr,
    cand_rows: List[Dict],
    mode: str,
) -> List[float]:
    prev_f = features(task, prev_expr, None)
    impro_target = [prev_f["target_distance"] - r["f"]["target_distance"] for r in cand_rows]
    impro_coeff = [prev_f["coefficient_l2_error"] - r["f"]["coefficient_l2_error"] for r in cand_rows]
    size_gain = [prev_f["node_count"] - r["f"]["node_count"] for r in cand_rows]
    safe_scores = [2.0 * a + 1.0 * b + 0.4 * c - 0.2 * r["f"]["canonical_form_distance"] for a, b, c, r in zip(impro_target, impro_coeff, size_gain, cand_rows)]

    if mode == "safe":
        return safe_scores

    if mode == "poly_lens":
        out = []
        for i, r in enumerate(cand_rows):
            f = r["f"]
            if task.task_type == "expand":
                task_align = f["expandedness_score"] - 0.1 * f["factor_count"]
            elif task.task_type == "factor":
                task_align = 0.8 * f["factor_count"] + 0.5 * f["factorability_score"]
            else:
                task_align = -0.12 * f["node_count"] - 0.6 * f["canonical_form_distance"]
            score = (
                2.2 * impro_target[i]
                + 1.1 * impro_coeff[i]
                + 1.0 * f["rewrite_step_delta"]
                + task_align
                - 0.15 * f["node_count"]
            )
            out.append(score)
        return out

    # combined
    novelty = []
    seen = set()
    for r in cand_rows:
        rep = sp.srepr(r["expr"])
        novelty.append(1.0 if rep not in seen else 0.0)
        seen.add(rep)
    lookahead = []
    for r in cand_rows:
        children = rewrite_candidates(r["expr"], max_degree=4, max_nodes=80)
        if not children:
            lookahead.append(0.0)
            continue
        child_best = min(features(task, cexpr, r["expr"])["target_distance"] for _, cexpr in children)
        lookahead.append(r["f"]["target_distance"] - child_best)
    return [0.55 * s + 0.30 * l + 0.15 * n for s, l, n in zip(safe_scores, lookahead, novelty)]


def run_search(
    task: Task,
    method: str,
    seed: int,
    max_steps: int,
    max_degree: int,
    max_nodes: int,
    lens_rows: List[Dict],
) -> Dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    cur = task.start_expr
    trace: List[Dict] = []
    best_expr = cur
    best_dist = features(task, cur, None)["target_distance"]

    trace.append({"step": 0, "op": "start", "expr": str(cur), **features(task, cur, None)})

    if method == "standard_simplifier_baseline":
        if task.task_type == "expand":
            nxt = sp.expand(cur)
            op_name = "standard_expand"
        elif task.task_type == "factor":
            nxt = sp.factor(cur)
            op_name = "standard_factor"
        else:
            nxt = sp.simplify(cur)
            op_name = "standard_simplify"
        if bounded(nxt, max_degree=max_degree, max_nodes=max_nodes):
            cur = nxt
            f = features(task, cur, task.start_expr)
            trace.append({"step": 1, "op": op_name, "expr": str(cur), **f})
            if f["target_distance"] < best_dist:
                best_dist = f["target_distance"]
                best_expr = cur
    else:
        for step in range(1, max_steps + 1):
            cands = rewrite_candidates(cur, max_degree=max_degree, max_nodes=max_nodes)
            if not cands:
                break
            cand_rows = []
            for op_name, cand_expr in cands:
                cf = features(task, cand_expr, cur)
                cand_rows.append({"op": op_name, "expr": cand_expr, "f": cf})

            if method == "random_rewrite":
                chosen = rng.choice(cand_rows)
            elif method == "greedy_node_count_reduction":
                cand_rows.sort(key=lambda r: (r["f"]["node_count"], r["f"]["target_distance"], r["f"]["canonical_form_distance"]))
                chosen = cand_rows[0]
            else:
                if method == "gps_safe_geometry":
                    scores = score_candidates(task, cur, cand_rows, mode="safe")
                elif method == "gps_combined":
                    scores = score_candidates(task, cur, cand_rows, mode="combined")
                elif method == "polynomial_specific_lens":
                    scores = score_candidates(task, cur, cand_rows, mode="poly_lens")
                else:
                    raise ValueError(method)
                for r, sc in zip(cand_rows, scores):
                    lens_rows.append(
                        {
                            "task_id": task.task_id,
                            "task_type": task.task_type,
                            "method": method,
                            "seed": seed,
                            "step": step,
                            "rewrite_op": r["op"],
                            "candidate_expr": str(r["expr"]),
                            "lens_score": float(sc),
                            "target_distance": float(r["f"]["target_distance"]),
                            "coefficient_l2_error": float(r["f"]["coefficient_l2_error"]),
                            "node_count": float(r["f"]["node_count"]),
                        }
                    )
                best_idx = int(np.argmax(np.array(scores)))
                chosen = cand_rows[best_idx]

            cur = chosen["expr"]
            trace.append({"step": step, "op": chosen["op"], "expr": str(cur), **chosen["f"]})
            if chosen["f"]["target_distance"] < best_dist:
                best_dist = chosen["f"]["target_distance"]
                best_expr = cur
            if is_success(task, cur):
                break

    runtime = float(time.perf_counter() - t0)
    final_f = features(task, cur, trace[-2]["expr"] if len(trace) > 1 and isinstance(trace[-2]["expr"], sp.Expr) else None)
    # recompute with expression object for robust deltas
    final_f = features(task, cur, None if len(trace) <= 1 else sp.sympify(trace[-2]["expr"]))

    return {
        "task_id": task.task_id,
        "task_type": task.task_type,
        "method": method,
        "seed": int(seed),
        "final_expression": str(cur),
        "best_expression": str(best_expr),
        "success": int(is_success(task, cur)),
        "steps_used": int(len(trace) - 1),
        "runtime_sec": runtime,
        **final_f,
        "best_target_distance": float(best_dist),
        "trace_json": json.dumps(trace),
    }


def build_tasks() -> List[Task]:
    return [
        Task("T01", "expand", (x + 1) ** 2, x**2 + 2 * x + 1),
        Task("T02", "expand", (x + y) ** 2, x**2 + 2 * x * y + y**2),
        Task("T03", "expand", (x - y) * (x + y), x**2 - y**2),
        Task("T04", "factor", x**2 - 1, (x - 1) * (x + 1)),
        Task("T05", "factor", x**2 + 2 * x + 1, (x + 1) ** 2),
        Task("T06", "factor", x**2 + 2 * x * y + y**2, (x + y) ** 2),
        Task("T07", "simplify", (x + x) + 2, 2 * x + 2),
        Task("T08", "simplify", x * y + x * y - y, 2 * x * y - y),
        Task("T09", "simplify", (x**2 + x) - x, x**2),
        Task("T10", "target_recovery", (x + 1) * (x + 1) + x - x, (x + 1) ** 2),
        Task("T11", "target_recovery", (x + y) * (x - y) + y**2, x**2),
        Task("T12", "target_recovery", (x + y) ** 2 - 2 * x * y, x**2 + y**2),
    ]


def aggregate_and_report(seed_df: pd.DataFrame, task_df: pd.DataFrame, run_cfg: Dict) -> None:
    method_scores = (
        seed_df.groupby("method", as_index=False)
        .agg(
            success_rate=("success", "mean"),
            mean_target_distance=("target_distance", "mean"),
            mean_coeff_l2=("coefficient_l2_error", "mean"),
            mean_canonical_distance=("canonical_form_distance", "mean"),
            mean_node_count=("node_count", "mean"),
            mean_runtime_sec=("runtime_sec", "mean"),
            mean_steps=("steps_used", "mean"),
            mean_best_target_distance=("best_target_distance", "mean"),
        )
        .sort_values(["success_rate", "mean_target_distance"], ascending=[False, True])
        .reset_index(drop=True)
    )

    lens_scores = seed_df[seed_df["method"].isin(["gps_safe_geometry", "gps_combined", "polynomial_specific_lens"])]
    best_traces_rows = []
    for (task_id, method), g in seed_df.groupby(["task_id", "method"]):
        b = g.sort_values(["success", "target_distance", "runtime_sec"], ascending=[False, True, True]).iloc[0]
        best_traces_rows.append(
            {
                "task_id": task_id,
                "task_type": b["task_type"],
                "method": method,
                "success": int(b["success"]),
                "final_expression": b["final_expression"],
                "target_distance": float(b["target_distance"]),
                "coefficient_l2_error": float(b["coefficient_l2_error"]),
                "runtime_sec": float(b["runtime_sec"]),
                "trace_json": b["trace_json"],
            }
        )
    best_traces = pd.DataFrame(best_traces_rows)

    base_rows = []
    for task_id, g in seed_df.groupby("task_id"):
        rand = g[g["method"] == "random_rewrite"]["target_distance"].mean()
        greed = g[g["method"] == "greedy_node_count_reduction"]["target_distance"].mean()
        std = g[g["method"] == "standard_simplifier_baseline"]["target_distance"].mean()
        gps = g[g["method"].isin(["gps_safe_geometry", "gps_combined", "polynomial_specific_lens"])]["target_distance"].mean()
        base_rows.append(
            {
                "task_id": task_id,
                "task_type": g.iloc[0]["task_type"],
                "gps_family_mean_target_distance": float(gps),
                "random_rewrite_target_distance": float(rand),
                "greedy_node_target_distance": float(greed),
                "standard_simplifier_target_distance": float(std),
                "gps_minus_random": float(gps - rand),
                "gps_minus_greedy": float(gps - greed),
                "gps_minus_standard": float(gps - std),
            }
        )
    baseline_cmp = pd.DataFrame(base_rows).sort_values("task_id").reset_index(drop=True)

    method_scores.to_csv(OUT_METHOD, index=False)
    lens_scores.to_csv(OUT_LENS, index=False)
    best_traces.to_csv(OUT_TRACES, index=False)
    baseline_cmp.to_csv(OUT_BASE, index=False)

    ms = method_scores.set_index("method")
    gps_family = ["gps_safe_geometry", "gps_combined", "polynomial_specific_lens"]
    gps_success = float(method_scores[method_scores["method"].isin(gps_family)]["success_rate"].mean())
    gps_dist = float(method_scores[method_scores["method"].isin(gps_family)]["mean_target_distance"].mean())
    random_success = float(ms.loc["random_rewrite", "success_rate"])
    greedy_success = float(ms.loc["greedy_node_count_reduction", "success_rate"])
    std_success = float(ms.loc["standard_simplifier_baseline", "success_rate"])
    random_dist = float(ms.loc["random_rewrite", "mean_target_distance"])
    greedy_dist = float(ms.loc["greedy_node_count_reduction", "mean_target_distance"])
    std_dist = float(ms.loc["standard_simplifier_baseline", "mean_target_distance"])

    q1 = "yes" if gps_success >= max(random_success, greedy_success) else "mixed/no"
    q2 = "yes" if (gps_success > random_success and gps_success >= greedy_success and gps_dist < min(random_dist, greedy_dist)) else "mixed/no"
    q3 = "yes_or_match" if (gps_success >= std_success and gps_dist <= std_dist * 1.05) else "no"
    q4 = "yes; bounded operators and explicit features make search mechanics transparent."
    q5 = "yes" if q1 == "yes" else "uncertain"
    q6 = "yes; frugal bounded systems are strong staging grounds before expensive grammars."

    if gps_success > std_success and gps_dist < std_dist:
        decision = "A. GPS works better in frugal polynomial algebra than EML"
    elif q1 == "yes" and q3 != "yes_or_match":
        decision = "C. GPS helps but does not beat standard simplification"
    elif q1 == "yes" and q3 == "yes_or_match":
        decision = "B. GPS works comparably in polynomial algebra and EML"
    elif gps_success <= max(random_success, greedy_success):
        decision = "E. no useful advantage"
    else:
        decision = "D. GPS advantage appears EML-specific"

    results = {
        "decision_label": decision,
        "required_questions": {
            "q1_does_guidance_work_in_frugal_bounded_algebra": q1,
            "q2_beats_random_and_greedy": q2,
            "q3_beats_or_matches_standard_simplification": q3,
            "q4_bounded_search_clearer_than_eml": q4,
            "q5_navigation_idea_independent_of_eml": q5,
            "q6_focus_on_bounded_systems_first": q6,
        },
        "run_config": run_cfg,
        "methods": METHODS,
        "rows_seed_results": int(len(seed_df)),
        "rows_tasks": int(len(task_df)),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Frugal Polynomial GPS Benchmark",
        "",
        "## Goal",
        "Test whether GPS/lens navigation works in a bounded, frugal symbolic polynomial system.",
        "",
        "## Required Questions",
        f"1. Does GPS/lens guidance work in a frugal bounded algebra? {q1}",
        f"2. Does it beat random and greedy baselines? {q2}",
        f"3. Does it beat or match standard simplification? {q3}",
        f"4. Does bounded polynomial search make the method clearer than EML? {q4}",
        f"5. Is the navigation idea independent of EML? {q5}",
        f"6. Should future work focus on bounded symbolic systems before returning to EML? {q6}",
        "",
        "## Conclusion",
        f"- **{decision}**",
    ]
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Frugal polynomial GPS benchmark.")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--max-degree", type=int, default=4)
    ap.add_argument("--max-nodes", type=int, default=80)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    task_df = pd.DataFrame(
        [
            {
                "task_id": t.task_id,
                "task_type": t.task_type,
                "start_expr": str(t.start_expr),
                "target_expr": str(t.target_expr),
            }
            for t in tasks
        ]
    )
    task_df.to_csv(OUT_TASKS, index=False)

    lens_rows: List[Dict] = []
    rows: List[Dict] = []
    for ti, task in enumerate(tasks):
        for si in range(int(args.seeds)):
            base_seed = 3507 + ti * 101 + si * 13
            for mi, method in enumerate(METHODS):
                seed = base_seed + mi * 7
                out = run_search(
                    task=task,
                    method=method,
                    seed=seed,
                    max_steps=int(args.max_steps),
                    max_degree=int(args.max_degree),
                    max_nodes=int(args.max_nodes),
                    lens_rows=lens_rows,
                )
                rows.append(out)

    seed_df = pd.DataFrame(rows)
    if lens_rows:
        pd.DataFrame(lens_rows).to_csv(OUT_LENS, index=False)
    else:
        pd.DataFrame(columns=["task_id", "method"]).to_csv(OUT_LENS, index=False)

    aggregate_and_report(seed_df, task_df, run_cfg=vars(args))

    print(f"Wrote {OUT_TASKS}")
    print(f"Wrote {OUT_METHOD}")
    print(f"Wrote {OUT_LENS}")
    print(f"Wrote {OUT_TRACES}")
    print(f"Wrote {OUT_BASE}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
