import argparse
import datetime
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from eml_rewrite_gps import CHAIN_JSON, is_missing_expression, run_gps_auto_rewrite


OUT_DIR = Path("phase3_outputs") / "auto_rewrite_operator_comparison"
OUT_SCORES = OUT_DIR / "auto_rewrite_operator_comparison_scores.csv"
OUT_TRACES = OUT_DIR / "auto_rewrite_operator_comparison_traces.json"
OUT_EXAMPLES = OUT_DIR / "auto_rewrite_operator_comparison_examples.md"
OUT_RESULTS = OUT_DIR / "auto_rewrite_operator_comparison_results.json"
OUT_REPORT = OUT_DIR / "EML_AUTO_REWRITE_OPERATOR_COMPARISON_REPORT.md"

OPERATOR_FILTERS = ["none", "ExpMinusLog", "ExpPlusLog", "XMinusLog"]
RANKING_MODES = ["safe_geometry", "lookahead3", "graph", "combined"]


def f(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def load_sample_starts(sample_size: int, seed: int) -> List[str]:
    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    starts = []
    seen = set()
    for r in records:
        expr = str(r.get("intermediate_expr", ""))
        if not expr or is_missing_expression(expr):
            continue
        if expr in seen:
            continue
        seen.add(expr)
        starts.append(expr)
    rng = random.Random(seed)
    if len(starts) > sample_size:
        starts = rng.sample(starts, sample_size)
    return starts


def trajectory_score_from_run(result: Dict[str, Any]) -> float:
    steps = list(result.get("steps", []))
    if not steps:
        return -1.0
    best_margin = max([f(s.get("basin_margin_delta"), float("-inf")) for s in steps] or [float("-inf")])
    best_h = min([f(s.get("distance_to_h_candidate"), float("inf")) for s in steps] or [float("inf")])
    avg_safe = pd.Series([f(s.get("safe_geometry_score")) for s in steps], dtype=float).replace([math.inf, -math.inf], math.nan).dropna()
    avg_safe_v = float(avg_safe.mean()) if not avg_safe.empty else float("nan")
    stop_reason = str(result.get("stop_reason", ""))
    bonus = 0.0
    if stop_reason in {"h_region_reached", "hard_visible_reached", "terminal_condition_met"}:
        bonus += 1.0
    if stop_reason == "no_legal_candidates_for_operator":
        bonus -= 0.4
    if stop_reason == "no_improvement":
        bonus -= 0.2
    safe_term = 0.0 if math.isnan(avg_safe_v) else avg_safe_v
    margin_term = 0.0 if not math.isfinite(best_margin) else max(-2.0, min(2.0, best_margin))
    h_term = 0.0 if not math.isfinite(best_h) else max(-2.0, min(2.0, -best_h))
    return float(0.50 * safe_term + 0.30 * margin_term + 0.20 * h_term + bonus)


def summarize_run(
    start_expr: str,
    ranking_mode: str,
    strict_operator: str,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    steps = list(result.get("steps", []))
    stop_reason = str(result.get("stop_reason", ""))
    final_expr = str(result.get("final_expression", ""))
    final_step = steps[-1] if steps else {}
    margins = [f(s.get("basin_margin_delta")) for s in steps]
    d_h_vals = [f(s.get("distance_to_h_candidate")) for s in steps]
    safe_vals = [f(s.get("safe_geometry_score")) for s in steps]
    c_before = [f(s.get("candidates_before_operator_filter")) for s in steps]
    c_after = [f(s.get("candidates_after_operator_filter")) for s in steps]
    selected_ops = [str(s.get("selected_rewrite_rule_operator", "")) for s in steps if str(s.get("selected_rewrite_rule_operator", ""))]
    finite_safe = [x for x in safe_vals if math.isfinite(x)]

    def _nanmean(vals: List[float]) -> float:
        finite = [v for v in vals if math.isfinite(v)]
        if not finite:
            return float("nan")
        return float(sum(finite) / len(finite))

    best_margin = max([v for v in margins if math.isfinite(v)] or [float("nan")])
    best_d_h = min([v for v in d_h_vals if math.isfinite(v)] or [float("nan")])
    final_margin = f(final_step.get("basin_margin_delta"))
    final_d_h = f(final_step.get("distance_to_h_candidate"))
    h_region_reached = int(stop_reason == "h_region_reached")
    hard_visible_reached = int(stop_reason == "hard_visible_reached")
    no_improvement_stop = int(stop_reason == "no_improvement")
    no_legal_stop = int(stop_reason in {"no_legal_candidates", "no_legal_candidates_for_operator"})
    terminal_outcome = "success" if stop_reason in {"h_region_reached", "hard_visible_reached", "terminal_condition_met"} else "not_success"

    return {
        "start_expression": start_expr,
        "strict_operator": strict_operator,
        "ranking_mode": ranking_mode,
        "terminal_outcome": terminal_outcome,
        "stop_reason": stop_reason,
        "steps_taken": int(result.get("steps_executed", len(steps))),
        "final_expression": final_expr,
        "final_basin_margin": final_margin,
        "final_distance_to_H": final_d_h,
        "best_basin_margin_reached": best_margin,
        "best_distance_to_H_reached": best_d_h,
        "H_region_reached": h_region_reached,
        "hard_visible_reached": hard_visible_reached,
        "no_improvement_stop": no_improvement_stop,
        "no_legal_candidates_stop": no_legal_stop,
        "number_of_legal_candidates_per_step_avg": _nanmean(c_before),
        "number_of_candidates_after_operator_filter_avg": _nanmean(c_after),
        "selected_operator_per_step": "|".join(selected_ops),
        "average_safe_geometry_score": _nanmean(finite_safe),
        "trajectory_score": trajectory_score_from_run(result),
    }


def question_answers(scores_df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if scores_df.empty:
        return out

    mode_rank = scores_df.groupby("ranking_mode", as_index=False)["trajectory_score"].mean().sort_values("trajectory_score", ascending=False)
    op_rank = scores_df.groupby("strict_operator", as_index=False)["trajectory_score"].mean().sort_values("trajectory_score", ascending=False)

    out["q1_best_ranking_mode"] = mode_rank.iloc[0].to_dict() if not mode_rank.empty else {}
    out["q2_best_operator_filter"] = op_rank.iloc[0].to_dict() if not op_rank.empty else {}

    sg_exp = scores_df[(scores_df["ranking_mode"] == "safe_geometry") & (scores_df["strict_operator"] == "ExpMinusLog")]
    out["q3_safe_geometry_expminuslog"] = {
        "run_count": int(len(sg_exp)),
        "mean_trajectory_score": float(sg_exp["trajectory_score"].mean()) if not sg_exp.empty else float("nan"),
        "success_rate": float((sg_exp["terminal_outcome"] == "success").mean()) if not sg_exp.empty else float("nan"),
    }

    all_ops = scores_df[scores_df["strict_operator"] == "none"]["trajectory_score"]
    strict_ops = scores_df[scores_df["strict_operator"] != "none"]["trajectory_score"]
    out["q4_all_operators_vs_restricted"] = {
        "none_mean": float(all_ops.mean()) if not all_ops.empty else float("nan"),
        "restricted_mean": float(strict_ops.mean()) if not strict_ops.empty else float("nan"),
        "effect": (
            "improves"
            if (not all_ops.empty and not strict_ops.empty and float(all_ops.mean()) > float(strict_ops.mean()))
            else "hurts_or_neutral"
        ),
    }

    stop_counts = scores_df["stop_reason"].value_counts(dropna=False).to_dict()
    out["q5_failure_causes"] = stop_counts

    clean = scores_df.sort_values(["terminal_outcome", "trajectory_score", "steps_taken"], ascending=[False, False, True]).head(1)
    out["q6_cleanest_demo_trace"] = clean.iloc[0].to_dict() if not clean.empty else {}
    return out


def write_examples_md(path: Path, scores_df: pd.DataFrame, traces: List[Dict[str, Any]]) -> None:
    lines: List[str] = []
    lines.append("# Auto-rewrite Operator Comparison Examples")
    lines.append("")
    if scores_df.empty:
        lines.append("No runs available.")
        path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return
    top = scores_df.sort_values("trajectory_score", ascending=False).head(3)
    trace_map = {(t["start_expression"], t["ranking_mode"], t["strict_operator"]): t for t in traces}
    for _, r in top.iterrows():
        k = (r["start_expression"], r["ranking_mode"], r["strict_operator"])
        t = trace_map.get(k, {})
        lines.append(
            f"## mode={r['ranking_mode']} | operator={r['strict_operator']} | score={float(r['trajectory_score']):.4f}"
        )
        lines.append(f"- terminal_outcome: `{r['terminal_outcome']}`")
        lines.append(f"- stop_reason: `{r['stop_reason']}`")
        lines.append(f"- steps_taken: `{int(r['steps_taken'])}`")
        lines.append(f"- final_expression: `{r['final_expression']}`")
        lines.append("")
        for s in (t.get("steps") or [])[:8]:
            lines.append(
                f"- step {s.get('step_number')}: op=`{s.get('selected_rewrite_rule_operator','')}` "
                f"safe_geometry_score={f(s.get('safe_geometry_score')):.6f} selected=`{s.get('selected_candidate','')}`"
            )
        lines.append("")
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def write_report_md(path: Path, results: Dict[str, Any]) -> None:
    q = results.get("required_questions", {})
    lines: List[str] = []
    lines.append("# EML Auto-rewrite Operator Comparison")
    lines.append("")
    lines.append("## Goal")
    lines.append(
        "Compare GPS auto-rewrite trajectories across operator filters and ranking modes using only legal rewrite candidates."
    )
    lines.append("")
    lines.append("## Run Summary")
    lines.append(f"- sampled start expressions: **{results.get('sampled_start_count', 0)}**")
    lines.append(f"- total runs: **{results.get('total_runs', 0)}**")
    lines.append(f"- stop condition: **{results.get('stop_when', '')}**")
    lines.append(f"- max steps: **{results.get('max_steps', 0)}**")
    lines.append("")
    lines.append("## Required Questions")
    lines.append(f"1. Best ranking mode: `{q.get('q1_best_ranking_mode', {})}`")
    lines.append(f"2. Best operator filter: `{q.get('q2_best_operator_filter', {})}`")
    lines.append(f"3. Safe-geometry with ExpMinusLog: `{q.get('q3_safe_geometry_expminuslog', {})}`")
    lines.append(f"4. All operators vs restricted: `{q.get('q4_all_operators_vs_restricted', {})}`")
    lines.append(f"5. Failure causes: `{q.get('q5_failure_causes', {})}`")
    lines.append(f"6. Cleanest demo trace: `{q.get('q6_cleanest_demo_trace', {})}`")
    lines.append("")
    lines.append("## Safe Claim")
    lines.append(
        "Auto-rewrite operator comparison tests whether the validated GPS ranking layer can actively steer legal rewrite trajectories, and whether its behavior depends on operator-family constraints."
    )
    lines.append("")
    lines.append("## Caveat")
    lines.append(
        "Empirical benchmark over sampled starts and legal rewrite records; not a theorem or universality claim."
    )
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare GPS auto-rewrite across operator filters and ranking modes.")
    ap.add_argument("--sample-size", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--stop-when", type=str, default="terminal", help="terminal|hard_visible|no_improvement|h_region")
    ap.add_argument("--risk-profile", type=str, default="balanced")
    ap.add_argument("--seed", type=int, default=3507)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    starts = load_sample_starts(sample_size=max(1, int(args.sample_size)), seed=int(args.seed))

    score_rows: List[Dict[str, Any]] = []
    trace_rows: List[Dict[str, Any]] = []
    run_i = 0
    for start_expr in starts:
        for strict_operator in OPERATOR_FILTERS:
            for ranking_mode in RANKING_MODES:
                run_i += 1
                print(
                    f"[run {run_i}] mode={ranking_mode} operator={strict_operator} start_len={len(start_expr)}",
                    flush=True,
                )
                result = run_gps_auto_rewrite(
                    expression=start_expr,
                    risk_profile=str(args.risk_profile),
                    ranking_mode=ranking_mode,
                    max_steps=int(args.max_steps),
                    stop_when=str(args.stop_when),
                    strict_operator=str(strict_operator),
                )
                score_rows.append(summarize_run(start_expr, ranking_mode, strict_operator, result))
                trace_rows.append(
                    {
                        "start_expression": start_expr,
                        "ranking_mode": ranking_mode,
                        "strict_operator": strict_operator,
                        "result": result,
                        "steps": result.get("steps", []),
                    }
                )

    scores_df = pd.DataFrame(score_rows)
    write_csv(OUT_SCORES, score_rows)
    OUT_TRACES.write_text(json.dumps(trace_rows, indent=2), encoding="utf-8")
    write_examples_md(OUT_EXAMPLES, scores_df, trace_rows)

    req = question_answers(scores_df)
    results = {
        "decision_label": (
            "A. legal auto-rewrite steering is robust"
            if not scores_df.empty and float((scores_df["terminal_outcome"] == "success").mean()) >= 0.50
            else "C. legal auto-rewrite steering is partial/mode-dependent"
        ),
        "generated_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "sampled_start_count": int(len(starts)),
        "total_runs": int(len(score_rows)),
        "max_steps": int(args.max_steps),
        "stop_when": str(args.stop_when),
        "risk_profile": str(args.risk_profile),
        "operator_filters": OPERATOR_FILTERS,
        "ranking_modes": RANKING_MODES,
        "required_questions": req,
        "safe_claim": "Auto-rewrite operator comparison tests whether the validated GPS ranking layer can actively steer legal rewrite trajectories, and whether its behavior depends on operator-family constraints.",
        "caveats": [
            "Empirical comparison over sampled starts.",
            "Dependent on available legal rewrite records.",
            "No theorem-level claim.",
            "No Lean theorem-stack changes.",
        ],
    }
    OUT_RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report_md(OUT_REPORT, results)

    print(f"Wrote {OUT_SCORES}")
    print(f"Wrote {OUT_TRACES}")
    print(f"Wrote {OUT_EXAMPLES}")
    print(f"Wrote {OUT_RESULTS}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
