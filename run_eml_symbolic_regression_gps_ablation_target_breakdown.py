import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


BASE = Path("phase4_outputs") / "symbolic_regression_gps_ablation"
IN_METHOD = BASE / "gps_ablation_method_scores.csv"
IN_DELTA = BASE / "gps_ablation_guidance_delta.csv"
IN_WIN = BASE / "gps_ablation_target_winners.csv"
IN_BEST = BASE / "gps_ablation_best_expressions.csv"

OUT_MD = BASE / "GPS_ABLATION_TARGET_BREAKDOWN.md"
OUT_CSV = BASE / "gps_ablation_target_breakdown.csv"


def family_of_target(t: str) -> str:
    if t == "x^2 + x + 1":
        return "polynomial"
    if t == "sin(x)":
        return "trig"
    if t == "exp(-x)":
        return "exponential decay"
    if t == "log(1+x)":
        return "log"
    return "mixed"


def to_float(x, default=float("nan")) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def maybe_int(x: float) -> str:
    return str(int(x)) if math.isfinite(x) else "n/a"


def run() -> None:
    ms = pd.read_csv(IN_METHOD)
    _delta = pd.read_csv(IN_DELTA)
    win = pd.read_csv(IN_WIN)
    best = pd.read_csv(IN_BEST)

    def get_rmse(target: str, method: str) -> float:
        g = ms[(ms["target_name"] == target) & (ms["method"] == method)]
        if g.empty:
            return float("nan")
        return to_float(g.iloc[0]["rmse_mean"])

    def get_std_baseline(target: str) -> float:
        g = ms[(ms["target_name"] == target) & (ms["method"].astype(str).str.contains("standard", case=False, na=False))]
        if g.empty:
            return float("nan")
        return to_float(g["rmse_mean"].min())

    rows: List[Dict] = []
    for target in sorted(ms["target_name"].unique().tolist()):
        gps_safe = get_rmse(target, "M1_eml_gps_safe_geometry")
        gps_combined = get_rmse(target, "M2_eml_gps_combined_lookahead")
        shuffled = get_rmse(target, "M5_eml_gps_shuffled_guidance")
        random_rank = get_rmse(target, "M7_eml_gps_random_candidate_ranking")
        complexity = get_rmse(target, "M8_eml_gps_complexity_only")
        guided = min([v for v in [gps_safe, gps_combined] if math.isfinite(v)]) if any(math.isfinite(v) for v in [gps_safe, gps_combined]) else float("nan")

        wr = win[win["target_name"] == target]
        best_method = str(wr.iloc[0]["per_target_winner"]) if not wr.empty else ""
        be = best[(best["target_name"] == target) & (best["method"] == best_method)]
        expr_depth = to_float(be.iloc[0]["expression_depth"]) if not be.empty else float("nan")
        node_count = to_float(be.iloc[0]["node_count"]) if not be.empty else float("nan")
        best_expr = str(be.iloc[0]["best_expression"]) if not be.empty else ""

        rows.append(
            {
                "target_name": target,
                "target_family": family_of_target(target),
                "best_method": best_method,
                "gps_safe_rmse": gps_safe,
                "gps_combined_rmse": gps_combined,
                "shuffled_guidance_rmse": shuffled,
                "random_ranking_rmse": random_rank,
                "complexity_only_rmse": complexity,
                "standard_expression_tree_baseline_rmse_if_available": get_std_baseline(target),
                "guided_vs_shuffled_delta": shuffled - guided if math.isfinite(shuffled) and math.isfinite(guided) else float("nan"),
                "guided_vs_random_ranking_delta": random_rank - guided if math.isfinite(random_rank) and math.isfinite(guided) else float("nan"),
                "guided_vs_complexity_only_delta": complexity - guided if math.isfinite(complexity) and math.isfinite(guided) else float("nan"),
                "expression_depth": expr_depth,
                "node_count": node_count,
                "best_expression_found": best_expr,
            }
        )

    bd = pd.DataFrame(rows).sort_values("target_name").reset_index(drop=True)
    bd.to_csv(OUT_CSV, index=False)

    help_most = bd.sort_values("guided_vs_shuffled_delta", ascending=False).head(3)[["target_name", "guided_vs_shuffled_delta"]].to_dict(orient="records")
    hurt = bd[
        (bd["guided_vs_shuffled_delta"] <= 0)
        | (bd["guided_vs_random_ranking_delta"] <= 0)
        | (bd["guided_vs_complexity_only_delta"] <= 0)
    ][
        ["target_name", "guided_vs_shuffled_delta", "guided_vs_random_ranking_delta", "guided_vs_complexity_only_delta"]
    ].to_dict(orient="records")
    fam_agg = (
        bd.groupby("target_family", as_index=False)[
            ["guided_vs_shuffled_delta", "guided_vs_random_ranking_delta", "guided_vs_complexity_only_delta"]
        ]
        .mean(numeric_only=True)
        .sort_values("guided_vs_shuffled_delta", ascending=False)
    )
    exp_decay = fam_agg[fam_agg["target_family"] == "exponential decay"]
    poly = fam_agg[fam_agg["target_family"] == "polynomial"]
    trig = fam_agg[fam_agg["target_family"] == "trig"]
    compare_decay = "inconclusive"
    if not exp_decay.empty:
        ed = to_float(exp_decay.iloc[0]["guided_vs_shuffled_delta"])
        others = []
        if not poly.empty:
            others.append(to_float(poly.iloc[0]["guided_vs_shuffled_delta"]))
        if not trig.empty:
            others.append(to_float(trig.iloc[0]["guided_vs_shuffled_delta"]))
        if others:
            compare_decay = "yes" if ed > max(others) else "no"

    err_improved = 0
    for _, r in bd.iterrows():
        guided_best = min([to_float(r["gps_safe_rmse"]), to_float(r["gps_combined_rmse"])])
        ablated_best = min([to_float(r["shuffled_guidance_rmse"]), to_float(r["random_ranking_rmse"]), to_float(r["complexity_only_rmse"])])
        if guided_best < ablated_best:
            err_improved += 1

    lines: List[str] = []
    lines.append("# GPS Ablation Target Breakdown")
    lines.append("")
    lines.append(
        "Built from: `gps_ablation_method_scores.csv`, `gps_ablation_guidance_delta.csv`, "
        "`gps_ablation_target_winners.csv`, `gps_ablation_best_expressions.csv`."
    )
    lines.append("")
    lines.append("## Target Breakdown")
    lines.append("")
    lines.append(
        "| Target | Family | Best method | GPS safe RMSE | GPS combined RMSE | Shuffled RMSE | Random-ranking RMSE | "
        "Complexity-only RMSE | Standard tree baseline RMSE | Guided-shuffled delta | Guided-random delta | "
        "Guided-complexity delta | Depth | Node count | Best expression |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for _, r in bd.iterrows():
        std_s = "n/a"
        if math.isfinite(to_float(r["standard_expression_tree_baseline_rmse_if_available"])):
            std_s = "{:.6f}".format(to_float(r["standard_expression_tree_baseline_rmse_if_available"]))
        lines.append(
            "| {target} | {family} | {best} | {safe:.6f} | {comb:.6f} | {shuf:.6f} | {rand:.6f} | {cplx:.6f} | {std} | "
            "{d1:.6f} | {d2:.6f} | {d3:.6f} | {depth} | {nodes} | `{expr}` |".format(
                target=r["target_name"],
                family=r["target_family"],
                best=r["best_method"],
                safe=to_float(r["gps_safe_rmse"]),
                comb=to_float(r["gps_combined_rmse"]),
                shuf=to_float(r["shuffled_guidance_rmse"]),
                rand=to_float(r["random_ranking_rmse"]),
                cplx=to_float(r["complexity_only_rmse"]),
                std=std_s,
                d1=to_float(r["guided_vs_shuffled_delta"]),
                d2=to_float(r["guided_vs_random_ranking_delta"]),
                d3=to_float(r["guided_vs_complexity_only_delta"]),
                depth=maybe_int(to_float(r["expression_depth"])),
                nodes=maybe_int(to_float(r["node_count"])),
                expr=str(r["best_expression_found"]),
            )
        )
    lines.append("")
    lines.append("## Required Questions")
    lines.append("")
    lines.append("1. Which targets does GPS guidance help most? {}.".format(help_most))
    lines.append(
        "2. Which targets does GPS guidance hurt or fail? {}.".format(
            hurt if hurt else "No target shows negative guided deltas against these ablations in this run"
        )
    )
    lines.append(
        "3. Does GPS help more on decay / exponential targets than trig or polynomial targets? {} "
        "(family means by guided-vs-shuffled delta: {}).".format(compare_decay, fam_agg.to_dict(orient="records"))
    )
    lines.append(
        "4. Are improvements coming from lower error, lower complexity, or both? Guided methods beat best ablations on error in "
        "{}/{} targets; complexity effects are mixed and target-specific (see node counts and winning methods).".format(
            err_improved, len(bd)
        )
    )
    lines.append(
        "5. Is there any target family where EML-GPS has a real advantage? Strongest families by guided-vs-shuffled mean delta: {}.".format(
            fam_agg[["target_family", "guided_vs_shuffled_delta"]].to_dict(orient="records")
        )
    )
    lines.append("")
    lines.append("## Caveat")
    lines.append("- Standard expression-tree baseline RMSE is `n/a` when not present in the ablation score table.")
    OUT_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    run()
