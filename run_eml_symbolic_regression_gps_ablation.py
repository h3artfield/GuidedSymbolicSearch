import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from run_eml_symbolic_regression_benchmark import (
    Expr,
    build_targets,
    expr_to_eml_like,
    expr_to_string,
    is_interpretable,
    method_greedy_low_complexity,
    method_random_search,
    mutate_expr,
    random_tree,
    score_expr,
    z_norm,
)


OUT_DIR = Path("phase4_outputs") / "symbolic_regression_gps_ablation"
OUT_METHOD = OUT_DIR / "gps_ablation_method_scores.csv"
OUT_SEED = OUT_DIR / "gps_ablation_seed_results.csv"
OUT_DELTA = OUT_DIR / "gps_ablation_guidance_delta.csv"
OUT_WIN = OUT_DIR / "gps_ablation_target_winners.csv"
OUT_BEST = OUT_DIR / "gps_ablation_best_expressions.csv"
OUT_JSON = OUT_DIR / "gps_ablation_results.json"
OUT_REPORT = OUT_DIR / "EML_SYMBOLIC_REGRESSION_GPS_ABLATION_REPORT.md"


METHODS = [
    "M1_eml_gps_safe_geometry",
    "M2_eml_gps_combined_lookahead",
    "M3_eml_random_tree_search",
    "M4_eml_greedy_low_complexity_search",
    "M5_eml_gps_shuffled_guidance",
    "M6_eml_gps_zeroed_guidance",
    "M7_eml_gps_random_candidate_ranking",
    "M8_eml_gps_complexity_only",
]


def f(x, default=float("nan")) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def guided_search_with_ablation(
    rng: random.Random,
    x: np.ndarray,
    y: np.ndarray,
    max_evals: int,
    max_depth: int,
    mode: str,
) -> Tuple[Expr, Dict[str, float], int]:
    unary_ops = ["sin", "exp", "log", "neg", "square"]
    binary_ops = ["p", "sub", "add"]
    beam = [random_tree(rng, max_depth=max_depth, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.45) for _ in range(5)]
    beam_m = [score_expr(e, x, y) for e in beam]
    evals = len(beam_m)
    best_idx = int(np.argmin([m["rmse"] for m in beam_m]))
    best_e, best_m = beam[best_idx], beam_m[best_idx]
    round_idx = 0

    while evals < max_evals:
        round_idx += 1
        cand_rows = []
        for bi, parent in enumerate(beam):
            p_rmse = beam_m[bi]["rmse"]
            for _ in range(6):
                if evals >= max_evals:
                    break
                c = mutate_expr(parent, rng, unary_ops, binary_ops, max_depth=max_depth)
                m = score_expr(c, x, y)
                evals += 1
                cand_rows.append({"expr": c, "metrics": m, "parent_rmse": p_rmse})
                if m["rmse"] < best_m["rmse"]:
                    best_e, best_m = c, m
        if not cand_rows:
            break

        improvements = [r["parent_rmse"] - r["metrics"]["rmse"] for r in cand_rows]
        neg_rmse = [-r["metrics"]["rmse"] for r in cand_rows]
        safe_a = z_norm(improvements)
        safe_b = z_norm(neg_rmse)
        safe_scores = [a + b for a, b in zip(safe_a, safe_b)]

        if mode == "safe_geometry":
            final_scores = list(safe_scores)
        elif mode == "combined":
            lookahead_gain = []
            novelty = []
            seen = {expr_to_eml_like(b) for b in beam}
            for r in cand_rows:
                probe_best = r["metrics"]["rmse"]
                for _ in range(2):
                    if evals >= max_evals:
                        break
                    p = mutate_expr(r["expr"], rng, unary_ops, binary_ops, max_depth=max_depth)
                    pm = score_expr(p, x, y)
                    evals += 1
                    probe_best = min(probe_best, pm["rmse"])
                    if pm["rmse"] < best_m["rmse"]:
                        best_e, best_m = p, pm
                lookahead_gain.append(float(r["metrics"]["rmse"] - probe_best))
                novelty.append(1.0 if expr_to_eml_like(r["expr"]) not in seen else 0.0)
            look_z = z_norm(lookahead_gain)
            nov_z = z_norm(novelty)
            final_scores = [0.5 * s + 0.35 * l + 0.15 * n for s, l, n in zip(safe_scores, look_z, nov_z)]
        elif mode == "shuffled":
            shuffled = list(safe_scores)
            rng.shuffle(shuffled)
            final_scores = shuffled
        elif mode == "zeroed":
            final_scores = [0.0 for _ in cand_rows]
        elif mode == "random_rank":
            final_scores = [rng.uniform(-1.0, 1.0) for _ in cand_rows]
        elif mode == "complexity_only":
            ncounts = [r["metrics"]["node_count"] for r in cand_rows]
            depths = [r["metrics"]["depth"] for r in cand_rows]
            n_z = z_norm(ncounts)
            d_z = z_norm(depths)
            final_scores = [-(0.7 * a + 0.3 * b) for a, b in zip(n_z, d_z)]
        else:
            raise ValueError(mode)

        if mode in {"zeroed", "shuffled"}:
            # Keep deterministic tie-break that does not use guidance signal meaningfully.
            idx = sorted(
                range(len(cand_rows)),
                key=lambda i: (final_scores[i], -cand_rows[i]["metrics"]["node_count"], -cand_rows[i]["metrics"]["depth"]),
                reverse=True,
            )[:5]
        else:
            idx = np.argsort(np.array(final_scores))[::-1][:5].tolist()

        beam = [cand_rows[i]["expr"] for i in idx]
        beam_m = [cand_rows[i]["metrics"] for i in idx]

    return best_e, best_m, evals


def run_method(
    method: str,
    seed: int,
    x: np.ndarray,
    y: np.ndarray,
    max_evals: int,
    max_depth: int,
) -> Dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    if method == "M1_eml_gps_safe_geometry":
        e, m, evals = guided_search_with_ablation(rng, x, y, max_evals, max_depth, mode="safe_geometry")
    elif method == "M2_eml_gps_combined_lookahead":
        e, m, evals = guided_search_with_ablation(rng, x, y, max_evals, max_depth, mode="combined")
    elif method == "M3_eml_random_tree_search":
        e, m, evals = method_random_search(rng, x, y, max_evals=max_evals, eml_style=True)
    elif method == "M4_eml_greedy_low_complexity_search":
        e, m, evals = method_greedy_low_complexity(rng, x, y, max_evals=max_evals)
    elif method == "M5_eml_gps_shuffled_guidance":
        e, m, evals = guided_search_with_ablation(rng, x, y, max_evals, max_depth, mode="shuffled")
    elif method == "M6_eml_gps_zeroed_guidance":
        e, m, evals = guided_search_with_ablation(rng, x, y, max_evals, max_depth, mode="zeroed")
    elif method == "M7_eml_gps_random_candidate_ranking":
        e, m, evals = guided_search_with_ablation(rng, x, y, max_evals, max_depth, mode="random_rank")
    elif method == "M8_eml_gps_complexity_only":
        e, m, evals = guided_search_with_ablation(rng, x, y, max_evals, max_depth, mode="complexity_only")
    else:
        raise ValueError(method)
    dt = float(time.perf_counter() - t0)
    return {
        "method": method,
        "seed": int(seed),
        "rmse": float(m["rmse"]),
        "mae": float(m["mae"]),
        "r2": float(m["r2"]),
        "expression_depth": int(m["depth"]),
        "node_count": int(m["node_count"]),
        "candidates_evaluated": int(evals),
        "runtime_sec": dt,
        "best_expression": expr_to_string(e),
        "best_expression_eml_like": expr_to_eml_like(e),
        "interpretable": int(is_interpretable(e)),
    }


def decision_label(method_scores: pd.DataFrame) -> str:
    if method_scores.empty:
        return "E. inconclusive"
    guided = method_scores[method_scores["method"].isin(["M1_eml_gps_safe_geometry", "M2_eml_gps_combined_lookahead"])]
    ablated = method_scores[~method_scores["method"].isin(["M1_eml_gps_safe_geometry", "M2_eml_gps_combined_lookahead"])]
    if guided.empty or ablated.empty:
        return "E. inconclusive"

    guided_better_rmse = 0
    guided_better_cplx = 0
    guided_comp = 0
    for tgt in sorted(method_scores["target_name"].unique().tolist()):
        g = guided[guided["target_name"] == tgt]
        a = ablated[ablated["target_name"] == tgt]
        if g.empty or a.empty:
            continue
        g_rmse = float(g["rmse_mean"].min())
        g_nodes = float(g["node_count_mean"].min())
        a_rmse = float(a["rmse_mean"].min())
        a_nodes = float(a["node_count_mean"].min())
        if g_rmse < a_rmse * 0.98:
            guided_better_rmse += 1
        if g_nodes < a_nodes * 0.98:
            guided_better_cplx += 1
        if g_rmse <= a_rmse * 1.02:
            guided_comp += 1
    n = len(method_scores["target_name"].unique())
    if guided_better_rmse >= 4 and guided_better_cplx >= 3:
        return "A. GPS guidance clearly improves EML search"
    if guided_better_rmse >= 3:
        return "B. GPS guidance moderately improves EML search"
    if guided_comp >= 3:
        return "C. GPS guidance has mixed/target-specific benefit"
    if guided_better_rmse == 0 and guided_better_cplx == 0:
        return "D. GPS guidance does not improve over ablated EML search"
    return "E. inconclusive"


def main() -> None:
    ap = argparse.ArgumentParser(description="GPS ablation for EML symbolic regression.")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--max-evals", type=int, default=220)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--noise-std", type=float, default=0.0)
    ap.add_argument("--grid-size", type=int, default=220)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(3507)
    targets = build_targets(noise_std=float(args.noise_std), n_grid=int(args.grid_size))

    seed_rows: List[Dict] = []
    for ti, tgt in enumerate(targets):
        x, y = tgt["x"], tgt["y"]
        for si in range(int(args.seeds)):
            base_seed = 3507 + ti * 1000 + si * 31
            for method in METHODS:
                r = run_method(
                    method=method,
                    seed=base_seed,
                    x=x,
                    y=y,
                    max_evals=int(args.max_evals),
                    max_depth=int(args.max_depth),
                )
                seed_rows.append(
                    {
                        "target_name": tgt["target_name"],
                        "x_min": tgt["x_min"],
                        "x_max": tgt["x_max"],
                        "noise_std": tgt["noise_std"],
                        "success_rmse_threshold": tgt["success_rmse_threshold"],
                        "method": method,
                        **r,
                        "success": int(r["rmse"] <= float(tgt["success_rmse_threshold"])),
                    }
                )

    seed_df = pd.DataFrame(seed_rows)
    method_scores = (
        seed_df.groupby(["target_name", "method"], as_index=False)
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            r2_mean=("r2", "mean"),
            expression_depth_mean=("expression_depth", "mean"),
            node_count_mean=("node_count", "mean"),
            candidates_evaluated_mean=("candidates_evaluated", "mean"),
            runtime_sec_mean=("runtime_sec", "mean"),
            success_rate=("success", "mean"),
            interpretable_rate=("interpretable", "mean"),
        )
        .sort_values(["target_name", "rmse_mean", "node_count_mean"])
        .reset_index(drop=True)
    )

    winners = (
        method_scores.sort_values(["target_name", "rmse_mean", "node_count_mean"])
        .groupby("target_name", as_index=False)
        .first()[["target_name", "method", "rmse_mean", "node_count_mean", "success_rate"]]
        .rename(columns={"method": "per_target_winner"})
    )

    best_expr_rows = []
    for (tgt, method), g in seed_df.groupby(["target_name", "method"]):
        b = g.sort_values(["rmse", "node_count", "expression_depth"]).iloc[0]
        best_expr_rows.append(
            {
                "target_name": tgt,
                "method": method,
                "best_expression": b["best_expression"],
                "best_expression_eml_like": b["best_expression_eml_like"],
                "rmse": float(b["rmse"]),
                "mae": float(b["mae"]),
                "r2": float(b["r2"]),
                "expression_depth": int(b["expression_depth"]),
                "node_count": int(b["node_count"]),
                "interpretable": int(b["interpretable"]),
            }
        )
    best_df = pd.DataFrame(best_expr_rows).sort_values(["target_name", "rmse"]).reset_index(drop=True)

    # average rank by method (lower is better)
    rank_rows = []
    for tgt, g in method_scores.groupby("target_name"):
        gx = g.copy()
        gx["rank_rmse"] = gx["rmse_mean"].rank(method="average", ascending=True)
        for _, r in gx.iterrows():
            rank_rows.append({"target_name": tgt, "method": r["method"], "rank_rmse": float(r["rank_rmse"])})
    rank_df = pd.DataFrame(rank_rows)
    avg_rank_df = rank_df.groupby("method", as_index=False)["rank_rmse"].mean().rename(columns={"rank_rmse": "average_rank"})

    # guidance deltas
    delta_rows = []
    for tgt in sorted(method_scores["target_name"].unique().tolist()):
        sub = method_scores[method_scores["target_name"] == tgt].set_index("method")
        for guided in ["M1_eml_gps_safe_geometry", "M2_eml_gps_combined_lookahead"]:
            if guided not in sub.index:
                continue
            g_rmse = float(sub.loc[guided, "rmse_mean"])
            g_succ = float(sub.loc[guided, "success_rate"])
            for comp in ["M5_eml_gps_shuffled_guidance", "M7_eml_gps_random_candidate_ranking", "M8_eml_gps_complexity_only"]:
                if comp not in sub.index:
                    continue
                c_rmse = float(sub.loc[comp, "rmse_mean"])
                c_succ = float(sub.loc[comp, "success_rate"])
                delta_rows.append(
                    {
                        "target_name": tgt,
                        "guided_method": guided,
                        "comparison_method": comp,
                        "guided_vs_comparison_rmse_delta": c_rmse - g_rmse,
                        "guided_vs_comparison_success_delta": g_succ - c_succ,
                    }
                )
    delta_df = pd.DataFrame(delta_rows)

    # consolidated mean deltas
    agg_delta = {
        "guided_vs_shuffled_delta_rmse": float("nan"),
        "guided_vs_random_ranking_delta_rmse": float("nan"),
        "guided_vs_complexity_only_delta_rmse": float("nan"),
    }
    if not delta_df.empty:
        d1 = delta_df[delta_df["comparison_method"] == "M5_eml_gps_shuffled_guidance"]["guided_vs_comparison_rmse_delta"]
        d2 = delta_df[delta_df["comparison_method"] == "M7_eml_gps_random_candidate_ranking"]["guided_vs_comparison_rmse_delta"]
        d3 = delta_df[delta_df["comparison_method"] == "M8_eml_gps_complexity_only"]["guided_vs_comparison_rmse_delta"]
        agg_delta["guided_vs_shuffled_delta_rmse"] = float(d1.mean()) if not d1.empty else float("nan")
        agg_delta["guided_vs_random_ranking_delta_rmse"] = float(d2.mean()) if not d2.empty else float("nan")
        agg_delta["guided_vs_complexity_only_delta_rmse"] = float(d3.mean()) if not d3.empty else float("nan")

    method_scores = method_scores.merge(avg_rank_df, on="method", how="left")
    decision = decision_label(method_scores)

    method_scores.to_csv(OUT_METHOD, index=False)
    seed_df.to_csv(OUT_SEED, index=False)
    delta_df.to_csv(OUT_DELTA, index=False)
    winners.to_csv(OUT_WIN, index=False)
    best_df.to_csv(OUT_BEST, index=False)

    results = {
        "decision_label": decision,
        "safe_target_claim": "GPS ablation tests whether the EML-GPS navigation signal improves EML symbolic-regression search under the same grammar, candidate budget, and target data.",
        "run_config": vars(args),
        "methods": METHODS,
        "targets": [t["target_name"] for t in targets],
        "aggregate_deltas": agg_delta,
        "rows_seed_results": int(len(seed_df)),
        "rows_method_scores": int(len(method_scores)),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Symbolic Regression GPS Ablation")
    lines.append("")
    lines.append("## Goal")
    lines.append("Test whether GPS guidance improves EML symbolic-regression search under fixed grammar, budget, depth, seeds, and target data.")
    lines.append("")
    lines.append("## Run Config")
    lines.append(f"- seeds: **{args.seeds}**")
    lines.append(f"- max evals: **{args.max_evals}**")
    lines.append(f"- max depth: **{args.max_depth}**")
    lines.append(f"- noise std: **{args.noise_std}**")
    lines.append("")
    lines.append("## Required Conclusion")
    lines.append(f"- **{decision}**")
    lines.append("")
    lines.append("## Aggregate Guidance Deltas (positive means guidance helps RMSE)")
    lines.append(f"- guided vs shuffled delta (RMSE): `{agg_delta['guided_vs_shuffled_delta_rmse']}`")
    lines.append(f"- guided vs random-ranking delta (RMSE): `{agg_delta['guided_vs_random_ranking_delta_rmse']}`")
    lines.append(f"- guided vs complexity-only delta (RMSE): `{agg_delta['guided_vs_complexity_only_delta_rmse']}`")
    lines.append("")
    lines.append("## Per-target winners")
    for _, r in winners.iterrows():
        lines.append(
            f"- {r['target_name']}: `{r['per_target_winner']}` rmse={float(r['rmse_mean']):.6f}, node_count={float(r['node_count_mean']):.2f}, success_rate={float(r['success_rate']):.3f}"
        )
    lines.append("")
    lines.append("## Safe Target Claim")
    lines.append(results["safe_target_claim"])
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_METHOD}")
    print(f"Wrote {OUT_SEED}")
    print(f"Wrote {OUT_DELTA}")
    print(f"Wrote {OUT_WIN}")
    print(f"Wrote {OUT_BEST}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()
