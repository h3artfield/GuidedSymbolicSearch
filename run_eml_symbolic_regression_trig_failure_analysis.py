import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import sympy as sp

from run_eml_symbolic_regression_benchmark_v2 import build_targets


BASE_V2 = Path("phase4_outputs") / "symbolic_regression_benchmark_v2"
IN_METHOD = BASE_V2 / "v2_method_scores.csv"
IN_TARGET = BASE_V2 / "v2_target_breakdown.csv"
IN_BEST = BASE_V2 / "v2_best_expressions.csv"
IN_RESULTS = BASE_V2 / "v2_results.json"

OUT_DIR = Path("phase4_outputs") / "symbolic_regression_trig_failure_analysis"
OUT_CAND = OUT_DIR / "trig_failure_candidate_metrics.csv"
OUT_GROUP = OUT_DIR / "trig_failure_group_summary.csv"
OUT_RESID = OUT_DIR / "trig_failure_residual_metrics.csv"
OUT_MISSING = OUT_DIR / "trig_failure_missing_signal_report.csv"
OUT_REC = OUT_DIR / "trig_lens_feature_recommendations.csv"
OUT_JSON = OUT_DIR / "trig_failure_analysis_results.json"
OUT_REPORT = OUT_DIR / "EML_SYMBOLIC_REGRESSION_TRIG_FAILURE_ANALYSIS_REPORT.md"


TARGETS = ["sin(x)", "exp(-x) * cos(3x)"]
GPS_METHODS = {"M6_eml_gps_safe_geometry", "M7_eml_gps_combined"}
STD_METHODS = {
    "M1_random_standard_expression_tree_search",
    "M2_greedy_standard_expression_tree_search",
    "M3_symbolic_regression_baseline_beam",
}
GREEDY_EML_METHOD = "M5_eml_greedy"
RANDOM_EML_METHOD = "M4_eml_random"


def safe_float(x, default=float("nan")) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def compile_expr(expr_str: str):
    x = sp.Symbol("x")
    expr = sp.sympify(str(expr_str).replace("^", "**"), locals={"x": x})
    return sp.lambdify(x, expr, modules=["numpy"])


def eval_expr(expr_str: str, x_grid: np.ndarray) -> np.ndarray:
    f = compile_expr(expr_str)
    y = f(x_grid)
    arr = np.array(y, dtype=float)
    if arr.shape != x_grid.shape:
        arr = np.full_like(x_grid, float(arr), dtype=float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)
    return np.clip(arr, -1e6, 1e6)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    den = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if den <= 1e-12:
        return float("nan")
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / den)


def zero_crossing_locations(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    s = np.sign(y)
    s[s == 0] = 1
    idx = np.where(np.diff(s) != 0)[0]
    locs = []
    for i in idx:
        x0, x1 = x[i], x[i + 1]
        y0, y1 = y[i], y[i + 1]
        if abs(y1 - y0) < 1e-12:
            locs.append(0.5 * (x0 + x1))
        else:
            t = -y0 / (y1 - y0)
            t = max(0.0, min(1.0, t))
            locs.append(x0 + t * (x1 - x0))
    return np.array(locs, dtype=float)


def local_extrema_locations(y: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d = np.diff(y)
    s = np.sign(d)
    s[s == 0] = 1
    change = np.diff(s)
    peak_idx = np.where(change < 0)[0] + 1
    trough_idx = np.where(change > 0)[0] + 1
    return x[peak_idx], x[trough_idx]


def nearest_location_error(pred: np.ndarray, true: np.ndarray) -> float:
    if len(pred) == 0 and len(true) == 0:
        return 0.0
    if len(pred) == 0 or len(true) == 0:
        return float("inf")
    errs = []
    for p in pred:
        errs.append(float(np.min(np.abs(true - p))))
    return float(np.mean(errs))


def dominant_freq_and_centroid(y: np.ndarray, x: np.ndarray) -> Tuple[float, float, float]:
    yy = y - np.mean(y)
    n = len(yy)
    if n < 8:
        return 0.0, 0.0, 0.0
    dx = float(np.mean(np.diff(x)))
    freqs = np.fft.rfftfreq(n, d=dx)
    spec = np.abs(np.fft.rfft(yy)) ** 2
    if len(spec) <= 1:
        return 0.0, 0.0, 0.0
    spec0 = spec.copy()
    spec0[0] = 0.0
    dom_idx = int(np.argmax(spec0))
    dom_freq = float(freqs[dom_idx])
    total = float(np.sum(spec0))
    centroid = float(np.sum(freqs * spec0) / total) if total > 1e-12 else 0.0
    peak_power_ratio = float(spec0[dom_idx] / total) if total > 1e-12 else 0.0
    return dom_freq, centroid, peak_power_ratio


def autocorr_frequency_estimate(y: np.ndarray, x: np.ndarray) -> float:
    yy = y - np.mean(y)
    n = len(yy)
    if n < 8:
        return 0.0
    ac = np.correlate(yy, yy, mode="full")[n - 1 :]
    if len(ac) < 3:
        return 0.0
    ac[0] = 0.0
    lag = int(np.argmax(ac[1:]) + 1)
    if lag <= 0:
        return 0.0
    period = lag * float(np.mean(np.diff(x)))
    if abs(period) < 1e-12:
        return 0.0
    return float(1.0 / period)


def phase_error_proxy(y_true: np.ndarray, y_pred: np.ndarray, x: np.ndarray) -> float:
    a = y_true - np.mean(y_true)
    b = y_pred - np.mean(y_pred)
    n = len(a)
    if n < 8:
        return 0.0
    cc = np.correlate(a, b, mode="full")
    lag = int(np.argmax(cc) - (n - 1))
    dt = lag * float(np.mean(np.diff(x)))
    f_true, _, _ = dominant_freq_and_centroid(y_true, x)
    if f_true <= 1e-12:
        return abs(dt)
    return float(abs(2.0 * math.pi * f_true * dt))


def envelope_decay_rate(y: np.ndarray, x: np.ndarray) -> float:
    env = np.abs(y)
    env = np.clip(env, 1e-9, None)
    lx = x - float(np.min(x))
    ly = np.log(env)
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, _, _, _ = np.linalg.lstsq(A, ly, rcond=None)
    slope = float(coef[0])
    return -slope


def sign_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    s1 = np.sign(y_true)
    s2 = np.sign(y_pred)
    return float(np.mean(s1 == s2))


def derivative_sign_change_count(y: np.ndarray) -> int:
    d = np.diff(y)
    s = np.sign(d)
    s[s == 0] = 1
    return int(np.sum(np.diff(s) != 0))


def candidate_metrics(y_true: np.ndarray, y_pred: np.ndarray, x: np.ndarray) -> Dict[str, float]:
    z_true = zero_crossing_locations(y_true, x)
    z_pred = zero_crossing_locations(y_pred, x)
    pk_true, tr_true = local_extrema_locations(y_true, x)
    pk_pred, tr_pred = local_extrema_locations(y_pred, x)
    f_true, sc_true, _ = dominant_freq_and_centroid(y_true, x)
    f_pred, sc_pred, _ = dominant_freq_and_centroid(y_pred, x)
    acf_true = autocorr_frequency_estimate(y_true, x)
    acf_pred = autocorr_frequency_estimate(y_pred, x)
    env_true = np.abs(y_true)
    env_pred = np.abs(y_pred)

    residual = y_true - y_pred
    res_freq, _, res_peak_ratio = dominant_freq_and_centroid(residual, x)

    dsc_true = derivative_sign_change_count(y_true)
    dsc_pred = derivative_sign_change_count(y_pred)

    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "max_error": float(np.max(np.abs(y_true - y_pred))),
        "zero_crossing_count": int(len(z_pred)),
        "zero_crossing_count_error": abs(int(len(z_pred)) - int(len(z_true))),
        "zero_crossing_location_error": nearest_location_error(z_pred, z_true),
        "sign_accuracy": sign_acc(y_true, y_pred),
        "peak_count": int(len(pk_pred)),
        "peak_count_error": abs(int(len(pk_pred)) - int(len(pk_true))),
        "peak_location_error": nearest_location_error(pk_pred, pk_true),
        "trough_count": int(len(tr_pred)),
        "trough_count_error": abs(int(len(tr_pred)) - int(len(tr_true))),
        "trough_location_error": nearest_location_error(tr_pred, tr_true),
        "derivative_sign_change_count": int(dsc_pred),
        "derivative_sign_change_error": abs(int(dsc_pred) - int(dsc_true)),
        "autocorrelation_frequency_estimate": acf_pred,
        "frequency_error": abs(f_pred - f_true),
        "phase_error_proxy": phase_error_proxy(y_true, y_pred, x),
        "spectral_centroid": sc_pred,
        "spectral_error": abs(sc_pred - sc_true),
        "amplitude_envelope_error": float(np.mean(np.abs(env_true - env_pred))),
        "envelope_decay_rate_estimate": envelope_decay_rate(y_pred, x),
        "envelope_decay_rate_error": abs(envelope_decay_rate(y_pred, x) - envelope_decay_rate(y_true, x)),
        "peak_amplitude_error": abs(float(np.max(env_pred)) - float(np.max(env_true))),
        "damping_ratio_proxy": float(np.max(env_pred) / max(np.mean(env_pred), 1e-9)),
        "residual_autocorrelation": float(np.corrcoef(residual[:-1], residual[1:])[0, 1]) if len(residual) > 2 else 0.0,
        "residual_zero_crossings": int(len(zero_crossing_locations(residual, x))),
        "residual_bias": float(np.mean(residual)),
        "residual_variance": float(np.var(residual)),
        "residual_spectral_peak": res_freq,
        "residual_periodic": int(res_peak_ratio > 0.35),
    }


def select_candidates(
    method_scores: pd.DataFrame,
    best_expr: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        g_target = method_scores[method_scores["target_name"] == target].copy()
        for mode in sorted(g_target["mode"].unique().tolist()):
            g = g_target[g_target["mode"] == mode].copy()
            if g.empty:
                continue
            # best GPS candidates
            g_gps = g[g["method"].isin(GPS_METHODS)].sort_values("rmse_mean")
            if not g_gps.empty:
                m = str(g_gps.iloc[0]["method"])
                rows.append((target, mode, "best_gps_candidates", m))
            # best greedy EML
            rows.append((target, mode, "best_greedy_eml_candidates", GREEDY_EML_METHOD))
            # best standard baseline
            g_std = g[g["method"].isin(STD_METHODS)].sort_values("rmse_mean")
            if not g_std.empty:
                rows.append((target, mode, "best_standard_baseline_candidates", str(g_std.iloc[0]["method"])))
            # failed GPS candidates
            std_best = float(g_std["rmse_mean"].min()) if not g_std.empty else float("inf")
            for _, rr in g[g["method"].isin(GPS_METHODS)].iterrows():
                if float(rr["rmse_mean"]) > std_best + 1e-12:
                    rows.append((target, mode, "failed_gps_candidates", str(rr["method"])))
            # random EML candidates
            rows.append((target, mode, "random_eml_candidates", RANDOM_EML_METHOD))

    cand = pd.DataFrame(rows, columns=["target_name", "mode", "candidate_group", "method"]).drop_duplicates()
    out_rows = []
    for _, r in cand.iterrows():
        sub = best_expr[
            (best_expr["target_name"] == r["target_name"])
            & (best_expr["mode"] == r["mode"])
            & (best_expr["method"] == r["method"])
        ].sort_values("rmse")
        if sub.empty:
            continue
        b = sub.iloc[0]
        out_rows.append(
            {
                "target_name": r["target_name"],
                "mode": r["mode"],
                "candidate_group": r["candidate_group"],
                "method": r["method"],
                "best_expression": str(b["best_expression"]),
                "best_expression_eml_like": str(b["best_expression_eml_like"]),
                "expression_depth": int(b["depth"]),
                "node_count": int(b["node_count"]),
                "interpretable": int(b["interpretable"]),
            }
        )
    return pd.DataFrame(out_rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    method_scores = pd.read_csv(IN_METHOD)
    _target_break = pd.read_csv(IN_TARGET)
    best_expr = pd.read_csv(IN_BEST)
    run_cfg = json.loads(IN_RESULTS.read_text(encoding="utf-8")).get("run_config", {})

    noise_std = float(run_cfg.get("noise_std", 0.0))
    grid_size = int(run_cfg.get("grid_size", 220))
    targets = build_targets(noise_std=noise_std, n_grid=grid_size)
    target_map = {str(t["target_name"]): t for t in targets}

    selected = select_candidates(method_scores, best_expr)
    rows = []
    for _, r in selected.iterrows():
        target_name = str(r["target_name"])
        t = target_map[target_name]
        x = t["x"]
        y_true = t["y"]
        expr = str(r["best_expression"])
        try:
            y_pred = eval_expr(expr, x)
        except Exception:
            # Mark failure as large-error flat output
            y_pred = np.full_like(x, fill_value=float(np.mean(y_true)), dtype=float)
        m = candidate_metrics(y_true, y_pred, x)
        # attach budget/runtime from method score table if available
        ms = method_scores[
            (method_scores["target_name"] == target_name)
            & (method_scores["mode"] == r["mode"])
            & (method_scores["method"] == r["method"])
        ]
        cand_budget = safe_float(ms.iloc[0]["candidates_evaluated_mean"]) if not ms.empty else float("nan")
        runtime = safe_float(ms.iloc[0]["runtime_sec_mean"]) if not ms.empty else float("nan")
        rows.append(
            {
                **r.to_dict(),
                **m,
                "candidate_budget": cand_budget,
                "runtime_sec": runtime,
            }
        )

    cand_df = pd.DataFrame(rows)
    cand_df.to_csv(OUT_CAND, index=False)

    group_summary = (
        cand_df.groupby(["target_name", "candidate_group"], as_index=False)
        .agg(
            rmse_mean=("rmse", "mean"),
            mae_mean=("mae", "mean"),
            r2_mean=("r2", "mean"),
            zero_crossing_count_error_mean=("zero_crossing_count_error", "mean"),
            zero_crossing_location_error_mean=("zero_crossing_location_error", "mean"),
            sign_accuracy_mean=("sign_accuracy", "mean"),
            frequency_error_mean=("frequency_error", "mean"),
            phase_error_proxy_mean=("phase_error_proxy", "mean"),
            amplitude_envelope_error_mean=("amplitude_envelope_error", "mean"),
            envelope_decay_rate_error_mean=("envelope_decay_rate_error", "mean"),
            residual_periodic_rate=("residual_periodic", "mean"),
            expression_depth_mean=("expression_depth", "mean"),
            node_count_mean=("node_count", "mean"),
        )
        .sort_values(["target_name", "rmse_mean"])
        .reset_index(drop=True)
    )
    group_summary.to_csv(OUT_GROUP, index=False)

    residual_cols = [
        "target_name",
        "mode",
        "candidate_group",
        "method",
        "residual_autocorrelation",
        "residual_zero_crossings",
        "residual_bias",
        "residual_variance",
        "residual_spectral_peak",
        "residual_periodic",
    ]
    resid_df = cand_df[residual_cols].copy()
    resid_df.to_csv(OUT_RESID, index=False)

    # Missing signal report: compare best GPS vs best standard/greedy per target/mode
    missing_rows = []
    for target in TARGETS:
        for mode in sorted(cand_df[cand_df["target_name"] == target]["mode"].unique().tolist()):
            cg = cand_df[(cand_df["target_name"] == target) & (cand_df["mode"] == mode)]
            gps = cg[cg["candidate_group"] == "best_gps_candidates"].sort_values("rmse")
            std = cg[cg["candidate_group"] == "best_standard_baseline_candidates"].sort_values("rmse")
            gr = cg[cg["candidate_group"] == "best_greedy_eml_candidates"].sort_values("rmse")
            if gps.empty or std.empty:
                continue
            g = gps.iloc[0]
            s = std.iloc[0]
            gg = gr.iloc[0] if not gr.empty else s
            missing_rows.append(
                {
                    "target_name": target,
                    "mode": mode,
                    "gps_rmse": safe_float(g["rmse"]),
                    "std_rmse": safe_float(s["rmse"]),
                    "greedy_eml_rmse": safe_float(gg["rmse"]),
                    "gps_minus_std_rmse": safe_float(g["rmse"]) - safe_float(s["rmse"]),
                    "gps_zero_crossing_error_minus_std": safe_float(g["zero_crossing_count_error"]) - safe_float(s["zero_crossing_count_error"]),
                    "gps_frequency_error_minus_std": safe_float(g["frequency_error"]) - safe_float(s["frequency_error"]),
                    "gps_phase_error_minus_std": safe_float(g["phase_error_proxy"]) - safe_float(s["phase_error_proxy"]),
                    "gps_envelope_error_minus_std": safe_float(g["amplitude_envelope_error"]) - safe_float(s["amplitude_envelope_error"]),
                    "gps_sign_accuracy_minus_std": safe_float(g["sign_accuracy"]) - safe_float(s["sign_accuracy"]),
                    "gps_residual_periodic_minus_std": safe_float(g["residual_periodic"]) - safe_float(s["residual_periodic"]),
                }
            )
    missing_df = pd.DataFrame(missing_rows)
    missing_df.to_csv(OUT_MISSING, index=False)

    # Trig lens recommendations based on biggest positive deficits
    rec_rows = []
    if not missing_df.empty:
        deficit_cols = [
            ("zero_crossing_count_error", "gps_zero_crossing_error_minus_std", "Match sign-change counts and zero-crossing structure."),
            ("frequency_error", "gps_frequency_error_minus_std", "Match dominant frequency and periodic spacing."),
            ("phase_error_proxy", "gps_phase_error_minus_std", "Align phase/shift through lag-aware scoring."),
            ("amplitude_envelope_error", "gps_envelope_error_minus_std", "Track envelope/amplitude decay explicitly."),
            ("sign_accuracy", "gps_sign_accuracy_minus_std", "Reward correct sign pattern across x-grid."),
        ]
        for feat_name, col, rationale in deficit_cols:
            if col not in missing_df.columns:
                continue
            vals = pd.to_numeric(missing_df[col], errors="coerce").dropna()
            mean_deficit = float(vals.mean()) if not vals.empty else 0.0
            rec_rows.append(
                {
                    "feature_name": feat_name,
                    "recommended_lens_feature": f"{feat_name}_score",
                    "priority": "high" if mean_deficit > 0.05 else ("medium" if mean_deficit > 0.0 else "low"),
                    "mean_gps_deficit_vs_standard": mean_deficit,
                    "rationale": rationale,
                }
            )
    rec_df = pd.DataFrame(rec_rows).sort_values("mean_gps_deficit_vs_standard", ascending=False)
    rec_df.to_csv(OUT_REC, index=False)

    # Required questions
    q: Dict[str, str] = {}
    if missing_df.empty:
        q["q1_why_underperform"] = "Insufficient paired GPS-vs-standard rows."
        q["q2_envelope_vs_phase"] = "insufficient"
        q["q3_zero_crossings"] = "insufficient"
        q["q4_frequency"] = "insufficient"
        q["q5_better_candidates_have_missing_metrics"] = "insufficient"
        q["q6_features_for_new_trig_lens"] = "See trig_lens_feature_recommendations.csv"
        q["q7_failure_cause"] = "insufficient"
        decision = "E. inconclusive"
    else:
        mean_phase = float(missing_df["gps_phase_error_minus_std"].mean())
        mean_env = float(missing_df["gps_envelope_error_minus_std"].mean())
        mean_z = float(missing_df["gps_zero_crossing_error_minus_std"].mean())
        mean_f = float(missing_df["gps_frequency_error_minus_std"].mean())
        mean_rmse_gap = float(missing_df["gps_minus_std_rmse"].mean())

        q["q1_why_underperform"] = (
            f"GPS underperformance correlates with oscillation deficits: mean phase gap={mean_phase:.4f}, "
            f"frequency gap={mean_f:.4f}, zero-crossing gap={mean_z:.4f}, envelope gap={mean_env:.4f}, "
            f"and RMSE gap={mean_rmse_gap:.4f} vs standard."
        )
        q["q2_envelope_vs_phase"] = (
            "GPS matches envelope better than phase."
            if mean_phase > mean_env + 0.02
            else ("GPS matches phase better than envelope." if mean_env > mean_phase + 0.02 else "GPS misses both phase and envelope similarly.")
        )
        q["q3_zero_crossings"] = "yes" if mean_z > 0 else "no_or_tied"
        q["q4_frequency"] = "yes" if mean_f > 0 else "no_or_tied"
        q["q5_better_candidates_have_missing_metrics"] = (
            "yes; better baseline/greedy candidates show improved oscillation metrics."
            if (mean_phase > 0 or mean_f > 0 or mean_z > 0)
            else "unclear"
        )
        q["q6_features_for_new_trig_lens"] = ", ".join(rec_df["recommended_lens_feature"].tolist()) if not rec_df.empty else "none"
        q["q7_failure_cause"] = (
            "missing behavioral scoring (phase/frequency/zero-crossing), not only complexity/primitives."
            if (mean_phase > 0 and mean_f > 0)
            else "mixed: complexity/primitive limits plus missing behavioral scoring."
        )

        if mean_phase > 0.03 and mean_f > 0.01 and mean_z > 0:
            decision = "A. GPS is blind to oscillation; add trig/phase lens"
        elif mean_phase > 0.03 and mean_env <= 0.03:
            decision = "C. GPS matches envelope but misses phase"
        elif mean_env > 0.03 and mean_phase <= 0.03:
            decision = "B. GPS matches phase but misses amplitude/envelope"
        elif mean_rmse_gap > 0.0:
            decision = "D. GPS failure is mostly expression-complexity/primitive-availability"
        else:
            decision = "E. inconclusive"

    results = {
        "decision_label": decision,
        "required_questions": q,
        "safe_target_claim": "Trig failure analysis tests whether EML-GPS underperforms on oscillatory targets because its current ranking features do not measure periodic behavior such as zero crossings, peaks, phase, and frequency.",
        "targets": TARGETS,
        "rows_candidate_metrics": int(len(cand_df)),
        "rows_group_summary": int(len(group_summary)),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Symbolic Regression Trig Failure Analysis")
    lines.append("")
    lines.append("## Goal")
    lines.append("Analyze why EML-GPS underperforms on oscillatory symbolic regression targets (`sin(x)`, `exp(-x)*cos(3x)`).")
    lines.append("")
    lines.append("## Decision")
    lines.append(f"- **{decision}**")
    lines.append("")
    lines.append("## Required Questions")
    lines.append(f"1. Why does GPS underperform on sin(x) and exp(-x)*cos(3x)? {q.get('q1_why_underperform','')}")
    lines.append(f"2. Does GPS match envelope but miss phase? {q.get('q2_envelope_vs_phase','')}")
    lines.append(f"3. Does GPS get zero crossings wrong? {q.get('q3_zero_crossings','')}")
    lines.append(f"4. Does GPS get frequency wrong? {q.get('q4_frequency','')}")
    lines.append(f"5. Do better standard/greedy candidates have oscillation metrics that GPS candidates lack? {q.get('q5_better_candidates_have_missing_metrics','')}")
    lines.append(f"6. Which oscillation-aware features should be added to a new trig lens? {q.get('q6_features_for_new_trig_lens','')}")
    lines.append(f"7. Is the failure due to expression complexity, missing primitives, or missing behavioral scoring? {q.get('q7_failure_cause','')}")
    lines.append("")
    lines.append("## Safe Target Claim")
    lines.append(results["safe_target_claim"])
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_CAND}")
    print(f"Wrote {OUT_GROUP}")
    print(f"Wrote {OUT_RESID}")
    print(f"Wrote {OUT_MISSING}")
    print(f"Wrote {OUT_REC}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()
