import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from run_eml_symbolic_regression_benchmark_v2 import (
    Expr,
    baseline_beam_search,
    build_targets,
    budget_exhausted,
    depth,
    eval_expr,
    expr_to_eml_like,
    expr_to_string,
    greedy_search,
    is_interpretable,
    mutate_expr,
    node_count,
    op_sets,
    random_search,
    random_tree,
    score_expr,
    z_norm,
)


OUT_DIR = Path("phase4_outputs") / "symbolic_regression_trig_lens_full_search"
OUT_SCORES = OUT_DIR / "trig_lens_full_search_scores.csv"
OUT_TARGET = OUT_DIR / "trig_lens_full_search_target_breakdown.csv"
OUT_DIAG = OUT_DIR / "trig_lens_full_search_candidate_pool_diagnostics.csv"
OUT_OSC = OUT_DIR / "trig_lens_full_search_oscillation_metrics.csv"
OUT_BEST = OUT_DIR / "trig_lens_full_search_best_expressions.csv"
OUT_JSON = OUT_DIR / "trig_lens_full_search_results.json"
OUT_REPORT = OUT_DIR / "EML_SYMBOLIC_REGRESSION_TRIG_LENS_FULL_SEARCH_REPORT.md"


TARGETS = ["sin(x)", "exp(-x) * cos(3x)"]
MODES = ["A_primitive_allowed", "B_primitive_heldout", "C_eml_only"]
METHODS = [
    "M6_eml_gps_safe_geometry",
    "M7_eml_gps_combined",
    "M11_eml_gps_trig_lens_score",
    "M12_eml_gps_combined_oscillatory_score",
    "M5_eml_greedy",
    "M4_eml_random",
    "M2_greedy_standard_expression_tree_search",
    "M3_symbolic_regression_baseline_beam",
]
GPS_ORIGINAL = {"M6_eml_gps_safe_geometry", "M7_eml_gps_combined"}
TRIG_LENS_METHODS = {"M11_eml_gps_trig_lens_score", "M12_eml_gps_combined_oscillatory_score"}
STANDARD_METHODS = {"M2_greedy_standard_expression_tree_search", "M3_symbolic_regression_baseline_beam"}


def nearest_loc_error(pred: np.ndarray, true: np.ndarray) -> float:
    if len(pred) == 0 and len(true) == 0:
        return 0.0
    if len(pred) == 0 or len(true) == 0:
        return 1e3
    return float(np.mean([np.min(np.abs(true - p)) for p in pred]))


def zero_crossings(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    s = np.sign(y)
    s[s == 0] = 1
    idx = np.where(np.diff(s) != 0)[0]
    locs: List[float] = []
    for i in idx:
        y0, y1 = y[i], y[i + 1]
        x0, x1 = x[i], x[i + 1]
        if abs(y1 - y0) < 1e-12:
            locs.append(float(0.5 * (x0 + x1)))
        else:
            t = -y0 / (y1 - y0)
            t = max(0.0, min(1.0, t))
            locs.append(float(x0 + t * (x1 - x0)))
    return np.array(locs, dtype=float)


def peak_and_trough_locations(y: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d = np.diff(y)
    s = np.sign(d)
    s[s == 0] = 1
    change = np.diff(s)
    peaks = x[np.where(change < 0)[0] + 1]
    troughs = x[np.where(change > 0)[0] + 1]
    return peaks, troughs


def dominant_frequency(y: np.ndarray, x: np.ndarray) -> float:
    yy = y - np.mean(y)
    n = len(yy)
    if n < 8:
        return 0.0
    dx = float(np.mean(np.diff(x)))
    freqs = np.fft.rfftfreq(n, d=dx)
    power = np.abs(np.fft.rfft(yy)) ** 2
    if len(power) <= 1:
        return 0.0
    power[0] = 0.0
    return float(freqs[int(np.argmax(power))])


def phase_proxy(y_true: np.ndarray, y_pred: np.ndarray, x: np.ndarray) -> float:
    a = y_true - np.mean(y_true)
    b = y_pred - np.mean(y_pred)
    if len(a) < 8:
        return 0.0
    cc = np.correlate(a, b, mode="full")
    lag = int(np.argmax(cc) - (len(a) - 1))
    dt = lag * float(np.mean(np.diff(x)))
    f = dominant_frequency(y_true, x)
    if f <= 1e-12:
        return abs(dt)
    return float(abs(2.0 * math.pi * f * dt))


def envelope_decay_rate(y: np.ndarray, x: np.ndarray) -> float:
    env = np.abs(y)
    env = np.clip(env, 1e-9, None)
    xx = x - float(np.min(x))
    yy = np.log(env)
    A = np.vstack([xx, np.ones_like(xx)]).T
    coef, _, _, _ = np.linalg.lstsq(A, yy, rcond=None)
    return float(-coef[0])


def residual_periodicity(y_true: np.ndarray, y_pred: np.ndarray, x: np.ndarray) -> float:
    r = y_true - y_pred
    if len(r) < 8:
        return 0.0
    dx = float(np.mean(np.diff(x)))
    freqs = np.fft.rfftfreq(len(r), d=dx)
    power = np.abs(np.fft.rfft(r - np.mean(r))) ** 2
    if len(power) <= 1:
        return 0.0
    power[0] = 0.0
    total = float(np.sum(power))
    if total <= 1e-12:
        return 0.0
    return float(np.max(power) / total)


def full_metrics(y_true: np.ndarray, y_pred: np.ndarray, x: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(err * err))
    rmse = float(math.sqrt(max(mse, 0.0)))
    mae = float(np.mean(np.abs(err)))
    den = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float("nan") if den <= 1e-12 else float(1.0 - np.sum(err * err) / den)

    z_t = zero_crossings(y_true, x)
    z_p = zero_crossings(y_pred, x)
    pk_t, tr_t = peak_and_trough_locations(y_true, x)
    pk_p, tr_p = peak_and_trough_locations(y_pred, x)
    f_t = dominant_frequency(y_true, x)
    f_p = dominant_frequency(y_pred, x)

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "sign_accuracy": float(np.mean(np.sign(y_true) == np.sign(y_pred))),
        "zero_crossing_count_error": float(abs(len(z_p) - len(z_t))),
        "zero_crossing_timing_error": nearest_loc_error(z_p, z_t),
        "peak_count_error": float(abs(len(pk_p) - len(pk_t))),
        "peak_timing_error": nearest_loc_error(pk_p, pk_t),
        "frequency_error": float(abs(f_p - f_t)),
        "amplitude_envelope_error": float(np.mean(np.abs(np.abs(y_true) - np.abs(y_pred)))),
        "phase_error_proxy": phase_proxy(y_true, y_pred, x),
        "residual_periodicity": residual_periodicity(y_true, y_pred, x),
        "trough_count_error": float(abs(len(tr_p) - len(tr_t))),
        "trough_timing_error": nearest_loc_error(tr_p, tr_t),
        "decay_envelope_error": float(abs(envelope_decay_rate(y_pred, x) - envelope_decay_rate(y_true, x))),
        "zero_crossings_pred_count": float(len(z_p)),
        "peak_pred_count": float(len(pk_p)),
    }


def _candidate_has_osc_signal(y_pred: np.ndarray, x: np.ndarray) -> bool:
    zc = len(zero_crossings(y_pred, x))
    pk, tr = peak_and_trough_locations(y_pred, x)
    f = dominant_frequency(y_pred, x)
    return bool((zc > 0) or (len(pk) + len(tr) > 1) or (f > 0.05))


def _candidate_has_sign_change(y_pred: np.ndarray) -> bool:
    s = np.sign(y_pred)
    return bool(np.any(np.diff(s) != 0))


def _trig_score_from_candidate_rows(cand_rows: List[Dict]) -> List[float]:
    zero_count = [r["full"]["zero_crossing_count_error"] for r in cand_rows]
    zero_timing = [r["full"]["zero_crossing_timing_error"] for r in cand_rows]
    peak_timing = [r["full"]["peak_timing_error"] for r in cand_rows]
    freq = [r["full"]["frequency_error"] for r in cand_rows]
    env = [r["full"]["amplitude_envelope_error"] for r in cand_rows]
    rmse = [r["metrics"]["rmse"] for r in cand_rows]
    node = [r["metrics"]["node_count"] for r in cand_rows]
    dep = [r["metrics"]["depth"] for r in cand_rows]
    sign = [r["full"]["sign_accuracy"] for r in cand_rows]

    zero_match = [0.5 * (-a) + 0.5 * (-b) for a, b in zip(z_norm(zero_count), z_norm(zero_timing))]
    peak_match = [-v for v in z_norm(peak_timing)]
    freq_match = [-v for v in z_norm(freq)]
    env_match = [-v for v in z_norm(env)]
    rmse_match = [-v for v in z_norm(rmse)]
    complexity_penalty = [0.5 * a + 0.5 * b for a, b in zip(z_norm(node), z_norm(dep))]

    return [
        zero_match[i] + peak_match[i] + freq_match[i] + sign[i] + env_match[i] + 0.5 * rmse_match[i] - complexity_penalty[i]
        for i in range(len(cand_rows))
    ]


def _combined_osc_score_from_candidate_rows(cand_rows: List[Dict]) -> List[float]:
    decay = [r["full"]["decay_envelope_error"] for r in cand_rows]
    phase = [r["full"]["phase_error_proxy"] for r in cand_rows]
    zero_count = [r["full"]["zero_crossing_count_error"] for r in cand_rows]
    zero_timing = [r["full"]["zero_crossing_timing_error"] for r in cand_rows]
    freq = [r["full"]["frequency_error"] for r in cand_rows]
    rmse = [r["metrics"]["rmse"] for r in cand_rows]
    node = [r["metrics"]["node_count"] for r in cand_rows]
    dep = [r["metrics"]["depth"] for r in cand_rows]

    decay_score = [-v for v in z_norm(decay)]
    phase_score = [-v for v in z_norm(phase)]
    zero_score = [0.5 * (-a) + 0.5 * (-b) for a, b in zip(z_norm(zero_count), z_norm(zero_timing))]
    freq_score = [-v for v in z_norm(freq)]
    rmse_score = [-v for v in z_norm(rmse)]
    complexity_penalty = [0.5 * a + 0.5 * b for a, b in zip(z_norm(node), z_norm(dep))]
    return [
        decay_score[i] + 0.5 * phase_score[i] + 0.5 * zero_score[i] + freq_score[i] + 0.5 * rmse_score[i] - complexity_penalty[i]
        for i in range(len(cand_rows))
    ]


def gps_search_with_mode(
    rng: random.Random,
    x: np.ndarray,
    y: np.ndarray,
    unary_ops: Sequence[str],
    binary_ops: Sequence[str],
    max_depth: int,
    max_evals: int,
    runtime_cap_sec: float,
    lens_mode: str,
) -> Tuple[Expr, Dict[str, float], int, Dict[str, float]]:
    t0 = time.perf_counter()
    beam = [random_tree(rng, max_depth=max_depth, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.45) for _ in range(5)]
    beam_m = [score_expr(e, x, y) for e in beam]
    evals = len(beam)

    y_true = y
    diag_total = len(beam)
    diag_osc = 0
    diag_sign = 0
    for b in beam:
        yp = eval_expr(b, x)
        diag_osc += int(_candidate_has_osc_signal(yp, x))
        diag_sign += int(_candidate_has_sign_change(yp))

    bi = int(np.argmin([m["rmse"] for m in beam_m]))
    best_e, best_m = beam[bi], beam_m[bi]

    while not budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
        cand_rows = []
        for bi, parent in enumerate(beam):
            p_rmse = beam_m[bi]["rmse"]
            for _ in range(6):
                if budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
                    break
                c = mutate_expr(parent, rng, unary_ops, binary_ops, max_depth=max_depth)
                m = score_expr(c, x, y)
                yp = eval_expr(c, x)
                fm = full_metrics(y_true, yp, x)
                evals += 1
                diag_total += 1
                diag_osc += int(_candidate_has_osc_signal(yp, x))
                diag_sign += int(_candidate_has_sign_change(yp))
                cand_rows.append({"expr": c, "metrics": m, "full": fm, "parent_rmse": p_rmse})
                if m["rmse"] < best_m["rmse"]:
                    best_e, best_m = c, m

        if not cand_rows:
            break

        if lens_mode == "safe_geometry":
            improv = [r["parent_rmse"] - r["metrics"]["rmse"] for r in cand_rows]
            neg_rmse = [-r["metrics"]["rmse"] for r in cand_rows]
            final_scores = [a + b for a, b in zip(z_norm(improv), z_norm(neg_rmse))]
        elif lens_mode == "combined":
            improv = [r["parent_rmse"] - r["metrics"]["rmse"] for r in cand_rows]
            neg_rmse = [-r["metrics"]["rmse"] for r in cand_rows]
            safe_scores = [a + b for a, b in zip(z_norm(improv), z_norm(neg_rmse))]
            look_gain = []
            novelty = []
            seen = {expr_to_eml_like(b) for b in beam}
            for r in cand_rows:
                probe_best = r["metrics"]["rmse"]
                for _ in range(2):
                    if budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
                        break
                    p = mutate_expr(r["expr"], rng, unary_ops, binary_ops, max_depth=max_depth)
                    pm = score_expr(p, x, y)
                    evals += 1
                    diag_total += 1
                    yp = eval_expr(p, x)
                    diag_osc += int(_candidate_has_osc_signal(yp, x))
                    diag_sign += int(_candidate_has_sign_change(yp))
                    probe_best = min(probe_best, pm["rmse"])
                    if pm["rmse"] < best_m["rmse"]:
                        best_e, best_m = p, pm
                look_gain.append(r["metrics"]["rmse"] - probe_best)
                novelty.append(1.0 if expr_to_eml_like(r["expr"]) not in seen else 0.0)
            final_scores = [0.50 * s + 0.35 * l + 0.15 * n for s, l, n in zip(safe_scores, z_norm(look_gain), z_norm(novelty))]
        elif lens_mode == "trig_lens_score":
            final_scores = _trig_score_from_candidate_rows(cand_rows)
        elif lens_mode == "combined_oscillatory_score":
            final_scores = _combined_osc_score_from_candidate_rows(cand_rows)
        else:
            raise ValueError(lens_mode)

        idx = np.argsort(np.array(final_scores))[::-1][:5]
        beam = [cand_rows[i]["expr"] for i in idx]
        beam_m = [cand_rows[i]["metrics"] for i in idx]

    diagnostics = {
        "candidates_scored": float(diag_total),
        "candidates_with_nonzero_oscillatory_features": float(diag_osc),
        "candidates_with_sign_changes_or_zero_crossings": float(diag_sign),
        "nonzero_oscillatory_ratio": float(diag_osc / max(diag_total, 1)),
        "sign_change_ratio": float(diag_sign / max(diag_total, 1)),
        "candidate_pool_lacks_oscillatory_candidates": int(diag_osc == 0),
    }
    return best_e, best_m, evals, diagnostics


def method_run(
    method: str,
    seed: int,
    x: np.ndarray,
    y: np.ndarray,
    std_unary: Sequence[str],
    std_binary: Sequence[str],
    eml_unary: Sequence[str],
    eml_binary: Sequence[str],
    max_depth: int,
    max_evals: int,
    runtime_cap_sec: float,
) -> Dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    if method == "M4_eml_random":
        e, m, evals = random_search(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec)
        diag = {
            "candidates_scored": float(evals),
            "candidates_with_nonzero_oscillatory_features": float("nan"),
            "candidates_with_sign_changes_or_zero_crossings": float("nan"),
            "nonzero_oscillatory_ratio": float("nan"),
            "sign_change_ratio": float("nan"),
            "candidate_pool_lacks_oscillatory_candidates": -1,
        }
    elif method == "M5_eml_greedy":
        e, m, evals = greedy_search(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec)
        diag = {
            "candidates_scored": float(evals),
            "candidates_with_nonzero_oscillatory_features": float("nan"),
            "candidates_with_sign_changes_or_zero_crossings": float("nan"),
            "nonzero_oscillatory_ratio": float("nan"),
            "sign_change_ratio": float("nan"),
            "candidate_pool_lacks_oscillatory_candidates": -1,
        }
    elif method == "M2_greedy_standard_expression_tree_search":
        e, m, evals = greedy_search(rng, x, y, std_unary, std_binary, max_depth, max_evals, runtime_cap_sec)
        diag = {
            "candidates_scored": float(evals),
            "candidates_with_nonzero_oscillatory_features": float("nan"),
            "candidates_with_sign_changes_or_zero_crossings": float("nan"),
            "nonzero_oscillatory_ratio": float("nan"),
            "sign_change_ratio": float("nan"),
            "candidate_pool_lacks_oscillatory_candidates": -1,
        }
    elif method == "M3_symbolic_regression_baseline_beam":
        e, m, evals = baseline_beam_search(rng, x, y, std_unary, std_binary, max_depth, max_evals, runtime_cap_sec)
        diag = {
            "candidates_scored": float(evals),
            "candidates_with_nonzero_oscillatory_features": float("nan"),
            "candidates_with_sign_changes_or_zero_crossings": float("nan"),
            "nonzero_oscillatory_ratio": float("nan"),
            "sign_change_ratio": float("nan"),
            "candidate_pool_lacks_oscillatory_candidates": -1,
        }
    elif method == "M6_eml_gps_safe_geometry":
        e, m, evals, diag = gps_search_with_mode(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec, "safe_geometry")
    elif method == "M7_eml_gps_combined":
        e, m, evals, diag = gps_search_with_mode(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec, "combined")
    elif method == "M11_eml_gps_trig_lens_score":
        e, m, evals, diag = gps_search_with_mode(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec, "trig_lens_score")
    elif method == "M12_eml_gps_combined_oscillatory_score":
        e, m, evals, diag = gps_search_with_mode(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec, "combined_oscillatory_score")
    else:
        raise ValueError(method)

    dt = float(time.perf_counter() - t0)
    y_pred = eval_expr(e, x)
    fm = full_metrics(y, y_pred, x)
    return {
        "rmse": float(fm["rmse"]),
        "mae": float(fm["mae"]),
        "r2": float(fm["r2"]),
        "sign_accuracy": float(fm["sign_accuracy"]),
        "zero_crossing_count_error": float(fm["zero_crossing_count_error"]),
        "zero_crossing_timing_error": float(fm["zero_crossing_timing_error"]),
        "peak_count_error": float(fm["peak_count_error"]),
        "peak_timing_error": float(fm["peak_timing_error"]),
        "frequency_error": float(fm["frequency_error"]),
        "amplitude_envelope_error": float(fm["amplitude_envelope_error"]),
        "residual_periodicity": float(fm["residual_periodicity"]),
        "phase_error_proxy": float(fm["phase_error_proxy"]),
        "expression_depth": int(depth(e)),
        "node_count": int(node_count(e)),
        "candidates_evaluated": int(evals),
        "runtime_sec": dt,
        "best_expression": expr_to_string(e),
        "best_expression_eml_like": expr_to_eml_like(e),
        "interpretable": int(is_interpretable(e)),
        **diag,
    }


def answer_questions(method_scores: pd.DataFrame, diagnostics: pd.DataFrame) -> Tuple[Dict[str, str], str]:
    q: Dict[str, str] = {}
    trig = method_scores[method_scores["method"].isin(TRIG_LENS_METHODS)]
    gps = method_scores[method_scores["method"].isin(GPS_ORIGINAL)]
    std = method_scores[method_scores["method"].isin(STANDARD_METHODS)]

    wins_vs_gps = 0
    wins_vs_std = {"sin(x)": 0, "exp(-x) * cos(3x)": 0}
    metric_but_not_rmse = 0
    total_cells = 0

    for (mode, target), g in method_scores.groupby(["mode", "target_name"]):
        if target not in TARGETS:
            continue
        t = g[g["method"].isin(TRIG_LENS_METHODS)]
        o = g[g["method"].isin(GPS_ORIGINAL)]
        s = g[g["method"].isin(STANDARD_METHODS)]
        if t.empty or o.empty:
            continue
        total_cells += 1
        trig_best = t.sort_values("rmse_mean").iloc[0]
        gps_best = o.sort_values("rmse_mean").iloc[0]
        if float(trig_best["rmse_mean"]) < float(gps_best["rmse_mean"]):
            wins_vs_gps += 1
        if not s.empty and float(trig_best["rmse_mean"]) < float(s["rmse_mean"].min()):
            wins_vs_std[target] += 1

        osc_better = (
            float(trig_best["frequency_error_mean"]) < float(gps_best["frequency_error_mean"])
            and float(trig_best["zero_crossing_count_error_mean"]) <= float(gps_best["zero_crossing_count_error_mean"])
            and float(trig_best["peak_timing_error_mean"]) <= float(gps_best["peak_timing_error_mean"])
        )
        rmse_worse = float(trig_best["rmse_mean"]) >= float(gps_best["rmse_mean"])
        if osc_better and rmse_worse:
            metric_but_not_rmse += 1

    improve_vs_gps_rate = float(wins_vs_gps / max(total_cells, 1))
    q["q1_actual_search_improvement_vs_original_gps"] = (
        f"yes ({wins_vs_gps}/{total_cells} mode-target cells)."
        if improve_vs_gps_rate > 0.5
        else f"partial/no ({wins_vs_gps}/{total_cells} mode-target cells)."
    )
    q["q2_beats_standard_on_sin"] = (
        f"yes ({wins_vs_std['sin(x)']}/3 modes)." if wins_vs_std["sin(x)"] > 0 else "no"
    )
    q["q3_beats_standard_on_exp_cos"] = (
        f"yes ({wins_vs_std['exp(-x) * cos(3x)']}/3 modes)." if wins_vs_std["exp(-x) * cos(3x)"] > 0 else "no"
    )
    q["q4_improves_oscillation_metrics_even_if_rmse_worse"] = (
        f"yes ({metric_but_not_rmse}/{total_cells} cells)." if metric_but_not_rmse > 0 else "no"
    )

    d_sub = diagnostics[diagnostics["method"].isin(TRIG_LENS_METHODS)].copy()
    low_osc = d_sub[d_sub["nonzero_oscillatory_ratio"] < 0.20]
    lacks = d_sub[d_sub["candidate_pool_lacks_oscillatory_candidates"] == 1]
    q["q5_remaining_failure_scoring_or_generation"] = (
        "candidate generation bottleneck appears likely."
        if len(lacks) > 0 or len(low_osc) > max(1, int(0.4 * len(d_sub)))
        else "scoring/optimization appears to be the dominant remaining issue."
    )

    bc = d_sub[d_sub["mode"].isin(["B_primitive_heldout", "C_eml_only"])]
    bc_low = bc[bc["nonzero_oscillatory_ratio"] < 0.20]
    q["q6_heldout_or_eml_only_lack_oscillatory_candidates"] = (
        f"yes ({len(bc_low)}/{max(len(bc),1)} runs with low oscillatory ratio)."
        if len(bc_low) > 0
        else "no"
    )

    if wins_vs_std["sin(x)"] >= 2 and wins_vs_std["exp(-x) * cos(3x)"] >= 2:
        decision = "A. trig lens beats standard baselines"
    elif improve_vs_gps_rate > 0.5 and (wins_vs_std["sin(x)"] + wins_vs_std["exp(-x) * cos(3x)"] == 0):
        decision = "B. trig lens improves GPS but not standard baselines"
    elif metric_but_not_rmse > 0:
        decision = "C. trig lens improves oscillation metrics but not RMSE"
    elif len(lacks) > 0 or len(bc_low) > max(1, int(0.5 * len(bc))):
        decision = "D. candidate generation lacks oscillatory candidates"
    else:
        decision = "E. no improvement / inconclusive"
    return q, decision


def main() -> None:
    ap = argparse.ArgumentParser(description="Trig-lens full search benchmark (v2-style protocol).")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--max-evals", type=int, default=220)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--runtime-cap-sec", type=float, default=1.25)
    ap.add_argument("--noise-std", type=float, default=0.0)
    ap.add_argument("--grid-size", type=int, default=220)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(3507)
    targets = [t for t in build_targets(noise_std=float(args.noise_std), n_grid=int(args.grid_size)) if t["target_name"] in TARGETS]

    seed_rows: List[Dict] = []
    for mode in MODES:
        for ti, tgt in enumerate(targets):
            target_name = str(tgt["target_name"])
            x, y = tgt["x"], tgt["y"]
            std_unary, std_binary, eml_unary, eml_binary = op_sets(mode, target_name)
            for si in range(int(args.seeds)):
                base_seed = 3507 + ti * 1000 + si * 31
                for mi, method in enumerate(METHODS):
                    seed = base_seed + mi * 7
                    r = method_run(
                        method=method,
                        seed=seed,
                        x=x,
                        y=y,
                        std_unary=std_unary,
                        std_binary=std_binary,
                        eml_unary=eml_unary,
                        eml_binary=eml_binary,
                        max_depth=int(args.max_depth),
                        max_evals=int(args.max_evals),
                        runtime_cap_sec=float(args.runtime_cap_sec),
                    )
                    seed_rows.append(
                        {
                            "mode": mode,
                            "target_name": target_name,
                            "x_min": float(tgt["x_min"]),
                            "x_max": float(tgt["x_max"]),
                            "noise_std": float(tgt["noise_std"]),
                            "success_rmse_threshold": float(tgt["success_rmse_threshold"]),
                            "method": method,
                            "seed": int(seed),
                            **r,
                            "success": int(r["rmse"] <= float(tgt["success_rmse_threshold"])),
                        }
                    )

    seed_df = pd.DataFrame(seed_rows)
    score_df = (
        seed_df.groupby(["mode", "target_name", "method"], as_index=False)
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            r2_mean=("r2", "mean"),
            sign_accuracy_mean=("sign_accuracy", "mean"),
            zero_crossing_count_error_mean=("zero_crossing_count_error", "mean"),
            zero_crossing_timing_error_mean=("zero_crossing_timing_error", "mean"),
            peak_count_error_mean=("peak_count_error", "mean"),
            peak_timing_error_mean=("peak_timing_error", "mean"),
            frequency_error_mean=("frequency_error", "mean"),
            amplitude_envelope_error_mean=("amplitude_envelope_error", "mean"),
            residual_periodicity_mean=("residual_periodicity", "mean"),
            depth_mean=("expression_depth", "mean"),
            node_count_mean=("node_count", "mean"),
            candidates_evaluated_mean=("candidates_evaluated", "mean"),
            runtime_sec_mean=("runtime_sec", "mean"),
            success_rate=("success", "mean"),
        )
        .sort_values(["mode", "target_name", "rmse_mean"])
        .reset_index(drop=True)
    )

    target_breakdown = (
        score_df.sort_values(["mode", "target_name", "rmse_mean", "node_count_mean"])
        .groupby(["mode", "target_name"], as_index=False)
        .first()[
            [
                "mode",
                "target_name",
                "method",
                "rmse_mean",
                "sign_accuracy_mean",
                "frequency_error_mean",
                "zero_crossing_count_error_mean",
                "success_rate",
            ]
        ]
        .rename(columns={"method": "per_target_winner"})
    )

    osc_metrics = seed_df[
        [
            "mode",
            "target_name",
            "method",
            "seed",
            "sign_accuracy",
            "zero_crossing_count_error",
            "zero_crossing_timing_error",
            "peak_count_error",
            "peak_timing_error",
            "frequency_error",
            "amplitude_envelope_error",
            "phase_error_proxy",
            "residual_periodicity",
        ]
    ].copy()

    best_rows = []
    for (mode, target_name, method), g in seed_df.groupby(["mode", "target_name", "method"]):
        b = g.sort_values(["rmse", "node_count", "expression_depth"]).iloc[0]
        best_rows.append(
            {
                "mode": mode,
                "target_name": target_name,
                "method": method,
                "best_expression": b["best_expression"],
                "best_expression_eml_like": b["best_expression_eml_like"],
                "rmse": float(b["rmse"]),
                "mae": float(b["mae"]),
                "r2": float(b["r2"]),
                "sign_accuracy": float(b["sign_accuracy"]),
                "zero_crossing_count_error": float(b["zero_crossing_count_error"]),
                "zero_crossing_timing_error": float(b["zero_crossing_timing_error"]),
                "peak_count_error": float(b["peak_count_error"]),
                "peak_timing_error": float(b["peak_timing_error"]),
                "frequency_error": float(b["frequency_error"]),
                "amplitude_envelope_error": float(b["amplitude_envelope_error"]),
                "residual_periodicity": float(b["residual_periodicity"]),
                "depth": int(b["expression_depth"]),
                "node_count": int(b["node_count"]),
                "interpretable": int(b["interpretable"]),
            }
        )
    best_df = pd.DataFrame(best_rows).sort_values(["mode", "target_name", "rmse", "node_count"]).reset_index(drop=True)

    diag_df = seed_df[
        [
            "mode",
            "target_name",
            "method",
            "seed",
            "candidates_scored",
            "candidates_with_nonzero_oscillatory_features",
            "candidates_with_sign_changes_or_zero_crossings",
            "nonzero_oscillatory_ratio",
            "sign_change_ratio",
            "candidate_pool_lacks_oscillatory_candidates",
        ]
    ].copy()

    score_df.to_csv(OUT_SCORES, index=False)
    target_breakdown.to_csv(OUT_TARGET, index=False)
    diag_df.to_csv(OUT_DIAG, index=False)
    osc_metrics.to_csv(OUT_OSC, index=False)
    best_df.to_csv(OUT_BEST, index=False)

    questions, decision = answer_questions(score_df, diag_df)
    results = {
        "decision_label": decision,
        "required_questions": questions,
        "safe_claim": "Trig-lens full search tests whether oscillation-aware features improve actual EML-GPS search, rather than merely selecting better candidates from a saved pool.",
        "run_config": vars(args),
        "modes": MODES,
        "methods": METHODS,
        "targets": TARGETS,
        "symbolic_regression_baseline_available": True,
        "rows_seed_results": int(len(seed_df)),
        "rows_scores": int(len(score_df)),
        "rows_candidate_pool_diagnostics": int(len(diag_df)),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Symbolic Regression Trig Lens Full Search")
    lines.append("")
    lines.append("## Goal")
    lines.append("Test whether oscillation-aware trig lenses improve actual search under v2-style constraints.")
    lines.append("")
    lines.append("## Run Config")
    lines.append(f"- seeds: **{args.seeds}**")
    lines.append(f"- max evals: **{args.max_evals}**")
    lines.append(f"- max depth: **{args.max_depth}**")
    lines.append(f"- runtime cap sec: **{args.runtime_cap_sec}**")
    lines.append(f"- grid size: **{args.grid_size}**")
    lines.append("")
    lines.append("## Required Questions")
    lines.append(f"1. Does the trig lens improve actual search versus original GPS? {questions['q1_actual_search_improvement_vs_original_gps']}")
    lines.append(f"2. Does it beat standard baselines on sin(x)? {questions['q2_beats_standard_on_sin']}")
    lines.append(f"3. Does it beat standard baselines on exp(-x)*cos(3x)? {questions['q3_beats_standard_on_exp_cos']}")
    lines.append(f"4. Does it improve phase/zero-crossing/frequency metrics even if RMSE remains worse? {questions['q4_improves_oscillation_metrics_even_if_rmse_worse']}")
    lines.append(f"5. Is the remaining failure due to scoring or candidate generation? {questions['q5_remaining_failure_scoring_or_generation']}")
    lines.append(f"6. Does primitive-heldout or EML-only mode lack enough oscillatory candidates? {questions['q6_heldout_or_eml_only_lack_oscillatory_candidates']}")
    lines.append("")
    lines.append("## Conclusion")
    lines.append(f"- **{decision}**")
    lines.append("")
    lines.append("## Safe Claim")
    lines.append(results["safe_claim"])
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_SCORES}")
    print(f"Wrote {OUT_TARGET}")
    print(f"Wrote {OUT_DIAG}")
    print(f"Wrote {OUT_OSC}")
    print(f"Wrote {OUT_BEST}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()
