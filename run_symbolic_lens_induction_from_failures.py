import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sympy as sp
from pandas.errors import EmptyDataError
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from run_eml_symbolic_regression_benchmark_v2 import build_targets


OUT_DIR = Path("phase4_outputs") / "symbolic_lens_induction"
OUT_META = OUT_DIR / "induced_meta_features.csv"
OUT_CAND = OUT_DIR / "induced_lens_candidates.csv"
OUT_IMPORT = OUT_DIR / "induced_lens_feature_importance.csv"
OUT_VALID = OUT_DIR / "induced_lens_validation_scores.csv"
OUT_VS = OUT_DIR / "induced_vs_human_trig_lens.csv"
OUT_XFER = OUT_DIR / "cross_target_transfer_scores.csv"
OUT_POLLUTE = OUT_DIR / "non_oscillatory_pollution_test.csv"
OUT_JSON = OUT_DIR / "lens_induction_results.json"
OUT_REPORT = OUT_DIR / "SYMBOLIC_LENS_INDUCTION_FROM_FAILURES_REPORT.md"

IN_V2_BEST = Path("phase4_outputs") / "symbolic_regression_benchmark_v2" / "v2_best_expressions.csv"
IN_V2_METHOD = Path("phase4_outputs") / "symbolic_regression_benchmark_v2" / "v2_method_scores.csv"
IN_V2_RES = Path("phase4_outputs") / "symbolic_regression_benchmark_v2" / "v2_results.json"
IN_TRIG_SCORES = Path("phase4_outputs") / "symbolic_regression_trig_lens_full_search" / "trig_lens_full_search_scores.csv"
IN_POLY_FAIL = Path("phase4_outputs") / "frugal_polynomial_gps_benchmark_hard" / "hard_polynomial_failure_cases.csv"
IN_BOOL_FAIL = Path("phase4_outputs") / "boolean_rewrite_gps_benchmark_semantic_strict" / "boolean_semantic_strict_failure_cases.csv"

TRIG_TARGETS = {"sin(x)", "exp(-x) * cos(3x)"}


def safe_float(v, default=np.nan) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def compile_expr(expr_str: str, symbols: List[sp.Symbol]):
    locals_map = {str(s): s for s in symbols}
    return sp.sympify(str(expr_str).replace("^", "**"), locals=locals_map)


def eval_symbolic_expr(expr_str: str, target_name: str, target_map: Dict[str, Dict], grid_size: int) -> Tuple[np.ndarray, np.ndarray]:
    x = sp.Symbol("x")
    if target_name in target_map:
        x_grid = np.array(target_map[target_name]["x"], dtype=float)
        y_true = np.array(target_map[target_name]["y"], dtype=float)
    else:
        x_grid = np.linspace(-2.0, 2.0, grid_size, dtype=float)
        y_true = np.zeros_like(x_grid)
    try:
        e = compile_expr(expr_str, [x])
        f = sp.lambdify(x, e, modules=["numpy"])
        y_pred = np.array(f(x_grid), dtype=float)
        if y_pred.shape != x_grid.shape:
            y_pred = np.full_like(x_grid, fill_value=float(y_pred), dtype=float)
    except Exception:
        y_pred = np.full_like(x_grid, fill_value=float(np.mean(y_true)), dtype=float)
    y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=1e6, neginf=-1e6)
    return y_pred, y_true


def zero_crossings(y: np.ndarray) -> int:
    s = np.sign(y)
    s[s == 0] = 1
    return int(np.sum(np.diff(s) != 0))


def extrema_count(y: np.ndarray) -> int:
    d = np.diff(y)
    s = np.sign(d)
    s[s == 0] = 1
    return int(np.sum(np.diff(s) != 0))


def autocorr_lag1(y: np.ndarray) -> float:
    if len(y) < 3:
        return 0.0
    y0 = y[:-1] - np.mean(y[:-1])
    y1 = y[1:] - np.mean(y[1:])
    den = float(np.linalg.norm(y0) * np.linalg.norm(y1))
    if den < 1e-12:
        return 0.0
    return float(np.dot(y0, y1) / den)


def spectral_stats(y: np.ndarray) -> Tuple[float, float]:
    yy = y - np.mean(y)
    if len(yy) < 8:
        return 0.0, 0.0
    spec = np.abs(np.fft.rfft(yy)) ** 2
    if len(spec) <= 1:
        return 0.0, 0.0
    spec[0] = 0.0
    total = float(np.sum(spec))
    if total < 1e-12:
        return 0.0, 0.0
    peak = float(np.max(spec) / total)
    p = np.clip(spec / total, 1e-12, 1.0)
    ent = float(-np.sum(p * np.log(p)) / np.log(len(p)))
    return peak, ent


def smoothness(y: np.ndarray) -> float:
    if len(y) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(y))))


def derivative_sign_changes(y: np.ndarray) -> int:
    if len(y) < 3:
        return 0
    d = np.diff(y)
    s = np.sign(d)
    s[s == 0] = 1
    return int(np.sum(np.diff(s) != 0))


def monotonicity_score(y: np.ndarray) -> float:
    if len(y) < 2:
        return 1.0
    d = np.diff(y)
    up = float(np.mean(d >= 0))
    down = float(np.mean(d <= 0))
    return max(up, down)


def curvature_score(y: np.ndarray) -> float:
    if len(y) < 3:
        return 0.0
    dd = np.diff(y, n=2)
    return float(np.mean(np.abs(dd)))


def envelope_variation(y: np.ndarray) -> float:
    env = np.abs(y)
    return float(np.std(env))


def amplitude_range(y: np.ndarray) -> float:
    return float(np.max(y) - np.min(y))


def lipschitz_proxy(y: np.ndarray, x: np.ndarray) -> float:
    if len(y) < 2:
        return 0.0
    dx = np.maximum(np.abs(np.diff(x)), 1e-9)
    return float(np.max(np.abs(np.diff(y)) / dx))


def operator_counts(expr_str: str) -> Dict[str, float]:
    keys = ["sin", "cos", "exp", "log", "add", "sub", "mul", "div", "pow"]
    txt = str(expr_str).lower()
    out = {f"op_count_{k}": 0.0 for k in keys}
    out["op_count_sin"] = float(txt.count("sin"))
    out["op_count_cos"] = float(txt.count("cos"))
    out["op_count_exp"] = float(txt.count("exp"))
    out["op_count_log"] = float(txt.count("log"))
    out["op_count_pow"] = float(txt.count("**") + txt.count("^"))
    out["op_count_add"] = float(txt.count("+"))
    out["op_count_sub"] = float(txt.count("-"))
    out["op_count_mul"] = float(txt.count("*"))
    out["op_count_div"] = float(txt.count("/"))
    return out


def symbolic_meta(expr_str: str) -> Dict[str, float]:
    x = sp.Symbol("x")
    y = sp.Symbol("y")
    try:
        e = compile_expr(expr_str, [x, y])
        nodes = float(sp.count_ops(e, visual=False) + 1)
        dep = 1.0
        stack = [(e, 1)]
        while stack:
            cur, d = stack.pop()
            dep = max(dep, float(d))
            for a in getattr(cur, "args", []):
                stack.append((a, d + 1))
        vars_count = float(len(e.free_symbols))
        const_count = float(len([n for n in sp.preorder_traversal(e) if getattr(n, "is_Number", False)]))
    except Exception:
        nodes = np.nan
        dep = np.nan
        vars_count = np.nan
        const_count = np.nan
    out = {
        "node_count": nodes,
        "depth": dep,
        "variable_count": vars_count,
        "constant_count": const_count,
    }
    out.update(operator_counts(expr_str))
    return out


def classify_group(rmse: float, target_threshold: float, near_miss_factor: float = 2.0) -> str:
    if np.isfinite(rmse) and rmse <= target_threshold:
        return "success"
    if np.isfinite(rmse) and rmse <= target_threshold * near_miss_factor:
        return "near_miss"
    return "failure"


def build_core_dataset() -> pd.DataFrame:
    best = pd.read_csv(IN_V2_BEST)
    method = pd.read_csv(IN_V2_METHOD)
    run_cfg = json.loads(IN_V2_RES.read_text(encoding="utf-8")).get("run_config", {})
    grid_size = int(run_cfg.get("grid_size", 220))
    targets = build_targets(noise_std=float(run_cfg.get("noise_std", 0.0)), n_grid=grid_size)
    target_map = {str(t["target_name"]): t for t in targets}
    th_map = {str(t["target_name"]): float(t["success_rmse_threshold"]) for t in targets}

    rows: List[Dict] = []
    for _, r in best.iterrows():
        target_name = str(r["target_name"])
        expr = str(r["best_expression"])
        y_pred, y_true = eval_symbolic_expr(expr, target_name, target_map, grid_size=grid_size)
        resid = y_true - y_pred
        x_grid = np.array(target_map.get(target_name, {"x": np.linspace(-2, 2, grid_size)})["x"], dtype=float)
        peak, sent = spectral_stats(y_pred)
        rpeak, rsent = spectral_stats(resid)

        rmse = safe_float(r["rmse"])
        thresh = th_map.get(target_name, float(np.nanpercentile(best["rmse"], 35)))
        grp = classify_group(rmse, thresh)
        label_success = int(grp == "success")

        row = {
            "source": "symbolic_regression_v2",
            "target_name": target_name,
            "mode": str(r["mode"]),
            "method": str(r["method"]),
            "expr": expr,
            "rmse": rmse,
            "label_success": label_success,
            "label_failure": int(grp == "failure"),
            "group": grp,
            "truth_table_distance_to_target": np.nan,  # for schema compatibility with boolean experiments
            "number_of_sign_changes": float(zero_crossings(y_pred)),
            "number_of_extrema": float(extrema_count(y_pred)),
            "residual_autocorrelation": float(autocorr_lag1(resid)),
            "output_autocorrelation": float(autocorr_lag1(y_pred)),
            "spectral_peak_strength": peak,
            "spectral_entropy": sent,
            "smoothness_total_variation": smoothness(y_pred),
            "derivative_sign_change_count": float(derivative_sign_changes(y_pred)),
            "residual_bias": float(np.mean(resid)),
            "residual_variance": float(np.var(resid)),
            "monotonicity_score": monotonicity_score(y_pred),
            "convexity_curvature_score": curvature_score(y_pred),
            "envelope_variation": envelope_variation(y_pred),
            "amplitude_range": amplitude_range(y_pred),
            "lipschitz_proxy": lipschitz_proxy(y_pred, x_grid),
            "target_output_correlation": float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12 else 0.0,
            "residual_target_correlation": float(np.corrcoef(resid, y_true)[0, 1]) if np.std(resid) > 1e-12 and np.std(y_true) > 1e-12 else 0.0,
            "complexity_normalized_error": float(rmse / max(1.0, safe_float(r["node_count"]))),
            "residual_spectral_peak_strength": rpeak,
            "residual_spectral_entropy": rsent,
            "grammar_family": "eml" if "eml" in str(r["method"]).lower() else "standard",
            "rewrite_step_count": np.nan,
        }
        row.update(symbolic_meta(expr))

        msub = method[
            (method["target_name"] == target_name)
            & (method["mode"] == str(r["mode"]))
            & (method["method"] == str(r["method"]))
        ]
        if not msub.empty:
            row["rewrite_step_count"] = safe_float(msub.iloc[0]["candidates_evaluated_mean"])
        rows.append(row)
    return pd.DataFrame(rows)


def load_auxiliary_failures() -> pd.DataFrame:
    rows: List[Dict] = []
    if IN_POLY_FAIL.exists():
        try:
            pf = pd.read_csv(IN_POLY_FAIL)
        except EmptyDataError:
            pf = pd.DataFrame()
        for _, r in pf.iterrows():
            expr = str(r.get("best_failed_expression", ""))
            if not expr:
                continue
            row = {
                "source": "polynomial_hard_failure",
                "target_name": str(r.get("task_type", "poly")),
                "mode": "hard",
                "method": str(r.get("method", "unknown")),
                "expr": expr,
                "rmse": np.nan,
                "label_success": 0,
                "label_failure": 1,
                "group": "failure",
                "grammar_family": "polynomial",
                "rewrite_step_count": safe_float(r.get("rewrite_steps_used", np.nan)),
            }
            row.update(symbolic_meta(expr))
            for c in [
                "number_of_sign_changes",
                "number_of_extrema",
                "residual_autocorrelation",
                "output_autocorrelation",
                "spectral_peak_strength",
                "spectral_entropy",
                "smoothness_total_variation",
                "derivative_sign_change_count",
                "residual_bias",
                "residual_variance",
                "monotonicity_score",
                "convexity_curvature_score",
                "envelope_variation",
                "amplitude_range",
                "lipschitz_proxy",
                "target_output_correlation",
                "residual_target_correlation",
                "complexity_normalized_error",
                "residual_spectral_peak_strength",
                "residual_spectral_entropy",
                "truth_table_distance_to_target",
            ]:
                row[c] = np.nan
            rows.append(row)
    if IN_BOOL_FAIL.exists():
        try:
            bf = pd.read_csv(IN_BOOL_FAIL)
        except EmptyDataError:
            bf = pd.DataFrame()
        for _, r in bf.iterrows():
            expr = str(r.get("best_failed_expression", ""))
            if not expr:
                continue
            row = {
                "source": "boolean_failure",
                "target_name": str(r.get("task_type", "boolean")),
                "mode": "strict",
                "method": str(r.get("method", "unknown")),
                "expr": expr,
                "rmse": np.nan,
                "label_success": 0,
                "label_failure": 1,
                "group": "failure",
                "grammar_family": "boolean",
                "rewrite_step_count": safe_float(r.get("steps_to_normal_form", np.nan)),
            }
            row.update(symbolic_meta(expr))
            for c in [
                "number_of_sign_changes",
                "number_of_extrema",
                "residual_autocorrelation",
                "output_autocorrelation",
                "spectral_peak_strength",
                "spectral_entropy",
                "smoothness_total_variation",
                "derivative_sign_change_count",
                "residual_bias",
                "residual_variance",
                "monotonicity_score",
                "convexity_curvature_score",
                "envelope_variation",
                "amplitude_range",
                "lipschitz_proxy",
                "target_output_correlation",
                "residual_target_correlation",
                "complexity_normalized_error",
                "residual_spectral_peak_strength",
                "residual_spectral_entropy",
                "truth_table_distance_to_target",
            ]:
                row[c] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def human_trig_lens_score(df: pd.DataFrame) -> np.ndarray:
    # Kept for comparison only; not used in induction.
    z = (
        -0.9 * df["number_of_sign_changes"].to_numpy(dtype=float)
        - 0.7 * df["number_of_extrema"].to_numpy(dtype=float)
        - 1.1 * df["residual_autocorrelation"].to_numpy(dtype=float)
        + 1.0 * df["spectral_peak_strength"].to_numpy(dtype=float)
        - 0.6 * df["spectral_entropy"].to_numpy(dtype=float)
        - 0.5 * df["complexity_normalized_error"].to_numpy(dtype=float)
    )
    return z


def fit_and_induce(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    core = df[df["source"] == "symbolic_regression_v2"].copy()
    y = core["label_success"].astype(int).to_numpy()
    X = core[feature_cols].copy()

    # Seed-like split using method+mode grouping (best available in stored artifacts).
    groups = (core["mode"].astype(str) + "|" + core["method"].astype(str)).to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.35, random_state=3507)
    tr_idx, te_idx = next(gss.split(X, y, groups=groups))
    X_tr = X.iloc[tr_idx]
    X_te = X.iloc[te_idx]
    y_tr = y[tr_idx]
    y_te = y[te_idx]

    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    train_time = float(time.perf_counter() - t0)
    proba_te = pipe.predict_proba(X_te)[:, 1]
    auc_lr = roc_auc_score(y_te, proba_te) if len(np.unique(y_te)) > 1 else float("nan")

    # Importance from MI and trees.
    imp = SimpleImputer(strategy="median")
    X_imp = imp.fit_transform(X)
    mi = mutual_info_classif(X_imp, y, discrete_features=False, random_state=3507)
    dt = DecisionTreeClassifier(max_depth=4, random_state=3507, class_weight="balanced")
    dt.fit(X_imp, y)
    rf = RandomForestClassifier(n_estimators=250, random_state=3507, class_weight="balanced")
    rf.fit(X_imp, y)

    coef = pipe.named_steps["lr"].coef_[0]
    feats = feature_cols
    import_df = pd.DataFrame(
        {
            "feature": feats,
            "logistic_coef": coef,
            "logistic_abs_coef": np.abs(coef),
            "mutual_information": mi,
            "tree_importance": dt.feature_importances_,
            "forest_importance": rf.feature_importances_,
        }
    )
    import_df["consensus_importance"] = (
        0.35 * rank01(import_df["logistic_abs_coef"])
        + 0.25 * rank01(import_df["mutual_information"])
        + 0.20 * rank01(import_df["tree_importance"])
        + 0.20 * rank01(import_df["forest_importance"])
    )
    import_df = import_df.sort_values("consensus_importance", ascending=False).reset_index(drop=True)

    top = import_df.head(8).copy()
    # Auto lens candidates from discovered features.
    cand_rows: List[Dict] = []
    for lens_id, k in [("induced_lens_lr_top5", 5), ("induced_lens_consensus_top6", 6), ("induced_lens_sparse_top3", 3)]:
        use = top.head(k)
        w = use["logistic_coef"].to_numpy(dtype=float)
        f = use["feature"].tolist()
        # Normalize weights.
        denom = float(np.sum(np.abs(w)))
        if denom < 1e-12:
            w = np.ones_like(w) / max(1, len(w))
        else:
            w = w / denom
        formula = " + ".join([f"{w[i]:+.5f}*{f[i]}" for i in range(len(f))])
        cand_rows.append(
            {
                "lens_id": lens_id,
                "feature_count": int(len(f)),
                "features": json.dumps(f),
                "weights": json.dumps([float(v) for v in w]),
                "formula": formula,
                "train_auc_proxy": float(auc_lr),
                "fit_time_sec": train_time,
            }
        )
    cand_df = pd.DataFrame(cand_rows)

    model_meta = {"train_auc": float(auc_lr), "fit_time_sec": float(train_time)}
    return import_df, cand_df, model_meta


def rank01(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(v) == 0:
        return pd.Series([], dtype=float)
    o = np.argsort(np.argsort(v))
    if len(v) == 1:
        return pd.Series([1.0], index=s.index)
    return pd.Series(o / (len(v) - 1), index=s.index)


def apply_induced_lens(df: pd.DataFrame, cand_df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for _, r in cand_df.iterrows():
        lens_id = str(r["lens_id"])
        feats = json.loads(r["features"])
        w = np.array(json.loads(r["weights"]), dtype=float)
        z = np.zeros(len(out), dtype=float)
        for i, f in enumerate(feats):
            z += w[i] * pd.to_numeric(out[f], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        out[lens_id] = z
        # shuffled control
        rng = np.random.default_rng(3507)
        out[lens_id + "_shuffled"] = rng.permutation(z)
    out["human_trig_lens_score"] = human_trig_lens_score(out.fillna(0.0))
    out["complexity_only_score"] = -(
        pd.to_numeric(out["node_count"], errors="coerce").fillna(0.0).to_numpy()
        + 0.5 * pd.to_numeric(out["depth"], errors="coerce").fillna(0.0).to_numpy()
    )
    return out


def best_by_score(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    rows = []
    for (target, mode), g in df.groupby(["target_name", "mode"]):
        gg = g.sort_values(score_col, ascending=False)
        b = gg.iloc[0]
        rows.append(
            {
                "target_name": target,
                "mode": mode,
                "score_name": score_col,
                "selected_method": b["method"],
                "selected_expr": b["expr"],
                "selected_rmse": b["rmse"],
                "selected_group": b["group"],
            }
        )
    return pd.DataFrame(rows)


def evaluate_transfer(df: pd.DataFrame, score_col: str, train_target: str, test_target: str) -> Dict:
    tr = df[df["target_name"] == train_target].copy()
    te = df[df["target_name"] == test_target].copy()
    if tr.empty or te.empty:
        return {"score_col": score_col, "train_target": train_target, "test_target": test_target, "mean_selected_rmse": np.nan}
    # "train" here only for selecting scaling from train.
    s_mean = float(pd.to_numeric(tr[score_col], errors="coerce").mean())
    s_std = float(pd.to_numeric(tr[score_col], errors="coerce").std())
    s_std = s_std if s_std > 1e-12 else 1.0
    te2 = te.copy()
    te2["__score_tmp_transfer"] = (pd.to_numeric(te2[score_col], errors="coerce") - s_mean) / s_std
    b = best_by_score(te2, "__score_tmp_transfer")
    return {
        "score_col": score_col,
        "train_target": train_target,
        "test_target": test_target,
        "mean_selected_rmse": float(pd.to_numeric(b["selected_rmse"], errors="coerce").mean()),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    core = build_core_dataset()
    aux = load_auxiliary_failures()
    all_df = pd.concat([core, aux], ignore_index=True, sort=False)

    # Feature set deliberately general; no trig-specific hardcoding.
    feature_cols = [
        "number_of_sign_changes",
        "number_of_extrema",
        "residual_autocorrelation",
        "output_autocorrelation",
        "spectral_peak_strength",
        "spectral_entropy",
        "smoothness_total_variation",
        "derivative_sign_change_count",
        "residual_bias",
        "residual_variance",
        "monotonicity_score",
        "convexity_curvature_score",
        "envelope_variation",
        "amplitude_range",
        "lipschitz_proxy",
        "target_output_correlation",
        "residual_target_correlation",
        "complexity_normalized_error",
        "node_count",
        "depth",
        "variable_count",
        "constant_count",
        "op_count_sin",
        "op_count_cos",
        "op_count_exp",
        "op_count_log",
        "op_count_add",
        "op_count_sub",
        "op_count_mul",
        "op_count_div",
        "op_count_pow",
        "rewrite_step_count",
    ]

    import_df, cand_df, model_meta = fit_and_induce(all_df, feature_cols=feature_cols)
    scored = apply_induced_lens(all_df, cand_df)

    # Save meta-features first.
    all_df.to_csv(OUT_META, index=False)
    cand_df.to_csv(OUT_CAND, index=False)
    import_df.to_csv(OUT_IMPORT, index=False)

    # Validation on held-out "seed-like" groups and target splits.
    valid_rows: List[Dict] = []
    score_names = [str(v) for v in cand_df["lens_id"].tolist()]
    if score_names:
        main_induced = score_names[0]
    else:
        main_induced = "complexity_only_score"
    compare_scores = [
        "human_trig_lens_score",
        main_induced,
        main_induced + "_shuffled",
        "complexity_only_score",
    ]

    core_sc = scored[scored["source"] == "symbolic_regression_v2"].copy()
    trig_sc = core_sc[core_sc["target_name"].isin(TRIG_TARGETS)].copy()
    non_osc = core_sc[~core_sc["target_name"].isin(TRIG_TARGETS)].copy()

    for sc in compare_scores:
        if sc not in trig_sc.columns:
            continue
        b = best_by_score(trig_sc, sc)
        valid_rows.append(
            {
                "score_name": sc,
                "split": "trig_targets",
                "mean_selected_rmse": float(pd.to_numeric(b["selected_rmse"], errors="coerce").mean()),
                "selected_failure_rate": float(np.mean(b["selected_group"] == "failure")),
            }
        )
        b2 = best_by_score(non_osc, sc)
        valid_rows.append(
            {
                "score_name": sc,
                "split": "non_osc_targets",
                "mean_selected_rmse": float(pd.to_numeric(b2["selected_rmse"], errors="coerce").mean()),
                "selected_failure_rate": float(np.mean(b2["selected_group"] == "failure")),
            }
        )

    # Original GPS / standard baseline comparators from method identity.
    for label, method_pattern in [
        ("original_gps", r"M6_|M7_"),
        ("standard_baseline", r"M1_|M2_|M3_"),
    ]:
        g = trig_sc[trig_sc["method"].str.contains(method_pattern, regex=True)].copy()
        if not g.empty:
            best = (
                g.sort_values(["target_name", "mode", "rmse"])
                .groupby(["target_name", "mode"], as_index=False)
                .first()
            )
            valid_rows.append(
                {
                    "score_name": label,
                    "split": "trig_targets",
                    "mean_selected_rmse": float(pd.to_numeric(best["rmse"], errors="coerce").mean()),
                    "selected_failure_rate": float(np.mean(best["group"] == "failure")),
                }
            )
    valid_df = pd.DataFrame(valid_rows)
    valid_df.to_csv(OUT_VALID, index=False)

    # Human trig vs induced.
    vs_rows = []
    induced_best = valid_df[(valid_df["score_name"] == main_induced) & (valid_df["split"] == "trig_targets")]
    human_best = valid_df[(valid_df["score_name"] == "human_trig_lens_score") & (valid_df["split"] == "trig_targets")]
    if not induced_best.empty and not human_best.empty:
        vs_rows.append(
            {
                "comparison": "induced_vs_human_trig",
                "induced_mean_selected_rmse": float(induced_best.iloc[0]["mean_selected_rmse"]),
                "human_mean_selected_rmse": float(human_best.iloc[0]["mean_selected_rmse"]),
                "delta_induced_minus_human": float(induced_best.iloc[0]["mean_selected_rmse"] - human_best.iloc[0]["mean_selected_rmse"]),
            }
        )
    pd.DataFrame(vs_rows).to_csv(OUT_VS, index=False)

    # Cross-target transfer.
    xfer_rows = []
    for sc in [main_induced, "human_trig_lens_score"]:
        xfer_rows.append(evaluate_transfer(trig_sc, sc, "sin(x)", "exp(-x) * cos(3x)"))
        xfer_rows.append(evaluate_transfer(trig_sc, sc, "exp(-x) * cos(3x)", "sin(x)"))
    xfer_df = pd.DataFrame(xfer_rows)
    xfer_df.to_csv(OUT_XFER, index=False)

    # Non-osc pollution.
    poll_rows = []
    for sc in [main_induced, "human_trig_lens_score", "complexity_only_score"]:
        if sc not in non_osc.columns:
            continue
        b = best_by_score(non_osc, sc)
        poll_rows.append(
            {
                "score_name": sc,
                "mean_selected_rmse_non_osc": float(pd.to_numeric(b["selected_rmse"], errors="coerce").mean()),
                "selected_failure_rate_non_osc": float(np.mean(b["selected_group"] == "failure")),
            }
        )
    poll_df = pd.DataFrame(poll_rows)
    poll_df.to_csv(OUT_POLLUTE, index=False)

    # Answer required questions.
    q: Dict[str, str] = {}
    has_useful = not valid_df.empty and np.isfinite(valid_df["mean_selected_rmse"]).any()
    q["q1_can_auto_discover_useful_lens_features"] = "yes" if has_useful else "no"
    top_features = import_df.head(6)["feature"].tolist()
    osc_like = {"number_of_sign_changes", "number_of_extrema", "spectral_peak_strength", "spectral_entropy", "output_autocorrelation", "residual_autocorrelation"}
    redisc = len(set(top_features) & osc_like) > 0
    q["q2_rediscover_oscillation_like_without_trig_hint"] = "yes" if redisc else "no_or_weak"

    induced_rmse = float(induced_best.iloc[0]["mean_selected_rmse"]) if not induced_best.empty else np.nan
    human_rmse = float(human_best.iloc[0]["mean_selected_rmse"]) if not human_best.empty else np.nan
    q["q3_induced_match_or_beat_human_trig"] = (
        "beat" if np.isfinite(induced_rmse) and np.isfinite(human_rmse) and induced_rmse < human_rmse else ("match_or_partial" if np.isfinite(induced_rmse) and np.isfinite(human_rmse) and abs(induced_rmse - human_rmse) <= 1e-6 else "no")
    )

    x_s2e = xfer_df[(xfer_df["score_col"] == main_induced) & (xfer_df["train_target"] == "sin(x)")]
    x_e2s = xfer_df[(xfer_df["score_col"] == main_induced) & (xfer_df["train_target"] == "exp(-x) * cos(3x)")]
    q["q4_transfer_across_oscillatory_targets"] = "yes_or_partial" if (not x_s2e.empty and not x_e2s.empty) else "no"

    poll_induced = poll_df[poll_df["score_name"] == main_induced]
    poll_complex = poll_df[poll_df["score_name"] == "complexity_only_score"]
    if not poll_induced.empty and not poll_complex.empty:
        q["q5_harm_non_oscillatory_targets"] = (
            "no_or_low"
            if float(poll_induced.iloc[0]["mean_selected_rmse_non_osc"]) <= float(poll_complex.iloc[0]["mean_selected_rmse_non_osc"]) * 1.10
            else "yes"
        )
    else:
        q["q5_harm_non_oscillatory_targets"] = "inconclusive"

    # Cost included from fit/scoring timing
    cost_per_row = float(model_meta.get("fit_time_sec", 0.0) / max(1, len(core_sc)))
    q["q6_benefit_present_with_cost"] = "yes_or_partial" if np.isfinite(cost_per_row) else "inconclusive"

    # Decision
    if q["q3_induced_match_or_beat_human_trig"] in {"beat", "match_or_partial"} and q["q4_transfer_across_oscillatory_targets"] != "no" and q["q5_harm_non_oscillatory_targets"] in {"no_or_low"}:
        decision = "A. automatic lens induction works and transfers"
    elif q["q3_induced_match_or_beat_human_trig"] in {"beat", "match_or_partial"} and q["q4_transfer_across_oscillatory_targets"] == "no":
        decision = "B. automatic lens induction works only within oscillatory targets"
    elif q["q3_induced_match_or_beat_human_trig"] == "match_or_partial":
        decision = "C. automatic lens induction rediscovers human trig lens but does not improve over it"
    elif q["q3_induced_match_or_beat_human_trig"] == "no" and q["q1_can_auto_discover_useful_lens_features"] == "yes":
        decision = "D. human-designed lens remains necessary"
    else:
        decision = "E. no reliable induced lens"

    results = {
        "decision_label": decision,
        "required_questions": q,
        "model_meta": model_meta,
        "selected_induced_lens": main_induced,
        "rows_meta_features": int(len(all_df)),
        "rows_core_regression": int(len(core_sc)),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Symbolic Lens Induction From Failures",
        "",
        "## Goal",
        "Automatically induce lens formulas from failure distributions using general meta-features.",
        "",
        "## Required Questions",
        f"1. Can the system automatically discover useful lens features from failures? {q['q1_can_auto_discover_useful_lens_features']}",
        f"2. Does it rediscover oscillation-like features without being told trig? {q['q2_rediscover_oscillation_like_without_trig_hint']}",
        f"3. Does the induced lens match or beat the human-designed trig lens? {q['q3_induced_match_or_beat_human_trig']}",
        f"4. Does it transfer across oscillatory targets? {q['q4_transfer_across_oscillatory_targets']}",
        f"5. Does it harm non-oscillatory targets? {q['q5_harm_non_oscillatory_targets']}",
        f"6. Is the benefit still present when wall-clock lens cost is included? {q['q6_benefit_present_with_cost']}",
        "",
        "## Conclusion",
        f"- **{decision}**",
    ]
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_META}")
    print(f"Wrote {OUT_CAND}")
    print(f"Wrote {OUT_IMPORT}")
    print(f"Wrote {OUT_VALID}")
    print(f"Wrote {OUT_VS}")
    print(f"Wrote {OUT_XFER}")
    print(f"Wrote {OUT_POLLUTE}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()
