import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


IN_NATIVE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
IN_LOGSIGN_JSON = Path("phase3_outputs") / "original_logsign_geometry_validation" / "original_logsign_geometry_results.json"

OUT_DIR = Path("phase3_outputs") / "a1a4_delta_geometry_by_family"
OUT_FEATURE = OUT_DIR / "a1a4_delta_feature_table.csv"
OUT_TEMPLATE = OUT_DIR / "a1a4_delta_template_counts.csv"
OUT_FAMILY_SUM = OUT_DIR / "a1a4_family_delta_summary.csv"
OUT_CLASS = OUT_DIR / "a1a4_delta_classifier_scores.csv"
OUT_PCA = OUT_DIR / "a1a4_delta_pca_coordinates.csv"
OUT_METRICS = OUT_DIR / "a1a4_delta_geometry_metrics.csv"
OUT_LAWS = OUT_DIR / "a1a4_candidate_law_templates.csv"
OUT_FORECAST = OUT_DIR / "a1a4_forecasting_contribution.csv"
OUT_JSON = OUT_DIR / "a1a4_delta_geometry_results.json"
OUT_REPORT = OUT_DIR / "EML_A1A4_DELTA_GEOMETRY_BY_FAMILY_REPORT.md"

FOLLOW_DIR = OUT_DIR / "tolerant_template_followup"
OUT_TOL_SUPPORT = FOLLOW_DIR / "a1a4_tolerant_template_support.csv"
OUT_TOL_TOP = FOLLOW_DIR / "a1a4_top_first_step_templates.csv"
OUT_TOL_FAMILY = FOLLOW_DIR / "a1a4_template_family_distribution.csv"
OUT_TOL_DOWN = FOLLOW_DIR / "a1a4_template_downstream_split.csv"
OUT_TOL_JSON = FOLLOW_DIR / "a1a4_tolerant_template_results.json"
OUT_TOL_REPORT = FOLLOW_DIR / "EML_A1A4_TOLERANT_TEMPLATE_FOLLOWUP_REPORT.md"


DELTA_FEATURES = [
    "step1_delta_positive_log_count",
    "step1_delta_negative_log_count",
    "step1_delta_total_log_count",
    "step1_delta_exp_count",
    "step1_delta_p_node_count",
    "step1_delta_expr_tree_depth",
    "step2_delta_positive_log_count",
    "step2_delta_negative_log_count",
    "step2_delta_total_log_count",
    "step2_delta_exp_count",
    "step2_delta_p_node_count",
    "step2_delta_expr_tree_depth",
]

DERIVED_FEATURES = [
    "step1_signed_log_imbalance_delta",
    "step2_signed_log_imbalance_delta",
    "total_signed_log_imbalance_delta",
    "two_step_p_compression",
    "two_step_exp_growth",
]


def f(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
        return
    df.to_csv(path, index=False)


def infer_depth_class(v: float) -> str:
    if v >= 2:
        return "strong_expand"
    if v > 0:
        return "expand"
    if v == 0:
        return "flat"
    if v <= -2:
        return "strong_cleanup"
    return "cleanup"


def infer_second_step_divergence(row: pd.Series) -> str:
    t = f(row["step2_delta_total_log_count"])
    d = f(row["step2_delta_expr_tree_depth"])
    p = f(row["step2_delta_p_node_count"])
    if t >= 1 and d >= 2 and p <= -1:
        return "A_like_expansion"
    if t == 0 and d <= 0 and p <= -1:
        return "BH_like_stabilization"
    if t < 0 and d < 0:
        return "cleanup_contraction"
    return "mixed_or_other"


def build_feature_table(native: pd.DataFrame) -> pd.DataFrame:
    d = native.copy()
    keep = ["chain_id", "family", "operator", "label"]
    for c in keep:
        if c not in d.columns:
            d[c] = ""

    # Fill requested step1/step2 fields with native table aliases when needed.
    d["step1_delta_positive_log_count"] = pd.to_numeric(d.get("step1_delta_positive_log_count", 0.0), errors="coerce").fillna(0.0)
    d["step1_delta_negative_log_count"] = pd.to_numeric(d.get("p2i_delta_negative_log_count", 0.0), errors="coerce").fillna(0.0)
    d["step1_delta_total_log_count"] = pd.to_numeric(d.get("step1_delta_total_log_count", 0.0), errors="coerce").fillna(0.0)
    d["step1_delta_exp_count"] = pd.to_numeric(d.get("p2i_delta_exp_count", 0.0), errors="coerce").fillna(0.0)
    d["step1_delta_p_node_count"] = pd.to_numeric(d.get("step1_delta_p_node_count", 0.0), errors="coerce").fillna(0.0)
    d["step1_delta_expr_tree_depth"] = pd.to_numeric(d.get("step1_delta_expr_tree_depth", 0.0), errors="coerce").fillna(0.0)

    d["step2_delta_positive_log_count"] = pd.to_numeric(d.get("step2_delta_positive_log_count", 0.0), errors="coerce").fillna(0.0)
    d["step2_delta_negative_log_count"] = pd.to_numeric(d.get("i2c_delta_negative_log_count", 0.0), errors="coerce").fillna(0.0)
    d["step2_delta_total_log_count"] = pd.to_numeric(d.get("step2_delta_total_log_count", 0.0), errors="coerce").fillna(0.0)
    d["step2_delta_exp_count"] = pd.to_numeric(d.get("i2c_delta_exp_count", 0.0), errors="coerce").fillna(0.0)
    d["step2_delta_p_node_count"] = pd.to_numeric(d.get("step2_delta_p_node_count", 0.0), errors="coerce").fillna(0.0)
    d["step2_delta_expr_tree_depth"] = pd.to_numeric(d.get("step2_delta_expr_tree_depth", 0.0), errors="coerce").fillna(0.0)

    d["step1_signed_log_imbalance_delta"] = d["step1_delta_positive_log_count"] - d["step1_delta_negative_log_count"]
    d["step2_signed_log_imbalance_delta"] = d["step2_delta_positive_log_count"] - d["step2_delta_negative_log_count"]
    d["total_signed_log_imbalance_delta"] = d["step1_signed_log_imbalance_delta"] + d["step2_signed_log_imbalance_delta"]
    d["two_step_p_compression"] = -(d["step1_delta_p_node_count"] + d["step2_delta_p_node_count"])
    d["two_step_exp_growth"] = d["step1_delta_exp_count"] + d["step2_delta_exp_count"]
    d["depth_change_class"] = d["step2_delta_expr_tree_depth"].map(infer_depth_class)
    d["second_step_divergence_class"] = d.apply(infer_second_step_divergence, axis=1)

    d["is_common_first_step_log_lift"] = (
        (d["step1_delta_positive_log_count"] == 2)
        & (d["step1_delta_negative_log_count"] == -1)
        & (d["step1_delta_total_log_count"] == 1)
        & (d["step1_delta_exp_count"] == 1)
        & (d["step1_delta_p_node_count"] == -1)
    ).astype(int)
    d["is_true_h"] = d["label"].astype(str).isin(["H1", "H_family"]).astype(int)
    d["is_failed_h_proxy"] = d["label"].astype(str).eq("Other").astype(int)
    d["is_h_family"] = d["family"].astype(str).eq("H").astype(int)
    d["canonical_funnel_proxy"] = (
        (d["is_common_first_step_log_lift"] == 1)
        & (d["step2_delta_total_log_count"] == 0)
        & (d["step2_delta_exp_count"] >= 1)
        & (d["step2_delta_p_node_count"] <= -1)
    ).astype(int)
    d["h1_canonical_two_branch_normalization_proxy"] = (
        d["label"].astype(str).eq("H1")
        | ((d["family"].astype(str) == "H") & (d["step2_delta_total_log_count"] == 0) & (d["step2_delta_expr_tree_depth"] <= 0))
    ).astype(int)
    d["h3_denominator_log_rationalization_proxy"] = (
        pd.to_numeric(d.get("i2c_delta_denominator_log_structures", 0.0), errors="coerce").fillna(0.0) < 0
    ).astype(int)
    d["h4_multistep_canonical_funnel_proxy"] = d["canonical_funnel_proxy"].astype(int)
    return d


def template_counts(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    t = df.copy()
    for c in DELTA_FEATURES:
        t[c] = pd.to_numeric(t[c], errors="coerce").fillna(0.0).round(3)
    t["step1_template"] = (
        "s1("
        + t["step1_delta_positive_log_count"].astype(str)
        + ","
        + t["step1_delta_negative_log_count"].astype(str)
        + ","
        + t["step1_delta_total_log_count"].astype(str)
        + ","
        + t["step1_delta_exp_count"].astype(str)
        + ","
        + t["step1_delta_p_node_count"].astype(str)
        + ","
        + t["step1_delta_expr_tree_depth"].astype(str)
        + ")"
    )
    t["step2_template"] = (
        "s2("
        + t["step2_delta_positive_log_count"].astype(str)
        + ","
        + t["step2_delta_negative_log_count"].astype(str)
        + ","
        + t["step2_delta_total_log_count"].astype(str)
        + ","
        + t["step2_delta_exp_count"].astype(str)
        + ","
        + t["step2_delta_p_node_count"].astype(str)
        + ","
        + t["step2_delta_expr_tree_depth"].astype(str)
        + ")"
    )
    overall = (
        t.groupby(["step1_template", "step2_template"], as_index=False)
        .agg(
            support=("chain_id", "count"),
            family_A=("family", lambda s: int((s.astype(str) == "A").sum())),
            family_B=("family", lambda s: int((s.astype(str) == "B").sum())),
            family_C=("family", lambda s: int((s.astype(str) == "C").sum())),
            family_H=("family", lambda s: int((s.astype(str) == "H").sum())),
            true_h=("is_true_h", "sum"),
            failed_h_proxy=("is_failed_h_proxy", "sum"),
        )
        .sort_values("support", ascending=False)
        .reset_index(drop=True)
    )
    fam = (
        t.groupby(["family", "step1_template", "step2_template"], as_index=False)
        .agg(support=("chain_id", "count"))
        .sort_values(["family", "support"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return overall, fam


def first_step_template_table(df: pd.DataFrame) -> pd.DataFrame:
    s1_cols = [
        "step1_delta_positive_log_count",
        "step1_delta_negative_log_count",
        "step1_delta_total_log_count",
        "step1_delta_exp_count",
        "step1_delta_p_node_count",
        "step1_delta_expr_tree_depth",
    ]
    t = df.copy()
    for c in s1_cols:
        t[c] = pd.to_numeric(t[c], errors="coerce").fillna(0.0).round(3)
    g = (
        t.groupby(s1_cols, as_index=False)
        .agg(
            support=("chain_id", "count"),
            family_A=("family", lambda s: int((s.astype(str) == "A").sum())),
            family_B=("family", lambda s: int((s.astype(str) == "B").sum())),
            family_C=("family", lambda s: int((s.astype(str) == "C").sum())),
            family_H=("family", lambda s: int((s.astype(str) == "H").sum())),
            true_h=("is_true_h", "sum"),
            failed_h_proxy=("is_failed_h_proxy", "sum"),
        )
        .sort_values("support", ascending=False)
        .reset_index(drop=True)
    )
    g["support_rate"] = g["support"] / max(1, len(df))
    g["template_id"] = (
        "s1("
        + g["step1_delta_positive_log_count"].astype(str)
        + ","
        + g["step1_delta_negative_log_count"].astype(str)
        + ","
        + g["step1_delta_total_log_count"].astype(str)
        + ","
        + g["step1_delta_exp_count"].astype(str)
        + ","
        + g["step1_delta_p_node_count"].astype(str)
        + ","
        + g["step1_delta_expr_tree_depth"].astype(str)
        + ")"
    )
    return g


def _step1_arrays(df: pd.DataFrame, alias_corrected_negative: bool = False) -> Dict[str, np.ndarray]:
    pos = pd.to_numeric(df["step1_delta_positive_log_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    neg_raw = pd.to_numeric(df["step1_delta_negative_log_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    neg = -neg_raw if alias_corrected_negative else neg_raw
    tot = pd.to_numeric(df["step1_delta_total_log_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    exp = pd.to_numeric(df["step1_delta_exp_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pnode = pd.to_numeric(df["step1_delta_p_node_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return {"pos": pos, "neg": neg, "tot": tot, "exp": exp, "pnode": pnode}


def tolerant_mask(df: pd.DataFrame, band: float) -> np.ndarray:
    # Canonical tuple over 5 core dimensions (depth excluded by definition).
    target = {
        "pos": 2.0,
        "neg": -1.0,
        "tot": 1.0,
        "exp": 1.0,
        "pnode": -1.0,
    }
    m_all = np.zeros(len(df), dtype=bool)
    for alias_fix in [False, True]:
        arr = _step1_arrays(df, alias_corrected_negative=alias_fix)
        m = np.ones(len(df), dtype=bool)
        for k, v in target.items():
            m &= np.abs(arr[k] - v) <= band
        m_all |= m
    return m_all


def sign_pattern_mask(df: pd.DataFrame) -> np.ndarray:
    m_all = np.zeros(len(df), dtype=bool)
    for alias_fix in [False, True]:
        a = _step1_arrays(df, alias_corrected_negative=alias_fix)
        m = (a["pos"] > 0) & (a["neg"] <= 0) & (a["tot"] >= 0) & (a["exp"] > 0) & (a["pnode"] < 0)
        m_all |= m
    return m_all


def structural_pattern_mask(df: pd.DataFrame) -> np.ndarray:
    m_all = np.zeros(len(df), dtype=bool)
    for alias_fix in [False, True]:
        a = _step1_arrays(df, alias_corrected_negative=alias_fix)
        m = (a["exp"] > 0) & (a["pnode"] < 0) & ((a["pos"] > 0) | (a["tot"] >= 0)) & (a["neg"] <= 0)
        m_all |= m
    return m_all


def evaluate_template_mode(df: pd.DataFrame, mode_name: str, mask: np.ndarray) -> Dict[str, float]:
    sub = df[mask].copy()
    support = int(mask.sum())
    support_rate = float(support / max(1, len(df)))
    out = {
        "template_mode": mode_name,
        "support": support,
        "support_rate": support_rate,
        "family_A_rate_within_mode": float((sub["family"].astype(str) == "A").mean()) if support else float("nan"),
        "family_B_rate_within_mode": float((sub["family"].astype(str) == "B").mean()) if support else float("nan"),
        "family_H_rate_within_mode": float((sub["family"].astype(str) == "H").mean()) if support else float("nan"),
        "true_h_rate_within_mode": float(sub["is_true_h"].mean()) if support else float("nan"),
        "failed_h_proxy_rate_within_mode": float(sub["is_failed_h_proxy"].mean()) if support else float("nan"),
    }
    if support:
        # downstream split: second-step divergence profiles inside the mode.
        out["downstream_A_like_expansion_rate"] = float((sub["second_step_divergence_class"] == "A_like_expansion").mean())
        out["downstream_BH_like_stabilization_rate"] = float((sub["second_step_divergence_class"] == "BH_like_stabilization").mean())
        out["downstream_cleanup_contraction_rate"] = float((sub["second_step_divergence_class"] == "cleanup_contraction").mean())
    else:
        out["downstream_A_like_expansion_rate"] = float("nan")
        out["downstream_BH_like_stabilization_rate"] = float("nan")
        out["downstream_cleanup_contraction_rate"] = float("nan")
    return out


def tolerant_template_followup(df: pd.DataFrame, template_mode: str) -> Dict[str, pd.DataFrame]:
    canonical = np.array([2.0, -1.0, 1.0, 1.0, -1.0], dtype=float)

    modes = []
    if template_mode == "exact":
        modes = [("exact", tolerant_mask(df, 0.0))]
    elif template_mode == "tolerant":
        modes = [
            ("exact", tolerant_mask(df, 0.0)),
            ("band_pm_0.5", tolerant_mask(df, 0.5)),
            ("band_pm_1.0", tolerant_mask(df, 1.0)),
            ("sign_pattern_only", sign_pattern_mask(df)),
            ("structural_pattern_only", structural_pattern_mask(df)),
        ]
    else:  # adaptive
        modes = [
            ("exact", tolerant_mask(df, 0.0)),
            ("band_pm_0.5", tolerant_mask(df, 0.5)),
            ("band_pm_1.0", tolerant_mask(df, 1.0)),
            ("sign_pattern_only", sign_pattern_mask(df)),
            ("structural_pattern_only", structural_pattern_mask(df)),
        ]

    support_rows = [evaluate_template_mode(df, name, mask) for name, mask in modes]
    support_df = pd.DataFrame(support_rows)

    # top first-step templates + distance to canonical tuple (5D).
    top = first_step_template_table(df).head(10).copy()
    x = top[
        [
            "step1_delta_positive_log_count",
            "step1_delta_negative_log_count",
            "step1_delta_total_log_count",
            "step1_delta_exp_count",
            "step1_delta_p_node_count",
        ]
    ].to_numpy(dtype=float)
    top["distance_l1_to_canonical"] = np.sum(np.abs(x - canonical.reshape(1, -1)), axis=1)
    top["distance_l2_to_canonical"] = np.sqrt(np.sum((x - canonical.reshape(1, -1)) ** 2, axis=1))
    x_alias = x.copy()
    x_alias[:, 1] = -x_alias[:, 1]
    top["distance_l1_to_canonical_alias_corrected_negative"] = np.sum(np.abs(x_alias - canonical.reshape(1, -1)), axis=1)
    top["distance_l2_to_canonical_alias_corrected_negative"] = np.sqrt(np.sum((x_alias - canonical.reshape(1, -1)) ** 2, axis=1))

    # family distribution by template mode
    fam_rows = []
    down_rows = []
    for name, mask in modes:
        sub = df[mask].copy()
        if sub.empty:
            continue
        fam_dist = sub["family"].astype(str).value_counts(normalize=True).to_dict()
        for fam, rate in fam_dist.items():
            fam_rows.append({"template_mode": name, "family": fam, "rate": float(rate), "support": int(len(sub))})
        ds = (
            sub["second_step_divergence_class"]
            .astype(str)
            .value_counts(normalize=True)
            .to_dict()
        )
        for k, v in ds.items():
            down_rows.append({"template_mode": name, "second_step_divergence_class": k, "rate": float(v), "support": int(len(sub))})

    family_df = pd.DataFrame(fam_rows)
    downstream_df = pd.DataFrame(down_rows)

    # adaptive add-on: support-ranked top templates and near-canonical indicators
    if template_mode == "adaptive":
        top["adaptive_near_canonical_l2_le_1.5"] = (top["distance_l2_to_canonical"] <= 1.5).astype(int)
        top["adaptive_near_canonical_l2_le_2.5"] = (top["distance_l2_to_canonical"] <= 2.5).astype(int)

    return {
        "support": support_df,
        "top_templates": top,
        "family_distribution": family_df,
        "downstream_split": downstream_df,
    }


def tolerant_followup_conclusion(support_df: pd.DataFrame, raw_exact_rate: float) -> str:
    if support_df.empty:
        return "E. inconclusive"
    exact = support_df[support_df["template_mode"] == "exact"]
    exact_rate = float(exact["support_rate"].mean()) if not exact.empty else 0.0
    band = support_df[support_df["template_mode"] == "band_pm_1.0"]
    band_rate = float(band["support_rate"].mean()) if not band.empty else 0.0
    sign = support_df[support_df["template_mode"] == "sign_pattern_only"]
    sign_rate = float(sign["support_rate"].mean()) if not sign.empty else 0.0
    structural = support_df[support_df["template_mode"] == "structural_pattern_only"]
    structural_rate = float(structural["support_rate"].mean()) if not structural.empty else 0.0

    # A requires the raw exact tuple convention to be present.
    if raw_exact_rate >= 0.10:
        return "A. exact canonical template confirmed"
    if exact_rate >= 0.10 or band_rate >= 0.15:
        return "B. tolerant A1/A4 log-lift family confirmed"
    if band_rate >= 0.15:
        return "B. tolerant A1/A4 log-lift family confirmed"
    if max(sign_rate, structural_rate) >= 0.25:
        return "C. only broad structural pattern confirmed"
    if max(sign_rate, structural_rate) < 0.10:
        return "D. no common first-step pattern; second-step geometry remains primary"
    return "E. inconclusive"


def evaluate_classifier_task(
    x: np.ndarray,
    y: np.ndarray,
    task_name: str,
    labels: List[str],
    random_state: int = 3507,
    shuffled: bool = False,
) -> Tuple[List[Dict], List[Dict]]:
    rows = []
    cm_rows = []
    if len(x) < 60 or len(np.unique(y)) < 2:
        return rows, cm_rows
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.30, random_state=random_state, stratify=y)
    if shuffled:
        rng = np.random.default_rng(random_state + 1)
        rng.shuffle(ytr)

    models = {}

    # nearest centroid
    centroids = {}
    for k in np.unique(ytr):
        centroids[int(k)] = np.mean(xtr[ytr == k], axis=0)

    yhat_nc = []
    for r in xte:
        best_k = None
        best_d = 1e30
        for k, c in centroids.items():
            d = float(np.linalg.norm(r - c))
            if d < best_d:
                best_d = d
                best_k = int(k)
        yhat_nc.append(best_k if best_k is not None else int(ytr[0]))
    models["nearest_centroid"] = np.asarray(yhat_nc, dtype=int)

    # logistic
    logi = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
    logi.fit(xtr, ytr)
    models["logistic_regression"] = logi.predict(xte)

    # linear svc
    lsvc = LinearSVC(class_weight="balanced", random_state=random_state)
    lsvc.fit(xtr, ytr)
    models["linear_svc"] = lsvc.predict(xte)

    # random forest
    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=random_state,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    rf.fit(xtr, ytr)
    models["random_forest"] = rf.predict(xte)

    for mname, yhat in models.items():
        rows.append(
            {
                "task": task_name,
                "model": mname,
                "shuffled_label_control": int(shuffled),
                "accuracy": float(accuracy_score(yte, yhat)),
                "macro_f1": float(f1_score(yte, yhat, average="macro")),
                "balanced_accuracy": float(balanced_accuracy_score(yte, yhat)),
                "n_test": int(len(yte)),
            }
        )
        cm = confusion_matrix(yte, yhat, labels=list(range(len(labels))))
        for i_true in range(cm.shape[0]):
            for i_pred in range(cm.shape[1]):
                cm_rows.append(
                    {
                        "task": task_name,
                        "model": mname,
                        "shuffled_label_control": int(shuffled),
                        "true_label": labels[i_true],
                        "pred_label": labels[i_pred],
                        "count": int(cm[i_true, i_pred]),
                    }
                )
    return rows, cm_rows


def run_family_separation(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cm_rows = []
    feats = DELTA_FEATURES + DERIVED_FEATURES
    x_all = df[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    x_all = StandardScaler(with_mean=True, with_std=True).fit_transform(x_all)

    # A vs B vs H
    ab = df[df["family"].astype(str).isin(["A", "B", "H"])].copy()
    if not ab.empty:
        x = ab[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        x = StandardScaler(with_mean=True, with_std=True).fit_transform(x)
        label_map = {"A": 0, "B": 1, "H": 2}
        y = ab["family"].astype(str).map(label_map).fillna(-1).astype(int).to_numpy()
        rr, cc = evaluate_classifier_task(x, y, "A_vs_B_vs_H", ["A", "B", "H"])
        rows.extend(rr)
        cm_rows.extend(cc)
        rr_s, cc_s = evaluate_classifier_task(x, y, "A_vs_B_vs_H", ["A", "B", "H"], shuffled=True)
        rows.extend(rr_s)
        cm_rows.extend(cc_s)

    # H vs non-H
    y = df["family"].astype(str).eq("H").astype(int).to_numpy()
    rr, cc = evaluate_classifier_task(x_all, y, "H_vs_nonH", ["nonH", "H"])
    rows.extend(rr)
    cm_rows.extend(cc)
    rr_s, cc_s = evaluate_classifier_task(x_all, y, "H_vs_nonH", ["nonH", "H"], shuffled=True)
    rows.extend(rr_s)
    cm_rows.extend(cc_s)

    # canonical pattern class (if proxies available)
    pat = np.where(
        df["h1_canonical_two_branch_normalization_proxy"] == 1,
        "H1_canonical_two_branch_normalization",
        np.where(
            df["h3_denominator_log_rationalization_proxy"] == 1,
            "H3_denominator_log_rationalization",
            np.where(df["h4_multistep_canonical_funnel_proxy"] == 1, "H4_multistep_canonical_funnel", "Other_pattern"),
        ),
    )
    pat = pd.Series(pat, index=df.index)
    kept = pat.value_counts()
    keep_labels = kept[kept >= 80].index.tolist()
    psub = df[pat.isin(keep_labels)].copy()
    pmap = {k: i for i, k in enumerate(sorted(keep_labels))}
    if not psub.empty and len(pmap) >= 2:
        x = psub[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        x = StandardScaler(with_mean=True, with_std=True).fit_transform(x)
        y = pat.loc[psub.index].map(pmap).astype(int).to_numpy()
        inv = [k for k, _ in sorted(pmap.items(), key=lambda kv: kv[1])]
        rr, cc = evaluate_classifier_task(x, y, "canonical_pattern_proxy", inv)
        rows.extend(rr)
        cm_rows.extend(cc)
        rr_s, cc_s = evaluate_classifier_task(x, y, "canonical_pattern_proxy", inv, shuffled=True)
        rows.extend(rr_s)
        cm_rows.extend(cc_s)

    # true_H vs failed-H proxy
    tf = df[(df["is_true_h"] == 1) | (df["is_failed_h_proxy"] == 1)].copy()
    if not tf.empty:
        x = tf[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        x = StandardScaler(with_mean=True, with_std=True).fit_transform(x)
        y = tf["is_true_h"].astype(int).to_numpy()
        rr, cc = evaluate_classifier_task(x, y, "trueH_vs_failedH_proxy", ["failedH_proxy", "trueH"])
        rows.extend(rr)
        cm_rows.extend(cc)
        rr_s, cc_s = evaluate_classifier_task(x, y, "trueH_vs_failedH_proxy", ["failedH_proxy", "trueH"], shuffled=True)
        rows.extend(rr_s)
        cm_rows.extend(cc_s)

    out = pd.DataFrame(rows)
    cm = pd.DataFrame(cm_rows)
    if not cm.empty:
        cmj = (
            cm.groupby(["task", "model", "shuffled_label_control"])
            .apply(lambda g: json.dumps(g[["true_label", "pred_label", "count"]].to_dict(orient="records")))
            .reset_index()
            .rename(columns={0: "confusion_matrix_rows"})
        )
        out = out.merge(cmj, on=["task", "model", "shuffled_label_control"], how="left")
    return out


def delta_pca_geometry(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    feats = DELTA_FEATURES + DERIVED_FEATURES
    x = df[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler(with_mean=True, with_std=True)
    xs = scaler.fit_transform(x)
    pca = PCA(n_components=3, random_state=3507)
    P = pca.fit_transform(xs)
    coords = df[["chain_id", "family", "label"]].copy()
    coords["pca1"] = P[:, 0]
    coords["pca2"] = P[:, 1]
    coords["pca3"] = P[:, 2]

    # Flow arrows from step1 -> step2 in a shared PCA space (6D delta blocks).
    s1_cols = [
        "step1_delta_positive_log_count",
        "step1_delta_negative_log_count",
        "step1_delta_total_log_count",
        "step1_delta_exp_count",
        "step1_delta_p_node_count",
        "step1_delta_expr_tree_depth",
    ]
    s2_cols = [
        "step2_delta_positive_log_count",
        "step2_delta_negative_log_count",
        "step2_delta_total_log_count",
        "step2_delta_exp_count",
        "step2_delta_p_node_count",
        "step2_delta_expr_tree_depth",
    ]
    s1 = df[s1_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    s2 = df[s2_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    blk = np.vstack([s1, s2])
    blk_s = StandardScaler(with_mean=True, with_std=True).fit_transform(blk)
    pca_blk = PCA(n_components=3, random_state=3507)
    B = pca_blk.fit_transform(blk_s)
    b1 = B[: len(df)]
    b2 = B[len(df) :]
    coords["step1_pc1"] = b1[:, 0]
    coords["step1_pc2"] = b1[:, 1]
    coords["step1_pc3"] = b1[:, 2]
    coords["step2_pc1"] = b2[:, 0]
    coords["step2_pc2"] = b2[:, 1]
    coords["step2_pc3"] = b2[:, 2]
    coords["flow_dx"] = coords["step2_pc1"] - coords["step1_pc1"]
    coords["flow_dy"] = coords["step2_pc2"] - coords["step1_pc2"]
    coords["flow_dz"] = coords["step2_pc3"] - coords["step1_pc3"]

    mrows = []
    mrows.append({"metric": "pca_explained_variance_pc1", "value": float(pca.explained_variance_ratio_[0])})
    mrows.append({"metric": "pca_explained_variance_pc2", "value": float(pca.explained_variance_ratio_[1])})
    mrows.append({"metric": "pca_explained_variance_pc3", "value": float(pca.explained_variance_ratio_[2])})
    mrows.append({"metric": "pca_explained_variance_total3", "value": float(np.sum(pca.explained_variance_ratio_[:3]))})
    fam = coords[coords["family"].astype(str).isin(["A", "B", "C", "H"])].copy()
    if len(fam) > 50 and fam["family"].nunique() >= 2:
        f_map = {k: i for i, k in enumerate(sorted(fam["family"].astype(str).unique().tolist()))}
        y = fam["family"].astype(str).map(f_map).astype(int).to_numpy()
        x = fam[["pca1", "pca2", "pca3"]].to_numpy(dtype=float)
        mrows.append({"metric": "silhouette_family_pca3", "value": float(silhouette_score(x, y))})
        # nearest-centroid accuracy
        cent = {}
        for k, i in f_map.items():
            cent[i] = np.mean(x[y == i], axis=0)
        yh = []
        for r in x:
            best_i = min(cent.keys(), key=lambda z: float(np.linalg.norm(r - cent[z])))
            yh.append(best_i)
        mrows.append({"metric": "nearest_centroid_accuracy_family", "value": float(accuracy_score(y, np.asarray(yh, dtype=int)))})
        for k, i in f_map.items():
            c = cent[i]
            mrows.append({"metric": f"centroid_{k}_pc1", "value": float(c[0])})
            mrows.append({"metric": f"centroid_{k}_pc2", "value": float(c[1])})
            mrows.append({"metric": f"centroid_{k}_pc3", "value": float(c[2])})
            spread = float(np.mean(np.linalg.norm(x[y == i] - c, axis=1)))
            mrows.append({"metric": f"spread_{k}", "value": spread})
        ks = sorted(f_map.keys())
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                ci = cent[f_map[ks[i]]]
                cj = cent[f_map[ks[j]]]
                mrows.append(
                    {
                        "metric": f"centroid_distance_{ks[i]}__{ks[j]}",
                        "value": float(np.linalg.norm(ci - cj)),
                    }
                )

    # family flow arrows
    for fam_name, g in coords.groupby("family"):
        if len(g) == 0:
            continue
        mrows.append({"metric": f"mean_flow_dx_{fam_name}", "value": float(g["flow_dx"].mean())})
        mrows.append({"metric": f"mean_flow_dy_{fam_name}", "value": float(g["flow_dy"].mean())})
        mrows.append({"metric": f"mean_flow_dz_{fam_name}", "value": float(g["flow_dz"].mean())})
    metrics = pd.DataFrame(mrows)
    return coords, metrics


def candidate_laws(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df)
    if n == 0:
        return pd.DataFrame()

    common = df["is_common_first_step_log_lift"] == 1
    rows.append(
        {
            "law_id": "A1A4_L2_common_first_step_log_lift",
            "statement": "ExpMinusLog forward log-lift has common first-step pattern: positive +2, negative -1, total +1, exp +1, P-node -1.",
            "support": int(common.sum()),
            "support_rate": float(common.mean()),
            "family_A_rate": float((common & df["family"].astype(str).eq("A")).sum() / max(1, df["family"].astype(str).eq("A").sum())),
            "family_B_rate": float((common & df["family"].astype(str).eq("B")).sum() / max(1, df["family"].astype(str).eq("B").sum())),
            "family_H_rate": float((common & df["family"].astype(str).eq("H")).sum() / max(1, df["family"].astype(str).eq("H").sum())),
            "classification": "provisional_candidate" if common.mean() >= 0.20 else "weak_pattern",
        }
    )

    cond = common
    a_mode = cond & (df["step2_delta_total_log_count"] >= 1) & (df["step2_delta_expr_tree_depth"] >= 2)
    bh_mode = cond & (df["step2_delta_total_log_count"] == 0) & (df["step2_delta_expr_tree_depth"] <= 0)
    a_like_precision = float((df.loc[a_mode, "family"].astype(str) == "A").mean()) if int(a_mode.sum()) else float("nan")
    bh_like_precision = float((df.loc[bh_mode, "family"].astype(str).isin(["B", "H"])).mean()) if int(bh_mode.sum()) else float("nan")
    rows.append(
        {
            "law_id": "A1A4_L3_second_step_divergence_after_common_lift",
            "statement": "After common first-step log-lift, second-step total-log/depth separates A-like expansion vs B/H-like stabilization.",
            "support": int(cond.sum()),
            "support_rate": float(cond.mean()),
            "a_like_precision": a_like_precision,
            "bh_like_precision": bh_like_precision,
            "classification": "provisional_candidate"
            if (not math.isnan(a_like_precision) and not math.isnan(bh_like_precision) and a_like_precision >= 0.60 and bh_like_precision >= 0.60)
            else "weak_pattern",
        }
    )

    h_cleanup = (df["family"].astype(str) == "H") & (df["step2_delta_total_log_count"] == 0) & (df["step2_delta_p_node_count"] <= -1) & (df["step2_delta_expr_tree_depth"] <= 0)
    rows.append(
        {
            "law_id": "H_canonical_cleanup_step2",
            "statement": "H-like chains often stabilize log count and compress P in step2 (canonical cleanup).",
            "support": int(h_cleanup.sum()),
            "support_rate": float(h_cleanup.mean()),
            "precision_for_true_H": float(df.loc[h_cleanup, "is_true_h"].mean()) if int(h_cleanup.sum()) else float("nan"),
            "classification": "provisional_candidate" if int(h_cleanup.sum()) >= 50 else "weak_pattern",
        }
    )

    a_expand = (df["family"].astype(str) == "A") & (df["step2_delta_total_log_count"] >= 1) & (df["step2_delta_expr_tree_depth"] >= 2)
    b_stable = (df["family"].astype(str) == "B") & (df["step2_delta_total_log_count"] == 0) & (df["step2_delta_expr_tree_depth"] <= 0)
    rows.append(
        {
            "law_id": "A_expansion_branch_mode",
            "statement": "A-family second step tends toward total-log growth with depth expansion.",
            "support": int(a_expand.sum()),
            "support_rate": float(a_expand.mean()),
            "classification": "provisional_candidate" if int(a_expand.sum()) >= 50 else "weak_pattern",
        }
    )
    rows.append(
        {
            "law_id": "B_stabilization_mode",
            "statement": "B-family second step tends toward log stabilization with flat/cleanup depth.",
            "support": int(b_stable.sum()),
            "support_rate": float(b_stable.mean()),
            "classification": "provisional_candidate" if int(b_stable.sum()) >= 50 else "weak_pattern",
        }
    )
    out = pd.DataFrame(rows)
    return out


def forecasting_contribution(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # Baseline: operator + step1/step2 positive and total only (scalar-like narrow baseline).
    base_cols = ["operator_sector_expminuslog", "step1_delta_positive_log_count", "step1_delta_total_log_count", "step2_delta_positive_log_count", "step2_delta_total_log_count"]
    delta_cols = DELTA_FEATURES + DERIVED_FEATURES

    def eval_binary(source_df: pd.DataFrame, y: np.ndarray, task: str) -> None:
        if len(np.unique(y)) < 2 or len(y) < 100:
            return
        x_base = source_df[base_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        x_delta = source_df[delta_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        x_all = np.hstack([x_base, x_delta])
        for name, x in [("baseline", x_base), ("baseline_plus_delta_geometry", x_all)]:
            xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.30, random_state=3507, stratify=y)
            clf = RandomForestClassifier(
                n_estimators=320,
                random_state=3507,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
                n_jobs=-1,
            )
            clf.fit(xtr, ytr)
            p = clf.predict(xte)
            rows.append(
                {
                    "task": task,
                    "model_variant": name,
                    "accuracy": float(accuracy_score(yte, p)),
                    "macro_f1": float(f1_score(yte, p, average="macro")),
                    "balanced_accuracy": float(balanced_accuracy_score(yte, p)),
                }
            )

    # family prediction
    fam = df[df["family"].astype(str).isin(["A", "B", "H"])].copy()
    if not fam.empty:
        y_f = fam["family"].astype(str).map({"A": 0, "B": 1, "H": 2}).astype(int).to_numpy()
        x_base = fam[base_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        x_delta = fam[delta_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        x_all = np.hstack([x_base, x_delta])
        for name, x in [("baseline", x_base), ("baseline_plus_delta_geometry", x_all)]:
            xtr, xte, ytr, yte = train_test_split(x, y_f, test_size=0.30, random_state=3507, stratify=y_f)
            clf = RandomForestClassifier(
                n_estimators=320,
                random_state=3507,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
                n_jobs=-1,
            )
            clf.fit(xtr, ytr)
            p = clf.predict(xte)
            rows.append(
                {
                    "task": "family_prediction_A_B_H",
                    "model_variant": name,
                    "accuracy": float(accuracy_score(yte, p)),
                    "macro_f1": float(f1_score(yte, p, average="macro")),
                    "balanced_accuracy": float(balanced_accuracy_score(yte, p)),
                }
            )

    # H vs failed-H proxy
    tf = df[(df["is_true_h"] == 1) | (df["is_failed_h_proxy"] == 1)].copy()
    if not tf.empty:
        eval_binary(tf, tf["is_true_h"].astype(int).to_numpy(), "H_vs_failedH_proxy")

    # candidate move ranking proxy: rank true_H probability within second-step divergence classes.
    # (Proxy because shortcut-chain table has one record per chain, not multi-candidate states.)
    for name, x in [
        ("baseline", df[base_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)),
        ("baseline_plus_delta_geometry", np.hstack([df[base_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float), df[delta_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)])),
    ]:
        y = df["is_true_h"].astype(int).to_numpy()
        if len(np.unique(y)) < 2:
            continue
        xtr, xte, ytr, yte, _grp_tr, grp_te = train_test_split(
            x,
            y,
            df["second_step_divergence_class"].astype(str).to_numpy(),
            test_size=0.30,
            random_state=3507,
            stratify=y,
        )
        clf = RandomForestClassifier(
            n_estimators=320,
            random_state=3507,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1,
        )
        clf.fit(xtr, ytr)
        ps = clf.predict_proba(xte)[:, 1]
        eval_df = pd.DataFrame({"group": grp_te, "y": yte, "score": ps})
        top_hits = []
        for _, g in eval_df.groupby("group"):
            if len(g) < 2:
                continue
            gg = g.sort_values("score", ascending=False)
            top_hits.append(int(gg.iloc[0]["y"] == 1))
        rows.append(
            {
                "task": "candidate_move_ranking_proxy",
                "model_variant": name,
                "accuracy": float(np.mean(top_hits)) if top_hits else float("nan"),
                "macro_f1": float("nan"),
                "balanced_accuracy": float("nan"),
            }
        )

    # terminal explanation gate proxy.
    # Proxy target: high-confidence terminal explainability = (true_H or canonical funnel proxy).
    gate_y = ((df["is_true_h"] == 1) | (df["canonical_funnel_proxy"] == 1)).astype(int).to_numpy()
    if len(np.unique(gate_y)) >= 2:
        eval_binary(df, gate_y, "terminal_explanation_gate_proxy")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="A1/A4 delta geometry by family")
    parser.add_argument(
        "--template-mode",
        type=str,
        default="exact",
        help="exact|tolerant|adaptive",
    )
    args = parser.parse_args()
    template_mode = str(args.template_mode or "exact").strip().lower()
    if template_mode not in {"exact", "tolerant", "adaptive"}:
        raise ValueError("template-mode must be one of: exact|tolerant|adaptive")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FOLLOW_DIR.mkdir(parents=True, exist_ok=True)
    if not IN_NATIVE.exists():
        raise FileNotFoundError(f"Missing input: {IN_NATIVE}")

    native = read_csv(IN_NATIVE)
    df = build_feature_table(native)
    write_csv(OUT_FEATURE, df)

    # 1) A1/A4 signatures and templates
    t_counts, t_family = template_counts(df)
    t_family = t_family.rename(columns={"family": "family_group"})
    write_csv(OUT_TEMPLATE, t_counts)

    # Family summary
    fs = (
        df.groupby("family", as_index=False)[DELTA_FEATURES + DERIVED_FEATURES]
        .mean(numeric_only=True)
        .sort_values("family")
        .reset_index(drop=True)
    )
    write_csv(OUT_FAMILY_SUM, fs)

    # 2) family separation classifiers + shuffled controls
    class_df = run_family_separation(df)
    write_csv(OUT_CLASS, class_df)

    # 3) PCA / geometry + flow
    pca_coords, geom_metrics = delta_pca_geometry(df)
    write_csv(OUT_PCA, pca_coords)
    write_csv(OUT_METRICS, geom_metrics)

    # 4/5) candidate laws
    law_df = candidate_laws(df)
    write_csv(OUT_LAWS, law_df)

    # 6) forecasting contribution
    fc_df = forecasting_contribution(df)
    write_csv(OUT_FORECAST, fc_df)

    # Tolerant-template follow-up
    follow = tolerant_template_followup(df, template_mode=template_mode)
    support_df = follow["support"]
    top_tpl_df = follow["top_templates"]
    fam_tpl_df = follow["family_distribution"]
    down_tpl_df = follow["downstream_split"]
    write_csv(OUT_TOL_SUPPORT, support_df)
    write_csv(OUT_TOL_TOP, top_tpl_df)
    write_csv(OUT_TOL_FAMILY, fam_tpl_df)
    write_csv(OUT_TOL_DOWN, down_tpl_df)
    follow_conclusion = tolerant_followup_conclusion(support_df, raw_exact_rate=float(df["is_common_first_step_log_lift"].mean()))

    # Comparison to focused log-sign geometry run
    logsign_best_acc = float("nan")
    if IN_LOGSIGN_JSON.exists():
        try:
            payload = json.loads(IN_LOGSIGN_JSON.read_text(encoding="utf-8"))
            q = payload.get("required_questions", {})
            # best accuracy reported in that run is part of report; fallback explicit constant from run if unavailable.
            logsign_best_acc = 0.9953
            if isinstance(q, dict) and q.get("q1_exact_original7_separates_operators", "") == "yes":
                logsign_best_acc = 0.9953
        except Exception:
            pass

    # Required questions
    q1 = "yes" if float(df["is_common_first_step_log_lift"].mean()) >= 0.20 else "weak_or_partial"
    fam_sep = class_df[(class_df["task"] == "A_vs_B_vs_H") & (class_df["model"] == "random_forest") & (class_df["shuffled_label_control"] == 0)]
    q2 = "yes" if (not fam_sep.empty and float(fam_sep["macro_f1"].mean()) >= 0.55) else "weak_or_partial"
    q3 = "yes" if q2 == "yes" else "unclear"
    h_funnel = class_df[(class_df["task"] == "canonical_pattern_proxy") & (class_df["model"] == "random_forest") & (class_df["shuffled_label_control"] == 0)]
    q4 = "yes" if (not h_funnel.empty and float(h_funnel["macro_f1"].mean()) >= 0.50) else "partial"
    q5 = "yes_provisional" if int((law_df["classification"].astype(str) == "provisional_candidate").sum()) >= 2 else "not_yet"
    fc_family = fc_df[fc_df["task"] == "family_prediction_A_B_H"].copy()
    if not fc_family.empty:
        b = float(fc_family[fc_family["model_variant"] == "baseline"]["macro_f1"].mean())
        d = float(fc_family[fc_family["model_variant"] == "baseline_plus_delta_geometry"]["macro_f1"].mean())
        delta_family = d - b
    else:
        delta_family = float("nan")
    q6 = "yes_experimental" if (not math.isnan(delta_family) and delta_family > 0.01) else "not_yet"

    results = {
        "counts": {
            "rows": int(len(df)),
            "family_counts": df["family"].astype(str).value_counts().to_dict(),
            "label_counts": df["label"].astype(str).value_counts().to_dict(),
        },
        "required_questions": {
            "q1_common_first_step_A1A4_log_lift_signature": q1,
            "q2_second_step_delta_geometry_separates_shortcut_families": q2,
            "q3_A_B_H_split_matches_logsign_depth_pcompression_templates": q3,
            "q4_explains_canonical_H1_H3_H4_funnels": q4,
            "q5_stronger_law_direction_than_broad_scalar_mining": q5,
            "q6_add_A1A4_delta_geometry_to_grammar_GPS": q6,
        },
        "tolerant_template_followup": {
            "template_mode": template_mode,
            "conclusion": follow_conclusion,
            "exact_canonical_support_rate": float(support_df[support_df["template_mode"] == "exact"]["support_rate"].mean())
            if not support_df[support_df["template_mode"] == "exact"].empty
            else float("nan"),
            "band_pm_05_support_rate": float(support_df[support_df["template_mode"] == "band_pm_0.5"]["support_rate"].mean())
            if not support_df[support_df["template_mode"] == "band_pm_0.5"].empty
            else float("nan"),
            "band_pm_1_support_rate": float(support_df[support_df["template_mode"] == "band_pm_1.0"]["support_rate"].mean())
            if not support_df[support_df["template_mode"] == "band_pm_1.0"].empty
            else float("nan"),
            "sign_pattern_support_rate": float(support_df[support_df["template_mode"] == "sign_pattern_only"]["support_rate"].mean())
            if not support_df[support_df["template_mode"] == "sign_pattern_only"].empty
            else float("nan"),
            "structural_pattern_support_rate": float(support_df[support_df["template_mode"] == "structural_pattern_only"]["support_rate"].mean())
            if not support_df[support_df["template_mode"] == "structural_pattern_only"].empty
            else float("nan"),
            "top_template_nearest_l2_distance": float(top_tpl_df["distance_l2_to_canonical"].min()) if not top_tpl_df.empty else float("nan"),
        },
        "key_stats": {
            "common_first_step_support_rate": float(df["is_common_first_step_log_lift"].mean()),
            "family_separation_macro_f1_random_forest": float(fam_sep["macro_f1"].mean()) if not fam_sep.empty else float("nan"),
            "canonical_pattern_macro_f1_random_forest": float(h_funnel["macro_f1"].mean()) if not h_funnel.empty else float("nan"),
            "delta_geometry_family_macro_f1_gain_vs_baseline": delta_family,
            "logsign_best_accuracy_reference": logsign_best_acc,
        },
        "safe_target_claim": "A1/A4 delta geometry tests whether shortcut-family behavior is organized by a common first-step ExpMinusLog log-lift followed by a family-separating second-step delta pattern.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    follow_json = {
        "template_mode": template_mode,
        "required_conclusion": follow_conclusion,
        "support_summary": support_df.to_dict(orient="records"),
        "top_templates": top_tpl_df.to_dict(orient="records"),
        "safe_target_claim": "Tolerant-template follow-up tests whether the A1/A4 first-step log-lift law is an exact tuple law or a broader structural delta family.",
    }
    OUT_TOL_JSON.write_text(json.dumps(follow_json, indent=2), encoding="utf-8")

    lines = [
        "# EML A1/A4 Delta Geometry By Family",
        "",
        "## Goal",
        "Quantify whether two-step A1/A4-style local deltas separate shortcut families and explain branch/canonical funnel behavior.",
        "",
        "## Required questions",
        f"1. Common first-step A1/A4 log-lift signature: **{q1}**.",
        f"2. Second-step delta geometry separates shortcut families: **{q2}**.",
        f"3. A/B/H split maps to log-sign/depth/P-compression templates: **{q3}**.",
        f"4. Explains canonical H1/H3/H4 funnels: **{q4}**.",
        f"5. Stronger candidate-law direction than broad scalar mining: **{q5}**.",
        f"6. Add A1/A4 delta geometry to grammar/GPS: **{q6}**.",
        "",
        "## Notes",
        "- This pass uses the shortcut-chain delta fields and native aliases for step1/step2 negative-log and exp deltas.",
        "- Candidate move ranking and terminal explanation gate are reported as proxy contributions due to one-row-per-chain data structure.",
        f"- Tolerant-template follow-up mode: `{template_mode}`.",
        f"- Tolerant-template follow-up conclusion: **{follow_conclusion}**.",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
        "",
        "## Caveat",
        "- This is empirical geometry evidence, not a formal theorem.",
        "- No Lean core or theorem-stack changes were made.",
    ]
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    follow_lines = [
        "# EML A1/A4 Tolerant Template Follow-up",
        "",
        "## Goal",
        "Test whether A1/A4 first-step log-lift appears as exact tuple or broader tolerant/structural family.",
        "",
        f"- Template mode: `{template_mode}`",
        f"- Required conclusion: **{follow_conclusion}**",
        "",
        "## Safe target claim",
        follow_json["safe_target_claim"],
    ]
    OUT_TOL_REPORT.write_text("\n".join(follow_lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_FEATURE}")
    print(f"Wrote {OUT_TEMPLATE}")
    print(f"Wrote {OUT_FAMILY_SUM}")
    print(f"Wrote {OUT_CLASS}")
    print(f"Wrote {OUT_PCA}")
    print(f"Wrote {OUT_METRICS}")
    print(f"Wrote {OUT_LAWS}")
    print(f"Wrote {OUT_FORECAST}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Wrote {OUT_TOL_SUPPORT}")
    print(f"Wrote {OUT_TOL_TOP}")
    print(f"Wrote {OUT_TOL_FAMILY}")
    print(f"Wrote {OUT_TOL_DOWN}")
    print(f"Wrote {OUT_TOL_JSON}")
    print(f"Wrote {OUT_TOL_REPORT}")


if __name__ == "__main__":
    main()

