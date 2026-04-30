import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit


IN_NATIVE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
IN_A1A4 = Path("phase3_outputs") / "a1a4_delta_geometry_by_family" / "a1a4_delta_feature_table.csv"
IN_PREV_MULTI = (
    Path("phase3_outputs")
    / "step2_depth_forecast_from_parent"
    / "step2_depth_forecast_scores.csv"
)
IN_PREV_H = (
    Path("phase3_outputs")
    / "h_mode_prechild_forecast"
    / "h_mode_forecast_scores.csv"
)
IN_GATE = (
    Path("phase3_outputs")
    / "terminal_explanation_precision_gate"
    / "terminal_explanation_gate_features.csv"
)

OUT_DIR = Path("phase3_outputs") / "rewrite_site_context_forecast"
OUT_SITE = OUT_DIR / "rewrite_site_context_features.csv"
OUT_OPP = OUT_DIR / "rewrite_site_candidate_opportunities.csv"
OUT_DEPTH_SCORES = OUT_DIR / "rewrite_site_depth_mode_scores.csv"
OUT_H_SCORES = OUT_DIR / "rewrite_site_h_mode_scores.csv"
OUT_CM = OUT_DIR / "rewrite_site_depth_mode_confusion_matrix.csv"
OUT_IMPORT = OUT_DIR / "rewrite_site_feature_importance.csv"
OUT_RULES = OUT_DIR / "rewrite_site_rule_candidates.csv"
OUT_EX = OUT_DIR / "rewrite_site_forecast_examples.csv"
OUT_JSON = OUT_DIR / "rewrite_site_context_forecast_results.json"
OUT_MD = OUT_DIR / "EML_REWRITE_SITE_CONTEXT_FORECAST_REPORT.md"


TARGET_COL = "step2_delta_expr_tree_depth"
MODE_LABEL = "step2_depth_mode"
H_LABEL = "H_mode"
MODES = [-1, 0, 1, 2]
MODE_NAME = {-1: "H", 0: "B", 1: "C", 2: "A"}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
    else:
        df.to_csv(path, index=False)


def ece_multiclass(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf < hi) if i < n_bins - 1 else (conf >= lo) & (conf <= hi)
        if not np.any(m):
            continue
        ece += float(np.mean(m)) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)


def ece_binary(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    pred = (p >= 0.5).astype(int)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        if not np.any(m):
            continue
        ece += float(np.mean(m)) * abs(float(np.mean(acc[m])) - float(np.mean(p[m])))
    return float(ece)


def strict_no_child_cols(cols: Sequence[str]) -> List[str]:
    keep = []
    block_exact = {TARGET_COL, MODE_LABEL, H_LABEL, "family", "operator", "label", "depth_change_class", "second_step_divergence_class"}
    for c in cols:
        if c in block_exact:
            continue
        low = c.lower()
        if (
            "step2" in low
            or low.startswith("i2c_")
            or "two_step" in low
            or "second_step" in low
            or low.startswith("is_")
            or "family" in low
            or "target" in low
            or "outcome" in low
        ):
            continue
        keep.append(c)
    return keep


def build_site_proxy_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # rewrite-site local subtree proxy features from intermediate state
    d["site_local_depth"] = pd.to_numeric(d.get("intermediate_max_depth", np.nan), errors="coerce")
    d["site_local_subtree_size"] = pd.to_numeric(d.get("intermediate_p_node_count", np.nan), errors="coerce")
    d["site_parent_subtree_size"] = pd.to_numeric(d.get("parent_p_node_count", np.nan), errors="coerce")
    d["site_local_branch_imbalance"] = pd.to_numeric(d.get("intermediate_branch_size_imbalance", np.nan), errors="coerce")
    d["site_local_exp_count"] = pd.to_numeric(d.get("intermediate_exp_count", np.nan), errors="coerce")
    d["site_local_log_count"] = pd.to_numeric(d.get("intermediate_total_log_count", np.nan), errors="coerce")
    d["site_local_p_count"] = pd.to_numeric(d.get("intermediate_p_node_count", np.nan), errors="coerce")
    d["site_local_negative_log_count"] = pd.to_numeric(d.get("intermediate_negative_log_count", np.nan), errors="coerce")
    d["site_local_positive_log_count"] = pd.to_numeric(d.get("intermediate_positive_log_count", np.nan), errors="coerce")
    d["site_local_exp_log_alternation"] = pd.to_numeric(d.get("intermediate_exp_log_towers", np.nan), errors="coerce")
    d["site_local_denominator_log_flag"] = (pd.to_numeric(d.get("intermediate_denominator_log_structures", 0), errors="coerce").fillna(0) > 0).astype(int)
    d["site_local_product_head_flag"] = (pd.to_numeric(d.get("intermediate_product_head_compression_opportunity", 0), errors="coerce").fillna(0) > 0).astype(int)

    # context path proxy features
    d["context_path_length_proxy"] = pd.to_numeric(d.get("intermediate_max_depth", np.nan), errors="coerce")
    d["context_p_ancestors_proxy"] = pd.to_numeric(d.get("intermediate_depth_hist_0", np.nan), errors="coerce")
    d["context_exp_ancestors_proxy"] = pd.to_numeric(d.get("intermediate_exp_count", np.nan), errors="coerce")
    d["context_log_ancestors_proxy"] = pd.to_numeric(d.get("intermediate_total_log_count", np.nan), errors="coerce")
    d["context_inside_denominator_like"] = (pd.to_numeric(d.get("intermediate_denominator_log_structures", 0), errors="coerce").fillna(0) > 0).astype(int)
    d["context_inside_negative_log_like"] = (pd.to_numeric(d.get("intermediate_negative_log_count", 0), errors="coerce").fillna(0) > 0).astype(int)
    d["context_left_right_unknown_flag"] = 0  # explicit placeholder since side indicator unavailable

    # local delta opportunity proxy features from parent->intermediate deltas / step1
    d["opp_candidate_depth_delta_proxy"] = pd.to_numeric(d.get("step1_delta_expr_tree_depth", np.nan), errors="coerce")
    d["opp_local_log_delta_proxy"] = pd.to_numeric(d.get("step1_delta_total_log_count", np.nan), errors="coerce")
    d["opp_local_pnode_delta_proxy"] = pd.to_numeric(d.get("step1_delta_p_node_count", np.nan), errors="coerce")
    d["opp_local_branch_imbalance_delta_proxy"] = pd.to_numeric(d.get("p2i_delta_branch_size_imbalance", np.nan), errors="coerce")
    d["opp_visibility_proxy"] = pd.to_numeric(d.get("p2i_delta_branch_symmetry", np.nan), errors="coerce")

    # candidate availability proxies for A/B/C/H modes from intermediate geometry
    depth_proxy = pd.to_numeric(d["opp_candidate_depth_delta_proxy"], errors="coerce").fillna(0.0)
    sym = pd.to_numeric(d.get("intermediate_branch_symmetry", 0), errors="coerce").fillna(0.0)
    imb = pd.to_numeric(d.get("intermediate_branch_size_imbalance", 0), errors="coerce").fillna(0.0)
    denom = pd.to_numeric(d.get("intermediate_denominator_log_structures", 0), errors="coerce").fillna(0.0)
    expc = pd.to_numeric(d.get("intermediate_exp_count", 0), errors="coerce").fillna(0.0)
    logc = pd.to_numeric(d.get("intermediate_total_log_count", 0), errors="coerce").fillna(0.0)

    # score proxies (not using child label)
    d["mode_score_H"] = (1.0 - sym) + 0.03 * imb + 0.25 * denom - 0.20 * depth_proxy
    d["mode_score_B"] = -np.abs(depth_proxy - 0.0) + 0.10 * sym - 0.01 * np.abs(imb)
    d["mode_score_C"] = -np.abs(depth_proxy - 1.0) + 0.10 * expc + 0.05 * logc
    d["mode_score_A"] = -np.abs(depth_proxy - 2.0) + 0.12 * expc - 0.03 * denom

    # chosen-vs-alternative proxy features
    scores = d[["mode_score_H", "mode_score_B", "mode_score_C", "mode_score_A"]].to_numpy(dtype=float)
    sort_idx = np.argsort(-scores, axis=1)
    top1 = scores[np.arange(len(d)), sort_idx[:, 0]]
    top2 = scores[np.arange(len(d)), sort_idx[:, 1]]
    d["chosen_margin_top1_top2"] = top1 - top2
    d["h_mode_candidate_existed_proxy"] = (d["mode_score_H"] >= np.maximum.reduce([d["mode_score_B"], d["mode_score_C"], d["mode_score_A"]]) - 0.10).astype(int)
    d["abc_candidate_existed_proxy"] = (
        ((d["mode_score_B"] >= d["mode_score_H"] - 0.10) | (d["mode_score_C"] >= d["mode_score_H"] - 0.10) | (d["mode_score_A"] >= d["mode_score_H"] - 0.10))
    ).astype(int)

    return d


def evaluate_multiclass(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    seed: int = 3507,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    use = [c for c in feature_cols if c in df.columns]
    d = df.dropna(subset=[MODE_LABEL]).copy()
    x = d[use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = d[MODE_LABEL].astype(int).to_numpy()
    groups = d["chain_id"].astype(str).to_numpy() if "chain_id" in d.columns else np.arange(len(d))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, te_idx = next(splitter.split(x, y, groups=groups))
    xtr, xte = x[tr_idx], x[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]
    dte = d.iloc[te_idx].copy()

    clf = RandomForestClassifier(
        n_estimators=600,
        random_state=seed,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    clf.fit(xtr, ytr)
    probs = clf.predict_proba(xte)
    classes = clf.classes_
    yhat = classes[np.argmax(probs, axis=1)]

    m = {
        "feature_bundle": "rewrite_site_context_proxy_strict",
        "n_features": int(len(use)),
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "accuracy": float(accuracy_score(yte, yhat)),
        "macro_f1": float(f1_score(yte, yhat, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(yte, yhat)),
        "calibration_ece": float(ece_multiclass(yte, probs)),
    }
    for cls in MODES:
        cname = MODE_NAME[cls]
        m[f"f1_{cname}"] = float(f1_score((yte == cls).astype(int), (yhat == cls).astype(int), zero_division=0))

    # confusion matrix
    cm = confusion_matrix(yte, yhat, labels=MODES)
    cm_rows = []
    for i, t in enumerate(MODES):
        for j, p in enumerate(MODES):
            cm_rows.append(
                {
                    "task": "depth_mode_multiclass",
                    "true_mode": MODE_NAME[t],
                    "pred_mode": MODE_NAME[p],
                    "true_depth_class": int(t),
                    "pred_depth_class": int(p),
                    "count": int(cm[i, j]),
                }
            )
    cm_df = pd.DataFrame(cm_rows)

    # feature importance
    imp_df = pd.DataFrame({"task": "depth_mode_multiclass", "feature": use, "importance": clf.feature_importances_}).sort_values("importance", ascending=False)

    # opportunities + examples
    pcols = {f"pred_prob_{MODE_NAME[c]}": probs[:, k] for k, c in enumerate(classes)}
    ex = dte.reset_index(drop=False).rename(columns={"index": "row_index"})
    ex["true_depth_class"] = yte
    ex["pred_depth_class"] = yhat
    ex["true_mode"] = ex["true_depth_class"].map(MODE_NAME)
    ex["pred_mode"] = ex["pred_depth_class"].map(MODE_NAME)
    ex["pred_confidence"] = np.max(probs, axis=1)
    ex["is_correct"] = (ex["true_depth_class"] == ex["pred_depth_class"]).astype(int)
    for k, v in pcols.items():
        ex[k] = v
    ex["chosen_rank_among_alternatives"] = (
        probs.argsort(axis=1)[:, ::-1]
    ).tolist()
    ex["true_mode_rank"] = [
        int(np.where(classes[order] == yt)[0][0] + 1) for order, yt in zip(probs.argsort(axis=1)[:, ::-1], yte)
    ]
    ex["top_margin"] = np.sort(probs, axis=1)[:, -1] - np.sort(probs, axis=1)[:, -2]
    ex["h_mode_candidate_existed"] = (ex.get("pred_prob_H", 0.0) >= 0.20).astype(int) if "pred_prob_H" in ex.columns else 0
    ex["abc_candidate_option_existed"] = (
        ((ex.get("pred_prob_A", 0.0) >= 0.20) | (ex.get("pred_prob_B", 0.0) >= 0.20) | (ex.get("pred_prob_C", 0.0) >= 0.20))
    ).astype(int)
    ex["example_type"] = "misprediction"
    ex.loc[(ex["is_correct"] == 1) & (ex["true_mode"] == "H"), "example_type"] = "correct_H"
    ex.loc[(ex["is_correct"] == 1) & (ex["true_mode"] == "A"), "example_type"] = "correct_A"
    ex.loc[(ex["is_correct"] == 1) & (ex["true_mode"] == "B"), "example_type"] = "correct_B"
    ex.loc[(ex["is_correct"] == 1) & (ex["true_mode"] == "C"), "example_type"] = "correct_C"
    ex.loc[
        (ex["true_mode"].isin(["B", "C"])) & (ex["pred_mode"].isin(["B", "C"])) & (ex["true_mode"] != ex["pred_mode"]),
        "example_type",
    ] = "ambiguous_BC_case"

    return m, cm_df, imp_df, ex, clf


def evaluate_h_binary(df: pd.DataFrame, feature_cols: Sequence[str], seed: int = 3507) -> Tuple[Dict, pd.DataFrame]:
    use = [c for c in feature_cols if c in df.columns]
    d = df.dropna(subset=[H_LABEL]).copy()
    x = d[use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = d[H_LABEL].astype(int).to_numpy()
    groups = d["chain_id"].astype(str).to_numpy() if "chain_id" in d.columns else np.arange(len(d))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, te_idx = next(splitter.split(x, y, groups=groups))
    xtr, xte = x[tr_idx], x[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]

    clf = RandomForestClassifier(
        n_estimators=600,
        random_state=seed,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    clf.fit(xtr, ytr)
    p = clf.predict_proba(xte)[:, 1]
    yhat = (p >= 0.5).astype(int)
    m = {
        "feature_bundle": "rewrite_site_context_proxy_strict",
        "n_features": int(len(use)),
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "accuracy": float(accuracy_score(yte, yhat)),
        "precision": float(precision_score(yte, yhat, zero_division=0)),
        "recall": float(recall_score(yte, yhat, zero_division=0)),
        "f1": float(f1_score(yte, yhat, zero_division=0)),
        "auc": float(roc_auc_score(yte, p)),
        "calibration_ece": float(ece_binary(yte, p)),
    }
    return m, clf


def build_rule_candidates(df: pd.DataFrame, imp_df: pd.DataFrame) -> pd.DataFrame:
    if imp_df.empty:
        return pd.DataFrame()
    top = imp_df.sort_values("importance", ascending=False).head(30)
    rows = []
    for _, r in top.iterrows():
        f = str(r["feature"])
        v = pd.to_numeric(df[f], errors="coerce")
        by = {}
        for cls in MODES:
            by[cls] = float(v[df[MODE_LABEL] == cls].mean())
        # which mode this feature tends to indicate
        mode_best = max(by.items(), key=lambda kv: kv[1])[0]
        rows.append(
            {
                "feature": f,
                "importance": float(r["importance"]),
                "mean_H_mode": by[-1],
                "mean_B_mode": by[0],
                "mean_C_mode": by[1],
                "mean_A_mode": by[2],
                "dominant_mode_signal": MODE_NAME[mode_best],
                "suggested_local_rule": f"if {f} is high then prefer {MODE_NAME[mode_best]}-mode (context-dependent)",
            }
        )
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def gate_transfer_check(examples: pd.DataFrame) -> Dict[str, float]:
    gate = read_csv(IN_GATE)
    if gate.empty or examples.empty or "chain_id" not in examples.columns or "chain_id" not in gate.columns:
        return {}
    if "pred_prob_H" not in examples.columns:
        return {}
    chain_prob = (
        examples.groupby("chain_id", as_index=False)["pred_prob_H"]
        .mean()
        .rename(columns={"pred_prob_H": "h_prob"})
    )
    g = gate.merge(chain_prob, on="chain_id", how="inner")
    if g.empty or "terminal_expl_correct" not in g.columns:
        return {}
    y = pd.to_numeric(g["terminal_expl_correct"], errors="coerce").fillna(0).astype(int).to_numpy()
    s = pd.to_numeric(g["h_prob"], errors="coerce").fillna(0).to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        return {}
    return {"gate_auc_from_site_h_probability": float(roc_auc_score(y, s))}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a1a4 = read_csv(IN_A1A4)
    native = read_csv(IN_NATIVE)
    prev_multi = read_csv(IN_PREV_MULTI)
    prev_h = read_csv(IN_PREV_H)

    if a1a4.empty:
        raise RuntimeError(f"Missing input: {IN_A1A4}")

    d = a1a4.copy()
    if not native.empty and "chain_id" in d.columns and "chain_id" in native.columns:
        add_cols = [c for c in native.columns if c not in d.columns and (c.startswith("parent_") or c.startswith("intermediate_") or c.startswith("p2i_") or c.startswith("step1_"))]
        if add_cols:
            d = d.merge(native[["chain_id"] + add_cols], on="chain_id", how="left")

    d = d[d["family"].astype(str).isin(["A", "B", "C", "H"])].copy()
    d[MODE_LABEL] = pd.to_numeric(d[TARGET_COL], errors="coerce")
    d = d[d[MODE_LABEL].isin(MODES)].copy()
    d[MODE_LABEL] = d[MODE_LABEL].astype(int)
    d[H_LABEL] = (d[MODE_LABEL] == -1).astype(int)

    # Build rewrite-site proxy context table
    d_site = build_site_proxy_features(d)

    base_cols = strict_no_child_cols(d_site.columns.tolist())
    # explicitly use rewrite-site proxy groups + safe pre-child aggregates
    site_proxy_cols = [c for c in d_site.columns if c.startswith("site_") or c.startswith("context_") or c.startswith("opp_") or c.startswith("mode_score_") or c in {"chosen_margin_top1_top2", "h_mode_candidate_existed_proxy", "abc_candidate_existed_proxy"}]
    prechild_agg_cols = [c for c in base_cols if c.startswith("parent_") or c.startswith("intermediate_") or c.startswith("p2i_") or c.startswith("step1_")]
    use_cols = sorted(set(site_proxy_cols + prechild_agg_cols))
    # drop columns still containing forbidden tokens defensively
    use_cols = strict_no_child_cols(use_cols)
    # keep only numeric useful columns
    final_cols = []
    for c in use_cols:
        x = pd.to_numeric(d_site[c], errors="coerce")
        if float(x.notna().mean()) >= 0.60 and float(x.std(skipna=True) or 0.0) > 1e-12:
            final_cols.append(c)

    # output context table
    context_cols = ["chain_id", "family", MODE_LABEL, H_LABEL] + final_cols
    context_cols = [c for c in context_cols if c in d_site.columns]
    write_csv(OUT_SITE, d_site[context_cols].copy())

    # evaluate depth mode and H mode
    depth_metrics, cm_df, imp_df, ex_df, _ = evaluate_multiclass(d_site, final_cols)
    h_metrics, _ = evaluate_h_binary(d_site, final_cols)

    write_csv(OUT_DEPTH_SCORES, pd.DataFrame([depth_metrics]))
    write_csv(OUT_H_SCORES, pd.DataFrame([h_metrics]))
    write_csv(OUT_CM, cm_df)

    # include h task importance as same feature ranking (shared model not directly comparable)
    imp2 = imp_df.copy()
    imp2["task"] = "depth_mode_multiclass"
    write_csv(OUT_IMPORT, imp2)

    # candidate opportunities and examples
    opp_cols = [
        "chain_id",
        "family",
        MODE_LABEL,
        "mode_score_H",
        "mode_score_B",
        "mode_score_C",
        "mode_score_A",
        "chosen_margin_top1_top2",
        "h_mode_candidate_existed_proxy",
        "abc_candidate_existed_proxy",
    ]
    opp_cols = [c for c in opp_cols if c in d_site.columns]
    write_csv(OUT_OPP, d_site[opp_cols].copy())

    if not ex_df.empty:
        ex_cols = [
            "row_index",
            "chain_id",
            "family",
            MODE_LABEL,
            "true_depth_class",
            "pred_depth_class",
            "true_mode",
            "pred_mode",
            "pred_confidence",
            "pred_prob_H",
            "pred_prob_B",
            "pred_prob_C",
            "pred_prob_A",
            "true_mode_rank",
            "top_margin",
            "h_mode_candidate_existed",
            "abc_candidate_option_existed",
            "example_type",
        ]
        ex_cols = [c for c in ex_cols if c in ex_df.columns]
        ex_out = []
        for t in ["correct_H", "correct_A", "correct_B", "correct_C", "ambiguous_BC_case", "misprediction"]:
            g = ex_df[ex_df["example_type"] == t]
            if not g.empty:
                ex_out.append(g[ex_cols].head(80))
        ex_final = pd.concat(ex_out, ignore_index=True) if ex_out else ex_df[ex_cols].head(300)
    else:
        ex_final = pd.DataFrame()
    write_csv(OUT_EX, ex_final)

    rules = build_rule_candidates(d_site, imp_df)
    write_csv(OUT_RULES, rules)

    # compare with aggregate baselines
    prev_multi_best = prev_multi.sort_values("macro_f1", ascending=False).iloc[0].to_dict() if not prev_multi.empty else {}
    prev_h_best = prev_h.sort_values("f1", ascending=False).iloc[0].to_dict() if not prev_h.empty else {}
    delta_multi = (
        float(depth_metrics["macro_f1"] - prev_multi_best.get("macro_f1", np.nan))
        if prev_multi_best
        else np.nan
    )
    delta_h = (
        float(h_metrics["f1"] - prev_h_best.get("f1", np.nan))
        if prev_h_best
        else np.nan
    )

    transfer_gate = gate_transfer_check(ex_df)

    # conclusion
    explicit_site_available = False  # detected earlier; no explicit site/path IDs in current tables
    if depth_metrics["macro_f1"] >= 0.85 and h_metrics["f1"] >= 0.80:
        conclusion = "A. rewrite-site context strongly predicts second-step depth/family"
    elif (
        (pd.notna(delta_multi) and delta_multi >= 0.05)
        or (pd.notna(delta_h) and delta_h >= 0.05)
    ):
        conclusion = "B. rewrite-site context moderately improves forecast"
    elif not explicit_site_available:
        conclusion = "C. aggregate features remain insufficient and site context not available/enough"
    else:
        conclusion = "D. inconclusive"

    results = {
        "goal": "Forecast second-step depth mode from rewrite-site local context proxies before child observation.",
        "strict_no_child_rule_enforced": True,
        "explicit_rewrite_site_path_available": explicit_site_available,
        "used_context_feature_count": len(final_cols),
        "depth_mode_metrics": depth_metrics,
        "h_mode_metrics": h_metrics,
        "aggregate_baseline_multiclass_best": prev_multi_best,
        "aggregate_baseline_h_mode_best": prev_h_best,
        "delta_vs_aggregate_multiclass_macro_f1": delta_multi,
        "delta_vs_aggregate_h_mode_f1": delta_h,
        "gate_or_h_shortcut_transfer": transfer_gate,
        "top_local_rule_candidates": rules.head(20).to_dict(orient="records") if not rules.empty else [],
        "conclusion_label": conclusion,
        "safe_target_claim": "Rewrite-site context forecasting tests whether the family-determining second-step depth change is governed by local rewrite-site geometry rather than global aggregate expression features.",
        "caveat": "No explicit rewrite-site path/subtree IDs were available; this run uses strict no-child local-context proxies from intermediate and parent->intermediate geometry.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report = [
        "# EML Rewrite-Site Context Forecast",
        "",
        "## Goal",
        results["goal"],
        "",
        "## Data reality check",
        "- Explicit rewrite-site path/subtree identifiers: **not available** in current tables.",
        "- This run uses strict no-child rewrite-site proxy context features.",
        "",
        "## Depth mode forecast",
        f"- Accuracy: **{depth_metrics['accuracy']:.4f}**",
        f"- Macro-F1: **{depth_metrics['macro_f1']:.4f}**",
        f"- Balanced accuracy: **{depth_metrics['balanced_accuracy']:.4f}**",
        f"- Per-class F1: H={depth_metrics['f1_H']:.4f}, B={depth_metrics['f1_B']:.4f}, C={depth_metrics['f1_C']:.4f}, A={depth_metrics['f1_A']:.4f}",
        "",
        "## H-mode forecast",
        f"- Accuracy: **{h_metrics['accuracy']:.4f}**",
        f"- Precision: **{h_metrics['precision']:.4f}**",
        f"- Recall: **{h_metrics['recall']:.4f}**",
        f"- F1: **{h_metrics['f1']:.4f}**",
        f"- AUC: **{h_metrics['auc']:.4f}**",
        "",
        "## Compare against aggregate pre-child baselines",
        f"- Delta macro-F1 vs prior aggregate multiclass best: **{delta_multi:.4f}**" if pd.notna(delta_multi) else "- Delta macro-F1 vs prior aggregate multiclass best: n/a",
        f"- Delta H-mode F1 vs prior aggregate H-best: **{delta_h:.4f}**" if pd.notna(delta_h) else "- Delta H-mode F1 vs prior aggregate H-best: n/a",
        "",
        "## Required conclusion",
        f"**{conclusion}**",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
        "",
        "## Caveat",
        results["caveat"],
    ]
    OUT_MD.write_text("\n".join(report).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_SITE}")
    print(f"Wrote {OUT_OPP}")
    print(f"Wrote {OUT_DEPTH_SCORES}")
    print(f"Wrote {OUT_H_SCORES}")
    print(f"Wrote {OUT_IMPORT}")
    print(f"Wrote {OUT_RULES}")
    print(f"Wrote {OUT_EX}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()

