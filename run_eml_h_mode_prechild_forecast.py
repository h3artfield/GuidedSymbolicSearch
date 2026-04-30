import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit


IN_FORECAST_FEATURE_TABLE = (
    Path("phase3_outputs")
    / "step2_depth_forecast_from_parent"
    / "step2_depth_forecast_feature_table.csv"
)
IN_FORECAST_SCORES = (
    Path("phase3_outputs")
    / "step2_depth_forecast_from_parent"
    / "step2_depth_forecast_scores.csv"
)
IN_FORECAST_IMPORT = (
    Path("phase3_outputs")
    / "step2_depth_forecast_from_parent"
    / "step2_depth_forecast_feature_importance.csv"
)
IN_FORECAST_EXAMPLES = (
    Path("phase3_outputs")
    / "step2_depth_forecast_from_parent"
    / "step2_depth_forecast_examples.csv"
)
IN_A1A4 = Path("phase3_outputs") / "a1a4_delta_geometry_by_family" / "a1a4_delta_feature_table.csv"
IN_NATIVE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
IN_GATE = (
    Path("phase3_outputs")
    / "terminal_explanation_precision_gate"
    / "terminal_explanation_gate_features.csv"
)

OUT_DIR = Path("phase3_outputs") / "h_mode_prechild_forecast"
OUT_SCORES = OUT_DIR / "h_mode_forecast_scores.csv"
OUT_CM = OUT_DIR / "h_mode_confusion_matrix.csv"
OUT_IMPORT = OUT_DIR / "h_mode_feature_importance.csv"
OUT_RULES = OUT_DIR / "h_mode_rule_candidates.csv"
OUT_EX = OUT_DIR / "h_mode_forecast_examples.csv"
OUT_JSON = OUT_DIR / "h_mode_forecast_results.json"
OUT_REPORT = OUT_DIR / "EML_H_MODE_PRECHILD_FORECAST_REPORT.md"


TARGET_STEP2 = "step2_delta_expr_tree_depth"
TARGET_BINARY = "H_mode"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
    else:
        df.to_csv(path, index=False)


def ece_binary(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    pred = (p >= 0.5).astype(int)
    acc = (pred == y_true).astype(float)
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        if not np.any(m):
            continue
        ece += float(np.mean(m)) * abs(float(np.mean(acc[m])) - float(np.mean(p[m])))
    return float(ece)


def strict_no_child_filter(cols: Sequence[str]) -> List[str]:
    out = []
    block_exact = {
        "family",
        "operator",
        "label",
        "depth_change_class",
        "second_step_divergence_class",
        TARGET_STEP2,
        TARGET_BINARY,
    }
    for c in cols:
        if c in block_exact:
            continue
        low = c.lower()
        if (
            "step2" in low
            or low.startswith("i2c_")
            or "two_step" in low
            or "second_step" in low
            or "family" in low
            or low.startswith("is_")
            or "a1_like" in low
            or "a4_like" in low
            or "operator_plus_second_step" in low
            or low.startswith("h1_")
            or low.startswith("h2_")
            or low.startswith("h3_")
            or low.startswith("h4_")
            or "proxy" in low
            or "canonical" in low
            or "lookahead" in low
        ):
            continue
        out.append(c)
    return out


def build_feature_sets(df: pd.DataFrame) -> Dict[str, List[str]]:
    cols = list(df.columns)
    parent = [c for c in cols if c.startswith("parent_")]
    intermediate = [c for c in cols if c.startswith("intermediate_")]
    p2i = [c for c in cols if c.startswith("p2i_")]
    strict = strict_no_child_filter(cols)
    strict_numeric = []
    for c in strict:
        x = pd.to_numeric(df[c], errors="coerce")
        if float(x.notna().mean()) >= 0.80 and float(x.std(skipna=True) or 0.0) > 1e-12:
            strict_numeric.append(c)
    return {
        "parent_only": parent,
        "intermediate_only": intermediate,
        "parent_to_intermediate_delta": p2i,
        "parent_plus_intermediate": sorted(set(parent + intermediate)),
        "strict_combined_no_child": sorted(set(strict_numeric)),
    }


def evaluate_binary_set(
    df: pd.DataFrame,
    features: Sequence[str],
    set_name: str,
    seed: int = 3507,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    use = [c for c in features if c in df.columns]
    if len(use) < 1:
        return {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    d = df.dropna(subset=[TARGET_BINARY]).copy()
    x = d[use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = d[TARGET_BINARY].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    groups = d["chain_id"].astype(str).to_numpy() if "chain_id" in d.columns else np.arange(len(d))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, te_idx = next(splitter.split(x, y, groups=groups))
    xtr, xte = x[tr_idx], x[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]
    dte = d.iloc[te_idx].copy()

    clf = RandomForestClassifier(
        n_estimators=500,
        random_state=seed,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    clf.fit(xtr, ytr)
    p = clf.predict_proba(xte)[:, 1]
    yhat = (p >= 0.5).astype(int)

    m = {
        "feature_set": set_name,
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

    cm = confusion_matrix(yte, yhat, labels=[0, 1])
    cm_df = pd.DataFrame(
        [
            {"feature_set": set_name, "true_H_mode": 0, "pred_H_mode": 0, "count": int(cm[0, 0])},
            {"feature_set": set_name, "true_H_mode": 0, "pred_H_mode": 1, "count": int(cm[0, 1])},
            {"feature_set": set_name, "true_H_mode": 1, "pred_H_mode": 0, "count": int(cm[1, 0])},
            {"feature_set": set_name, "true_H_mode": 1, "pred_H_mode": 1, "count": int(cm[1, 1])},
        ]
    )

    imp_df = pd.DataFrame(
        {"feature_set": set_name, "feature": use, "importance": clf.feature_importances_}
    ).sort_values("importance", ascending=False)

    ex = dte.reset_index(drop=False).rename(columns={"index": "row_index"})
    ex["true_H_mode"] = yte
    ex["pred_H_mode"] = yhat
    ex["pred_h_mode_probability"] = p
    ex["example_type"] = "TN"
    ex.loc[(ex["true_H_mode"] == 1) & (ex["pred_H_mode"] == 1), "example_type"] = "TP"
    ex.loc[(ex["true_H_mode"] == 0) & (ex["pred_H_mode"] == 1), "example_type"] = "FP"
    ex.loc[(ex["true_H_mode"] == 1) & (ex["pred_H_mode"] == 0), "example_type"] = "FN"
    keep_cols = ["feature_set", "row_index", "chain_id", "family", TARGET_STEP2, "true_H_mode", "pred_H_mode", "pred_h_mode_probability", "example_type"]
    keep_cols = [c for c in keep_cols if c in ex.columns]
    ex_df = ex[keep_cols].copy()

    return m, cm_df, imp_df, ex_df


def build_rule_candidates(df: pd.DataFrame, import_df: pd.DataFrame, best_set: str, top_n: int = 20) -> pd.DataFrame:
    if import_df.empty:
        return pd.DataFrame()
    top = import_df[import_df["feature_set"] == best_set].sort_values("importance", ascending=False).head(top_n).copy()
    rows = []
    for _, r in top.iterrows():
        f = str(r["feature"])
        if f not in df.columns:
            continue
        v = pd.to_numeric(df[f], errors="coerce")
        h = v[df[TARGET_BINARY] == 1]
        o = v[df[TARGET_BINARY] == 0]
        b = v[df[df["family"].astype(str) == "B"].index] if "family" in df.columns else pd.Series(dtype=float)
        ac = v[df[df["family"].astype(str).isin(["A", "C"])].index] if "family" in df.columns else pd.Series(dtype=float)

        h_mean = float(h.mean()) if len(h) else np.nan
        o_mean = float(o.mean()) if len(o) else np.nan
        b_mean = float(b.mean()) if len(b) else np.nan
        ac_mean = float(ac.mean()) if len(ac) else np.nan
        direction = "higher_in_H" if pd.notna(h_mean) and pd.notna(o_mean) and h_mean > o_mean else "lower_in_H"
        suggested = f"H_mode if {f} {'>' if direction=='higher_in_H' else '<'} median_non_H"

        rows.append(
            {
                "feature": f,
                "importance": float(r["importance"]),
                "H_mean": h_mean,
                "non_H_mean": o_mean,
                "delta_H_vs_non_H": float(h_mean - o_mean) if pd.notna(h_mean) and pd.notna(o_mean) else np.nan,
                "B_mean": b_mean,
                "A_C_mean": ac_mean,
                "delta_H_vs_B": float(h_mean - b_mean) if pd.notna(h_mean) and pd.notna(b_mean) else np.nan,
                "delta_H_vs_A_C": float(h_mean - ac_mean) if pd.notna(h_mean) and pd.notna(ac_mean) else np.nan,
                "direction": direction,
                "suggested_rule": suggested,
            }
        )
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def terminal_gate_transfer_check(pred_examples_best: pd.DataFrame) -> Dict[str, float]:
    gate = read_csv(IN_GATE)
    if gate.empty or pred_examples_best.empty or "chain_id" not in gate.columns or "chain_id" not in pred_examples_best.columns:
        return {}
    chain_prob = (
        pred_examples_best.groupby("chain_id", as_index=False)["pred_h_mode_probability"]
        .mean()
        .rename(columns={"pred_h_mode_probability": "h_mode_chain_probability"})
    )
    g = gate.merge(chain_prob, on="chain_id", how="inner")
    if g.empty or "terminal_expl_correct" not in g.columns:
        return {}
    y = pd.to_numeric(g["terminal_expl_correct"], errors="coerce").fillna(0).astype(int).to_numpy()
    s = pd.to_numeric(g["h_mode_chain_probability"], errors="coerce").fillna(0).to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        return {}
    out = {"gate_transfer_auc_from_h_mode_probability": float(roc_auc_score(y, s))}
    if "score_current_gps" in g.columns:
        sg = pd.to_numeric(g["score_current_gps"], errors="coerce").fillna(0).to_numpy(dtype=float)
        try:
            out["gate_transfer_auc_current_gps_score"] = float(roc_auc_score(y, sg))
        except Exception:
            pass
    return out


def h_canonical_shortcut_check(pred_examples_best: pd.DataFrame, df_all: pd.DataFrame) -> Dict[str, float]:
    if pred_examples_best.empty or "chain_id" not in pred_examples_best.columns:
        return {}
    merged = pred_examples_best.merge(
        df_all[["chain_id", "is_true_h"]].drop_duplicates("chain_id"),
        on="chain_id",
        how="left",
    )
    if "is_true_h" not in merged.columns:
        return {}
    y = pd.to_numeric(merged["is_true_h"], errors="coerce").fillna(0).astype(int).to_numpy()
    s = pd.to_numeric(merged["pred_h_mode_probability"], errors="coerce").fillna(0).to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        return {}
    return {"h_canonical_shortcut_auc_from_h_mode_probability": float(roc_auc_score(y, s))}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    _ft = read_csv(IN_FORECAST_FEATURE_TABLE)
    multiclass_scores = read_csv(IN_FORECAST_SCORES)
    _imp_prev = read_csv(IN_FORECAST_IMPORT)
    _ex_prev = read_csv(IN_FORECAST_EXAMPLES)
    a1a4 = read_csv(IN_A1A4)
    native = read_csv(IN_NATIVE)

    if a1a4.empty:
        raise RuntimeError(f"Missing input: {IN_A1A4}")

    d = a1a4.copy()
    if not native.empty and "chain_id" in d.columns and "chain_id" in native.columns:
        add_cols = [c for c in native.columns if c not in d.columns and (c.startswith("parent_") or c.startswith("intermediate_") or c.startswith("p2i_") or c.startswith("step1_"))]
        if add_cols:
            d = d.merge(native[["chain_id"] + add_cols], on="chain_id", how="left")

    d = d[d["family"].astype(str).isin(["A", "B", "C", "H"])].copy()
    d[TARGET_STEP2] = pd.to_numeric(d[TARGET_STEP2], errors="coerce")
    d = d[d[TARGET_STEP2].isin([-1, 0, 1, 2])].copy()
    d[TARGET_BINARY] = (d[TARGET_STEP2] == -1).astype(int)

    fsets = build_feature_sets(d)

    score_rows, cm_rows, imp_rows, ex_rows = [], [], [], []
    for set_name, feats in fsets.items():
        m, cm, imp, ex = evaluate_binary_set(d, feats, set_name)
        if m:
            score_rows.append(m)
        if not cm.empty:
            cm_rows.append(cm)
        if not imp.empty:
            imp_rows.append(imp)
        if not ex.empty:
            ex_rows.append(ex)

    scores = pd.DataFrame(score_rows).sort_values("f1", ascending=False)
    cm = pd.concat(cm_rows, ignore_index=True) if cm_rows else pd.DataFrame()
    imp = pd.concat(imp_rows, ignore_index=True) if imp_rows else pd.DataFrame()
    ex = pd.concat(ex_rows, ignore_index=True) if ex_rows else pd.DataFrame()

    write_csv(OUT_SCORES, scores)
    write_csv(OUT_CM, cm)
    write_csv(OUT_IMPORT, imp)

    if not ex.empty:
        pick = []
        for t in ["TP", "TN", "FP", "FN"]:
            g = ex[ex["example_type"] == t].copy()
            if not g.empty:
                pick.append(g.head(120))
        ex_out = pd.concat(pick, ignore_index=True) if pick else ex.head(300)
    else:
        ex_out = pd.DataFrame()
    write_csv(OUT_EX, ex_out)

    best_set = str(scores.iloc[0]["feature_set"]) if not scores.empty else ""
    if not ex.empty and best_set and "feature_set" in ex.columns:
        best_ex = ex[ex["feature_set"] == best_set].copy()
    else:
        best_ex = pd.DataFrame()
    rules = build_rule_candidates(d, imp, best_set=best_set, top_n=24)
    write_csv(OUT_RULES, rules)

    # Compare vs multiclass prior run
    multi_best = multiclass_scores.iloc[0].to_dict() if not multiclass_scores.empty else {}
    multi_h_f1 = float(multi_best.get("f1_H-mode", np.nan)) if multi_best else np.nan
    binary_best = scores.iloc[0].to_dict() if not scores.empty else {}

    transfer_gate = terminal_gate_transfer_check(best_ex)
    transfer_hcanon = h_canonical_shortcut_check(best_ex, d)

    # conclusion A/B/C/D
    bf1 = float(binary_best.get("f1", np.nan)) if binary_best else np.nan
    prec = float(binary_best.get("precision", np.nan)) if binary_best else np.nan
    rec = float(binary_best.get("recall", np.nan)) if binary_best else np.nan
    if pd.notna(bf1) and bf1 >= 0.90 and pd.notna(prec) and prec >= 0.90 and pd.notna(rec) and rec >= 0.90:
        conclusion = "A. H-mode is strongly forecastable before child"
    elif pd.notna(bf1) and bf1 >= 0.75:
        conclusion = "B. H-mode is moderately forecastable"
    elif pd.notna(bf1):
        conclusion = "C. H-mode forecast relies on unstable/leaky features"
    else:
        conclusion = "D. inconclusive"

    results = {
        "goal": "Test whether H-mode can be forecast reliably before the second-step child.",
        "strict_feature_rule_no_child_enforced": True,
        "target": "H_mode=1 if step2_depth_class=-1/family H, else 0",
        "feature_sets": {k: len(v) for k, v in fsets.items()},
        "best_feature_set": best_set,
        "best_binary_metrics": binary_best,
        "multiclass_reference_best": multi_best,
        "multiclass_reference_h_mode_f1": multi_h_f1,
        "rule_candidates_top": rules.head(20).to_dict(orient="records") if not rules.empty else [],
        "terminal_gate_transfer_check": transfer_gate,
        "h_canonical_shortcut_check": transfer_hcanon,
        "conclusion_label": conclusion,
        "safe_target_claim": "H-mode pre-child forecasting tests whether the canonical H-collapse path can be recognized before the second-step depth outcome is observed.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report_lines = [
        "# EML H-Mode Pre-Child Forecast",
        "",
        "## Goal",
        results["goal"],
        "",
        "## Best binary H-mode forecast",
        f"- Best feature set: `{best_set}`",
        f"- Accuracy: **{float(binary_best.get('accuracy', np.nan)):.4f}**" if binary_best else "- Accuracy: n/a",
        f"- Precision: **{float(binary_best.get('precision', np.nan)):.4f}**" if binary_best else "- Precision: n/a",
        f"- Recall: **{float(binary_best.get('recall', np.nan)):.4f}**" if binary_best else "- Recall: n/a",
        f"- F1: **{float(binary_best.get('f1', np.nan)):.4f}**" if binary_best else "- F1: n/a",
        f"- AUC: **{float(binary_best.get('auc', np.nan)):.4f}**" if binary_best else "- AUC: n/a",
        f"- Calibration ECE: **{float(binary_best.get('calibration_ece', np.nan)):.4f}**" if binary_best else "- Calibration ECE: n/a",
        "",
        "## Compare with multi-class mode forecast",
        f"- Multi-class best macro-F1: **{float(multi_best.get('macro_f1', np.nan)):.4f}**" if multi_best else "- Multi-class reference: n/a",
        f"- Multi-class H-mode F1: **{multi_h_f1:.4f}**" if pd.notna(multi_h_f1) else "- Multi-class H-mode F1: n/a",
        "",
        "## Required conclusion",
        f"**{conclusion}**",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
    ]
    OUT_REPORT.write_text("\n".join(report_lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_SCORES}")
    print(f"Wrote {OUT_CM}")
    print(f"Wrote {OUT_IMPORT}")
    print(f"Wrote {OUT_RULES}")
    print(f"Wrote {OUT_EX}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()

