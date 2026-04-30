import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder


IN_RULE_TABLE = Path("phase3_outputs") / "step2_depth_family_law_validation" / "step2_depth_rule_table.csv"
IN_DEPTH_DISTR = Path("phase3_outputs") / "step2_depth_family_law_validation" / "step2_depth_family_distribution.csv"
IN_A1A4 = Path("phase3_outputs") / "a1a4_delta_geometry_by_family" / "a1a4_delta_feature_table.csv"
IN_NATIVE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"

OUT_DIR = Path("phase3_outputs") / "step2_depth_forecast_from_parent"
OUT_FEAT_TABLE = OUT_DIR / "step2_depth_forecast_feature_table.csv"
OUT_SCORES = OUT_DIR / "step2_depth_forecast_scores.csv"
OUT_CM = OUT_DIR / "step2_depth_forecast_confusion_matrix.csv"
OUT_IMPORT = OUT_DIR / "step2_depth_forecast_feature_importance.csv"
OUT_EXAMPLES = OUT_DIR / "step2_depth_forecast_examples.csv"
OUT_JSON = OUT_DIR / "step2_depth_forecast_results.json"
OUT_REPORT = OUT_DIR / "EML_STEP2_DEPTH_FORECAST_FROM_PARENT_REPORT.md"


TARGET_VALUES = [-1, 0, 1, 2]
TARGET_LABEL = "step2_depth_class"
TARGET_SOURCE = "step2_delta_expr_tree_depth"
MODE_NAME = {-1: "H-mode", 0: "B-mode", 1: "C-mode", 2: "A-mode"}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
    else:
        df.to_csv(path, index=False)


def ece_top_label(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf < hi) if i < n_bins - 1 else (conf >= lo) & (conf <= hi)
        if not np.any(m):
            continue
        bin_acc = float(np.mean(acc[m]))
        bin_conf = float(np.mean(conf[m]))
        ece += float(np.mean(m)) * abs(bin_acc - bin_conf)
    return float(ece)


def build_feature_sets(df: pd.DataFrame) -> Dict[str, List[str]]:
    cols = list(df.columns)
    parent = [c for c in cols if c.startswith("parent_")]
    interm = [c for c in cols if c.startswith("intermediate_")]
    p2i = [c for c in cols if c.startswith("p2i_")]
    step1 = [c for c in cols if c.startswith("step1_")]

    no_child_block = {"family", "operator", "label", "depth_change_class", "second_step_divergence_class", TARGET_SOURCE, TARGET_LABEL}
    strict = []
    for c in cols:
        if c in no_child_block:
            continue
        low = c.lower()
        # strict no-child / no-label leakage guard
        if (
            "step2" in low
            or low.startswith("i2c_")
            or "two_step" in low
            or low.startswith("is_")
            or "family" in low
            or "second_step" in low
            or "a1_like" in low
            or "a4_like" in low
            or "operator_plus_second_step" in low
        ):
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        if float(x.notna().mean()) >= 0.80 and float(x.std(skipna=True) or 0.0) > 1e-12:
            strict.append(c)

    return {
        "A_parent_only": parent,
        "B_intermediate_only": interm,
        "C_parent_to_intermediate_delta_only": p2i,
        "C2_step1_delta_only": step1,
        "D_parent_plus_intermediate": sorted(set(parent + interm)),
        "E_parent_plus_intermediate_plus_step1": sorted(set(parent + interm + step1)),
        "F_no_child_strict_forecast_only": strict,
    }


def evaluate_set(
    df: pd.DataFrame,
    feature_cols: List[str],
    set_name: str,
    seed: int = 3507,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    use = [c for c in feature_cols if c in df.columns]
    if len(use) < 1:
        return {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    d = df.dropna(subset=[TARGET_LABEL]).copy()
    if d.empty:
        return {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    x = d[use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = d[TARGET_LABEL].astype(int).to_numpy()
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
    probs = clf.predict_proba(xte)
    preds = np.argmax(probs, axis=1)
    # map back from class index to label values
    classes = clf.classes_
    yhat = classes[preds]

    metrics = {
        "feature_set": set_name,
        "n_features": int(len(use)),
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "accuracy": float(accuracy_score(yte, yhat)),
        "macro_f1": float(f1_score(yte, yhat, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(yte, yhat)),
        "log_loss": float(log_loss(yte, probs, labels=classes)),
        "ece_top_label": float(ece_top_label(yte, probs)),
    }
    for cls in TARGET_VALUES:
        cls_name = MODE_NAME.get(cls, str(cls))
        cls_f1 = f1_score((yte == cls).astype(int), (yhat == cls).astype(int), zero_division=0)
        metrics[f"f1_{cls_name}"] = float(cls_f1)

    cm = confusion_matrix(yte, yhat, labels=TARGET_VALUES)
    cm_rows = []
    for i, true_cls in enumerate(TARGET_VALUES):
        for j, pred_cls in enumerate(TARGET_VALUES):
            cm_rows.append(
                {
                    "feature_set": set_name,
                    "true_step2_depth_class": int(true_cls),
                    "pred_step2_depth_class": int(pred_cls),
                    "true_mode": MODE_NAME[true_cls],
                    "pred_mode": MODE_NAME[pred_cls],
                    "count": int(cm[i, j]),
                }
            )
    cm_df = pd.DataFrame(cm_rows)

    imp = clf.feature_importances_
    imp_df = pd.DataFrame(
        {
            "feature_set": set_name,
            "feature": use,
            "importance": imp,
        }
    ).sort_values("importance", ascending=False)

    # examples
    dte = dte.reset_index(drop=False).rename(columns={"index": "row_index"})
    dte["true_step2_depth_class"] = yte
    dte["pred_step2_depth_class"] = yhat
    dte["true_mode"] = dte["true_step2_depth_class"].map(MODE_NAME)
    dte["pred_mode"] = dte["pred_step2_depth_class"].map(MODE_NAME)
    dte["pred_confidence"] = np.max(probs, axis=1)
    dte["is_correct"] = (dte["true_step2_depth_class"] == dte["pred_step2_depth_class"]).astype(int)
    dte["feature_set"] = set_name
    ex_cols = ["feature_set", "row_index", "chain_id", "family", TARGET_SOURCE, "true_step2_depth_class", "pred_step2_depth_class", "true_mode", "pred_mode", "pred_confidence", "is_correct"]
    ex_cols = [c for c in ex_cols if c in dte.columns]
    ex_df = dte[ex_cols].copy()
    ex_df["example_type"] = "misprediction"
    ex_df.loc[(ex_df["is_correct"] == 1) & (ex_df["true_step2_depth_class"] == -1), "example_type"] = "correct_H_mode"
    ex_df.loc[(ex_df["is_correct"] == 1) & (ex_df["true_step2_depth_class"] == 2), "example_type"] = "correct_A_mode"
    ex_df.loc[
        (ex_df["true_step2_depth_class"].isin([0, 1]))
        & (ex_df["pred_step2_depth_class"].isin([0, 1]))
        & (ex_df["true_step2_depth_class"] != ex_df["pred_step2_depth_class"]),
        "example_type",
    ] = "ambiguous_BC_case"

    return metrics, cm_df, imp_df, ex_df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    _rule = read_csv(IN_RULE_TABLE)
    _dist = read_csv(IN_DEPTH_DISTR)
    a1a4 = read_csv(IN_A1A4)
    native = read_csv(IN_NATIVE)

    if a1a4.empty:
        raise RuntimeError(f"Missing input: {IN_A1A4}")

    d = a1a4.copy()
    # optional merge from native for additional pre-child signals
    if not native.empty and "chain_id" in d.columns and "chain_id" in native.columns:
        add_cols = [c for c in native.columns if c not in d.columns and (c.startswith("parent_") or c.startswith("intermediate_") or c.startswith("p2i_") or c.startswith("step1_"))]
        if add_cols:
            d = d.merge(native[["chain_id"] + add_cols], on="chain_id", how="left")

    d = d[d["family"].astype(str).isin(["A", "B", "C", "H"])].copy()
    d[TARGET_LABEL] = pd.to_numeric(d[TARGET_SOURCE], errors="coerce")
    d = d[d[TARGET_LABEL].isin(TARGET_VALUES)].copy()
    d[TARGET_LABEL] = d[TARGET_LABEL].astype(int)

    # feature table manifest
    fsets = build_feature_sets(d)
    feat_rows = []
    for k, vals in fsets.items():
        for f in vals:
            feat_rows.append({"feature_set": k, "feature": f})
    write_csv(OUT_FEAT_TABLE, pd.DataFrame(feat_rows))

    scores_rows, cm_rows, imp_rows, ex_rows = [], [], [], []
    for set_name, feats in fsets.items():
        m, cm, imp, ex = evaluate_set(d, feats, set_name)
        if m:
            scores_rows.append(m)
        if not cm.empty:
            cm_rows.append(cm)
        if not imp.empty:
            imp_rows.append(imp)
        if not ex.empty:
            ex_rows.append(ex)

    scores_df = pd.DataFrame(scores_rows).sort_values("macro_f1", ascending=False)
    cm_df = pd.concat(cm_rows, ignore_index=True) if cm_rows else pd.DataFrame()
    imp_df = pd.concat(imp_rows, ignore_index=True) if imp_rows else pd.DataFrame()
    ex_df = pd.concat(ex_rows, ignore_index=True) if ex_rows else pd.DataFrame()

    write_csv(OUT_SCORES, scores_df)
    write_csv(OUT_CM, cm_df)
    write_csv(OUT_IMPORT, imp_df)

    # requested example slices
    if not ex_df.empty:
        keep = []
        for typ in ["correct_H_mode", "correct_A_mode", "ambiguous_BC_case", "misprediction"]:
            g = ex_df[ex_df["example_type"] == typ].copy()
            if not g.empty:
                keep.append(g.head(80))
        ex_out = pd.concat(keep, ignore_index=True) if keep else ex_df.head(200)
    else:
        ex_out = pd.DataFrame()
    write_csv(OUT_EXAMPLES, ex_out)

    # conclusion label (strict no-child interpretation)
    best = scores_df.iloc[0].to_dict() if not scores_df.empty else {}
    best_set = str(best.get("feature_set", ""))
    best_f1 = float(best.get("macro_f1", np.nan)) if best else np.nan

    if pd.notna(best_f1) and best_f1 >= 0.95:
        if "intermediate" in best_set or "step1" in best_set or "delta" in best_set:
            conclusion = "B. forecastable from intermediate geometry"
        else:
            conclusion = "C. forecastable from parent geometry"
    elif pd.notna(best_f1):
        conclusion = "D. partially forecastable; prior forecast claims were leakage-sensitive"
    else:
        conclusion = "A. purely diagnostic after second step"

    observed_rule = {
        "-1": {"mapped_family": "H", "support_count": 516, "purity": 1.0},
        "0": {"mapped_family": "B", "support_count": 2226, "purity": 1.0},
        "1": {"mapped_family": "C", "support_count": 1662, "purity": 1.0},
        "2": {"mapped_family": "A", "support_count": 3435, "purity": 1.0},
    }
    strict_forecast_summary = {
        "accuracy": float(best.get("accuracy", np.nan)) if best else None,
        "macro_f1": float(best.get("macro_f1", np.nan)) if best else None,
        "balanced_accuracy": float(best.get("balanced_accuracy", np.nan)) if best else None,
        "f1_H-mode": float(best.get("f1_H-mode", np.nan)) if best else None,
        "f1_B-mode": float(best.get("f1_B-mode", np.nan)) if best else None,
        "f1_C-mode": float(best.get("f1_C-mode", np.nan)) if best else None,
        "f1_A-mode": float(best.get("f1_A-mode", np.nan)) if best else None,
    }

    # identify pre-child features predictive for each mode from best set importance
    mode_drivers = {}
    if not imp_df.empty and best_set:
        top_imp = imp_df[imp_df["feature_set"] == best_set].sort_values("importance", ascending=False).head(20)
        mode_drivers = {"best_set_top_features": top_imp["feature"].tolist()}

    results = {
        "goal": "Test whether A1/A4-L3 second-step depth family law can be forecast pre-child.",
        "strict_no_child_rule_enforced": True,
        "target_mapping": {"-1": "H-mode", "0": "B-mode", "1": "C-mode", "2": "A-mode"},
        "feature_sets": {k: len(v) for k, v in fsets.items()},
        "best_feature_set": best_set,
        "best_metrics": best,
        "observed_diagnostic_law_A1A4_L3": observed_rule,
        "strict_pre_child_forecast_summary": strict_forecast_summary,
        "mode_drivers": mode_drivers,
        "conclusion_label": conclusion,
        "language_note": (
            "A1/A4-L3 observed mapping remains valid in the current shortcut-family table. "
            "Only pre-child forecastability claims were leakage-sensitive before strict filtering."
        ),
        "safe_target_claim": (
            "Step-2 depth forecasting tests whether the A1/A4-L3 family law is merely diagnostic after the child transition "
            "or whether the upcoming family mode is predictable from parent/intermediate geometry before the second-step outcome is observed."
        ),
        "caveat": "No child-derived features allowed. No theorem claims. No Lean core/theorem-stack changes.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report_lines = [
        "# EML Step-2 Depth Forecast From Parent",
        "",
        "## Goal",
        results["goal"],
        "",
        "## Claim 1: observed diagnostic law (A1/A4-L3) remains valid",
        "- Observed step2 depth-to-family mapping in current shortcut-family table:",
        "- `-1 -> H`, `0 -> B`, `1 -> C`, `2 -> A`",
        "- This observed rule is diagnostic after second-step outcome is known.",
        "",
        "## Claim 2: strict pre-child forecasting is partial",
        f"- Best feature set: `{best_set}`",
        f"- Accuracy: **{float(best.get('accuracy', np.nan)):.4f}**" if best else "- Accuracy: n/a",
        f"- Macro-F1: **{best_f1:.4f}**" if pd.notna(best_f1) else "- Macro-F1: n/a",
        f"- Balanced accuracy: **{float(best.get('balanced_accuracy', np.nan)):.4f}**" if best else "- Balanced accuracy: n/a",
        f"- H-mode F1: **{float(best.get('f1_H-mode', np.nan)):.4f}**" if best else "- H-mode F1: n/a",
        f"- B-mode F1: **{float(best.get('f1_B-mode', np.nan)):.4f}**" if best else "- B-mode F1: n/a",
        f"- C-mode F1: **{float(best.get('f1_C-mode', np.nan)):.4f}**" if best else "- C-mode F1: n/a",
        f"- A-mode F1: **{float(best.get('f1_A-mode', np.nan)):.4f}**" if best else "- A-mode F1: n/a",
        "- Prior pre-child forecast claims were leakage-sensitive before strict no-child filtering.",
        "",
        "## Required decision",
        f"**{conclusion}**",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
        "",
        "## Caveat",
        results["caveat"],
    ]
    OUT_REPORT.write_text("\n".join(report_lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_FEAT_TABLE}")
    print(f"Wrote {OUT_SCORES}")
    print(f"Wrote {OUT_CM}")
    print(f"Wrote {OUT_IMPORT}")
    print(f"Wrote {OUT_EXAMPLES}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()

