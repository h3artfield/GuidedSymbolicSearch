import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


IN_A1A4 = Path("phase3_outputs") / "a1a4_delta_geometry_by_family" / "a1a4_delta_feature_table.csv"
IN_HEAD2HEAD = Path("phase3_outputs") / "geometry_lens_head_to_head" / "geometry_lens_scores.csv"
OUT_DIR = Path("phase3_outputs") / "step2_depth_family_law_validation"

OUT_DISTR = OUT_DIR / "step2_depth_family_distribution.csv"
OUT_RULES = OUT_DIR / "step2_depth_rule_table.csv"
OUT_DEPTH_SCORES = OUT_DIR / "step2_depth_classifier_scores.csv"
OUT_DEPTH_CM = OUT_DIR / "step2_depth_confusion_matrix.csv"
OUT_PLUS_BRANCH = OUT_DIR / "step2_depth_plus_branch_scores.csv"
OUT_LENS7_CMP = OUT_DIR / "lens7_rule_comparison.csv"
OUT_FAIL = OUT_DIR / "step2_depth_failure_examples.csv"
OUT_JSON = OUT_DIR / "step2_depth_family_law_results.json"
OUT_MD = OUT_DIR / "EML_STEP2_DEPTH_FAMILY_LAW_VALIDATION_REPORT.md"


TARGET_FAMILIES = ["A", "B", "C", "H"]
DEPTH_COL = "step2_delta_expr_tree_depth"
BRANCH_COL = "i2c_delta_branch_size_imbalance"
VISIBILITY_COL = "candidate_visibility_rank"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
    else:
        df.to_csv(path, index=False)


def eval_family_classifier(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    random_state: int = 3507,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    use = [c for c in feature_cols if c in df.columns]
    if len(use) < 1:
        return {}, pd.DataFrame()
    d = df.dropna(subset=["family"]).copy()
    if d.empty:
        return {}, pd.DataFrame()
    x = d[use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = d["family"].astype(str).to_numpy()
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    if len(np.unique(y_enc)) < 2:
        return {}, pd.DataFrame()

    x = StandardScaler().fit_transform(x)
    xtr, xte, ytr, yte, idx_tr, idx_te = train_test_split(
        x,
        y_enc,
        d.index.to_numpy(),
        test_size=0.30,
        random_state=random_state,
        stratify=y_enc,
    )
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=random_state)
    clf.fit(xtr, ytr)
    yhat = clf.predict(xte)

    metrics = {
        "accuracy": float(accuracy_score(yte, yhat)),
        "macro_f1": float(f1_score(yte, yhat, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(yte, yhat)),
        "n_test": int(len(yte)),
    }
    pred_df = pd.DataFrame(
        {
            "row_index": idx_te,
            "true_family": le.inverse_transform(yte),
            "pred_family": le.inverse_transform(yhat),
        }
    )
    return metrics, pred_df


def eval_shuffled_control(df: pd.DataFrame, feature_cols: Sequence[str], random_state: int = 3507) -> float:
    use = [c for c in feature_cols if c in df.columns]
    if len(use) < 1:
        return float("nan")
    d = df.dropna(subset=["family"]).copy()
    x = d[use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = d["family"].astype(str).to_numpy()
    if len(np.unique(y)) < 2:
        return float("nan")
    rng = np.random.default_rng(random_state)
    y_shuf = rng.permutation(y)
    le = LabelEncoder()
    y_enc = le.fit_transform(y_shuf)
    x = StandardScaler().fit_transform(x)
    xtr, xte, ytr, yte = train_test_split(x, y_enc, test_size=0.30, random_state=random_state, stratify=y_enc)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=random_state)
    clf.fit(xtr, ytr)
    yhat = clf.predict(xte)
    return float(f1_score(yte, yhat, average="macro"))


def compare_against_head2head(h2h: pd.DataFrame, model_macro_f1: float) -> Dict[str, object]:
    out = {}
    for lens, key in [
        ("a1a4_two_step_delta_geometry", "beats_a1a4_two_step_delta_geometry"),
        ("logsign_operator_geometry", "beats_logsign_geometry"),
        ("broad_morphology_geometry", "beats_broad_morphology_geometry"),
        ("current_gps_score", "beats_current_gps_score"),
    ]:
        s = h2h[
            (h2h["task"] == "shortcut_family_classification_A_B_C_H")
            & (h2h["lens"] == lens)
            & (h2h["metric"] == "macro_f1")
        ]["value"]
        if len(s):
            base = float(s.mean())
            out[f"{lens}_macro_f1"] = base
            out[key] = bool(model_macro_f1 > base)
        else:
            out[f"{lens}_macro_f1"] = None
            out[key] = None
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = read_csv(IN_A1A4)
    h2h = read_csv(IN_HEAD2HEAD)

    if df.empty:
        raise RuntimeError(f"Missing input: {IN_A1A4}")
    df = df[df["family"].astype(str).isin(TARGET_FAMILIES)].copy()
    if df.empty:
        raise RuntimeError("No A/B/C/H rows found in family dataset.")

    # 1) Family distribution by step2 depth delta
    depth_dist = (
        df.groupby([DEPTH_COL, "family"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    depth_tot = depth_dist.groupby(DEPTH_COL, as_index=False)["count"].sum().rename(columns={"count": "depth_total"})
    depth_dist = depth_dist.merge(depth_tot, on=DEPTH_COL, how="left")
    depth_dist["share_within_depth"] = depth_dist["count"] / depth_dist["depth_total"]
    write_csv(OUT_DISTR, depth_dist.sort_values([DEPTH_COL, "family"]))

    # 2) Rule table from depth bins
    rule_rows = []
    for depth_val, g in depth_dist.groupby(DEPTH_COL):
        g2 = g.sort_values("share_within_depth", ascending=False).reset_index(drop=True)
        dominant_family = str(g2.loc[0, "family"])
        purity = float(g2.loc[0, "share_within_depth"])
        ambiguity = "low" if purity >= 0.85 else ("medium" if purity >= 0.65 else "high")
        second_family = str(g2.loc[1, "family"]) if len(g2) > 1 else ""
        second_share = float(g2.loc[1, "share_within_depth"]) if len(g2) > 1 else 0.0
        rule_rows.append(
            {
                DEPTH_COL: depth_val,
                "dominant_family": dominant_family,
                "purity": purity,
                "ambiguity_level": ambiguity,
                "second_family": second_family,
                "second_share": second_share,
                "depth_support_count": int(g["depth_total"].iloc[0]),
            }
        )
    rule_table = pd.DataFrame(rule_rows).sort_values(DEPTH_COL)
    write_csv(OUT_RULES, rule_table)

    # 3) Models
    depth_metrics, depth_pred = eval_family_classifier(df, [DEPTH_COL])
    depth_shuf = eval_shuffled_control(df, [DEPTH_COL])
    depth_plus_branch_metrics, _ = eval_family_classifier(df, [DEPTH_COL, BRANCH_COL])

    lens7_features = [DEPTH_COL, BRANCH_COL, VISIBILITY_COL]
    lens7_available = [c for c in lens7_features if c in df.columns]
    lens7_missing = [c for c in lens7_features if c not in df.columns]
    lens7_metrics, lens7_pred = eval_family_classifier(df, lens7_available)

    # A1/A4 baseline
    a1a4_cols = [
        c
        for c in df.columns
        if c.startswith("step1_")
        or c.startswith("step2_")
        or c.startswith("two_step_")
        or "signed_log_imbalance_delta" in c
    ]
    a1a4_metrics, _ = eval_family_classifier(df, a1a4_cols)

    # Broad baseline
    exclude = {"chain_id", "family", "operator", "label", "depth_change_class", "second_step_divergence_class"}
    broad_cols = []
    for c in df.columns:
        if c in exclude:
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        if float(x.notna().mean()) >= 0.85 and float(x.std(skipna=True) or 0.0) > 1e-12:
            broad_cols.append(c)
    broad_metrics, _ = eval_family_classifier(df, broad_cols)

    # confusion matrix depth alone
    if not depth_pred.empty:
        cm_df = depth_pred.copy().groupby(["true_family", "pred_family"], as_index=False).size().rename(columns={"size": "count"})
    else:
        cm_df = pd.DataFrame()
    write_csv(OUT_DEPTH_CM, cm_df)

    # scores
    depth_scores = pd.DataFrame(
        [
            {"model": "depth_alone", **depth_metrics, "shuffled_macro_f1": depth_shuf},
        ]
    )
    write_csv(OUT_DEPTH_SCORES, depth_scores)

    plus_branch = pd.DataFrame(
        [
            {"model": "depth_plus_branch_imbalance", **depth_plus_branch_metrics},
            {
                "model": "full_lens_00000007_available_features",
                **lens7_metrics,
                "lens7_requested_features": "|".join(lens7_features),
                "lens7_available_features": "|".join(lens7_available),
                "lens7_missing_features": "|".join(lens7_missing),
            },
            {"model": "a1a4_two_step_delta_geometry_baseline", **a1a4_metrics},
            {"model": "broad_morphology_geometry_baseline", **broad_metrics},
        ]
    )
    write_csv(OUT_PLUS_BRANCH, plus_branch)

    # lens7 rule comparison against baselines
    lens7_macro = float(lens7_metrics.get("macro_f1", np.nan)) if lens7_metrics else float("nan")
    cmp = compare_against_head2head(h2h, lens7_macro) if pd.notna(lens7_macro) else {}
    lens7_cmp = pd.DataFrame(
        [
            {
                "lens_id": "lens_00000007",
                "requested_features": "|".join(lens7_features),
                "available_features": "|".join(lens7_available),
                "missing_features": "|".join(lens7_missing),
                "macro_f1": lens7_macro,
                **cmp,
            }
        ]
    )
    write_csv(OUT_LENS7_CMP, lens7_cmp)

    # failure examples (depth alone)
    fail_cols = ["chain_id", "family", DEPTH_COL, BRANCH_COL, "operator", "label"]
    fail_cols = [c for c in fail_cols if c in df.columns]
    if not depth_pred.empty:
        ex = depth_pred.merge(df.reset_index().rename(columns={"index": "row_index"})[["row_index"] + fail_cols], on="row_index", how="left")
        fails = ex[ex["true_family"] != ex["pred_family"]].copy()
        fails = fails.sort_values(["true_family", "pred_family"]).head(250)
    else:
        fails = pd.DataFrame()
    write_csv(OUT_FAIL, fails)

    # Support by family for law claim
    support_by_family = (
        depth_dist.groupby("family", as_index=False)["count"].sum().rename(columns={"count": "support_count"})
        if not depth_dist.empty
        else pd.DataFrame()
    )

    # Conclusion label A-E
    d_f1 = float(depth_metrics.get("macro_f1", np.nan)) if depth_metrics else np.nan
    db_f1 = float(depth_plus_branch_metrics.get("macro_f1", np.nan)) if depth_plus_branch_metrics else np.nan
    l7_f1 = float(lens7_metrics.get("macro_f1", np.nan)) if lens7_metrics else np.nan
    if pd.notna(d_f1) and d_f1 >= 0.90:
        conclusion = "A. step2 depth alone is a strong family law"
    elif pd.notna(db_f1) and db_f1 >= 0.90:
        conclusion = "B. step2 depth plus branch/visibility is a strong provisional law"
    elif pd.notna(l7_f1) and l7_f1 >= 0.75:
        conclusion = "C. useful feature but not law-like"
    elif pd.notna(l7_f1) and l7_f1 < 0.60:
        conclusion = "D. weak/artifact"
    else:
        conclusion = "E. inconclusive"

    results = {
        "goal": "Test whether step2_delta_expr_tree_depth is the core shortcut-family separator and candidate family law with branch imbalance and visibility rank.",
        "tested_law_wording": (
            "Shortcut-family identity is primarily determined by the second-step expression-depth delta "
            "after the A1/A4 log-lift phase, with branch-size imbalance and visibility rank resolving residual ambiguity."
        ),
        "lens7_requested_features": lens7_features,
        "lens7_available_features": lens7_available,
        "lens7_missing_features": lens7_missing,
        "depth_alone_metrics": depth_metrics,
        "depth_plus_branch_metrics": depth_plus_branch_metrics,
        "lens7_metrics": lens7_metrics,
        "a1a4_baseline_metrics": a1a4_metrics,
        "broad_baseline_metrics": broad_metrics,
        "depth_alone_shuffled_macro_f1": depth_shuf,
        "support_by_family": support_by_family.to_dict(orient="records") if not support_by_family.empty else [],
        "head2head_comparison": cmp,
        "conclusion": conclusion,
        "safe_target_claim": (
            "Step2 depth-family validation tests whether shortcut-family lane geometry is governed by "
            "second-step expression-depth change after the A1/A4 log-lift phase."
        ),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Markdown report
    md = [
        "# EML Step2 Depth Family Law Validation",
        "",
        "## Goal",
        results["goal"],
        "",
        "## Candidate law wording tested",
        results["tested_law_wording"],
        "",
        "## Key results",
        f"- Depth alone macro-F1: **{d_f1:.4f}**" if pd.notna(d_f1) else "- Depth alone macro-F1: n/a",
        f"- Depth + branch macro-F1: **{db_f1:.4f}**" if pd.notna(db_f1) else "- Depth + branch macro-F1: n/a",
        f"- Full lens_00000007 available-features macro-F1: **{l7_f1:.4f}**" if pd.notna(l7_f1) else "- Full lens_00000007 macro-F1: n/a",
        f"- Shuffled-control (depth-alone) macro-F1: **{depth_shuf:.4f}**" if pd.notna(depth_shuf) else "- Shuffled-control: n/a",
        f"- Lens7 available features: `{', '.join(lens7_available)}`",
        f"- Lens7 missing features: `{', '.join(lens7_missing)}`" if lens7_missing else "- Lens7 missing features: none",
        "",
        "## Baseline comparisons",
        f"- A1/A4 two-step baseline macro-F1: **{float(a1a4_metrics.get('macro_f1', np.nan)):.4f}**" if a1a4_metrics else "- A1/A4 baseline: n/a",
        f"- Broad morphology baseline macro-F1: **{float(broad_metrics.get('macro_f1', np.nan)):.4f}**" if broad_metrics else "- Broad baseline: n/a",
        "",
        "## Required conclusion",
        f"**{conclusion}**",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
    ]
    OUT_MD.write_text("\n".join(md).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_DISTR}")
    print(f"Wrote {OUT_RULES}")
    print(f"Wrote {OUT_DEPTH_SCORES}")
    print(f"Wrote {OUT_DEPTH_CM}")
    print(f"Wrote {OUT_PLUS_BRANCH}")
    print(f"Wrote {OUT_LENS7_CMP}")
    print(f"Wrote {OUT_FAIL}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()

