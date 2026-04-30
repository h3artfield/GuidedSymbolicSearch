import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


IN_BASE = Path("phase3_outputs") / "rewrite_site_instrumented_corpus_v2" / "modes"

OUT_DIR = Path("phase3_outputs") / "rewrite_site_true_forecast_v2"
OUT_DEPTH = OUT_DIR / "rewrite_site_true_forecast_v2_scores.csv"
OUT_H = OUT_DIR / "rewrite_site_true_h_mode_v2_scores.csv"
OUT_IMP = OUT_DIR / "rewrite_site_true_feature_importance_v2.csv"
OUT_RULE = OUT_DIR / "rewrite_site_true_rule_candidates_v2.csv"
OUT_JSON = OUT_DIR / "rewrite_site_true_forecast_v2_results.json"
OUT_MD = OUT_DIR / "EML_REWRITE_SITE_TRUE_FORECAST_V2_REPORT.md"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def summarize_numeric(df: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    if df.empty or key not in df.columns:
        return pd.DataFrame()
    numeric_cols = [c for c in df.columns if c != key and pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        return pd.DataFrame({key: df[key].astype(str).unique()})
    agg = df.groupby(key)[numeric_cols].agg(["mean", "max", "min"]).reset_index()
    agg.columns = [key] + [f"{prefix}_{c}_{s}" for c, s in agg.columns.tolist()[1:]]
    return agg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate rewrite-site forecast V2 comparisons.")
    p.add_argument("--modes-base-dir", default=str(IN_BASE))
    return p.parse_args()


def prepare_features(mode_dir: Path, mode_label: str, confidence_filter: str) -> Tuple[pd.DataFrame, Dict[str, List[str]], float]:
    triples = read_csv(mode_dir / "rewrite_site_triples_v2.csv")
    local = read_csv(mode_dir / "rewrite_site_local_features_v2.csv")
    opp = read_csv(mode_dir / "rewrite_site_candidate_opportunities_v2.csv")
    trans = read_csv(mode_dir / "rewrite_site_transitions_v2.csv")
    if triples.empty:
        raise RuntimeError("Missing rewrite_site_triples.csv or file is empty.")

    if trans.empty:
        raise RuntimeError(f"Missing transitions in {mode_dir}")

    triples["chain_id"] = triples["chain_id"].astype(str)
    keep = triples.copy()
    keep["depth_mode_class"] = pd.to_numeric(keep["step2_depth_mode_class"], errors="coerce")
    keep = keep[keep["depth_mode_class"].isin([-1, 0, 1, 2])].copy()
    keep["H_mode"] = (keep["depth_mode_class"] == -1).astype(int)
    keep["group_key"] = (
        keep.get("parent_expression_proxy", "").astype(str).fillna("")
        + "||"
        + keep.get("intermediate_expression_proxy", "").astype(str).fillna("")
    )
    keep.loc[keep["group_key"].str.strip("|") == "", "group_key"] = keep["chain_id"]

    conf_by_chain = trans.groupby("chain_id", as_index=False).agg(
        site_extraction_confidence=("site_extraction_confidence", "first"),
        site_extraction_mode=("site_extraction_mode", "first"),
    )
    keep = keep.merge(conf_by_chain, on="chain_id", how="left")

    if confidence_filter == "exact_only":
        keep = keep[keep["site_extraction_confidence"] == "exact"].copy()
    elif confidence_filter == "exact_or_high":
        keep = keep[keep["site_extraction_confidence"].isin(["exact", "high_confidence_fuzzy"])].copy()

    total_rows = max(1, len(triples))
    support_retained = float(len(keep) / total_rows)

    global_cols = [c for c in keep.columns if c.startswith(("parent_", "intermediate_", "p2i_", "step1_"))]
    global_num = [c for c in global_cols if pd.api.types.is_numeric_dtype(keep[c])]

    local["chain_id"] = local.get("chain_id", "").astype(str)
    opp["chain_id"] = opp.get("chain_id", "").astype(str)
    local_agg = summarize_numeric(local, "chain_id", "local")
    opp_agg = summarize_numeric(opp, "chain_id", "opp")
    if not opp.empty:
        extra = (
            opp.groupby("chain_id", as_index=False)
            .agg(
                opp_candidate_count=("state_id", "count"),
                opp_states=("state_id", pd.Series.nunique),
                opp_any_observed_match=("matches_observed_child", "max"),
            )
            .fillna(0)
        )
        opp_agg = extra if opp_agg.empty else opp_agg.merge(extra, on="chain_id", how="outer")

    base = keep[["chain_id", "group_key", "depth_mode_class", "H_mode"] + global_num].copy()
    if not local_agg.empty:
        base = base.merge(local_agg, on="chain_id", how="left")
    if not opp_agg.empty:
        base = base.merge(opp_agg, on="chain_id", how="left")

    for c in base.columns:
        if c in ("chain_id", "group_key", "depth_mode_class", "H_mode"):
            continue
        if not pd.api.types.is_numeric_dtype(base[c]):
            base[c] = pd.factorize(base[c].astype(str))[0]
    base = base.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    local_cols = [c for c in base.columns if c.startswith("local_")]
    opp_cols = [c for c in base.columns if c.startswith("opp_")]
    feature_sets = {
        "global_aggregate_features": global_num,
        "rewrite_site_local_features": local_cols,
        "candidate_opportunity_features": opp_cols,
        "local_plus_opportunity_features": sorted(set(local_cols + opp_cols)),
    }
    base["comparison_mode"] = mode_label
    base["confidence_filter"] = confidence_filter
    return base, feature_sets, support_retained


def split_train_test(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    idx = np.arange(len(df))
    tr, te = next(gss.split(idx, groups=df["group_key"].astype(str)))
    return tr, te


def eval_depth(df: pd.DataFrame, feature_sets: Dict[str, List[str]], mode_label: str, confidence_filter: str, support_retained: float) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]], str]:
    tr, te = split_train_test(df)
    rows = []
    best_set = ""
    best_f1 = -1.0
    feature_importances = {}
    for name, cols in feature_sets.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        xtr = df.iloc[tr][cols].to_numpy()
        xte = df.iloc[te][cols].to_numpy()
        ytr = df.iloc[tr]["depth_mode_class"].astype(int).to_numpy()
        yte = df.iloc[te]["depth_mode_class"].astype(int).to_numpy()
        clf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1, class_weight="balanced_subsample")
        clf.fit(xtr, ytr)
        yp = clf.predict(xte)
        row = {
            "comparison_mode": mode_label,
            "confidence_filter": confidence_filter,
            "support_rows": int(len(df)),
            "support_retained": support_retained,
            "feature_set": name,
            "n_features": len(cols),
            "n_train": len(tr),
            "n_test": len(te),
            "accuracy": float(accuracy_score(yte, yp)),
            "macro_f1": float(f1_score(yte, yp, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(yte, yp)),
            "macro_recall": float(recall_score(yte, yp, average="macro", zero_division=0)),
            "macro_precision": float(precision_score(yte, yp, average="macro", zero_division=0)),
        }
        rows.append(row)
        if row["macro_f1"] > best_f1:
            best_f1 = row["macro_f1"]
            best_set = name
        fi = pd.Series(clf.feature_importances_, index=cols).sort_values(ascending=False).head(30)
        feature_importances[name] = fi.to_dict()
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False), feature_importances, best_set


def eval_h(df: pd.DataFrame, feature_sets: Dict[str, List[str]], mode_label: str, confidence_filter: str, support_retained: float) -> Tuple[pd.DataFrame, str]:
    tr, te = split_train_test(df)
    rows = []
    best_set = ""
    best_f1 = -1.0
    for name, cols in feature_sets.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        xtr = df.iloc[tr][cols].to_numpy()
        xte = df.iloc[te][cols].to_numpy()
        ytr = df.iloc[tr]["H_mode"].astype(int).to_numpy()
        yte = df.iloc[te]["H_mode"].astype(int).to_numpy()
        clf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1, class_weight="balanced_subsample")
        clf.fit(xtr, ytr)
        yp = clf.predict(xte)
        proba = clf.predict_proba(xte)[:, 1] if len(np.unique(ytr)) > 1 else np.zeros(len(yte))
        row = {
            "comparison_mode": mode_label,
            "confidence_filter": confidence_filter,
            "support_rows": int(len(df)),
            "support_retained": support_retained,
            "feature_set": name,
            "n_features": len(cols),
            "n_train": len(tr),
            "n_test": len(te),
            "accuracy": float(accuracy_score(yte, yp)),
            "precision": float(precision_score(yte, yp, zero_division=0)),
            "recall": float(recall_score(yte, yp, zero_division=0)),
            "f1": float(f1_score(yte, yp, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(yte, yp)),
            "auc": float(roc_auc_score(yte, proba)) if len(np.unique(yte)) > 1 else np.nan,
        }
        rows.append(row)
        if row["f1"] > best_f1:
            best_f1 = row["f1"]
            best_set = name
    return pd.DataFrame(rows).sort_values("f1", ascending=False), best_set


def make_rule_candidates(df: pd.DataFrame, best_depth: str, best_h: str, feature_sets: Dict[str, List[str]], mode_label: str, confidence_filter: str) -> pd.DataFrame:
    rows = []
    for tag, target in [("depth", "depth_mode_class"), ("h_mode", "H_mode")]:
        fs = best_depth if tag == "depth" else best_h
        cols = [c for c in feature_sets.get(fs, []) if c in df.columns]
        if not cols:
            continue
        means = df.groupby(target)[cols].mean(numeric_only=True)
        for cls, r in means.iterrows():
            top = r.abs().sort_values(ascending=False).head(10)
            for feat, val in top.items():
                rows.append(
                    {
                        "comparison_mode": mode_label,
                        "confidence_filter": confidence_filter,
                        "task": tag,
                        "feature_set": fs,
                        "class_label": int(cls),
                        "feature": feat,
                        "class_mean": float(val),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    modes_base = Path(args.modes_base_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = [
        ("token_diff", "token_diff", "all"),
        ("ast_exact", "ast_exact", "exact_only"),
        ("ast_exact_or_high_confidence", "ast_fuzzy", "exact_or_high"),
    ]

    all_depth = []
    all_h = []
    all_rules = []
    fi_rows = []
    scenario_summary = []

    for label, mode_folder, conf_filter in scenarios:
        mode_dir = modes_base / mode_folder
        if not mode_dir.exists():
            continue
        df, feature_sets, support_retained = prepare_features(mode_dir, label, conf_filter)
        if df.empty:
            scenario_summary.append({"comparison_mode": label, "status": "empty_after_filter"})
            continue
        depth_scores, feat_importances, best_depth = eval_depth(df, feature_sets, label, conf_filter, support_retained)
        h_scores, best_h = eval_h(df, feature_sets, label, conf_filter, support_retained)
        rules = make_rule_candidates(df, best_depth, best_h, feature_sets, label, conf_filter)

        all_depth.append(depth_scores)
        all_h.append(h_scores)
        all_rules.append(rules)
        for fs, fmap in feat_importances.items():
            for k, v in fmap.items():
                fi_rows.append(
                    {
                        "comparison_mode": label,
                        "confidence_filter": conf_filter,
                        "task": "depth_mode",
                        "feature_set": fs,
                        "feature": k,
                        "importance": float(v),
                    }
                )
        scenario_summary.append(
            {
                "comparison_mode": label,
                "support_rows": int(len(df)),
                "support_retained": float(support_retained),
                "best_depth_feature_set": best_depth,
                "best_h_feature_set": best_h,
                "best_depth_macro_f1": float(depth_scores["macro_f1"].max()) if not depth_scores.empty else np.nan,
                "best_h_f1": float(h_scores["f1"].max()) if not h_scores.empty else np.nan,
            }
        )

    depth_out = pd.concat(all_depth, ignore_index=True) if all_depth else pd.DataFrame()
    h_out = pd.concat(all_h, ignore_index=True) if all_h else pd.DataFrame()
    rules_out = pd.concat(all_rules, ignore_index=True) if all_rules else pd.DataFrame()
    fi_df = pd.DataFrame(fi_rows)

    depth_out.to_csv(OUT_DEPTH, index=False)
    h_out.to_csv(OUT_H, index=False)
    rules_out.to_csv(OUT_RULE, index=False)
    fi_df.to_csv(OUT_IMP, index=False)

    s_df = pd.DataFrame(scenario_summary)
    if s_df.empty:
        conclusion = "E. parser/reconstruction inconclusive"
    else:
        tok = s_df[s_df["comparison_mode"] == "token_diff"]
        ast = s_df[s_df["comparison_mode"] == "ast_exact_or_high_confidence"]
        ex = s_df[s_df["comparison_mode"] == "ast_exact"]
        if ex.empty or float(ex["support_retained"].iloc[0]) < 0.10:
            conclusion = "D. insufficient high-confidence site rows"
        elif tok.empty or ast.empty:
            conclusion = "E. parser/reconstruction inconclusive"
        else:
            d_gain = float(ast["best_depth_macro_f1"].iloc[0] - tok["best_depth_macro_f1"].iloc[0])
            h_gain = float(ast["best_h_f1"].iloc[0] - tok["best_h_f1"].iloc[0])
            if d_gain >= 0.10 and h_gain >= 0.10:
                conclusion = "A. AST site extraction reveals strong local forecast signal"
            elif d_gain >= 0.03 or h_gain >= 0.03:
                conclusion = "B. AST site extraction moderately improves local forecast signal"
            else:
                conclusion = "C. local signal remains weak even with better extraction"

    results = {
        "safe_target_claim": "Rewrite-site forecast V2 tests whether the weak local forecast result was caused by noisy token-diff site reconstruction rather than absence of local rewrite-site signal.",
        "grouping": "Grouped split by parent/intermediate expression proxies; fallback to chain_id.",
        "scenarios": scenario_summary,
        "conclusion": conclusion,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report_lines = [
        "# EML Rewrite-Site True Forecast V2 Report",
        "",
        "## Goal",
        "Compare token-diff vs AST-based site extraction for depth-mode and H-mode forecasting.",
        "",
        "## Comparison scenarios",
        "- token_diff mode (all reconstructed rows)",
        "- ast_exact mode (exact-only rows)",
        "- ast_exact_or_high_confidence mode (exact + high-confidence fuzzy rows)",
        "",
        "## Conclusion",
        f"- {conclusion}",
        "",
        "## Safe target claim",
        "Rewrite-site forecast V2 tests whether the weak local forecast result was caused by noisy token-diff site reconstruction rather than absence of local rewrite-site signal.",
    ]
    OUT_MD.write_text("\n".join(report_lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_DEPTH}")
    print(f"Wrote {OUT_H}")
    print(f"Wrote {OUT_IMP}")
    print(f"Wrote {OUT_RULE}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()

