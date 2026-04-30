import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

import run_eml_basin_predictor as bp


OUT_DIR = Path("phase2_outputs") / "soft_visibility_tiers"
TIER_SCORES_CSV = OUT_DIR / "soft_visibility_tier_scores.csv"
TIER_CALIB_CSV = OUT_DIR / "soft_visibility_tier_calibration.csv"
TIER_FEAT_CSV = OUT_DIR / "soft_visibility_tier_feature_means.csv"
TIER_LEAD_CSV = OUT_DIR / "soft_visibility_tier_leadtime.csv"
TIER_ERR_CSV = OUT_DIR / "soft_visibility_tier_errors.csv"
COLLAPSED_CSV = OUT_DIR / "collapsed_tier_comparison.csv"
RESULTS_JSON = OUT_DIR / "soft_visibility_tiers_results.json"
REPORT_MD = OUT_DIR / "EML_SOFT_VISIBILITY_TIERS_REPORT.md"

PHASE_TABLE = Path("phase2_outputs") / "rewrite_trajectory_phase_map" / "trajectory_phase_table.csv"
FAIL_TAX = Path("phase2_outputs") / "visibility_failure_audit" / "failure_taxonomy.csv"
AMBIG_EX = Path("phase2_outputs") / "basin_visibility_threshold" / "ambiguous_chain_examples.csv"
VIS_THRESH = Path("phase2_outputs") / "basin_visibility_threshold" / "threshold_sweep_scores.csv"
LEAD_SCORES = Path("phase2_outputs") / "basin_leadtime_prediction" / "leadtime_scores.csv"

LABELS = bp.LABELS_MAIN


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def f(x, default=0.0) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def tier5(conf: float) -> str:
    if conf >= 0.80:
        return "hard basin-visible"
    if conf >= 0.75:
        return "likely basin-visible"
    if conf >= 0.70:
        return "soft basin-visible"
    if conf >= 0.60:
        return "emerging basin-visible"
    return "ambiguous"


def tier3(conf: float) -> str:
    if conf >= 0.75:
        return "visible"
    if conf >= 0.60:
        return "emerging"
    return "ambiguous"


def metric_block(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if len(y_true) == 0:
        return {"macro_f1": None, "balanced_accuracy": None}
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def per_class(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if len(y_true) == 0:
        return {}
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    out = {}
    for i, lab in enumerate(LABELS):
        out[f"{lab}_precision"] = float(p[i])
        out[f"{lab}_recall"] = float(r[i])
        out[f"{lab}_f1"] = float(f1[i])
        out[f"{lab}_support"] = int(sup[i])
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Rebuild full held-out predictor outputs (strict endpoint-blind)
    ds = bp.build_dataset()
    feat = bp.feature_sets(ds.rows)
    X = bp.matrix(ds.rows, feat["all_endpoint_blind_L2_model"])
    y = np.array(ds.labels)
    tr, te = bp.split_indices(y, test_size=0.25, random_state=2026)
    clf = bp.fit_model(X[tr], y[tr], random_state=3001)
    pred = clf.predict(X[te])
    proba = clf.predict_proba(X[te])
    maxp = np.max(proba, axis=1)

    # Optional failure causes from existing audit artifacts (best-effort join on chain_id).
    fail_tax = {r["chain_id"]: r.get("taxonomy_reason", "") for r in read_csv(FAIL_TAX)}
    ambig_causes = {r["chain_id"]: r.get("ambiguity_causes", "") for r in read_csv(AMBIG_EX)}

    pred_rows = []
    for k, idx in enumerate(te):
        cid = str(ds.meta[idx].get("chain_id", ""))
        t5 = tier5(float(maxp[k]))
        t3 = tier3(float(maxp[k]))
        true = y[idx]
        p = pred[k]
        correct = int(true == p)
        cause = ""
        if correct == 0:
            cause = fail_tax.get(cid, "") or ambig_causes.get(cid, "") or "prediction_error"
        pred_rows.append(
            {
                "chain_id": cid,
                "true_label": true,
                "pred_label": p,
                "confidence": float(maxp[k]),
                "tier5": t5,
                "tier3": t3,
                "correct": correct,
                "error_cause": cause,
                # morphology proxies from held-out row features
                "exp_log_towers": float(ds.rows[idx].get("intermediate_exp_log_towers", 0.0)),
                "denominator_log_structures": float(ds.rows[idx].get("intermediate_denominator_log_structures", 0.0)),
                "branch_symmetry": float(ds.rows[idx].get("intermediate_branch_symmetry", 0.0)),
                "branch_imbalance": float(ds.rows[idx].get("intermediate_branch_size_imbalance", 0.0)),
            }
        )

    # Tier scores/calibration/errors from prediction rows
    tier_score_rows = []
    tier_calib_rows = []
    tier_err_rows = []
    for t in ["hard basin-visible", "likely basin-visible", "soft basin-visible", "emerging basin-visible", "ambiguous"]:
        rows = [r for r in pred_rows if r["tier5"] == t]
        n = len(rows)
        pct = n / len(pred_rows) if pred_rows else 0.0
        yt = np.array([r["true_label"] for r in rows], dtype=object)
        yp = np.array([r["pred_label"] for r in rows], dtype=object)
        m = metric_block(yt, yp)
        pc = per_class(yt, yp)
        acc = (mean([r["correct"] for r in rows]) if rows else 0.0)
        ece = abs((mean([r["confidence"] for r in rows]) if rows else 0.0) - acc)
        tier_score_rows.append(
            {
                "tier": t,
                "count": n,
                "percentage": pct,
                "macro_f1": m["macro_f1"],
                "balanced_accuracy": m["balanced_accuracy"],
                **pc,
            }
        )
        tier_calib_rows.append(
            {
                "tier": t,
                "count": n,
                "mean_confidence": (mean([r["confidence"] for r in rows]) if rows else None),
                "accuracy": acc,
                "abs_calibration_gap": ece,
            }
        )
        causes = Counter([r["error_cause"] for r in rows if r["correct"] == 0 and r["error_cause"]])
        tier_err_rows.append(
            {
                "tier": t,
                "count": n,
                "error_rate": (1.0 - acc if rows else None),
                "dominant_failure_modes": json.dumps(dict(causes.most_common(5))),
            }
        )

    # Tier morphology means from prediction rows
    tier_feat_rows = []
    for t in ["hard basin-visible", "likely basin-visible", "soft basin-visible", "emerging basin-visible", "ambiguous"]:
        rows = [r for r in pred_rows if r["tier5"] == t]
        tier_feat_rows.append(
            {
                "tier": t,
                "count": len(rows),
                "avg_exp_log_tower_count": (mean([r["exp_log_towers"] for r in rows]) if rows else None),
                "avg_denominator_log_structure_count": (mean([r["denominator_log_structures"] for r in rows]) if rows else None),
                "avg_branch_symmetry": (mean([r["branch_symmetry"] for r in rows]) if rows else None),
                "avg_branch_imbalance": (mean([r["branch_imbalance"] for r in rows]) if rows else None),
            }
        )

    # Lead-time + bridge corridor means by tier from phase map rows.
    phase_rows = read_csv(PHASE_TABLE)
    tier_lead_rows = []
    for t in ["hard basin-visible", "likely basin-visible", "soft basin-visible", "emerging basin-visible", "ambiguous"]:
        rows = [r for r in phase_rows if tier5(f(r.get("endpoint_blind_confidence"))) == t]
        tier_lead_rows.append(
            {
                "tier": t,
                "count": len(rows),
                "avg_lead_to_terminal": (mean([f(r.get("distance_to_terminal")) for r in rows]) if rows else None),
                "avg_bridge_corridor_score": (mean([f(r.get("bridge_corridor_score")) for r in rows]) if rows else None),
                "avg_exp_log_tower_count": (mean([f(r.get("exp_log_towers")) for r in rows]) if rows else None),
                "avg_denominator_log_structure_count": (mean([f(r.get("denominator_log_structures")) for r in rows]) if rows else None),
                "avg_branch_symmetry": (mean([f(r.get("branch_symmetry")) for r in rows]) if rows else None),
                "avg_branch_imbalance": (mean([f(r.get("branch_imbalance")) for r in rows]) if rows else None),
            }
        )

    # Collapsed 3-tier comparison
    collapsed_rows = []
    for t in ["visible", "emerging", "ambiguous"]:
        rows = [r for r in pred_rows if r["tier3"] == t]
        yt = np.array([r["true_label"] for r in rows], dtype=object)
        yp = np.array([r["pred_label"] for r in rows], dtype=object)
        m = metric_block(yt, yp)
        acc = (mean([r["correct"] for r in rows]) if rows else 0.0)
        collapsed_rows.append(
            {
                "collapsed_tier": t,
                "count": len(rows),
                "percentage": (len(rows) / len(pred_rows) if pred_rows else 0.0),
                "macro_f1": m["macro_f1"],
                "balanced_accuracy": m["balanced_accuracy"],
                "error_rate": (1.0 - acc if rows else None),
                "mean_confidence": (mean([r["confidence"] for r in rows]) if rows else None),
            }
        )

    # Model recommendation A/B/C
    # A binary visible/absent(>=0.80 vs <0.80), B five-tier, C three-tier.
    hard = next((r for r in tier_score_rows if r["tier"] == "hard basin-visible"), None)
    likely = next((r for r in tier_score_rows if r["tier"] == "likely basin-visible"), None)
    soft = next((r for r in tier_score_rows if r["tier"] == "soft basin-visible"), None)
    emerg = next((r for r in tier_score_rows if r["tier"] == "emerging basin-visible"), None)
    amb = next((r for r in tier_score_rows if r["tier"] == "ambiguous"), None)
    vis3 = next((r for r in collapsed_rows if r["collapsed_tier"] == "visible"), None)
    em3 = next((r for r in collapsed_rows if r["collapsed_tier"] == "emerging"), None)
    am3 = next((r for r in collapsed_rows if r["collapsed_tier"] == "ambiguous"), None)

    # decide if likely meaningfully distinct from hard; if not, collapse.
    hard_likely_gap = None
    if hard and likely and hard["macro_f1"] is not None and likely["macro_f1"] is not None:
        hard_likely_gap = abs(hard["macro_f1"] - likely["macro_f1"])
    soft_vs_amb_gain = None
    if soft and amb and soft["macro_f1"] is not None and amb["macro_f1"] is not None:
        soft_vs_amb_gain = soft["macro_f1"] - amb["macro_f1"]

    if hard_likely_gap is not None and hard_likely_gap < 0.05 and (soft_vs_amb_gain is None or soft_vs_amb_gain > 0.03):
        recommendation = "C_three_tier_graded_visibility"
    elif hard_likely_gap is not None and hard_likely_gap >= 0.05:
        recommendation = "B_five_tier_graded_visibility"
    else:
        recommendation = "C_three_tier_graded_visibility"

    # include context from prior outputs
    vis_thresh_rows = read_csv(VIS_THRESH)
    lead_rows = read_csv(LEAD_SCORES)

    write_csv(TIER_SCORES_CSV, tier_score_rows)
    write_csv(TIER_CALIB_CSV, tier_calib_rows)
    write_csv(TIER_FEAT_CSV, tier_feat_rows)
    write_csv(TIER_LEAD_CSV, tier_lead_rows)
    write_csv(TIER_ERR_CSV, tier_err_rows)
    write_csv(COLLAPSED_CSV, collapsed_rows)

    out_json = {
        "n_predictions": len(pred_rows),
        "five_tier_scores": tier_score_rows,
        "five_tier_calibration": tier_calib_rows,
        "five_tier_feature_means": tier_feat_rows,
        "five_tier_leadtime": tier_lead_rows,
        "five_tier_errors": tier_err_rows,
        "collapsed_tier_comparison": collapsed_rows,
        "tier_deltas": {
            "hard_vs_likely_macro_f1_gap": hard_likely_gap,
            "soft_vs_ambiguous_macro_f1_gain": soft_vs_amb_gain,
        },
        "recommendation": recommendation,
        "safe_claim_tested": "Basin visibility in EML rewrite trajectories is graded. Higher confidence tiers should show higher predictive reliability, stronger basin-facing morphology, and shorter lead-to-terminal distance.",
        "supporting_context": {
            "visibility_threshold_rows": vis_thresh_rows[:8],
            "leadtime_rows": lead_rows[:8],
        },
    }
    RESULTS_JSON.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # report
    lines = []
    lines.append("# EML Soft Visibility Tiers Report")
    lines.append("")
    lines.append("This is an empirical tier-validation study, not a theorem proof.")
    lines.append("")
    lines.append("## Tier definition")
    lines.append("- hard basin-visible: confidence >= 0.80")
    lines.append("- likely basin-visible: confidence >= 0.75 and < 0.80")
    lines.append("- soft basin-visible: confidence >= 0.70 and < 0.75")
    lines.append("- emerging basin-visible: confidence >= 0.60 and < 0.70")
    lines.append("- ambiguous: confidence < 0.60")
    lines.append("")
    lines.append("## Main questions")
    lines.append("1) Higher tiers should show better reliability.")
    lines.append("2) Higher tiers should occur closer to terminal.")
    lines.append("3) Higher tiers should show stronger morphology (Exp-Log towers, denominator-log, symmetry, corridor).")
    lines.append("")
    lines.append("## Key outputs")
    lines.append(f"- Five-tier scores: `{TIER_SCORES_CSV}`")
    lines.append(f"- Calibration: `{TIER_CALIB_CSV}`")
    lines.append(f"- Feature means: `{TIER_FEAT_CSV}`")
    lines.append(f"- Lead-time means: `{TIER_LEAD_CSV}`")
    lines.append(f"- Error modes: `{TIER_ERR_CSV}`")
    lines.append(f"- Collapsed 3-tier comparison: `{COLLAPSED_CSV}`")
    lines.append("")
    lines.append("## Recommended final model")
    lines.append(f"- Recommendation: `{recommendation}`.")
    if recommendation == "C_three_tier_graded_visibility":
        lines.append("- Proposed collapsed tiers: visible (>=0.75), emerging (>=0.60 and <0.75), ambiguous (<0.60).")
    lines.append("")
    lines.append("## Safe claim")
    lines.append(out_json["safe_claim_tested"])

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {TIER_SCORES_CSV}")
    print(f"Wrote {TIER_CALIB_CSV}")
    print(f"Wrote {TIER_FEAT_CSV}")
    print(f"Wrote {TIER_LEAD_CSV}")
    print(f"Wrote {TIER_ERR_CSV}")
    print(f"Wrote {COLLAPSED_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
