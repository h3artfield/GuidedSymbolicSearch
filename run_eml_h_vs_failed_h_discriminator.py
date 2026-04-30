import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

import run_eml_basin_predictor as bp


OUT_DIR = Path("phase2_outputs") / "h_vs_failed_h_discriminator"
SCORES_CSV = OUT_DIR / "h_vs_failed_h_scores.csv"
IMPORTANCE_CSV = OUT_DIR / "h_vs_failed_h_feature_importance.csv"
LEADTIME_CSV = OUT_DIR / "h_vs_failed_h_leadtime.csv"
COMP_CTRL_CSV = OUT_DIR / "h_vs_failed_h_compression_controls.csv"
INDICATORS_CSV = OUT_DIR / "h_completion_vs_failure_indicators.csv"
EXAMPLES_CSV = OUT_DIR / "h_vs_failed_h_examples.csv"
RESULTS_JSON = OUT_DIR / "h_vs_failed_h_results.json"
REPORT_MD = OUT_DIR / "EML_H_VS_FAILED_H_DISCRIMINATOR_REPORT.md"

DICT_V3_VALIDATED = Path("phase2_outputs") / "subtype_stability_validation" / "EML_SHAPE_GRAMMAR_DICTIONARY_V3_VALIDATED.md"
PROMOTION_CSV = Path("phase2_outputs") / "subtype_stability_validation" / "subtype_promotion_decisions.csv"
R_SUB_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "r_family_subtypes.csv"
O_SUB_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "other_subtypes.csv"
SUBTYPE_ENRICH_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "subtype_feature_enrichment.csv"
NATIVE_CSV = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
DISC_CSV = Path("phase2_outputs") / "discovered_motif_reintegration" / "discovered_motif_feature_table.csv"
BASIN_SCORES_CSV = Path("phase2_outputs") / "basin_predictor" / "basin_predictor_scores.csv"
LEADTIME_SCORES_CSV = Path("phase2_outputs") / "basin_leadtime_prediction" / "leadtime_scores.csv"
COMP_BASELINE_CSV = Path("phase2_outputs") / "compression_vs_morphology_control" / "compression_vs_morphology_scores.csv"

OPTIONAL_CONTRAST_SUBTYPES = {"Other_failed_H_2", "Other_canonical_like", "Other_bridge_only"}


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


def split_indices(y: np.ndarray, test_size: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    return bp.split_indices(y, test_size=test_size, random_state=seed)


def fit_rf(X: np.ndarray, y: np.ndarray, seed: int) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=420,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
    )
    clf.fit(X, y)
    return clf


def quantile_bins(vals: np.ndarray, q: int = 4) -> np.ndarray:
    if len(vals) == 0:
        return np.array([], dtype=int)
    edges = np.quantile(vals, np.linspace(0, 1, q + 1))
    edges = np.unique(edges)
    if len(edges) <= 2:
        return np.zeros(len(vals), dtype=int)
    return np.digitize(vals, edges[1:-1], right=False).astype(int)


def eval_binary(y_true: np.ndarray, y_pred: np.ndarray, y_prob_true_h: np.ndarray, model_name: str, n_test: int) -> Dict[str, float]:
    labels = ["true_H", "failed_H"]
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal = balanced_accuracy_score(y_true, y_pred)
    p, r, f1s, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    acc = float(np.mean(y_true == y_pred))
    conf = np.maximum(y_prob_true_h, 1.0 - y_prob_true_h)
    cal_gap = float(abs(np.mean(conf) - acc))
    amb_rate = float(np.mean(np.abs(y_prob_true_h - 0.5) <= 0.10))
    out = {
        "model": model_name,
        "n_test": int(n_test),
        "macro_f1": float(macro),
        "balanced_accuracy": float(bal),
        "accuracy": acc,
        "calibration_gap": cal_gap,
        "ambiguity_rate": amb_rate,
    }
    for i, lab in enumerate(labels):
        out[f"{lab}_precision"] = float(p[i])
        out[f"{lab}_recall"] = float(r[i])
        out[f"{lab}_f1"] = float(f1s[i])
        out[f"{lab}_support"] = int(sup[i])
    return out


def top_k(rows: List[Dict], key: str, k: int = 8, reverse: bool = True) -> List[Dict]:
    return sorted(rows, key=lambda r: r.get(key, 0.0), reverse=reverse)[:k]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Touch required inputs for lineage.
    _ = DICT_V3_VALIDATED.exists()
    promotion_rows = read_csv(PROMOTION_CSV)
    r_sub = read_csv(R_SUB_CSV)
    o_sub = read_csv(O_SUB_CSV)
    subtype_enrich = read_csv(SUBTYPE_ENRICH_CSV)
    native = read_csv(NATIVE_CSV)
    disc = read_csv(DISC_CSV)
    basin_scores = read_csv(BASIN_SCORES_CSV)
    leadtime_scores = read_csv(LEADTIME_SCORES_CSV)
    comp_baseline = read_csv(COMP_BASELINE_CSV)
    if not native or not disc or not o_sub:
        raise FileNotFoundError("Missing required core inputs for H-vs-failed-H discriminator.")

    native_by_chain = {str(r["chain_id"]): r for r in native}
    disc_by_chain = {str(r["chain_id"]): r for r in disc}
    other_subtype_by_chain = {str(r["chain_id"]): str(r.get("subtype_label", "")) for r in o_sub}
    _ = {str(r["chain_id"]): str(r.get("subtype_label", "")) for r in r_sub}  # lineage only

    chain_payload = json.loads(bp.CHAIN_JSON.read_text(encoding="utf-8"))
    rec_by_chain = {str(r.get("chain_id", "")): r for r in chain_payload.get("records", [])}

    # Build rows for core and optional groups.
    rows = []
    for cid, nrow in native_by_chain.items():
        drow = disc_by_chain.get(cid)
        if drow is None:
            continue
        label = str(nrow.get("label", "Other"))
        subtype = other_subtype_by_chain.get(cid, "")
        if label == "H_family":
            group = "true_H"
            subtype_final = "H_family"
        elif subtype == "Other_failed_H":
            group = "failed_H"
            subtype_final = subtype
        elif subtype in OPTIONAL_CONTRAST_SUBTYPES:
            group = "optional_contrast"
            subtype_final = subtype
        else:
            continue

        rec = rec_by_chain.get(cid, {})
        intermediate_layer = int(f(rec.get("intermediate_layer"), 0.0))
        child_layer = int(f(rec.get("child_layer"), intermediate_layer + 1))
        lead_to_terminal = max(1, child_layer - intermediate_layer)

        r = {
            "chain_id": cid,
            "group": group,
            "subtype_label": subtype_final,
            "source_label": label,
            "intermediate_layer": intermediate_layer,
            "lead_to_terminal": lead_to_terminal,
            "parent_expr": str(rec.get("parent_expr", "")),
            "intermediate_expr": str(rec.get("intermediate_expr", "")),
            "child_expr": str(rec.get("child_expr", "")),
        }
        for k, v in nrow.items():
            if k in {"chain_id", "family", "operator", "label"}:
                continue
            r[k] = f(v)
        for k, v in drow.items():
            if k == "chain_id":
                continue
            r[k] = f(v)
        rows.append(r)

    if not rows:
        raise RuntimeError("No rows available after H/failed-H filtering.")

    # Core binary subset.
    core_rows = [r for r in rows if r["group"] in {"true_H", "failed_H"}]
    y = np.array([r["group"] for r in core_rows], dtype=object)

    completion_candidates = [
        "intermediate_exp_log_towers",
        "intermediate_two_branch_separable_forms",
        "intermediate_branch_symmetry",
        "p2i_delta_branch_symmetry",
        "intermediate_p_node_count",
        "p2i_delta_p_node_count",
        "p2i_delta_total_log_count",
        "A1_like_p_compress_step2",
        "A4_like_log_mass_cons_step2",
        "discovered_motif_collapsed_two_arm_exp_log_form_present",
        "discovered_motif_collapsed_two_arm_exp_log_form_count",
        "discovered_motif_double_exp_log_separable_branch_present",
        "discovered_motif_branch_preserving_pre_canonical_form_present",
    ]
    obstruction_candidates = [
        "intermediate_denominator_log_structures",
        "intermediate_log_anchored_branches",
        "intermediate_nested_p_ladders",
        "intermediate_branch_size_imbalance",
        "intermediate_branch_depth_imbalance",
        "p2i_delta_branch_size_imbalance",
        "p2i_delta_branch_depth_imbalance",
        "discovered_motif_denominator_log_bridge_branch_present",
        "discovered_motif_log_anchored_parent_ladder_present",
        "discovered_motif_nested_denominator_log_bridge_present",
        "discovered_motif_p_preserving_rational_bridge_present",
        "discovered_motif_asymmetric_exp_log_p_bridge_present",
    ]
    compression_controls = [
        "comp_size_delta_parent_to_intermediate",
        "comp_depth_delta_parent_to_intermediate",
        "comp_P_node_delta",
        "comp_compression_ratio",
    ]
    keyset = set(core_rows[0].keys())
    completion_keys = [k for k in completion_candidates if k in keyset]
    obstruction_keys = [k for k in obstruction_candidates if k in keyset]
    comp_keys = [k for k in compression_controls if k in keyset]
    targeted_keys = sorted(set(completion_keys + obstruction_keys + comp_keys))
    # full endpoint-blind numeric set (for benchmark)
    full_keys = sorted(
        [
            k
            for k, v in core_rows[0].items()
            if k
            not in {
                "chain_id",
                "group",
                "subtype_label",
                "source_label",
                "parent_expr",
                "intermediate_expr",
                "child_expr",
            }
            and isinstance(v, (int, float, np.floating))
        ]
    )

    X_target = np.array([[float(r.get(k, 0.0)) for k in targeted_keys] for r in core_rows], dtype=float)
    X_full = np.array([[float(r.get(k, 0.0)) for k in full_keys] for r in core_rows], dtype=float)

    tr, te = split_indices(y, test_size=0.25, seed=4040)
    y_tr, y_te = y[tr], y[te]

    clf_target = fit_rf(X_target[tr], y_tr, seed=5101)
    pred_target = clf_target.predict(X_target[te])
    proba_target = clf_target.predict_proba(X_target[te])
    idx_true_h_target = list(clf_target.classes_).index("true_H")
    p_true_h_target = proba_target[:, idx_true_h_target]
    score_target = eval_binary(y_te, pred_target, p_true_h_target, "targeted_h_completion_vs_obstruction", len(te))

    clf_full = fit_rf(X_full[tr], y_tr, seed=5102)
    pred_full = clf_full.predict(X_full[te])
    proba_full = clf_full.predict_proba(X_full[te])
    idx_true_h_full = list(clf_full.classes_).index("true_H")
    p_true_h_full = proba_full[:, idx_true_h_full]
    score_full = eval_binary(y_te, pred_full, p_true_h_full, "full_endpoint_blind_numeric", len(te))

    # Optional contrast proximity under targeted model.
    contrast_rows = [r for r in rows if r["group"] == "optional_contrast"]
    score_rows = [score_target, score_full]
    if contrast_rows:
        Xc = np.array([[float(r.get(k, 0.0)) for k in targeted_keys] for r in contrast_rows], dtype=float)
        pc = clf_target.predict_proba(Xc)[:, idx_true_h_target]
        by_sub = defaultdict(list)
        for i, r in enumerate(contrast_rows):
            by_sub[r["subtype_label"]].append(float(pc[i]))
        for st, vals in sorted(by_sub.items()):
            score_rows.append(
                {
                    "model": "optional_contrast_projection",
                    "contrast_subtype": st,
                    "n_samples": len(vals),
                    "mean_predicted_true_H_probability": float(mean(vals)),
                    "std_predicted_true_H_probability": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
                }
            )

    write_csv(SCORES_CSV, score_rows)

    # Feature importance + effects.
    mu_true = {k: float(np.mean(X_target[y == "true_H", i])) for i, k in enumerate(targeted_keys)}
    mu_fail = {k: float(np.mean(X_target[y == "failed_H", i])) for i, k in enumerate(targeted_keys)}
    std_all = {k: float(np.std(X_target[:, i], ddof=1) if np.std(X_target[:, i], ddof=1) > 1e-9 else 1.0) for i, k in enumerate(targeted_keys)}
    imp_rows = []
    indicator_rows = []
    for i, k in enumerate(targeted_keys):
        imp = float(clf_target.feature_importances_[i])
        diff = mu_true[k] - mu_fail[k]
        effect = diff / std_all[k]
        role = "completion_indicator" if diff > 0 else "failure_indicator"
        motif_group = (
            "H_like_motif"
            if k in completion_keys
            else ("obstruction_motif" if k in obstruction_keys else "compression_control")
        )
        imp_rows.append(
            {
                "feature": k,
                "importance": imp,
                "rank": 0,  # filled after sort
                "mean_true_H": mu_true[k],
                "mean_failed_H": mu_fail[k],
                "true_minus_failed": diff,
                "effect_size_std": effect,
                "motif_group": motif_group,
            }
        )
        indicator_rows.append(
            {
                "feature": k,
                "indicator_type": role,
                "motif_group": motif_group,
                "importance": imp,
                "effect_size_std": effect,
                "mean_true_H": mu_true[k],
                "mean_failed_H": mu_fail[k],
                "composite_score": abs(effect) * max(imp, 1e-9),
            }
        )
    imp_rows = sorted(imp_rows, key=lambda r: r["importance"], reverse=True)
    for i, r in enumerate(imp_rows, start=1):
        r["rank"] = i
    write_csv(IMPORTANCE_CSV, imp_rows)

    # Completion vs failure indicators.
    comp_ind = [r for r in indicator_rows if r["indicator_type"] == "completion_indicator"]
    fail_ind = [r for r in indicator_rows if r["indicator_type"] == "failure_indicator"]
    comp_ind = sorted(comp_ind, key=lambda r: r["composite_score"], reverse=True)
    fail_ind = sorted(fail_ind, key=lambda r: r["composite_score"], reverse=True)
    write_csv(INDICATORS_CSV, comp_ind[:20] + fail_ind[:20])

    # Lead-time / early-separability by intermediate layer caps.
    layer_caps = sorted(set(int(r["intermediate_layer"]) for r in core_rows))
    lead_rows = []
    for cap in layer_caps:
        idx = np.array([i for i, r in enumerate(core_rows) if int(r["intermediate_layer"]) <= cap], dtype=int)
        if len(idx) < 120:
            continue
        y_cap = y[idx]
        X_cap = X_target[idx]
        trc, tec = split_indices(y_cap, test_size=0.25, seed=6000 + cap)
        clf = fit_rf(X_cap[trc], y_cap[trc], seed=7000 + cap)
        pred = clf.predict(X_cap[tec])
        proba = clf.predict_proba(X_cap[tec])
        ih = list(clf.classes_).index("true_H")
        p_true_h = proba[:, ih]
        met = eval_binary(y_cap[tec], pred, p_true_h, "leadtime_layer_cap", len(tec))
        met["intermediate_layer_cap"] = int(cap)
        met["n_samples_available"] = int(len(idx))
        lead_rows.append(met)
    write_csv(LEADTIME_CSV, lead_rows)

    # Compression-matched validation.
    comp_ratio = np.array([float(r.get("comp_compression_ratio", 1.0)) for r in core_rows], dtype=float)
    comp_size = np.array([float(r.get("comp_size_delta_parent_to_intermediate", 0.0)) for r in core_rows], dtype=float)
    b1 = quantile_bins(comp_ratio, 4)
    b2 = quantile_bins(comp_size, 4)
    bins = np.array([int(a) * 10 + int(b) for a, b in zip(b1, b2)], dtype=int)
    comp_rows = []
    for b in sorted(set(bins[te].tolist())):
        idx_bin = np.array([i for i in te.tolist() if bins[i] == b], dtype=int)
        if len(idx_bin) < 25:
            continue
        yb = y[idx_bin]
        pb = clf_target.predict(X_target[idx_bin])
        probb = clf_target.predict_proba(X_target[idx_bin])[:, idx_true_h_target]
        met = eval_binary(yb, pb, probb, "compression_matched_bin", len(idx_bin))
        met["compression_bin"] = int(b)
        met["bin_prevalence_true_H"] = float(np.mean(yb == "true_H"))
        met["bin_mean_comp_ratio"] = float(np.mean(comp_ratio[idx_bin]))
        met["bin_mean_size_delta"] = float(np.mean(comp_size[idx_bin]))
        comp_rows.append(met)
    write_csv(COMP_CTRL_CSV, comp_rows)

    # Example chains by requested categories.
    prob_all = clf_target.predict_proba(X_target)[:, idx_true_h_target]
    pred_all = clf_target.predict(X_target)

    # corridor proxy and obstruction proxy for diagnostics
    def corridor_score(row: Dict[str, float]) -> float:
        return (
            0.35 * f(row.get("intermediate_exp_log_towers"))
            + 0.35 * f(row.get("intermediate_branch_symmetry"))
            + 0.20 * f(row.get("intermediate_two_branch_separable_forms"))
            + 0.10 * max(0.0, -f(row.get("p2i_delta_branch_size_imbalance")))
        )

    def obstruction_score(row: Dict[str, float]) -> float:
        return (
            0.30 * f(row.get("intermediate_denominator_log_structures"))
            + 0.25 * f(row.get("intermediate_branch_size_imbalance"))
            + 0.20 * f(row.get("intermediate_branch_depth_imbalance"))
            + 0.15 * f(row.get("intermediate_nested_p_ladders"))
            + 0.10 * f(row.get("intermediate_log_anchored_branches"))
        )

    ex = []
    for i, r in enumerate(core_rows):
        ex.append(
            {
                "chain_id": r["chain_id"],
                "group": r["group"],
                "predicted_group": str(pred_all[i]),
                "prob_true_H": float(prob_all[i]),
                "corridor_score": float(corridor_score(r)),
                "obstruction_score": float(obstruction_score(r)),
                "intermediate_layer": int(r["intermediate_layer"]),
                "lead_to_terminal": int(r["lead_to_terminal"]),
                "parent_expr": r["parent_expr"],
                "intermediate_expr": r["intermediate_expr"],
                "child_expr": r["child_expr"],
            }
        )

    true_success = sorted([r for r in ex if r["group"] == "true_H"], key=lambda x: x["prob_true_H"], reverse=True)[:12]
    failed_near_miss = sorted(
        [r for r in ex if r["group"] == "failed_H" and 0.40 <= r["prob_true_H"] <= 0.65],
        key=lambda x: abs(x["prob_true_H"] - 0.5),
    )[:12]
    failed_obstruction = sorted(
        [r for r in ex if r["group"] == "failed_H"],
        key=lambda x: (x["obstruction_score"], -x["prob_true_H"]),
        reverse=True,
    )[:12]
    ambiguous = sorted([r for r in ex if abs(r["prob_true_H"] - 0.5) <= 0.05], key=lambda x: abs(x["prob_true_H"] - 0.5))[:12]

    example_rows = []
    for bucket, items in [
        ("true_H_successful_canonicalization", true_success),
        ("failed_H_near_miss", failed_near_miss),
        ("failed_H_obstruction", failed_obstruction),
        ("ambiguous_H_like_chain", ambiguous),
    ]:
        for r in items:
            x = dict(r)
            x["example_bucket"] = bucket
            example_rows.append(x)
    write_csv(EXAMPLES_CSV, example_rows)

    # Summaries for key questions.
    corridor_vals = [corridor_score(r) for r in core_rows]
    corridor_thr = float(np.quantile(corridor_vals, 0.75)) if corridor_vals else 0.0
    enter_corridor_true = float(np.mean([corridor_score(r) >= corridor_thr for r in core_rows if r["group"] == "true_H"]))
    enter_corridor_fail = float(np.mean([corridor_score(r) >= corridor_thr for r in core_rows if r["group"] == "failed_H"]))
    obstruction_true = float(np.mean([obstruction_score(r) for r in core_rows if r["group"] == "true_H"]))
    obstruction_fail = float(np.mean([obstruction_score(r) for r in core_rows if r["group"] == "failed_H"]))
    earliest_good = None
    for r in sorted(lead_rows, key=lambda x: x["intermediate_layer_cap"]):
        if f(r.get("macro_f1"), 0.0) >= 0.80 and f(r.get("balanced_accuracy"), 0.0) >= 0.80:
            earliest_good = int(r["intermediate_layer_cap"])
            break

    top_completion = top_k(comp_ind, "composite_score", 10, reverse=True)
    top_failure = top_k(fail_ind, "composite_score", 10, reverse=True)

    results = {
        "safe_target_claim_tested": "Other_failed_H is a stable subtype representing H-like morphology that does not complete canonicalization. The H-vs-failed-H discriminator tests which morphological indicators separate successful H convergence from failed H-like trajectories.",
        "dataset": {
            "n_total_rows_used": len(rows),
            "n_core_binary_rows": len(core_rows),
            "counts_core": dict(Counter([r["group"] for r in core_rows])),
            "counts_optional_subtypes": dict(Counter([r["subtype_label"] for r in contrast_rows])),
        },
        "model_scores": {
            "targeted": score_target,
            "full": score_full,
        },
        "leadtime_summary": {
            "rows": lead_rows,
            "earliest_layer_cap_with_f1_and_balacc_at_least_0_80": earliest_good,
        },
        "compression_control": {
            "rows": len(comp_rows),
            "mean_macro_f1_across_bins": float(mean([r["macro_f1"] for r in comp_rows])) if comp_rows else 0.0,
            "mean_balanced_accuracy_across_bins": float(mean([r["balanced_accuracy"] for r in comp_rows])) if comp_rows else 0.0,
        },
        "corridor_vs_obstruction": {
            "corridor_entry_rate_true_H": enter_corridor_true,
            "corridor_entry_rate_failed_H": enter_corridor_fail,
            "mean_obstruction_true_H": obstruction_true,
            "mean_obstruction_failed_H": obstruction_fail,
        },
        "top_true_H_completion_indicators": top_completion,
        "top_failed_H_obstruction_indicators": top_failure,
        "optional_contrast_projection_rows": [r for r in score_rows if r.get("model") == "optional_contrast_projection"],
        "supporting_inputs_snapshot": {
            "dictionary_v3_validated_exists": DICT_V3_VALIDATED.exists(),
            "promotion_decisions": promotion_rows,
            "subtype_feature_enrichment_head": subtype_enrich[:8],
            "basin_predictor_scores_head": basin_scores[:6],
            "leadtime_scores_head": leadtime_scores[:6],
            "compression_baseline_head": comp_baseline[:6],
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Compact report.
    lines = []
    lines.append("# EML H vs Failed-H Discriminator Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("Distinguish true H-family trajectories from stable Other_failed_H trajectories using pre-terminal morphology.")
    lines.append("")
    lines.append("## Core binary classifier (endpoint-blind)")
    lines.append(
        f"- Targeted model: macro-F1 `{score_target['macro_f1']:.4f}`, balanced accuracy `{score_target['balanced_accuracy']:.4f}`, ambiguity rate `{score_target['ambiguity_rate']:.4f}`"
    )
    lines.append(
        f"- Full numeric model: macro-F1 `{score_full['macro_f1']:.4f}`, balanced accuracy `{score_full['balanced_accuracy']:.4f}`, ambiguity rate `{score_full['ambiguity_rate']:.4f}`"
    )
    lines.append("")
    lines.append("## Corridor and obstruction diagnostics")
    lines.append(f"- Corridor-entry share (proxy): true_H `{enter_corridor_true:.4f}` vs failed_H `{enter_corridor_fail:.4f}`")
    lines.append(f"- Mean obstruction score: true_H `{obstruction_true:.4f}` vs failed_H `{obstruction_fail:.4f}`")
    lines.append("")
    lines.append("## Lead-time separability")
    lines.append(f"- Earliest intermediate-layer cap with macro-F1 and balanced accuracy >= 0.80: `{earliest_good}`")
    lines.append("")
    lines.append("## Top indicators")
    lines.append("- Top true_H completion indicators:")
    for r in top_completion[:6]:
        lines.append(f"  - `{r['feature']}` (importance={r['importance']:.4f}, effect={r['effect_size_std']:.3f})")
    lines.append("- Top failed_H obstruction indicators:")
    for r in top_failure[:6]:
        lines.append(f"  - `{r['feature']}` (importance={r['importance']:.4f}, effect={r['effect_size_std']:.3f})")
    lines.append("")
    lines.append("## Safe claim")
    lines.append(results["safe_target_claim_tested"])
    lines.append("")
    lines.append("Caveat: empirical Phase-2 evidence over proxy labels and feature-derived taxonomy; not a Lean theorem, not a causal claim, and no Lean core or theorem-stack changes were made.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {SCORES_CSV}")
    print(f"Wrote {IMPORTANCE_CSV}")
    print(f"Wrote {LEADTIME_CSV}")
    print(f"Wrote {COMP_CTRL_CSV}")
    print(f"Wrote {INDICATORS_CSV}")
    print(f"Wrote {EXAMPLES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
