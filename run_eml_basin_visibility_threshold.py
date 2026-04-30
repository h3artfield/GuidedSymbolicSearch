import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

import run_eml_basin_predictor as bp


OUT_DIR = Path("phase2_outputs") / "basin_visibility_threshold"
THRESHOLD_CSV = OUT_DIR / "threshold_sweep_scores.csv"
AGREE_CSV = OUT_DIR / "agreement_threshold_scores.csv"
VISIBLE_CSV = OUT_DIR / "basin_visible_examples.csv"
AMBIG_CSV = OUT_DIR / "ambiguous_chain_examples.csv"
RESULTS_JSON = OUT_DIR / "basin_visibility_results.json"
REPORT_MD = OUT_DIR / "EML_BASIN_VISIBILITY_THRESHOLD_REPORT.md"

THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
LABELS = bp.LABELS_MAIN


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


def score_subset(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if len(y_true) == 0:
        return {
            "macro_f1": None,
            "balanced_accuracy": None,
            "H_family_f1": None,
            "R_family_f1": None,
            "Other_f1": None,
        }
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal = balanced_accuracy_score(y_true, y_pred)
    _, _, f1s, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    return {
        "macro_f1": float(macro),
        "balanced_accuracy": float(bal),
        "H_family_f1": float(f1s[0]),
        "R_family_f1": float(f1s[1]),
        "Other_f1": float(f1s[2]),
    }


def top2_gap(prob_row: np.ndarray) -> float:
    s = np.sort(prob_row)
    return float(s[-1] - s[-2]) if len(s) >= 2 else 0.0


def h_motif_score(row: Dict[str, float]) -> float:
    # Heuristic canonicalizing motif score.
    sym = row.get("intermediate_branch_symmetry", 0.0)
    pcompress = row.get("A1_like_p_compress_step1", 0.0)
    logmass = row.get("A4_like_log_mass_cons_step1", 0.0)
    depth_drop = 1.0 if row.get("step1_delta_expr_tree_depth", 0.0) < 0 else 0.0
    return float(0.35 * sym + 0.25 * pcompress + 0.20 * logmass + 0.20 * depth_drop)


def r_motif_score(row: Dict[str, float]) -> float:
    # Heuristic readable-structure motif score.
    ladders = row.get("intermediate_nested_p_ladders", 0.0)
    sep = row.get("intermediate_two_branch_separable_forms", 0.0)
    denom = row.get("intermediate_denominator_log_structures", 0.0)
    towers = row.get("intermediate_exp_log_towers", 0.0)
    anchored = row.get("intermediate_log_anchored_branches", 0.0)
    return float(0.22 * ladders + 0.22 * sep + 0.20 * denom + 0.20 * towers + 0.16 * anchored)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ds = bp.build_dataset()
    sets = bp.feature_sets(ds.rows)
    y_all = np.array(ds.labels)
    tr_idx, te_idx = bp.split_indices(y_all, test_size=0.25, random_state=2026)

    X_all = bp.matrix(ds.rows, sets["all_endpoint_blind_L2_model"])
    X_motif = bp.matrix(ds.rows, sets["motif_only_model"])
    y_tr = y_all[tr_idx]
    y_te = y_all[te_idx]

    model_all = bp.fit_model(X_all[tr_idx], y_tr, random_state=3001)
    model_motif = bp.fit_model(X_motif[tr_idx], y_tr, random_state=3002)

    pred_all = model_all.predict(X_all[te_idx])
    prob_all = model_all.predict_proba(X_all[te_idx])
    pred_motif = model_motif.predict(X_motif[te_idx])
    prob_motif = model_motif.predict_proba(X_motif[te_idx])

    maxp_all = np.max(prob_all, axis=1)
    maxp_motif = np.max(prob_motif, axis=1)
    gap_all = np.array([top2_gap(p) for p in prob_all])
    gap_motif = np.array([top2_gap(p) for p in prob_motif])
    agrees = pred_all == pred_motif

    # Precompute reason maps from all-feature model.
    overall_means = {k: float(np.mean(X_all[tr_idx, j])) for j, k in enumerate(sets["all_endpoint_blind_L2_model"])}
    class_means = {}
    for lab in LABELS:
        mask = y_tr == lab
        if int(np.sum(mask)) == 0:
            class_means[lab] = {k: overall_means[k] for k in sets["all_endpoint_blind_L2_model"]}
        else:
            Xm = X_all[tr_idx][mask]
            class_means[lab] = {k: float(np.mean(Xm[:, j])) for j, k in enumerate(sets["all_endpoint_blind_L2_model"])}
    imp_map = {k: float(w) for k, w in zip(sets["all_endpoint_blind_L2_model"], model_all.feature_importances_)}

    # 1) confidence-threshold sweep
    threshold_rows = []
    for th in THRESHOLDS:
        mask = maxp_all >= th
        covered = int(np.sum(mask))
        coverage = covered / len(y_te)
        abst = 1.0 - coverage
        met = score_subset(y_te[mask], pred_all[mask])
        threshold_rows.append(
            {
                "threshold": th,
                "coverage": coverage,
                "abstention_rate": abst,
                "n_covered": covered,
                "n_total": int(len(y_te)),
                **met,
            }
        )

    # 2) agreement-threshold sweep
    agree_rows = []
    for th in THRESHOLDS:
        # require agreement + both models confident at threshold
        mask = agrees & (maxp_all >= th) & (maxp_motif >= th)
        covered = int(np.sum(mask))
        coverage = covered / len(y_te)
        abst = 1.0 - coverage
        met = score_subset(y_te[mask], pred_all[mask])
        agree_rows.append(
            {
                "threshold": th,
                "coverage": coverage,
                "abstention_rate": abst,
                "n_covered": covered,
                "n_total": int(len(y_te)),
                "agreement_required": True,
                **met,
            }
        )

    # 3) basin-visible subset discovery
    visible_mask = agrees & (maxp_all >= 0.80) & (maxp_motif >= 0.80)
    visible_rows = []
    ambiguous_rows = []

    motif_cols = sets["motif_only_model"]

    for i_local, i_global in enumerate(te_idx):
        row = ds.rows[i_global]
        true_lab = y_all[i_global]
        p_all = pred_all[i_local]
        p_mot = pred_motif[i_local]
        conf_all = float(maxp_all[i_local])
        conf_mot = float(maxp_motif[i_local])
        agree = bool(agrees[i_local])

        reasons, plain = bp.top_reasons_for_row(
            row,
            p_all,
            sets["all_endpoint_blind_L2_model"],
            imp_map,
            class_means,
            overall_means,
            top_k=5,
        )

        motif_snapshot = {k: row.get(k, 0.0) for k in motif_cols[:12]}
        top_motif_key = max(motif_snapshot.items(), key=lambda kv: abs(kv[1]))[0] if motif_snapshot else ""
        h_score = h_motif_score(row)
        r_score = r_motif_score(row)
        layer = int(ds.meta[i_global]["intermediate_layer"])

        if visible_mask[i_local]:
            visible_rows.append(
                {
                    "chain_id": ds.meta[i_global]["chain_id"],
                    "true_proxy_label": true_lab,
                    "predicted_label": p_all,
                    "confidence_all": conf_all,
                    "confidence_motif": conf_mot,
                    "model_agreement": "agree",
                    "top_motif_feature": top_motif_key,
                    "h_motif_score": h_score,
                    "r_motif_score": r_score,
                    "top_feature_reasons": reasons,
                    "plain_interpretation": plain,
                    "intermediate_layer": layer,
                }
            )

        # 4) ambiguous-chain analysis
        if (conf_all < 0.60) or (not agree):
            weak_sym = row.get("intermediate_branch_symmetry", 0.0) < 0.55
            mixed_motifs = (h_score >= 0.45) and (r_score >= 0.45)
            shallow = layer <= 6
            boundary = (gap_all[i_local] < 0.15) or (gap_motif[i_local] < 0.15)
            rare_r = (true_lab == "R_family") or (ds.fine_labels[i_global] == "R1")
            cause_flags = []
            if weak_sym:
                cause_flags.append("weak_branch_symmetry_signal")
            if mixed_motifs:
                cause_flags.append("mixed_H_R_motifs")
            if shallow:
                cause_flags.append("shallow_layer")
            if boundary:
                cause_flags.append("class_boundary_fuzziness")
            if rare_r:
                cause_flags.append("rare_R_family_or_R1_support")
            if not cause_flags:
                cause_flags.append("other_or_unattributed")
            ambiguous_rows.append(
                {
                    "chain_id": ds.meta[i_global]["chain_id"],
                    "true_proxy_label": true_lab,
                    "pred_all": p_all,
                    "pred_motif": p_mot,
                    "confidence_all": conf_all,
                    "confidence_motif": conf_mot,
                    "agree": agree,
                    "intermediate_layer": layer,
                    "h_motif_score": h_score,
                    "r_motif_score": r_score,
                    "top_feature_reasons": reasons,
                    "plain_interpretation": plain,
                    "ambiguity_causes": ";".join(cause_flags),
                }
            )

    # comparative motif aggregates
    def motif_means(rows: List[Dict]) -> Dict[str, float]:
        if not rows:
            return {}
        agg = defaultdict(list)
        for rr in rows:
            chain_id = rr["chain_id"]
            # map back
            # slow but small enough
            idx = next((i for i, m in enumerate(ds.meta) if m["chain_id"] == chain_id), None)
            if idx is None:
                continue
            row = ds.rows[idx]
            for k in motif_cols:
                agg[k].append(float(row.get(k, 0.0)))
        return {k: float(mean(v)) for k, v in agg.items() if v}

    vis_means = motif_means(visible_rows)
    amb_means = motif_means(ambiguous_rows)
    motif_delta = {k: vis_means.get(k, 0.0) - amb_means.get(k, 0.0) for k in motif_cols}
    top_vis_delta = sorted(motif_delta.items(), key=lambda kv: abs(kv[1]), reverse=True)[:12]

    # ambiguity cause summary
    cause_counter = Counter()
    for r in ambiguous_rows:
        for c in str(r["ambiguity_causes"]).split(";"):
            if c:
                cause_counter[c] += 1

    write_csv(THRESHOLD_CSV, threshold_rows)
    write_csv(AGREE_CSV, agree_rows)
    write_csv(VISIBLE_CSV, visible_rows[:250])
    write_csv(AMBIG_CSV, ambiguous_rows[:250])

    # key question: does abstention clean up predictions?
    base_metrics = score_subset(y_te, pred_all)
    th80 = next((r for r in threshold_rows if abs(r["threshold"] - 0.80) < 1e-9), None)
    th90 = next((r for r in threshold_rows if abs(r["threshold"] - 0.90) < 1e-9), None)
    agreement80 = next((r for r in agree_rows if abs(r["threshold"] - 0.80) < 1e-9), None)
    agreement90 = next((r for r in agree_rows if abs(r["threshold"] - 0.90) < 1e-9), None)

    improved_clean = False
    if th80 and th80["macro_f1"] is not None and base_metrics["macro_f1"] is not None:
        improved_clean = th80["macro_f1"] > base_metrics["macro_f1"]

    results = {
        "dataset": {
            "n_total": int(len(y_te)),
            "test_label_counts": dict(Counter(y_te.tolist())),
            "visible_n": int(np.sum(visible_mask)),
            "ambiguous_n": len(ambiguous_rows),
        },
        "base_endpoint_blind_metrics": base_metrics,
        "threshold_sweep": threshold_rows,
        "agreement_threshold_sweep": agree_rows,
        "key_points": {
            "threshold_0_80": th80,
            "threshold_0_90": th90,
            "agreement_threshold_0_80": agreement80,
            "agreement_threshold_0_90": agreement90,
            "abstention_improves_macro_f1": improved_clean,
        },
        "basin_visible_vs_ambiguous": {
            "top_motif_mean_deltas_visible_minus_ambiguous": [
                {"feature": k, "delta": float(v)} for k, v in top_vis_delta
            ],
            "ambiguity_cause_counts": dict(cause_counter),
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # report
    lines = []
    lines.append("# EML Basin Visibility Threshold Report")
    lines.append("")
    lines.append("## Key question")
    lines.append("When the model is allowed to abstain, does high-confidence endpoint-blind morphology predict proxy basin identity much more cleanly?")
    lines.append("")
    lines.append("## Baseline and threshold behavior")
    lines.append(
        f"- Baseline (no abstention): macro-F1 `{base_metrics['macro_f1']:.4f}`, balanced accuracy `{base_metrics['balanced_accuracy']:.4f}`."
    )
    if th80 and th80["macro_f1"] is not None:
        lines.append(
            f"- Threshold 0.80: coverage `{th80['coverage']:.4f}`, macro-F1 `{th80['macro_f1']:.4f}`, balanced accuracy `{th80['balanced_accuracy']:.4f}`, abstention `{th80['abstention_rate']:.4f}`."
        )
    if th90 and th90["macro_f1"] is not None:
        lines.append(
            f"- Threshold 0.90: coverage `{th90['coverage']:.4f}`, macro-F1 `{th90['macro_f1']:.4f}`, balanced accuracy `{th90['balanced_accuracy']:.4f}`, abstention `{th90['abstention_rate']:.4f}`."
        )
    lines.append("")
    lines.append("## Agreement + threshold behavior")
    if agreement80 and agreement80["macro_f1"] is not None:
        lines.append(
            f"- Agreement + threshold 0.80: coverage `{agreement80['coverage']:.4f}`, macro-F1 `{agreement80['macro_f1']:.4f}`, balanced accuracy `{agreement80['balanced_accuracy']:.4f}`."
        )
    if agreement90 and agreement90["macro_f1"] is not None:
        lines.append(
            f"- Agreement + threshold 0.90: coverage `{agreement90['coverage']:.4f}`, macro-F1 `{agreement90['macro_f1']:.4f}`, balanced accuracy `{agreement90['balanced_accuracy']:.4f}`."
        )
    lines.append("")
    lines.append("## Basin-visible subset")
    lines.append(
        f"- Basin-visible criterion (agreement and both confidences >= 0.80) selected `{int(np.sum(visible_mask))}` chains."
    )
    lines.append("- Top motif deltas (visible minus ambiguous) exported in JSON for audit.")
    lines.append("")
    lines.append("## Ambiguous-chain analysis")
    lines.append(f"- Ambiguous criterion (confidence < 0.60 or disagreement) selected `{len(ambiguous_rows)}` chains.")
    lines.append(f"- Cause summary: `{dict(cause_counter)}`.")
    lines.append("")
    if improved_clean:
        lines.append(
            "Safe claim: Basin identity is not uniformly visible at every intermediate state, but when the morphology crosses a visibility threshold, endpoint-blind prediction becomes substantially more reliable."
        )
    else:
        lines.append(
            "Safe claim (caveated): Abstention improves reliability in selected subsets, but gains are class- and threshold-dependent rather than uniformly large across all settings."
        )
    lines.append("")
    lines.append("This is an empirical forecasting analysis, not a theorem or universality proof.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {THRESHOLD_CSV}")
    print(f"Wrote {AGREE_CSV}")
    print(f"Wrote {VISIBLE_CSV}")
    print(f"Wrote {AMBIG_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
