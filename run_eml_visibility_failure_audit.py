import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional


ROOT = Path("phase2_outputs")
PHASE_TABLE = ROOT / "rewrite_trajectory_phase_map" / "trajectory_phase_table.csv"
BRIDGE_VIS = ROOT / "rewrite_trajectory_phase_map" / "bridge_to_visibility_stats.csv"
NATIVE_TABLE = ROOT / "multiscale_phase2_native" / "native_chain_feature_table.csv"
PRED_EXAMPLES = ROOT / "basin_predictor" / "basin_predictor_example_predictions.csv"
VIS_THRESH = ROOT / "basin_visibility_threshold" / "threshold_sweep_scores.csv"
LEAD_SCORES = ROOT / "basin_leadtime_prediction" / "leadtime_scores.csv"

OUT_DIR = ROOT / "visibility_failure_audit"
GROUPS_CSV = OUT_DIR / "visibility_failure_groups.csv"
RELAX_CSV = OUT_DIR / "threshold_relaxation.csv"
NEARMISS_CSV = OUT_DIR / "near_miss_chains.csv"
TAXONOMY_CSV = OUT_DIR / "failure_taxonomy.csv"
DIFF_CSV = OUT_DIR / "visible_vs_absent_feature_differences.csv"
BRIDGE_WO_VIS_CSV = OUT_DIR / "bridge_without_visibility_analysis.csv"
RESULTS_JSON = OUT_DIR / "visibility_failure_audit_results.json"
REPORT_MD = OUT_DIR / "EML_VISIBILITY_FAILURE_AUDIT_REPORT.md"


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def f(x, default=0.0) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def i(x, default=0) -> int:
    try:
        if x is None or x == "":
            return default
        return int(float(x))
    except Exception:
        return default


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


def summarize_chain_layers(layer_rows: List[Dict[str, str]]) -> Dict[str, object]:
    confs = [f(r.get("endpoint_blind_confidence")) for r in layer_rows]
    motif_confs = [f(r.get("motif_only_confidence")) for r in layer_rows]
    by_layer = defaultdict(list)
    for r in layer_rows:
        by_layer[i(r.get("layer"))].append(f(r.get("endpoint_blind_confidence")))
    layer_stats = {k: mean(v) for k, v in by_layer.items() if v}

    terminal_label = layer_rows[-1].get("terminal_proxy_label", "") if layer_rows else ""
    terminal_layer = i(layer_rows[-1].get("terminal_layer")) if layer_rows else 0
    max_conf = max(confs) if confs else 0.0
    closest_080 = min([abs(c - 0.80) for c in confs], default=1.0)
    reach_060 = max_conf >= 0.60
    reach_070 = max_conf >= 0.70
    reach_075 = max_conf >= 0.75

    branch_sym = mean([f(r.get("branch_symmetry")) for r in layer_rows]) if layer_rows else 0.0
    depth_red = mean([abs(f(r.get("delta_depth"))) for r in layer_rows]) if layer_rows else 0.0
    local_score = mean([f(r.get("local_law_score")) for r in layer_rows]) if layer_rows else 0.0
    bridge_score = mean([f(r.get("bridge_corridor_score")) for r in layer_rows]) if layer_rows else 0.0
    h_motif = mean([f(r.get("nested_p_ladders")) + f(r.get("branch_symmetry")) + f(r.get("exp_log_towers")) for r in layer_rows]) if layer_rows else 0.0
    r_motif = mean([f(r.get("two_branch_separable_forms")) + f(r.get("denominator_log_structures")) + f(r.get("log_anchored_branches")) for r in layer_rows]) if layer_rows else 0.0
    conflict = min(h_motif, r_motif) / max(1e-9, max(h_motif, r_motif))
    ambiguity = 1.0 - max_conf

    motifs = {
        "nested_p_ladders": mean([f(r.get("nested_p_ladders")) for r in layer_rows]) if layer_rows else 0.0,
        "exp_log_towers": mean([f(r.get("exp_log_towers")) for r in layer_rows]) if layer_rows else 0.0,
        "denominator_log_structures": mean([f(r.get("denominator_log_structures")) for r in layer_rows]) if layer_rows else 0.0,
        "log_anchored_branches": mean([f(r.get("log_anchored_branches")) for r in layer_rows]) if layer_rows else 0.0,
        "two_branch_separable_forms": mean([f(r.get("two_branch_separable_forms")) for r in layer_rows]) if layer_rows else 0.0,
    }

    return {
        "terminal_proxy_label": terminal_label,
        "terminal_layer": terminal_layer,
        "max_confidence": max_conf,
        "mean_confidence": (mean(confs) if confs else 0.0),
        "max_motif_confidence": (max(motif_confs) if motif_confs else 0.0),
        "closest_to_0_80": closest_080,
        "reach_0_60": int(reach_060),
        "reach_0_70": int(reach_070),
        "reach_0_75": int(reach_075),
        "branch_symmetry_score": branch_sym,
        "depth_redistribution_score": depth_red,
        "local_law_activity_score": local_score,
        "bridge_corridor_score": bridge_score,
        "h_r_motif_conflict_score": conflict,
        "proxy_label_ambiguity_score": ambiguity,
        "layer_conf_mean_json": json.dumps(layer_stats),
        **motifs,
    }


def dominant_missing_motifs(rows: List[Dict]) -> str:
    if not rows:
        return ""
    keys = [
        "nested_p_ladders",
        "exp_log_towers",
        "denominator_log_structures",
        "log_anchored_branches",
        "two_branch_separable_forms",
    ]
    means = {k: mean([f(r.get(k)) for r in rows]) for k in keys}
    # missing: lowest two
    miss = sorted(means.items(), key=lambda kv: kv[1])[:2]
    return ",".join([k for k, _ in miss])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    phase_rows = read_csv(PHASE_TABLE)
    bridge_rows = read_csv(BRIDGE_VIS)
    native_rows = read_csv(NATIVE_TABLE)
    pred_rows = read_csv(PRED_EXAMPLES)
    vis_thresh = read_csv(VIS_THRESH)
    lead_scores = read_csv(LEAD_SCORES)

    # Chain-level summaries from phase-map
    by_chain = defaultdict(list)
    for r in phase_rows:
        by_chain[r["chain_id"]].append(r)
    chain_summary = {cid: summarize_chain_layers(sorted(rows, key=lambda r: i(r.get("layer")))) for cid, rows in by_chain.items()}

    # visibility status
    visible_chains = {cid for cid, rows in by_chain.items() if any(i(r.get("basin_visible_flag_0_80")) == 1 for r in rows)}
    all_chains = set(by_chain.keys())
    absent_chains = all_chains - visible_chains

    bridge_wo_vis = {r["chain_id"] for r in bridge_rows if r.get("relation") == "bridge_without_visibility"}

    # groups D/E from predictor examples (shortcut ids, separate population)
    high_conf_wrong = {r["chain_id"] for r in pred_rows if f(r.get("confidence")) >= 0.80 and r.get("predicted_label") != r.get("true_proxy_label")}
    low_conf_correct = {r["chain_id"] for r in pred_rows if f(r.get("confidence")) < 0.60 and r.get("predicted_label") == r.get("true_proxy_label")}

    # chain-level features for D/E from native table
    native_by_chain = {r["chain_id"]: r for r in native_rows}

    # Build group rows
    group_defs = [
        ("A_visible_chains", visible_chains),
        ("B_visibility_absent_chains", absent_chains),
        ("C_bridge_without_visibility", bridge_wo_vis),
    ]
    group_rows = []
    for gname, cset in group_defs:
        rows = [chain_summary[c] for c in cset if c in chain_summary]
        if not rows:
            continue
        labels = Counter([r["terminal_proxy_label"] for r in rows])
        group_rows.append(
            {
                "group": gname,
                "count": len(rows),
                "terminal_label_distribution": json.dumps(dict(labels)),
                "mean_terminal_layer": mean([r["terminal_layer"] for r in rows]),
                "mean_confidence": mean([r["mean_confidence"] for r in rows]),
                "max_confidence": max([r["max_confidence"] for r in rows]),
                "mean_closest_to_0_80": mean([r["closest_to_0_80"] for r in rows]),
                "reach_0_60_rate": mean([r["reach_0_60"] for r in rows]),
                "reach_0_70_rate": mean([r["reach_0_70"] for r in rows]),
                "reach_0_75_rate": mean([r["reach_0_75"] for r in rows]),
                "branch_symmetry_score_mean": mean([r["branch_symmetry_score"] for r in rows]),
                "depth_redistribution_score_mean": mean([r["depth_redistribution_score"] for r in rows]),
                "local_law_activity_score_mean": mean([r["local_law_activity_score"] for r in rows]),
                "bridge_corridor_score_mean": mean([r["bridge_corridor_score"] for r in rows]),
                "h_r_motif_conflict_score_mean": mean([r["h_r_motif_conflict_score"] for r in rows]),
                "proxy_label_ambiguity_score_mean": mean([r["proxy_label_ambiguity_score"] for r in rows]),
                "dominant_missing_motifs": dominant_missing_motifs(rows),
            }
        )

    # Add D/E as predictor-population groups
    for gname, cset in [("D_high_confidence_wrong", high_conf_wrong), ("E_low_confidence_correct", low_conf_correct)]:
        rows = [native_by_chain[c] for c in cset if c in native_by_chain]
        if not rows:
            continue
        labels = Counter([r.get("label", "") for r in rows])
        group_rows.append(
            {
                "group": gname,
                "count": len(rows),
                "terminal_label_distribution": json.dumps(dict(labels)),
                "mean_terminal_layer": None,
                "mean_confidence": mean([f(r.get("operator_plus_second_step_shape_delta")) for r in rows]),
                "max_confidence": max([f(r.get("operator_plus_second_step_shape_delta")) for r in rows]),
                "mean_closest_to_0_80": None,
                "reach_0_60_rate": None,
                "reach_0_70_rate": None,
                "reach_0_75_rate": None,
                "branch_symmetry_score_mean": mean([f(r.get("intermediate_branch_symmetry")) for r in rows]),
                "depth_redistribution_score_mean": mean([abs(f(r.get("i2c_delta_max_depth"))) for r in rows]),
                "local_law_activity_score_mean": mean([f(r.get("A1_like_p_compress_step2")) + f(r.get("A4_like_log_mass_cons_step2")) for r in rows]),
                "bridge_corridor_score_mean": mean([f(r.get("operator_plus_second_step_shape_delta")) for r in rows]),
                "h_r_motif_conflict_score_mean": mean(
                    [
                        min(
                            f(r.get("intermediate_nested_p_ladders")) + f(r.get("intermediate_branch_symmetry")),
                            f(r.get("intermediate_two_branch_separable_forms")) + f(r.get("intermediate_denominator_log_structures")),
                        )
                        / max(
                            1e-9,
                            max(
                                f(r.get("intermediate_nested_p_ladders")) + f(r.get("intermediate_branch_symmetry")),
                                f(r.get("intermediate_two_branch_separable_forms")) + f(r.get("intermediate_denominator_log_structures")),
                            ),
                        )
                        for r in rows
                    ]
                ),
                "proxy_label_ambiguity_score_mean": None,
                "dominant_missing_motifs": "",
            }
        )

    # 1) Threshold relaxation (absent chains)
    absent_summaries = [chain_summary[c] for c in absent_chains if c in chain_summary]
    relax_rows = []
    for th in [0.75, 0.70, 0.65, 0.60]:
        became = sum(1 for r in absent_summaries if r["max_confidence"] >= th)
        relax_rows.append(
            {
                "threshold": th,
                "absent_total": len(absent_summaries),
                "would_become_visible_n": became,
                "would_become_visible_rate": (became / len(absent_summaries) if absent_summaries else None),
            }
        )

    # 2) Near-miss analysis
    near_rows = []
    for cid in absent_chains:
        s = chain_summary.get(cid)
        if not s:
            continue
        mx = s["max_confidence"]
        band = None
        if 0.75 <= mx < 0.80:
            band = "0.75_to_0.80"
        elif 0.70 <= mx < 0.75:
            band = "0.70_to_0.75"
        elif 0.60 <= mx < 0.70:
            band = "0.60_to_0.70"
        if band:
            near_rows.append(
                {
                    "chain_id": cid,
                    "terminal_proxy_label": s["terminal_proxy_label"],
                    "max_confidence": mx,
                    "near_miss_band": band,
                    "closest_to_0_80": s["closest_to_0_80"],
                }
            )

    # 3) Failure taxonomy
    tax_rows = []
    for cid in absent_chains:
        s = chain_summary.get(cid)
        if not s:
            continue
        reason = "unknown"
        if s["max_confidence"] >= 0.75:
            reason = "near_miss_threshold"
        elif s["terminal_layer"] <= 3:
            reason = "too_short_before_terminal"
        elif s["h_r_motif_conflict_score"] >= 0.75:
            reason = "mixed_motifs"
        elif s["branch_symmetry_score"] < 0.45 and s["bridge_corridor_score"] < 0.45:
            reason = "weak_shape_signal"
        elif s["proxy_label_ambiguity_score"] >= 0.45:
            reason = "proxy_label_fuzzy"
        elif s["terminal_proxy_label"] == "R_family":
            reason = "rare_class_support"
        elif s["local_law_activity_score"] >= 0.6 and s["shape_motif_score"] if "shape_motif_score" in s else 0 < 0.35:
            reason = "feature_blind_spot"
        tax_rows.append(
            {
                "chain_id": cid,
                "terminal_proxy_label": s["terminal_proxy_label"],
                "max_confidence": s["max_confidence"],
                "terminal_layer": s["terminal_layer"],
                "branch_symmetry_score": s["branch_symmetry_score"],
                "bridge_corridor_score": s["bridge_corridor_score"],
                "h_r_motif_conflict_score": s["h_r_motif_conflict_score"],
                "proxy_label_ambiguity_score": s["proxy_label_ambiguity_score"],
                "taxonomy_reason": reason,
            }
        )

    # 4) Visible vs absent feature differences
    vis_rows = [chain_summary[c] for c in visible_chains if c in chain_summary]
    abs_rows = [chain_summary[c] for c in absent_chains if c in chain_summary]
    diff_rows = []
    keys = [
        "max_confidence",
        "mean_confidence",
        "branch_symmetry_score",
        "depth_redistribution_score",
        "local_law_activity_score",
        "bridge_corridor_score",
        "h_r_motif_conflict_score",
        "proxy_label_ambiguity_score",
        "nested_p_ladders",
        "exp_log_towers",
        "denominator_log_structures",
        "log_anchored_branches",
        "two_branch_separable_forms",
    ]
    for k in keys:
        v_mean = mean([f(r.get(k)) for r in vis_rows]) if vis_rows else 0.0
        a_mean = mean([f(r.get(k)) for r in abs_rows]) if abs_rows else 0.0
        diff_rows.append(
            {
                "feature": k,
                "visible_mean": v_mean,
                "absent_mean": a_mean,
                "difference_visible_minus_absent": v_mean - a_mean,
            }
        )
    diff_rows.sort(key=lambda r: abs(r["difference_visible_minus_absent"]), reverse=True)

    # 5) Bridge-without-visibility analysis
    bwv_rows = [chain_summary[c] for c in bridge_wo_vis if c in chain_summary]
    bwv_analysis = []
    for idx, s in enumerate(bwv_rows, start=1):
        generic_bridge = s["bridge_corridor_score"] >= 0.6 and s["h_r_motif_conflict_score"] >= 0.7
        too_early = s["terminal_layer"] >= 4 and s["max_confidence"] < 0.6
        not_basin_specific = s["h_r_motif_conflict_score"] >= 0.75
        missing_amp = s["bridge_corridor_score"] >= 0.6 and s["branch_symmetry_score"] < 0.5
        bwv_analysis.append(
            {
                "chain_id": list(bridge_wo_vis)[idx - 1] if idx - 1 < len(bridge_wo_vis) else "",
                "terminal_proxy_label": s["terminal_proxy_label"],
                "bridge_corridor_score": s["bridge_corridor_score"],
                "max_confidence": s["max_confidence"],
                "branch_symmetry_score": s["branch_symmetry_score"],
                "h_r_motif_conflict_score": s["h_r_motif_conflict_score"],
                "too_generic_bridge": int(generic_bridge),
                "too_early_bridge": int(too_early),
                "not_basin_specific": int(not_basin_specific),
                "missing_downstream_shape_amplification": int(missing_amp),
            }
        )

    # 6) Recommended fix
    tax_counts = Counter([r["taxonomy_reason"] for r in tax_rows])
    top_reason = tax_counts.most_common(1)[0][0] if tax_counts else "unknown"
    if top_reason == "near_miss_threshold":
        rec = "lower_visibility_threshold_or_soft_tiers"
    elif top_reason in {"mixed_motifs", "weak_shape_signal", "feature_blind_spot"}:
        rec = "add_new_motif_features"
    elif top_reason == "proxy_label_fuzzy":
        rec = "revise_proxy_labels"
    elif top_reason == "too_short_before_terminal":
        rec = "require_longer_trajectories"
    elif top_reason == "rare_class_support":
        rec = "class_rebalance_and_rare_class_handling"
    else:
        rec = "separate_bridge_detection_from_basin_prediction"

    # Write outputs
    write_csv(GROUPS_CSV, group_rows)
    write_csv(RELAX_CSV, relax_rows)
    write_csv(NEARMISS_CSV, near_rows)
    write_csv(TAXONOMY_CSV, tax_rows)
    write_csv(DIFF_CSV, diff_rows[:80])
    write_csv(BRIDGE_WO_VIS_CSV, bwv_analysis)

    out_json = {
        "n_phase_chains": len(all_chains),
        "n_visible": len(visible_chains),
        "n_visibility_absent": len(absent_chains),
        "n_bridge_without_visibility": len(bridge_wo_vis),
        "n_high_conf_wrong": len(high_conf_wrong),
        "n_low_conf_correct": len(low_conf_correct),
        "threshold_relaxation": relax_rows,
        "near_miss_counts": dict(Counter([r["near_miss_band"] for r in near_rows])),
        "failure_taxonomy_counts": dict(tax_counts),
        "top_feature_differences": diff_rows[:12],
        "bridge_without_visibility_flags": {
            "too_generic_bridge_rate": mean([r["too_generic_bridge"] for r in bwv_analysis]) if bwv_analysis else None,
            "too_early_bridge_rate": mean([r["too_early_bridge"] for r in bwv_analysis]) if bwv_analysis else None,
            "not_basin_specific_rate": mean([r["not_basin_specific"] for r in bwv_analysis]) if bwv_analysis else None,
            "missing_downstream_shape_amplification_rate": mean([r["missing_downstream_shape_amplification"] for r in bwv_analysis]) if bwv_analysis else None,
        },
        "recommended_fix": rec,
        "supporting_context": {
            "baseline_visibility_threshold_rows": vis_thresh[:8],
            "leadtime_scores_rows": lead_scores[:8],
        },
    }
    RESULTS_JSON.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Report
    lines = []
    lines.append("# EML Visibility Failure Audit Report")
    lines.append("")
    lines.append("## 1) Why are most chains visibility-absent at threshold 0.80?")
    lines.append(f"- Visibility-absent chains: `{len(absent_chains)}` of `{len(all_chains)}` in the phase-map slice.")
    lines.append(f"- Failure taxonomy counts: `{dict(tax_counts)}`.")
    lines.append("")
    lines.append("## 2) Is 0.80 too strict for this corpus slice?")
    lines.append("- Threshold relaxation summary:")
    for r in relax_rows:
        lines.append(
            f"  - th={r['threshold']}: become-visible `{r['would_become_visible_n']}/{r['absent_total']}` ({(r['would_become_visible_rate'] or 0):.3f})"
        )
    lines.append(f"- Near-miss bands: `{dict(Counter([r['near_miss_band'] for r in near_rows]))}`.")
    lines.append("")
    lines.append("## 3) Are bridge states failing to amplify into basin-specific morphology?")
    lines.append(f"- Bridge-without-visibility chains: `{len(bridge_wo_vis)}`.")
    lines.append(f"- Bridge-without-visibility flag rates: `{out_json['bridge_without_visibility_flags']}`.")
    lines.append("")
    lines.append("## 4) Which features distinguish visible from absent chains?")
    lines.append("- Top separating features are in `visible_vs_absent_feature_differences.csv`.")
    if diff_rows:
        lines.append(
            f"- Largest mean gap feature: `{diff_rows[0]['feature']}` (visible-absent delta `{diff_rows[0]['difference_visible_minus_absent']:.4f}`)."
        )
    lines.append("")
    lines.append("## 5) What is the best next fix?")
    lines.append(f"- Recommended fix: `{rec}`.")
    lines.append("")
    lines.append("This is an empirical failure audit over proxy labels and export slices, not a formal theorem.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {GROUPS_CSV}")
    print(f"Wrote {RELAX_CSV}")
    print(f"Wrote {NEARMISS_CSV}")
    print(f"Wrote {TAXONOMY_CSV}")
    print(f"Wrote {DIFF_CSV}")
    print(f"Wrote {BRIDGE_WO_VIS_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
