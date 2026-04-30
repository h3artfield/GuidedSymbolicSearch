import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple


OUT_DIR = Path("phase2_outputs") / "h_completion_failure_dictionary"
COMP_RANKED_CSV = OUT_DIR / "h_completion_indicators_ranked.csv"
FAIL_RANKED_CSV = OUT_DIR / "h_failure_indicators_ranked.csv"
EXAMPLES_CSV = OUT_DIR / "h_completion_failure_examples.csv"
RESULTS_JSON = OUT_DIR / "h_completion_failure_dictionary_results.json"
REPORT_MD = OUT_DIR / "EML_H_COMPLETION_FAILURE_DICTIONARY_REPORT.md"
DICT_V4_MD = OUT_DIR / "EML_SHAPE_GRAMMAR_DICTIONARY_V4.md"

INDICATORS_CSV = Path("phase2_outputs") / "h_vs_failed_h_discriminator" / "h_completion_vs_failure_indicators.csv"
IMPORTANCE_CSV = Path("phase2_outputs") / "h_vs_failed_h_discriminator" / "h_vs_failed_h_feature_importance.csv"
EXAMPLES_IN_CSV = Path("phase2_outputs") / "h_vs_failed_h_discriminator" / "h_vs_failed_h_examples.csv"
RESULTS_IN_JSON = Path("phase2_outputs") / "h_vs_failed_h_discriminator" / "h_vs_failed_h_results.json"
DICT_V3_MD = Path("phase2_outputs") / "subtype_stability_validation" / "EML_SHAPE_GRAMMAR_DICTIONARY_V3_VALIDATED.md"
NATIVE_CSV = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
DISC_CSV = Path("phase2_outputs") / "discovered_motif_reintegration" / "discovered_motif_feature_table.csv"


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


def normalize(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def root_p_branches(expr: str) -> List[str]:
    s = normalize(expr)
    if not s.startswith("P["):
        return []
    args = []
    depth = 0
    cur = []
    for ch in s[2:]:
        if ch == "[":
            depth += 1
            cur.append(ch)
        elif ch == "]":
            if depth == 0:
                if cur:
                    args.append("".join(cur))
                break
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    return [a for a in args if a]


def expression_indicators(parent_expr: str, inter_expr: str, child_expr: str) -> Tuple[List[str], List[str]]:
    p = normalize(parent_expr)
    i = normalize(inter_expr)
    c = normalize(child_expr)

    completion = []
    failure = []
    i_branches = root_p_branches(i)
    if len(i_branches) == 2:
        b1, b2 = i_branches
        denom = max(1.0, len(b1) + len(b2))
        sym = 1.0 - abs(len(b1) - len(b2)) / denom
    else:
        sym = 0.0

    # Completion heuristics
    if len(i_branches) == 2 and i.count("E^") >= 1 and i.count("Log[") >= 1:
        completion.append("balanced_two_branch_exp_log_form")
    if i.count("E^") >= 2 and i.count("Log[") >= 2:
        completion.append("organized_exp_log_tower_formation")
    if "P[P[" in p and "P[P[" not in i:
        completion.append("P_node_compression")
    if sym >= 0.70:
        completion.append("branch_symmetry_increase")
    if i.count("Log[") == p.count("Log["):
        completion.append("log_mass_conservation_inside_shape")
    if len(i) <= len(p):
        completion.append("controlled_depth_or_size_reduction")
    if "P[x1,P[E^x4-Log[x6],E^x5-Log[E^x2-Log[x3]]]]" in i.replace(" ", ""):
        completion.append("collapsed_two_arm_exp_log_form")

    # Failure heuristics
    if len(i_branches) == 2 and sym < 0.68 and i.count("E^") >= 1 and i.count("Log[") >= 1:
        failure.append("H_like_morphology_without_final_branch_symmetry")
    if i.count("P[P[") >= 1:
        failure.append("persistent_nested_P_ladder")
    if re.search(r"/[^,\]]{0,80}Log\[", i):
        failure.append("denominator_log_obstruction")
    if re.search(r"(?:^|,)-?Log\[", i):
        failure.append("log_anchored_branch_not_resolved")
    if len(i_branches) == 2 and abs(len(i_branches[0]) - len(i_branches[1])) > 10:
        failure.append("branch_imbalance_persistence")
    if i.count("P[") >= 4 and "P[P[" in i and "E^" in i and "Log[" in i:
        failure.append("bridge_only_state_without_downstream_amplification")
    if i.count("E^") >= 2 and i.count("Log[") >= 2 and ("/" in i or "P[P[" in i):
        failure.append("mixed_H_R_motif_conflict")
    if len(c) >= len(i):
        failure.append("canonicalization_non_completion_step")

    return sorted(set(completion)), sorted(set(failure))


def feature_category_specs() -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    completion_specs = [
        {
            "category": "balanced two-branch Exp-Log form",
            "patterns": ["intermediate_two_branch_separable_forms", "intermediate_branch_symmetry", "intermediate_exp_log_towers"],
            "description": "Two-branch separable shape with aligned Exp-Log branch structure.",
        },
        {
            "category": "collapsed_two_arm_exp_log_form",
            "patterns": ["collapsed_two_arm_exp_log_form"],
            "description": "Detected collapsed two-arm Exp-Log canonical scaffold.",
        },
        {
            "category": "branch symmetry increase",
            "patterns": ["p2i_delta_branch_symmetry", "intermediate_branch_symmetry"],
            "description": "Parent-to-intermediate transition increases branch symmetry.",
        },
        {
            "category": "branch imbalance decrease",
            "patterns": ["p2i_delta_branch_size_imbalance", "intermediate_branch_size_imbalance"],
            "description": "Branch-size mismatch is reduced during canonicalization.",
        },
        {
            "category": "P-node compression",
            "patterns": ["p2i_delta_p_node_count", "comp_P_node_delta", "A1_like_p_compress_step2", "intermediate_p_node_count"],
            "description": "Product-head compression toward compact canonical structure.",
        },
        {
            "category": "controlled depth reduction",
            "patterns": ["comp_depth_delta_parent_to_intermediate", "step2_delta_expr_tree_depth", "intermediate_max_depth"],
            "description": "Depth changes stay controlled while canonical shape stabilizes.",
        },
        {
            "category": "organized Exp-Log tower formation",
            "patterns": ["intermediate_exp_log_towers", "p2i_delta_exp_log_towers"],
            "description": "Exp-Log tower motifs appear in organized canonicalizing form.",
        },
        {
            "category": "log-mass conservation inside canonicalizing shape",
            "patterns": ["A4_like_log_mass_cons_step2", "p2i_delta_total_log_count"],
            "description": "Log-mass remains conserved while structural canonicalization progresses.",
        },
    ]
    failure_specs = [
        {
            "category": "H-like morphology without final branch symmetry",
            "patterns": ["intermediate_branch_symmetry", "intermediate_two_branch_separable_forms"],
            "description": "H-like shape appears but branch alignment remains incomplete.",
        },
        {
            "category": "persistent nested P ladder",
            "patterns": ["intermediate_nested_p_ladders", "p2i_delta_nested_p_ladders"],
            "description": "Nested P-ladder scaffolds persist instead of resolving.",
        },
        {
            "category": "denominator-log obstruction",
            "patterns": ["intermediate_denominator_log_structures", "denominator_log_bridge"],
            "description": "Denominator-log motifs remain and block final canonicalization.",
        },
        {
            "category": "log-anchored branch that does not resolve",
            "patterns": ["intermediate_log_anchored_branches", "log_anchored_parent_ladder"],
            "description": "Log-anchored branch structures persist without downstream cleanup.",
        },
        {
            "category": "branch imbalance persistence",
            "patterns": ["intermediate_branch_size_imbalance", "p2i_delta_branch_size_imbalance"],
            "description": "Asymmetry persists in branch size even when H-like motifs appear.",
        },
        {
            "category": "depth imbalance persistence",
            "patterns": ["intermediate_branch_depth_imbalance", "p2i_delta_branch_depth_imbalance"],
            "description": "Branch depth mismatch remains unresolved.",
        },
        {
            "category": "bridge-only state without downstream amplification",
            "patterns": ["p_preserving_rational_bridge", "asymmetric_exp_log_p_bridge", "denominator_log_bridge_branch"],
            "description": "Bridge motifs appear without transition into canonical H completion.",
        },
        {
            "category": "mixed H/R motif conflict",
            "patterns": ["intermediate_exp_log_towers", "intermediate_denominator_log_structures", "nested_denominator_log_bridge"],
            "description": "H-facing and bridge/denominator motifs co-occur in conflicting trajectory states.",
        },
    ]
    return completion_specs, failure_specs


def aggregate_category_scores(
    specs: List[Dict[str, object]],
    feature_rows: List[Dict[str, str]],
    indicator_type: str,
) -> List[Dict[str, object]]:
    out = []
    for sp in specs:
        pats = sp["patterns"]
        matches = []
        for r in feature_rows:
            feat = str(r.get("feature", ""))
            if any(p in feat for p in pats):
                if str(r.get("indicator_type", "")) == indicator_type:
                    matches.append(r)
        if not matches:
            score = 0.0
            mean_imp = 0.0
            mean_eff = 0.0
        else:
            imp = [f(r.get("importance")) for r in matches]
            eff = [abs(f(r.get("effect_size_std"))) for r in matches]
            score = float(sum(i * e for i, e in zip(imp, eff)))
            mean_imp = float(mean(imp))
            mean_eff = float(mean(eff))
        if score >= 0.020:
            promote = "promote_to_v4_core"
        elif score >= 0.004:
            promote = "promote_to_v4_provisional"
        elif score > 0.0:
            promote = "keep_experimental"
        else:
            promote = "insufficient_signal"
        out.append(
            {
                "category": sp["category"],
                "description": sp["description"],
                "indicator_type": indicator_type,
                "matched_features": "; ".join(sorted({str(r.get("feature", "")) for r in matches})),
                "n_matched_features": len(matches),
                "aggregate_score": score,
                "mean_importance": mean_imp,
                "mean_abs_effect_size": mean_eff,
                "promotion_recommendation": promote,
                "interpretability": "high" if len(matches) >= 1 else "low",
            }
        )
    return sorted(out, key=lambda r: r["aggregate_score"], reverse=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    indicator_rows = read_csv(INDICATORS_CSV)
    _ = read_csv(IMPORTANCE_CSV)
    examples_in = read_csv(EXAMPLES_IN_CSV)
    results_in = json.loads(RESULTS_IN_JSON.read_text(encoding="utf-8")) if RESULTS_IN_JSON.exists() else {}
    dict_v3 = DICT_V3_MD.read_text(encoding="utf-8") if DICT_V3_MD.exists() else ""
    native = read_csv(NATIVE_CSV)
    disc = read_csv(DISC_CSV)
    if not indicator_rows or not examples_in:
        raise FileNotFoundError("Required H-vs-failed-H discriminator outputs are missing.")

    native_by_chain = {str(r["chain_id"]): r for r in native}
    disc_by_chain = {str(r["chain_id"]): r for r in disc}

    completion_specs, failure_specs = feature_category_specs()
    completion_ranked = aggregate_category_scores(completion_specs, indicator_rows, "completion_indicator")
    failure_ranked = aggregate_category_scores(failure_specs, indicator_rows, "failure_indicator")

    write_csv(COMP_RANKED_CSV, completion_ranked)
    write_csv(FAIL_RANKED_CSV, failure_ranked)

    # Example-level comparison table with detected indicators.
    ex_out = []
    for r in examples_in:
        cid = str(r.get("chain_id", ""))
        nrow = native_by_chain.get(cid, {})
        drow = disc_by_chain.get(cid, {})
        comp_detect, fail_detect = expression_indicators(
            str(r.get("parent_expr", "")),
            str(r.get("intermediate_expr", "")),
            str(r.get("child_expr", "")),
        )
        # feature-derived enrichments
        if f(nrow.get("A4_like_log_mass_cons_step2"), -1) == 1:
            comp_detect.append("log_mass_conservation_inside_canonicalizing_shape")
        if f(nrow.get("p2i_delta_branch_symmetry"), 0.0) > 0.01:
            comp_detect.append("branch_symmetry_increase")
        if f(nrow.get("p2i_delta_p_node_count"), 0.0) <= -1:
            comp_detect.append("P_node_compression")
        if f(nrow.get("intermediate_denominator_log_structures"), 0.0) >= 1.0:
            fail_detect.append("denominator_log_obstruction")
        if f(nrow.get("intermediate_nested_p_ladders"), 0.0) >= 1.0:
            fail_detect.append("persistent_nested_P_ladder")
        if f(drow.get("discovered_motif_p_preserving_rational_bridge_present"), 0.0) >= 1.0:
            fail_detect.append("bridge_only_state_without_downstream_amplification")

        comp_detect = sorted(set(comp_detect))
        fail_detect = sorted(set(fail_detect))
        bucket = str(r.get("example_bucket", ""))
        prob_h = f(r.get("prob_true_H"), 0.0)
        if "true_H_successful" in bucket:
            plain = "Trajectory shows H-completion morphology with strong canonicalization confidence."
        elif "near_miss" in bucket:
            plain = "Trajectory looks H-like but remains near the completion boundary and fails to converge to H endpoint."
        elif "obstruction" in bucket:
            plain = "Trajectory exhibits persistent obstruction motifs that block H completion."
        else:
            plain = "Trajectory is H-like but ambiguous under endpoint-blind evidence."
        # Keep successful true_H exemplars focused on completion cues.
        if str(r.get("group", "")) == "true_H" and "true_H_successful" in bucket:
            fail_detect = [x for x in fail_detect if x in {"denominator_log_obstruction", "branch_imbalance_persistence"}]

        ex_out.append(
            {
                "example_bucket": bucket,
                "chain_id": cid,
                "group": str(r.get("group", "")),
                "confidence_prob_true_H": prob_h,
                "parent_expr": str(r.get("parent_expr", "")),
                "intermediate_expr": str(r.get("intermediate_expr", "")),
                "child_expr": str(r.get("child_expr", "")),
                "detected_completion_indicators": "; ".join(comp_detect),
                "detected_failure_indicators": "; ".join(fail_detect),
                "plain_english_explanation": plain,
            }
        )
    write_csv(EXAMPLES_CSV, ex_out)

    # Questions / synthesis
    top_completion = [r["category"] for r in completion_ranked[:5] if f(r["aggregate_score"]) > 0]
    top_failure = [r["category"] for r in failure_ranked[:5] if f(r["aggregate_score"]) > 0]

    key_scores = {r["category"]: f(r["aggregate_score"]) for r in failure_ranked}
    symmetry_block = key_scores.get("H-like morphology without final branch symmetry", 0.0) + key_scores.get("branch imbalance persistence", 0.0)
    denom_block = key_scores.get("denominator-log obstruction", 0.0)
    bridge_block = key_scores.get("bridge-only state without downstream amplification", 0.0)
    if max(symmetry_block, denom_block, bridge_block) <= 0:
        dominant_block = "inconclusive in this pass"
    elif denom_block >= max(symmetry_block, bridge_block):
        dominant_block = "denominator-log obstruction dominates among ranked obstruction categories"
    elif symmetry_block >= max(denom_block, bridge_block):
        dominant_block = "symmetry/imbalance persistence dominates among ranked obstruction categories"
    else:
        dominant_block = "bridge-state persistence dominates among ranked obstruction categories"

    interpretable_promoted = [r["category"] for r in completion_ranked + failure_ranked if r["promotion_recommendation"] in {"promote_to_v4_core", "promote_to_v4_provisional"}]
    keep_experimental = [r["category"] for r in completion_ranked + failure_ranked if r["promotion_recommendation"] in {"keep_experimental", "insufficient_signal"}]

    # Dictionary V4
    d = []
    d.append("# EML Shape Grammar Dictionary V4")
    d.append("")
    d.append("## Core motifs")
    d.append("- Exp-Log towers")
    d.append("- two-branch separable forms")
    d.append("- branch symmetry and branch-imbalance controls")
    d.append("- denominator-log structures")
    d.append("- nested P-ladders")
    d.append("")
    d.append("## Provisional discovered motifs")
    d.append("- collapsed_two_arm_exp_log_form")
    d.append("- denominator_log_bridge_branch")
    d.append("- log_anchored_parent_ladder")
    d.append("- p_preserving_rational_bridge")
    d.append("")
    d.append("## Stable subtypes")
    d.append("- core: Other_failed_H")
    d.append("- provisional: Other_failed_H_2")
    d.append("- experimental: Other_failed_H_1, R_mixed_bridge, R_denominator_bridge, R_mixed_bridge_3")
    d.append("")
    d.append("## H completion indicators")
    for r in completion_ranked:
        if f(r["aggregate_score"]) <= 0:
            continue
        d.append(f"- {r['category']} ({r['promotion_recommendation']}, score={f(r['aggregate_score']):.4f})")
    d.append("")
    d.append("## H failure / obstruction indicators")
    for r in failure_ranked:
        if f(r["aggregate_score"]) <= 0:
            continue
        d.append(f"- {r['category']} ({r['promotion_recommendation']}, score={f(r['aggregate_score']):.4f})")
    d.append("")
    d.append("## Visibility tiers")
    d.append("- hard basin-visible: confidence >= 0.80")
    d.append("- likely basin-visible: 0.75 <= confidence < 0.80")
    d.append("- soft basin-visible: 0.70 <= confidence < 0.75")
    d.append("- emerging basin-visible: 0.60 <= confidence < 0.70")
    d.append("- ambiguous: confidence < 0.60")
    d.append("")
    d.append("## Caveats")
    d.append("- Empirical Phase-2 taxonomy only; indicators are not laws.")
    d.append("- No causality claim and no universality claim.")
    d.append("- Proxy labels and feature-derived structure may shift with future corpus extensions.")
    d.append("- No Lean core or theorem-stack changes were made.")
    DICT_V4_MD.write_text("\n".join(d) + "\n", encoding="utf-8")

    results = {
        "safe_target_claim_tested": "Successful H canonicalization and failed H-like morphology are separated by identifiable completion and obstruction indicators. This refines the EML shape grammar by distinguishing H-like appearance from H completion.",
        "input_snapshot": {
            "v3_dictionary_exists": bool(dict_v3),
            "n_indicator_rows": len(indicator_rows),
            "n_example_rows": len(examples_in),
            "n_native_rows": len(native),
            "n_discovered_rows": len(disc),
            "h_vs_failed_h_scores": results_in.get("model_scores", {}),
        },
        "completion_ranked": completion_ranked,
        "failure_ranked": failure_ranked,
        "answers": {
            "q1_what_morphology_completes_H": top_completion,
            "q2_what_morphology_blocks_H": top_failure,
            "q3_dominant_failure_mode": dominant_block,
            "q4_interpretable_indicators_to_promote_v4": interpretable_promoted,
            "q5_indicators_to_keep_experimental": keep_experimental,
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Short report
    lines = []
    lines.append("# EML H Completion/Failure Dictionary Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("Extract H completion and H obstruction indicators from the H-vs-failed-H discriminator and promote interpretable indicators into dictionary V4.")
    lines.append("")
    lines.append("## Required questions")
    lines.append(f"1. What morphology completes H? {top_completion if top_completion else ['inconclusive in this pass']}")
    lines.append(f"2. What morphology blocks H? {top_failure if top_failure else ['inconclusive in this pass']}")
    lines.append(f"3. Is failed-H mostly missing symmetry, blocked by denominator-log forms, or stuck in bridge states? {dominant_block}.")
    lines.append(f"4. Which indicators are interpretable enough to promote to dictionary V4? {interpretable_promoted if interpretable_promoted else ['none']}")
    lines.append(f"5. Which indicators should remain experimental? {keep_experimental if keep_experimental else ['none']}")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append(results["safe_target_claim_tested"])
    lines.append("")
    lines.append("Caveat: empirical Phase-2 evidence using proxy labels and feature-derived subtype structure; not a causal proof, not a universality claim, not laws, and no Lean core or theorem-stack changes were made.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {COMP_RANKED_CSV}")
    print(f"Wrote {FAIL_RANKED_CSV}")
    print(f"Wrote {EXAMPLES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {DICT_V4_MD}")


if __name__ == "__main__":
    main()
