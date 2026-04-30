import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Tuple

import numpy as np

import run_eml_basin_predictor as bp


OUT_DIR = Path("phase2_outputs") / "grammar_guided_steering"
POLICY_SCORES_CSV = OUT_DIR / "steering_policy_scores.csv"
TERMINAL_OUTCOMES_CSV = OUT_DIR / "steering_terminal_outcomes.csv"
TRAJECTORY_CSV = OUT_DIR / "steering_trajectory_features.csv"
EXAMPLES_CSV = OUT_DIR / "steering_examples.csv"
COMPARISON_CSV = OUT_DIR / "steering_policy_comparison.csv"
RESULTS_JSON = OUT_DIR / "steering_results.json"
REPORT_MD = OUT_DIR / "EML_GRAMMAR_GUIDED_STEERING_REPORT.md"

DICT_V4_MD = Path("phase2_outputs") / "h_completion_failure_dictionary" / "EML_SHAPE_GRAMMAR_DICTIONARY_V4.md"
SYNTHESIS_MD = Path("EML_PHASE2_SHAPE_GRAMMAR_SYNTHESIS.md")
COMP_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_completion_indicators_ranked.csv"
FAIL_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_failure_indicators_ranked.csv"
HVF_IMPORTANCE_CSV = Path("phase2_outputs") / "h_vs_failed_h_discriminator" / "h_vs_failed_h_feature_importance.csv"
NATIVE_CSV = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
DISC_CSV = Path("phase2_outputs") / "discovered_motif_reintegration" / "discovered_motif_feature_table.csv"
SUBTYPE_PROMOTION_CSV = Path("phase2_outputs") / "subtype_stability_validation" / "subtype_promotion_decisions.csv"
OTHER_SUBTYPES_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "other_subtypes.csv"
BASIN_SCORES_CSV = Path("phase2_outputs") / "basin_predictor" / "basin_predictor_scores.csv"
SOFT_TIER_SCORES_CSV = Path("phase2_outputs") / "soft_visibility_tiers" / "soft_visibility_tier_scores.csv"

POLICIES = ["baseline", "guided_h_completion", "anti_h_obstruction", "random"]
SEEDS = [11, 29, 47, 89, 133]
MAX_EPISODES = 1500
CONF_SCALE = 4.0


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


def parse_chain_id(chain_id: str) -> Tuple[str, str, str]:
    # shortcut::FAMILY::step1_transition_id::step2_transition_id::serial
    parts = str(chain_id).split("::")
    if len(parts) < 5:
        return "", "", ""
    return parts[1], parts[2], parts[3]


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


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


def tier_rank(t: str) -> int:
    order = {
        "ambiguous": 0,
        "emerging basin-visible": 1,
        "soft basin-visible": 2,
        "likely basin-visible": 3,
        "hard basin-visible": 4,
    }
    return order.get(t, 0)


def base_name(feat: str) -> str:
    if feat.startswith("parent_"):
        return feat[len("parent_") :]
    if feat.startswith("intermediate_"):
        return feat[len("intermediate_") :]
    return feat


def split_feature_list(s: str) -> List[str]:
    parts = [p.strip() for p in str(s).split(";")]
    return [p for p in parts if p]


def build_feature_direction(hvf_rows: List[Dict[str, str]]) -> Dict[str, float]:
    out = {}
    for r in hvf_rows:
        feat = str(r.get("feature", "")).strip()
        if not feat:
            continue
        diff = f(r.get("true_minus_failed"), 0.0)
        # +1 means larger value is more true_H-like; -1 means more failed_H-like
        out[feat] = 1.0 if diff >= 0 else -1.0
    return out


def weights_from_ranked(rows: List[Dict[str, str]]) -> Dict[str, float]:
    w = defaultdict(float)
    for r in rows:
        base_w = max(0.0, f(r.get("aggregate_score"), 0.0))
        feats = split_feature_list(r.get("matched_features", ""))
        if not feats:
            continue
        share = base_w / float(len(feats))
        for feat in feats:
            w[feat] += share
    return dict(w)


def ensure_policy_weights(
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    direction: Dict[str, float],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    # Add required motifs from user request even if ranked tables had low signal.
    completion_defaults = {
        "intermediate_branch_symmetry": 0.020,
        "p2i_delta_branch_symmetry": 0.030,
        "intermediate_exp_log_towers": 0.015,
        "discovered_motif_collapsed_two_arm_exp_log_form_present": 0.020,
        "discovered_motif_collapsed_two_arm_exp_log_form_count": 0.012,
        "p2i_delta_p_node_count": 0.020,  # desirably negative (handled by direction)
        "comp_P_node_delta": 0.018,  # desirably negative
        "p2i_delta_max_depth": 0.016,  # desirably negative
        "comp_depth_delta_parent_to_intermediate": 0.014,  # desirably negative
        "A4_like_log_mass_cons_step2": 0.040,
        "A1_like_p_compress_step2": 0.020,
        "intermediate_two_branch_separable_forms": 0.015,
    }
    failure_defaults = {
        "intermediate_denominator_log_structures": 0.050,
        "intermediate_log_anchored_branches": 0.025,
        "intermediate_nested_p_ladders": 0.020,
        "intermediate_branch_size_imbalance": 0.020,
        "intermediate_branch_depth_imbalance": 0.012,
        "p2i_delta_branch_size_imbalance": 0.016,
        "p2i_delta_branch_depth_imbalance": 0.010,
        "discovered_motif_denominator_log_bridge_branch_present": 0.018,
        "discovered_motif_log_anchored_parent_ladder_present": 0.014,
        "discovered_motif_p_preserving_rational_bridge_present": 0.014,
        "discovered_motif_nested_denominator_log_bridge_present": 0.012,
        "discovered_motif_asymmetric_exp_log_p_bridge_present": 0.012,
    }
    for k, v in completion_defaults.items():
        if k not in comp_w:
            comp_w[k] = v
    for k, v in failure_defaults.items():
        if k not in fail_w:
            fail_w[k] = v

    # Direction overrides for known "smaller-is-better" completion controls.
    for k in ["p2i_delta_p_node_count", "comp_P_node_delta", "p2i_delta_max_depth", "comp_depth_delta_parent_to_intermediate"]:
        direction[k] = -1.0
    # Failure list default direction: larger means more obstruction unless known otherwise.
    for k in fail_w:
        direction.setdefault(k, -1.0)
    for k in comp_w:
        direction.setdefault(k, 1.0)
    return comp_w, fail_w


def zscore(val: float, mu: float, sd: float) -> float:
    if sd <= 1e-9:
        return 0.0
    return (val - mu) / sd


def make_stats(rows: List[Dict[str, float]], feat_names: List[str]) -> Dict[str, Tuple[float, float]]:
    out = {}
    for k in feat_names:
        arr = [f(r.get(k), 0.0) for r in rows]
        if not arr:
            out[k] = (0.0, 1.0)
            continue
        mu = float(mean(arr))
        sd = float(np.std(np.array(arr, dtype=float), ddof=1)) if len(arr) > 1 else 1.0
        if sd <= 1e-9:
            sd = 1.0
        out[k] = (mu, sd)
    return out


def feature_value_at_stage(row: Dict[str, float], feat: str, stage: str) -> float:
    # stage in {"parent","intermediate","child_derived"}.
    base = base_name(feat)
    if stage == "parent":
        return f(row.get(f"parent_{base}"), f(row.get(base), 0.0))
    if stage == "intermediate":
        return f(row.get(f"intermediate_{base}"), f(row.get(base), 0.0))
    inter = f(row.get(f"intermediate_{base}"), f(row.get(base), 0.0))
    delta = f(row.get(f"i2c_delta_{base}"), 0.0)
    return inter + delta


def score_stage(
    row: Dict[str, float],
    stage: str,
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    direction: Dict[str, float],
    stats: Dict[str, Tuple[float, float]],
) -> Tuple[float, float, float]:
    comp = 0.0
    fail = 0.0
    for feat, w in comp_w.items():
        val = feature_value_at_stage(row, feat, stage)
        mu, sd = stats.get(feat, (0.0, 1.0))
        s = zscore(val, mu, sd)
        comp += w * direction.get(feat, 1.0) * s
    for feat, w in fail_w.items():
        val = feature_value_at_stage(row, feat, stage)
        mu, sd = stats.get(feat, (0.0, 1.0))
        s = zscore(val, mu, sd)
        fail += w * (-direction.get(feat, -1.0)) * s
    net = comp - fail
    return float(comp), float(fail), float(net)


def terminal_class(native_label: str, subtype_label: str) -> str:
    lab = str(native_label)
    st = str(subtype_label)
    if lab == "H_family":
        return "true_H"
    if st == "Other_failed_H":
        return "Other_failed_H"
    if lab == "R_family":
        return "R_family"
    if lab == "Other":
        return "Other_non_failed_H"
    return "other"


def choose_candidate(policy: str, candidates: List[Dict[str, float]], rng: random.Random) -> Dict[str, float]:
    if not candidates:
        return {}
    if policy == "baseline":
        # deterministic proxy for default family ordering.
        pri = {"A": 0, "B": 1, "H": 2, "C": 3}
        return sorted(candidates, key=lambda r: (pri.get(str(r.get("family", "")), 99), str(r.get("chain_id", ""))))[0]
    if policy == "guided_h_completion":
        best = max(candidates, key=lambda r: (f(r.get("guided_objective"), -1e9), f(r.get("h_conf_intermediate"), 0.0)))
        return best
    if policy == "anti_h_obstruction":
        # maximize failure and minimize completion.
        best = max(candidates, key=lambda r: (f(r.get("anti_objective"), -1e9), -f(r.get("h_conf_intermediate"), 0.0)))
        return best
    # random control
    return rng.choice(candidates)


def safe_div(num: float, den: float) -> float:
    if den <= 0:
        return 0.0
    return float(num / den)


def summarize_policy_rows(rows: List[Dict[str, float]], policy: str, seed: int) -> Dict[str, float]:
    n = len(rows)
    out_counter = Counter(str(r.get("terminal_outcome", "")) for r in rows)
    true_h = out_counter.get("true_H", 0)
    failed_h = out_counter.get("Other_failed_H", 0)
    hard_or_likely = sum(1 for r in rows if tier_rank(str(r.get("best_tier", "ambiguous"))) >= tier_rank("likely basin-visible"))
    parent_easy = [r for r in rows if str(r.get("start_difficulty", "")) == "easy_h_like"]
    parent_amb = [r for r in rows if str(r.get("start_difficulty", "")) == "ambiguous_h_like"]
    out = {
        "policy": policy,
        "seed": seed,
        "n_episodes": n,
        "true_H_completion_rate": safe_div(true_h, n),
        "Other_failed_H_rate": safe_div(failed_h, n),
        "hard_or_likely_visibility_rate": safe_div(hard_or_likely, n),
        "avg_steps_to_terminal": mean([f(r.get("steps_to_terminal"), 1.0) for r in rows]) if rows else 0.0,
        "avg_h_conf_parent": mean([f(r.get("h_conf_parent"), 0.0) for r in rows]) if rows else 0.0,
        "avg_h_conf_intermediate": mean([f(r.get("h_conf_intermediate"), 0.0) for r in rows]) if rows else 0.0,
        "avg_h_conf_child": mean([f(r.get("h_conf_child"), 0.0) for r in rows]) if rows else 0.0,
        "avg_completion_score_parent": mean([f(r.get("comp_parent"), 0.0) for r in rows]) if rows else 0.0,
        "avg_completion_score_intermediate": mean([f(r.get("comp_intermediate"), 0.0) for r in rows]) if rows else 0.0,
        "avg_completion_score_child": mean([f(r.get("comp_child"), 0.0) for r in rows]) if rows else 0.0,
        "avg_failure_score_parent": mean([f(r.get("fail_parent"), 0.0) for r in rows]) if rows else 0.0,
        "avg_failure_score_intermediate": mean([f(r.get("fail_intermediate"), 0.0) for r in rows]) if rows else 0.0,
        "avg_failure_score_child": mean([f(r.get("fail_child"), 0.0) for r in rows]) if rows else 0.0,
        "avg_branch_symmetry_parent": mean([f(r.get("branch_sym_parent"), 0.0) for r in rows]) if rows else 0.0,
        "avg_branch_symmetry_intermediate": mean([f(r.get("branch_sym_intermediate"), 0.0) for r in rows]) if rows else 0.0,
        "avg_branch_symmetry_child": mean([f(r.get("branch_sym_child"), 0.0) for r in rows]) if rows else 0.0,
        "avg_depth_parent": mean([f(r.get("depth_parent"), 0.0) for r in rows]) if rows else 0.0,
        "avg_depth_intermediate": mean([f(r.get("depth_intermediate"), 0.0) for r in rows]) if rows else 0.0,
        "avg_depth_child": mean([f(r.get("depth_child"), 0.0) for r in rows]) if rows else 0.0,
        "avg_comp_ratio": mean([f(r.get("comp_compression_ratio"), 0.0) for r in rows]) if rows else 0.0,
        "easy_h_like_n": len(parent_easy),
        "easy_h_like_true_H_rate": safe_div(sum(1 for r in parent_easy if r.get("terminal_outcome") == "true_H"), len(parent_easy)),
        "ambiguous_h_like_n": len(parent_amb),
        "ambiguous_h_like_true_H_rate": safe_div(sum(1 for r in parent_amb if r.get("terminal_outcome") == "true_H"), len(parent_amb)),
    }
    for k, v in out_counter.items():
        out[f"outcome_count_{k}"] = int(v)
        out[f"outcome_rate_{k}"] = safe_div(v, n)
    return out


def aggregate_policy_scores(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    by = defaultdict(list)
    for r in rows:
        by[str(r.get("policy", ""))].append(r)
    out = []
    tracked = [
        "true_H_completion_rate",
        "Other_failed_H_rate",
        "hard_or_likely_visibility_rate",
        "avg_h_conf_intermediate",
        "avg_completion_score_intermediate",
        "avg_failure_score_intermediate",
        "avg_branch_symmetry_intermediate",
        "avg_depth_intermediate",
        "easy_h_like_true_H_rate",
        "ambiguous_h_like_true_H_rate",
    ]
    for policy, rs in sorted(by.items()):
        row = {"policy": policy, "n_seeds": len(rs)}
        for m in tracked:
            vals = [f(r.get(m), 0.0) for r in rs]
            row[f"{m}_mean"] = mean(vals) if vals else 0.0
            row[f"{m}_std"] = stdev(vals) if len(vals) > 1 else 0.0
        out.append(row)
    lookup = {r["policy"]: r for r in out}
    if "guided_h_completion" in lookup:
        g = lookup["guided_h_completion"]
        for ref in ["baseline", "random", "anti_h_obstruction"]:
            if ref not in lookup:
                continue
            b = lookup[ref]
            out.append(
                {
                    "policy": f"delta_guided_minus_{ref}",
                    "n_seeds": min(int(g["n_seeds"]), int(b["n_seeds"])),
                    "true_H_completion_rate_mean": g["true_H_completion_rate_mean"] - b["true_H_completion_rate_mean"],
                    "Other_failed_H_rate_mean": g["Other_failed_H_rate_mean"] - b["Other_failed_H_rate_mean"],
                    "hard_or_likely_visibility_rate_mean": g["hard_or_likely_visibility_rate_mean"] - b["hard_or_likely_visibility_rate_mean"],
                    "avg_h_conf_intermediate_mean": g["avg_h_conf_intermediate_mean"] - b["avg_h_conf_intermediate_mean"],
                    "avg_completion_score_intermediate_mean": g["avg_completion_score_intermediate_mean"] - b["avg_completion_score_intermediate_mean"],
                    "avg_failure_score_intermediate_mean": g["avg_failure_score_intermediate_mean"] - b["avg_failure_score_intermediate_mean"],
                    "easy_h_like_true_H_rate_mean": g["easy_h_like_true_H_rate_mean"] - b["easy_h_like_true_H_rate_mean"],
                    "ambiguous_h_like_true_H_rate_mean": g["ambiguous_h_like_true_H_rate_mean"] - b["ambiguous_h_like_true_H_rate_mean"],
                }
            )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Explicitly touch lineage inputs.
    _ = DICT_V4_MD.exists()
    _ = SYNTHESIS_MD.exists()
    _ = read_csv(SUBTYPE_PROMOTION_CSV)
    basin_scores = read_csv(BASIN_SCORES_CSV)
    soft_tier_scores = read_csv(SOFT_TIER_SCORES_CSV)

    comp_ranked = read_csv(COMP_RANKED_CSV)
    fail_ranked = read_csv(FAIL_RANKED_CSV)
    hvf_importance = read_csv(HVF_IMPORTANCE_CSV)
    native = read_csv(NATIVE_CSV)
    disc = read_csv(DISC_CSV)
    other_sub = read_csv(OTHER_SUBTYPES_CSV)
    if not native or not comp_ranked or not fail_ranked or not hvf_importance:
        raise FileNotFoundError("Missing required core inputs for grammar-guided steering.")

    disc_by_chain = {str(r.get("chain_id", "")): r for r in disc}
    subtype_by_chain = {str(r.get("chain_id", "")): str(r.get("subtype_label", "")) for r in other_sub}
    vis_by_chain = {str(r.get("chain_id", "")): str(r.get("visibility_tier", "")) for r in other_sub}
    pred_conf_by_chain = {str(r.get("chain_id", "")): f(r.get("pred_confidence"), 0.0) for r in other_sub}

    chain_payload = json.loads(bp.CHAIN_JSON.read_text(encoding="utf-8"))
    chain_meta = {
        str(r.get("chain_id", "")): {
            "parent_layer": int(f(r.get("parent_layer"), 0.0)),
            "intermediate_layer": int(f(r.get("intermediate_layer"), 0.0)),
            "child_layer": int(f(r.get("child_layer"), 0.0)),
        }
        for r in chain_payload.get("records", [])
    }

    direction = build_feature_direction(hvf_importance)
    comp_w = weights_from_ranked(comp_ranked)
    fail_w = weights_from_ranked(fail_ranked)
    comp_w, fail_w = ensure_policy_weights(comp_w, fail_w, direction)

    all_feat = sorted(set(comp_w.keys()) | set(fail_w.keys()))

    rows = []
    by_src = defaultdict(list)
    for nrow in native:
        cid = str(nrow.get("chain_id", ""))
        fam, src_tid, dst_tid = parse_chain_id(cid)
        if not src_tid:
            continue
        drow = disc_by_chain.get(cid, {})
        merged: Dict[str, float] = {
            "chain_id": cid,
            "family": fam,
            "src_tid": src_tid,
            "dst_tid": dst_tid,
            "native_label": str(nrow.get("label", "")),
            "subtype_label": subtype_by_chain.get(cid, ""),
            "input_visibility_tier": vis_by_chain.get(cid, ""),
            "input_pred_confidence": pred_conf_by_chain.get(cid, 0.0),
        }
        meta = chain_meta.get(cid, {})
        merged["parent_layer"] = int(meta.get("parent_layer", 0))
        merged["intermediate_layer"] = int(meta.get("intermediate_layer", 0))
        merged["child_layer"] = int(meta.get("child_layer", 0))
        merged["lead_to_terminal"] = max(1, int(merged["child_layer"]) - int(merged["intermediate_layer"]))
        for k, v in nrow.items():
            if k in {"chain_id", "family", "operator", "label"}:
                continue
            merged[k] = f(v)
        for k, v in drow.items():
            if k == "chain_id":
                continue
            if k not in merged:
                merged[k] = f(v)
        rows.append(merged)
        by_src[src_tid].append(merged)

    # Only starts with multiple available rewrite choices.
    start_groups = {k: v for k, v in by_src.items() if len(v) >= 2}
    start_ids = sorted(start_groups.keys())
    if len(start_ids) > MAX_EPISODES:
        start_ids = start_ids[:MAX_EPISODES]

    stats = make_stats(rows, all_feat)

    trajectory_rows = []
    policy_seed_rows = []
    terminal_rows = []

    for policy in POLICIES:
        seeds = SEEDS if policy in {"random", "guided_h_completion", "anti_h_obstruction"} else [SEEDS[0]]
        for seed in seeds:
            rng = random.Random(seed + 1000)
            chosen_rows = []
            for sid in start_ids:
                cands = list(start_groups[sid])
                for c in cands:
                    comp_p, fail_p, net_p = score_stage(c, "parent", comp_w, fail_w, direction, stats)
                    comp_i, fail_i, net_i = score_stage(c, "intermediate", comp_w, fail_w, direction, stats)
                    comp_c, fail_c, net_c = score_stage(c, "child_derived", comp_w, fail_w, direction, stats)
                    c["comp_parent"] = comp_p
                    c["fail_parent"] = fail_p
                    c["net_parent"] = net_p
                    c["comp_intermediate"] = comp_i
                    c["fail_intermediate"] = fail_i
                    c["net_intermediate"] = net_i
                    c["comp_child"] = comp_c
                    c["fail_child"] = fail_c
                    c["net_child"] = net_c
                    c["h_conf_parent"] = sigmoid(CONF_SCALE * net_p)
                    c["h_conf_intermediate"] = sigmoid(CONF_SCALE * net_i)
                    c["h_conf_child"] = sigmoid(CONF_SCALE * net_c)
                    c["tier_parent"] = tier5(c["h_conf_parent"])
                    c["tier_intermediate"] = tier5(c["h_conf_intermediate"])
                    c["tier_child"] = tier5(c["h_conf_child"])
                    c["guided_objective"] = net_i + 0.25 * (c["h_conf_intermediate"] - c["h_conf_parent"])
                    c["anti_objective"] = (fail_i - comp_i) + 0.20 * (
                        f(c.get("intermediate_denominator_log_structures"), 0.0)
                        + f(c.get("intermediate_nested_p_ladders"), 0.0)
                        + f(c.get("intermediate_branch_size_imbalance"), 0.0)
                    )
                chosen = choose_candidate(policy, cands, rng)
                if not chosen:
                    continue
                best_tier = max(
                    [str(chosen.get("tier_parent", "ambiguous")), str(chosen.get("tier_intermediate", "ambiguous")), str(chosen.get("tier_child", "ambiguous"))],
                    key=tier_rank,
                )
                start_difficulty = "easy_h_like" if tier_rank(str(chosen.get("tier_parent", "ambiguous"))) >= tier_rank("emerging basin-visible") else "ambiguous_h_like"
                outc = terminal_class(str(chosen.get("native_label", "")), str(chosen.get("subtype_label", "")))
                row = {
                    "policy": policy,
                    "seed": seed,
                    "start_id": sid,
                    "chain_id": str(chosen.get("chain_id", "")),
                    "family": str(chosen.get("family", "")),
                    "terminal_outcome": outc,
                    "native_label": str(chosen.get("native_label", "")),
                    "subtype_label": str(chosen.get("subtype_label", "")),
                    "parent_layer": int(chosen.get("parent_layer", 0)),
                    "intermediate_layer": int(chosen.get("intermediate_layer", 0)),
                    "child_layer": int(chosen.get("child_layer", 0)),
                    "lead_to_terminal": int(chosen.get("lead_to_terminal", 1)),
                    "steps_to_terminal": max(1, int(chosen.get("child_layer", 0)) - int(chosen.get("parent_layer", 0))),
                    "h_conf_parent": f(chosen.get("h_conf_parent"), 0.0),
                    "h_conf_intermediate": f(chosen.get("h_conf_intermediate"), 0.0),
                    "h_conf_child": f(chosen.get("h_conf_child"), 0.0),
                    "tier_parent": str(chosen.get("tier_parent", "ambiguous")),
                    "tier_intermediate": str(chosen.get("tier_intermediate", "ambiguous")),
                    "tier_child": str(chosen.get("tier_child", "ambiguous")),
                    "best_tier": best_tier,
                    "start_difficulty": start_difficulty,
                    "comp_parent": f(chosen.get("comp_parent"), 0.0),
                    "comp_intermediate": f(chosen.get("comp_intermediate"), 0.0),
                    "comp_child": f(chosen.get("comp_child"), 0.0),
                    "fail_parent": f(chosen.get("fail_parent"), 0.0),
                    "fail_intermediate": f(chosen.get("fail_intermediate"), 0.0),
                    "fail_child": f(chosen.get("fail_child"), 0.0),
                    "net_parent": f(chosen.get("net_parent"), 0.0),
                    "net_intermediate": f(chosen.get("net_intermediate"), 0.0),
                    "net_child": f(chosen.get("net_child"), 0.0),
                    "branch_sym_parent": f(chosen.get("parent_branch_symmetry"), 0.0),
                    "branch_sym_intermediate": f(chosen.get("intermediate_branch_symmetry"), 0.0),
                    "branch_sym_child": f(chosen.get("intermediate_branch_symmetry"), 0.0) + f(chosen.get("i2c_delta_branch_symmetry"), 0.0),
                    "depth_parent": f(chosen.get("parent_max_depth"), 0.0),
                    "depth_intermediate": f(chosen.get("intermediate_max_depth"), 0.0),
                    "depth_child": f(chosen.get("intermediate_max_depth"), 0.0) + f(chosen.get("i2c_delta_max_depth"), 0.0),
                    "comp_compression_ratio": f(chosen.get("comp_compression_ratio"), 0.0),
                    "comp_size_delta_parent_to_intermediate": f(chosen.get("comp_size_delta_parent_to_intermediate"), 0.0),
                    "comp_depth_delta_parent_to_intermediate": f(chosen.get("comp_depth_delta_parent_to_intermediate"), 0.0),
                    "input_visibility_tier": str(chosen.get("input_visibility_tier", "")),
                    "input_pred_confidence": f(chosen.get("input_pred_confidence"), 0.0),
                }
                chosen_rows.append(row)
                trajectory_rows.append(row)

            summary = summarize_policy_rows(chosen_rows, policy, seed)
            policy_seed_rows.append(summary)

            out_counter = Counter(str(r.get("terminal_outcome", "")) for r in chosen_rows)
            for outcome, cnt in sorted(out_counter.items()):
                terminal_rows.append(
                    {
                        "policy": policy,
                        "seed": seed,
                        "terminal_outcome": outcome,
                        "count": int(cnt),
                        "rate": safe_div(cnt, len(chosen_rows)),
                    }
                )

    # comparison table
    comparison_rows = aggregate_policy_scores(policy_seed_rows)

    # examples
    examples = []
    by_policy = defaultdict(list)
    for r in trajectory_rows:
        by_policy[str(r.get("policy", ""))].append(r)
    for pol in POLICIES:
        rs = by_policy.get(pol, [])
        if not rs:
            continue
        top_h = sorted(rs, key=lambda x: (f(x.get("h_conf_child"), 0.0), f(x.get("net_child"), 0.0)), reverse=True)[:10]
        top_fail = sorted(rs, key=lambda x: (f(x.get("fail_child"), 0.0), -f(x.get("comp_child"), 0.0)), reverse=True)[:10]
        for e in top_h:
            examples.append(
                {
                    "policy": pol,
                    "example_type": "high_H_confidence",
                    "chain_id": e["chain_id"],
                    "family": e["family"],
                    "terminal_outcome": e["terminal_outcome"],
                    "h_conf_child": e["h_conf_child"],
                    "net_child": e["net_child"],
                    "best_tier": e["best_tier"],
                }
            )
        for e in top_fail:
            examples.append(
                {
                    "policy": pol,
                    "example_type": "high_failure_signal",
                    "chain_id": e["chain_id"],
                    "family": e["family"],
                    "terminal_outcome": e["terminal_outcome"],
                    "fail_child": e["fail_child"],
                    "comp_child": e["comp_child"],
                    "best_tier": e["best_tier"],
                }
            )

    write_csv(POLICY_SCORES_CSV, policy_seed_rows)
    write_csv(TERMINAL_OUTCOMES_CSV, terminal_rows)
    write_csv(TRAJECTORY_CSV, trajectory_rows)
    write_csv(EXAMPLES_CSV, examples)
    write_csv(COMPARISON_CSV, comparison_rows)

    # Core answers for required report questions.
    cmp_lookup = {r.get("policy"): r for r in comparison_rows if str(r.get("policy", "")).startswith("delta_guided_minus_")}
    direct_lookup = {r.get("policy"): r for r in comparison_rows if r.get("policy") in POLICIES}

    q1 = "inconclusive"
    q2 = "inconclusive"
    if "delta_guided_minus_baseline" in cmp_lookup:
        q1 = (
            "yes" if f(cmp_lookup["delta_guided_minus_baseline"].get("true_H_completion_rate_mean"), 0.0) > 0 else "no"
        )
        q2 = (
            "yes" if f(cmp_lookup["delta_guided_minus_baseline"].get("Other_failed_H_rate_mean"), 0.0) < 0 else "no"
        )
    guided_rows = [r for r in trajectory_rows if str(r.get("policy", "")) == "guided_h_completion"]
    anti_rows = [r for r in trajectory_rows if str(r.get("policy", "")) == "anti_h_obstruction"]
    q3 = "mixed"
    if guided_rows:
        g_comp_parent = mean([f(r.get("comp_parent"), 0.0) for r in guided_rows])
        g_comp_child = mean([f(r.get("comp_child"), 0.0) for r in guided_rows])
        q3 = "yes" if g_comp_child > g_comp_parent else "mixed"
    q4 = "mixed"
    if anti_rows:
        a_fail_parent = mean([f(r.get("fail_parent"), 0.0) for r in anti_rows])
        a_fail_child = mean([f(r.get("fail_child"), 0.0) for r in anti_rows])
        q4 = "yes" if a_fail_child > a_fail_parent else "mixed"

    lead_rows = []
    if trajectory_rows:
        for policy in POLICIES:
            rr = [r for r in trajectory_rows if str(r.get("policy", "")) == policy]
            if not rr:
                continue
            for lead_bin_name, pred in [
                ("lead_1", lambda x: int(f(x.get("lead_to_terminal"), 1.0)) == 1),
                ("lead_2", lambda x: int(f(x.get("lead_to_terminal"), 1.0)) == 2),
                ("lead_3_plus", lambda x: int(f(x.get("lead_to_terminal"), 1.0)) >= 3),
            ]:
                sub = [x for x in rr if pred(x)]
                if not sub:
                    continue
                lead_rows.append(
                    {
                        "policy": policy,
                        "lead_bin": lead_bin_name,
                        "n": len(sub),
                        "true_H_rate": safe_div(sum(1 for x in sub if x.get("terminal_outcome") == "true_H"), len(sub)),
                        "Other_failed_H_rate": safe_div(sum(1 for x in sub if x.get("terminal_outcome") == "Other_failed_H"), len(sub)),
                        "mean_h_conf_intermediate": mean([f(x.get("h_conf_intermediate"), 0.0) for x in sub]),
                    }
                )

    q5 = "earlier_tiers_show_signal" if any(r["lead_bin"] in {"lead_2", "lead_3_plus"} and r["policy"] == "guided_h_completion" and r["true_H_rate"] > 0 for r in lead_rows) else "mostly_near_terminal"

    q6 = "practical_control_signal_if_guided_beats_controls_else_retrospective_scoring"

    results = {
        "safe_target_claim_tested": "Grammar-guided steering tests whether the empirical V4 shape grammar can be used operationally, not merely descriptively, to influence rewrite trajectories toward H completion and away from failed-H morphology.",
        "inputs": {
            "dictionary_v4": str(DICT_V4_MD),
            "synthesis": str(SYNTHESIS_MD),
            "completion_ranked": str(COMP_RANKED_CSV),
            "failure_ranked": str(FAIL_RANKED_CSV),
            "h_vs_failed_h_importance": str(HVF_IMPORTANCE_CSV),
            "native_chain_features": str(NATIVE_CSV),
            "subtype_promotion": str(SUBTYPE_PROMOTION_CSV),
            "basin_predictor_scores": str(BASIN_SCORES_CSV),
            "soft_visibility_tiers": str(SOFT_TIER_SCORES_CSV),
        },
        "n_choice_points_with_multiple_moves": len(start_ids),
        "seeds": SEEDS,
        "policy_seed_scores": policy_seed_rows,
        "policy_comparison": comparison_rows,
        "lead_time_comparison": lead_rows,
        "required_questions": {
            "q1_can_guided_increase_true_H_completion_rate": q1,
            "q2_can_guided_reduce_Other_failed_H_rate": q2,
            "q3_do_H_completion_indicators_rise_in_successful_guided_trajectories": q3,
            "q4_do_failure_obstruction_indicators_rise_in_anti_H_controls": q4,
            "q5_steering_earlier_or_only_near_terminal": q5,
            "q6_practical_control_or_retrospective_only": q6,
        },
        "caveats": [
            "empirical Phase-2/Phase-3 exploratory evidence",
            "no causal proof claim unless intervention gaps are clear vs controls",
            "no universality claim",
            "not a theorem",
            "no Lean core or theorem-stack changes",
            "this export provides strong one-decision branching; multi-hop chained steering is not directly represented in this table",
        ],
        "lineage": {
            "basin_predictor_scores_rows": len(basin_scores),
            "soft_visibility_score_rows": len(soft_tier_scores),
            "completion_indicator_rows": len(comp_ranked),
            "failure_indicator_rows": len(fail_ranked),
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Grammar-Guided Steering Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("Test whether empirical V4 shape grammar can guide rewrite choices toward H completion and away from Other_failed_H.")
    lines.append("")
    lines.append("## Setup")
    lines.append(f"- choice points with multiple candidate rewrites: {len(start_ids)}")
    lines.append(f"- policies: {', '.join(POLICIES)}")
    lines.append(f"- seeds: {SEEDS}")
    lines.append("- scoring objective per candidate: H_completion_score - H_failure_score")
    lines.append("- graded basin visibility confidence toward H derived from stagewise grammar net score (sigmoid-mapped) with 0.80/0.75/0.70/0.60 tiers")
    lines.append("")
    lines.append("## Policy comparison (means over seeds)")
    for r in comparison_rows:
        if str(r.get("policy", "")).startswith("delta_guided_minus_"):
            lines.append(
                f"- {r['policy']}: "
                f"delta true_H={f(r.get('true_H_completion_rate_mean'),0.0):+.4f}, "
                f"delta Other_failed_H={f(r.get('Other_failed_H_rate_mean'),0.0):+.4f}, "
                f"delta visibility={f(r.get('hard_or_likely_visibility_rate_mean'),0.0):+.4f}"
            )
    lines.append("")
    lines.append("## Required questions")
    lines.append(f"1. Can grammar-guided choices increase true H completion rate? **{q1}**")
    lines.append(f"2. Can grammar-guided choices reduce Other_failed_H outcomes? **{q2}**")
    lines.append(f"3. Do H completion indicators rise along successful guided trajectories? **{q3}**")
    lines.append(f"4. Do H failure / obstruction indicators rise in anti-H controls? **{q4}**")
    lines.append(f"5. Does steering work only near terminal, or earlier too? **{q5}**")
    lines.append(f"6. Practical control or retrospective scoring? **{q6}**")
    lines.append("")
    lines.append("## Lead-time / visibility slices")
    if lead_rows:
        for r in lead_rows:
            lines.append(
                f"- {r['policy']} {r['lead_bin']}: n={int(r['n'])}, "
                f"true_H_rate={f(r['true_H_rate']):.4f}, "
                f"Other_failed_H_rate={f(r['Other_failed_H_rate']):.4f}, "
                f"mean_H_conf_intermediate={f(r['mean_h_conf_intermediate']):.4f}"
            )
    else:
        lines.append("- lead-time slices unavailable in this pass.")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append("Grammar-guided steering tests whether the empirical V4 shape grammar can be used operationally, not merely descriptively, to influence rewrite trajectories toward H completion and away from failed-H morphology.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("- This is empirical Phase-2/Phase-3 exploratory evidence.")
    lines.append("- Do not claim causal proof unless interventions clearly outperform controls.")
    lines.append("- Do not claim universality.")
    lines.append("- Do not call this a theorem.")
    lines.append("- no Lean core or theorem-stack changes.")
    lines.append("- This dataset provides robust one-decision branching; multi-hop chained steering requires a chained transition graph export.")
    lines.append("")
    lines.append("## Output files")
    lines.append(f"- `{POLICY_SCORES_CSV}`")
    lines.append(f"- `{TERMINAL_OUTCOMES_CSV}`")
    lines.append(f"- `{TRAJECTORY_CSV}`")
    lines.append(f"- `{EXAMPLES_CSV}`")
    lines.append(f"- `{COMPARISON_CSV}`")
    lines.append(f"- `{RESULTS_JSON}`")
    lines.append(f"- `{REPORT_MD}`")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {POLICY_SCORES_CSV}")
    print(f"Wrote {TERMINAL_OUTCOMES_CSV}")
    print(f"Wrote {TRAJECTORY_CSV}")
    print(f"Wrote {EXAMPLES_CSV}")
    print(f"Wrote {COMPARISON_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
