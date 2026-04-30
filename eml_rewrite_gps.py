import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import run_eml_basin_predictor as bp
from run_eml_h_completion_failure_dictionary import expression_indicators


OUT_DIR = Path("phase3_outputs") / "rewrite_gps_demo"
OUT_MD = OUT_DIR / "gps_example_outputs.md"
OUT_JSON = OUT_DIR / "gps_example_outputs.json"
OUT_CSV = OUT_DIR / "gps_candidate_rankings.csv"
OUT_README = OUT_DIR / "EML_REWRITE_GPS_README.md"
AUTO_OUT_DIR = Path("phase3_outputs") / "rewrite_gps_auto_rewrite"
AUTO_OUT_JSON = AUTO_OUT_DIR / "auto_rewrite_trace.json"
AUTO_OUT_CSV = AUTO_OUT_DIR / "auto_rewrite_trace.csv"
AUTO_OUT_MD = AUTO_OUT_DIR / "auto_rewrite_report.md"

RISK_RECS_CSV = Path("phase2_outputs") / "pareto_steering_frontier" / "risk_profile_recommendations.csv"
REFINED_WEIGHTS_CSV = Path("phase2_outputs") / "global_reward_refinement" / "refined_reward_weights.csv"
PHASE_WEIGHTS_CSV = Path("phase2_outputs") / "phase_aware_reward_controller" / "phase_specific_reward_weights.csv"
COMP_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_completion_indicators_ranked.csv"
FAIL_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_failure_indicators_ranked.csv"
SECOND_VAL_JSON = Path("phase3_outputs") / "second_external_validation" / "second_external_validation_results.json"
CHAIN_JSON = bp.CHAIN_JSON

FEATURES = [
    "log_mass_conservation",
    "exp_log_tower_count",
    "denominator_log_obstruction",
    "denominator_log_structures_raw",
    "log_anchored_obstruction",
    "branch_symmetry",
    "branch_imbalance",
    "p_node_compression",
    "graded_h_visibility_confidence",
    "collapsed_two_arm_exp_log_form",
    "mixed_h_r_conflict",
    "depth_cleanup",
    "completion_score",
    "failure_score",
]

PROFILE_SET = {
    "aggressive_H",
    "balanced",
    "conservative",
    "short_horizon",
    "long_horizon",
    "fastest_terminal",
}

VISIBLE_THRESHOLDS = {"hard": 0.80, "likely": 0.75, "soft": 0.70, "emerging": 0.60}
CALIBRATED_FAILED_H_TAU = 0.15  # pre-registered threshold from external calibration/validation


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = sorted({k for r in rows for k in r.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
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


def normalize_expr(s: str) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def slugify(s: str) -> str:
    s = str(s or "").lower().replace("/", " ")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def tier_from_conf(conf: float) -> str:
    if conf >= VISIBLE_THRESHOLDS["hard"]:
        return "hard"
    if conf >= VISIBLE_THRESHOLDS["likely"]:
        return "likely"
    if conf >= VISIBLE_THRESHOLDS["soft"]:
        return "soft"
    if conf >= VISIBLE_THRESHOLDS["emerging"]:
        return "emerging"
    return "ambiguous"


def build_layered_explanation_fields(
    feat: Dict[str, float],
    cur_feat: Dict[str, float],
    delta_branch_sym: float,
    delta_branch_imb: float,
    delta_denom_obs: float,
    delta_tower: float,
    delta_true_h: float,
    delta_failed_h: float,
    cand_true_h_prob: float,
    cand_failed_h: float,
    use_v61_scoped_rules: bool = True,
) -> Dict[str, str]:
    local_bits = []
    if delta_denom_obs < 0:
        local_bits.append("This candidate reduces denominator-log obstruction.")
    if delta_tower > 0:
        local_bits.append("This candidate preserves Exp-Log tower structure.")
    if delta_branch_sym > 0:
        local_bits.append("This candidate increases branch symmetry.")
    if delta_branch_imb > 0:
        local_bits.append("This candidate increases branch imbalance.")
    if not local_bits:
        local_bits.append("This candidate changes local morphology with mixed effects.")

    if use_v61_scoped_rules:
        if delta_denom_obs < 0 and delta_true_h > 0 and delta_failed_h <= 0:
            traj = "Over 3-step lookahead, this matches a recoverable-bridge style pattern (V6.1 scoped default)."
            scope = "trajectory"
        elif delta_true_h > 0 and delta_failed_h < 0:
            traj = "Over 3-step lookahead, visibility improves and failed-H risk declines."
            scope = "trajectory"
        elif delta_failed_h > 0 and (delta_branch_imb > 0 or delta_branch_sym <= 0):
            traj = "Obstruction and imbalance appear to persist through lookahead."
            scope = "trajectory"
        else:
            traj = "This appears to be a delayed-cleanup path with mixed short-horizon evidence."
            scope = "trajectory"
    else:
        traj = "Short-horizon trajectory evidence is mixed."
        scope = "local"

    if cand_true_h_prob >= 0.60 and cand_failed_h <= 0.35:
        term = "Associated with higher true_H outcomes in held-out fork validation."
        scope = "terminal forecast"
    elif cand_failed_h >= 0.50:
        term = "Still carries high Other_failed_H risk."
        scope = "terminal forecast"
    else:
        term = "Terminal outcome remains uncertain."

    caveat = "Local improvement does not guarantee terminal completion. This is empirical steering guidance, not a theorem."

    return {
        "local_move_effect": " ".join(local_bits),
        "short_horizon_trajectory_effect": traj,
        "terminal_forecast": term,
        "explanation_caveat": caveat,
        "explanation_scope": scope,
    }


def build_indicator_weights(rows: List[Dict[str, str]]) -> Dict[str, float]:
    out = defaultdict(float)
    for r in rows:
        out[slugify(r.get("category", ""))] += max(0.0, f(r.get("aggregate_score"), 0.0))
    return dict(out)


def ensure_default_weights(comp_w: Dict[str, float], fail_w: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    comp_defaults = {
        "log_mass_conservation_inside_shape": 0.07,
        "branch_symmetry_increase": 0.02,
        "balanced_two_branch_exp_log_form": 0.01,
        "organized_exp_log_tower_formation": 0.01,
        "collapsed_two_arm_exp_log_form": 0.01,
        "p_node_compression": 0.01,
        "controlled_depth_or_size_reduction": 0.01,
    }
    fail_defaults = {
        "denominator_log_obstruction": 0.14,
        "mixed_h_r_motif_conflict": 0.14,
        "h_like_morphology_without_final_branch_symmetry": 0.01,
        "branch_imbalance_persistence": 0.01,
        "persistent_nested_p_ladder": 0.01,
        "log_anchored_branch_not_resolved": 0.01,
        "bridge_only_state_without_downstream_amplification": 0.01,
    }
    for k, v in comp_defaults.items():
        comp_w.setdefault(k, v)
    for k, v in fail_defaults.items():
        fail_w.setdefault(k, v)
    return comp_w, fail_w


def parse_features(parent_expr: str, inter_expr: str, child_expr: str, comp_w: Dict[str, float], fail_w: Dict[str, float]) -> Dict[str, float]:
    comp_inds, fail_inds = expression_indicators(parent_expr, inter_expr, child_expr)
    comp_slug = [slugify(x) for x in comp_inds]
    fail_slug = [slugify(x) for x in fail_inds]
    comp_score = sum(comp_w.get(k, 0.0) for k in comp_slug)
    fail_score = sum(fail_w.get(k, 0.0) for k in fail_slug)

    fp = bp.expr_features(parent_expr)
    fi = bp.expr_features(inter_expr)
    fc = bp.expr_features(child_expr)
    # Candidate-specific structural signals must come from candidate (child) state.
    branch_sym = f(fc.get("branch_symmetry"), 0.0)
    branch_imb = f(fc.get("branch_size_imbalance"), 0.0)
    exp_towers = f(fc.get("exp_log_towers"), 0.0)
    denom_logs = f(fc.get("denominator_log_structures"), 0.0)
    depth_cleanup = max(0.0, f(fi.get("max_depth"), 0.0) - f(fc.get("max_depth"), 0.0))
    pnode_compress = max(0.0, f(fi.get("p_node_count"), 0.0) - f(fc.get("p_node_count"), 0.0))
    log_mass_cons = 1.0 if abs(f(fc.get("total_log_count"), 0.0) - f(fi.get("total_log_count"), 0.0)) < 1e-9 else 0.0
    collapsed = 1.0 if "collapsed_two_arm_exp_log_form" in comp_slug else 0.0
    mixed = 1.0 if "mixed_h_r_motif_conflict" in fail_slug else 0.0
    denom_obs = 1.0 if "denominator_log_obstruction" in fail_slug else 0.0
    loganch_obs = 1.0 if "log_anchored_branch_not_resolved" in fail_slug else 0.0
    comp_minus_fail = comp_score - fail_score
    vis_conf = sigmoid(4.0 * (comp_minus_fail + 0.10 * branch_sym - 0.06 * denom_logs - 0.03 * branch_imb))
    return {
        "completion_score": float(comp_score),
        "failure_score": float(fail_score),
        "completion_minus_failure": float(comp_minus_fail),
        "branch_symmetry": float(branch_sym),
        "branch_imbalance": float(branch_imb),
        "branch_count": float(f(fc.get("branch_count_under_root_p"), 0.0)),
        "collapsed_two_arm_exp_log_form": float(collapsed),
        "exp_log_tower_count": float(exp_towers),
        "denominator_log_obstruction": float(denom_obs),
        "denominator_log_obstruction_count": float(denom_logs),
        "denominator_log_structures_raw": float(denom_logs),
        "log_anchored_obstruction": float(loganch_obs),
        "log_anchored_branch_count": float(f(fc.get("log_anchored_branches"), 0.0)),
        "unresolved_log_anchored_branch_count": float(loganch_obs),
        "mixed_h_r_conflict": float(mixed),
        "graded_h_visibility_confidence": float(vis_conf),
        "depth_cleanup": float(depth_cleanup),
        "p_node_compression": float(pnode_compress),
        "log_mass_conservation": float(log_mass_cons),
        "bridge_state_flag": float((vis_conf < 0.60) and ((denom_obs > 0) or (exp_towers > 0))),
        "node_count": float(f(fc.get("p_node_count"), 0.0) + f(fc.get("total_log_count"), 0.0) + f(fc.get("exp_count"), 0.0)),
        "max_depth": float(f(fc.get("max_depth"), 0.0)),
        "p_node_count": float(f(fc.get("p_node_count"), 0.0)),
        "exp_count": float(f(fc.get("exp_count"), 0.0)),
        "log_count": float(f(fc.get("total_log_count"), 0.0)),
        "denominator_log_structures": float(f(fc.get("denominator_log_structures"), 0.0)),
        "nested_p_ladders": float(f(fc.get("nested_p_ladders"), 0.0)),
        "nested_p_ladder_count": float(f(fc.get("nested_p_ladders"), 0.0)),
        "comp_indicators": comp_slug,
        "fail_indicators": fail_slug,
    }


def load_weight_sets(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    out = defaultdict(dict)
    for r in rows:
        p = str(r.get("policy_weight_set", ""))
        feat = str(r.get("feature", ""))
        if p and feat:
            out[p][feat] = f(r.get("weight"), 0.0)
    return dict(out)


def load_phase_weights(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    out = defaultdict(dict)
    for r in rows:
        ph = str(r.get("phase", ""))
        feat = str(r.get("feature", ""))
        if ph and feat:
            out[ph][feat] = f(r.get("weight"), 0.0)
    return dict(out)


def reward_from_weights(comp: Dict[str, float], weights: Dict[str, float]) -> float:
    s = f(weights.get("intercept"), 0.0)
    for k in FEATURES:
        s += f(weights.get(k), 0.0) * f(comp.get(k), 0.0)
    return float(s)


def map_phase(conf: float, lead_to_terminal: int, step: int, bridge_flag: int) -> str:
    if conf >= 0.80 or lead_to_terminal <= 2:
        return "hard_visible_or_near_terminal"
    if conf >= 0.75:
        return "likely_visible"
    if conf >= 0.60:
        return "emerging_visibility"
    if bridge_flag == 1 or step <= 2:
        return "early_bridge"
    return "early_bridge"


def score_policy(policy: str, comp: Dict[str, float], weight_sets: Dict[str, Dict[str, float]], phase_weights: Dict[str, Dict[str, float]]) -> float:
    if policy == "static_completion_minus_failure":
        return f(comp.get("completion_minus_failure"), 0.0)
    if policy.startswith("joint_reward_lambda_"):
        lam = f(policy.split("_")[-1], 1.0)
        s_true = reward_from_weights(comp, weight_sets.get("true_H_optimized_reward", {}))
        s_fail = reward_from_weights(comp, weight_sets.get("failed_H_risk_reward", {}))
        return s_true - lam * s_fail
    if policy in {"current_learned_weighted_reward", "failed_H_avoidance_reward", "single_global_weight_control"}:
        return reward_from_weights(comp, weight_sets.get(policy, {}))
    if policy in {"phase_aware_beam_w3", "phase_aware_beam_w5", "phase_aware_with_hysteresis", "phase_aware_greedy"}:
        ph = map_phase(f(comp.get("graded_h_visibility_confidence"), 0.0), lead_to_terminal=3, step=1, bridge_flag=int(f(comp.get("bridge_state_flag"), 0.0)))
        return reward_from_weights(comp, phase_weights.get(ph, phase_weights.get("global", {})))
    return reward_from_weights(comp, weight_sets.get("single_global_weight_control", {}))


def safe_tradeoff_text(r: Dict[str, str]) -> str:
    t = r.get("true_H_rate", "")
    fh = r.get("Other_failed_H_rate", "")
    steps = r.get("avg_steps", "")
    if t in {"", "nan", "NaN"}:
        return "horizon-specialized profile (see profile rationale)"
    return f"true_H ~ {f(t):.3f}, Other_failed_H ~ {f(fh):.3f}, avg_steps ~ {f(steps):.3f}"


def top_names(vals: Dict[str, float], n: int = 3, reverse: bool = True) -> List[str]:
    return [k for k, _ in sorted(vals.items(), key=lambda kv: kv[1], reverse=reverse)[:n]]


def tier_rank(tier: str) -> int:
    order = {"ambiguous": 0, "emerging": 1, "soft": 2, "likely": 3, "hard": 4}
    return int(order.get(str(tier), -1))


def is_missing_expression(expr: str) -> bool:
    s = str(expr or "").strip().lower()
    return (not s) or ("[expr_missing:" in s) or s.startswith("expr_missing:")


LEGAL_REWRITE_INDEX: Dict[str, Dict[str, Dict[str, str]]] = {}


def _build_legal_rewrite_index() -> Dict[str, Dict[str, Dict[str, str]]]:
    global LEGAL_REWRITE_INDEX
    if LEGAL_REWRITE_INDEX:
        return LEGAL_REWRITE_INDEX
    if not CHAIN_JSON.exists():
        LEGAL_REWRITE_INDEX = {}
        return LEGAL_REWRITE_INDEX
    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    idx: Dict[str, Dict[str, Dict[str, str]]] = defaultdict(dict)
    for r in payload.get("records", []):
        current_expr = str(r.get("intermediate_expr", ""))
        child_expr = str(r.get("child_expr", ""))
        if not current_expr or not child_expr or is_missing_expression(child_expr):
            continue
        cur_norm = normalize_expr(current_expr)
        child_norm = normalize_expr(child_expr)
        if not cur_norm or not child_norm:
            continue
        op = str(r.get("operator", "unknown"))
        step2_id = str(r.get("step2_transition_id", ""))
        rule_label = f"{op}:{step2_id}" if step2_id else op
        if child_norm not in idx[cur_norm]:
            idx[cur_norm][child_norm] = {
                "candidate_expr": child_expr,
                "selected_rewrite_rule_operator": op or "unknown",
                "selected_rewrite_rule_label": rule_label or "unknown",
            }
    LEGAL_REWRITE_INDEX = dict(idx)
    return LEGAL_REWRITE_INDEX


def legal_next_rewrite_candidates(current_expr: str) -> List[Dict[str, str]]:
    idx = _build_legal_rewrite_index()
    cur_norm = normalize_expr(current_expr)
    cand_map = idx.get(cur_norm, {})
    if not cand_map:
        return []
    rows = list(cand_map.values())
    rows = sorted(rows, key=lambda x: normalize_expr(x.get("candidate_expr", "")))
    return rows


def _normalize_strict_operator(strict_operator: str) -> str:
    s = str(strict_operator or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low in {"none", "default", "all", "off"}:
        return ""
    return s


def _ranking_score_for_mode(row: Dict[str, Any], ranking_mode: str) -> float:
    mode = str(ranking_mode or row.get("ranking_mode_used", "current")).strip().lower()
    if mode in {"safe_geometry", "combined", "lookahead3", "graph"}:
        return float(f(row.get("final_ranking_score", row.get("lookahead_final_score", row.get("policy_score", 0.0))), -1e9))
    return float(f(row.get("policy_score", 0.0), -1e9))


def _auto_reason_selected(row: Dict[str, Any], ranking_mode: str) -> str:
    mode = str(ranking_mode or row.get("ranking_mode_used", "current")).strip().lower()
    if mode in {"safe_geometry", "combined"}:
        sg = str(row.get("safe_geometry_explanation", "")).strip()
        if sg:
            return sg
    if mode in {"lookahead3", "graph", "combined"}:
        le = str(row.get("lookahead_explanation", "")).strip()
        if le:
            return le
    pr = str(row.get("candidate_rank_profile_reason", "")).strip()
    if pr:
        return pr
    tb = str(row.get("tie_break_reason", "")).strip()
    if tb:
        return tb
    return "Top-ranked legal rewrite under selected ranking mode."


def _terminal_stop_hit(row: Dict[str, Any]) -> bool:
    if float(f(row.get("true_H_likelihood", 0.0), 0.0)) >= 0.60 and float(f(row.get("Other_failed_H_risk", 1.0), 1.0)) <= 0.35:
        return True
    term = str(row.get("terminal_forecast", "")).lower()
    return "higher true_h outcomes" in term


def _h_region_stop_hit(row: Dict[str, Any]) -> bool:
    basin = str(row.get("predicted_basin", ""))
    if basin == "H_family":
        return True
    d_h = f(row.get("distance_to_h_candidate", float("nan")), float("nan"))
    return (not math.isnan(d_h)) and d_h <= 0.10


def simple_edit_distance(a: str, b: str) -> int:
    sa = normalize_expr(a)
    sb = normalize_expr(b)
    n = len(sa)
    m = len(sb)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if sa[i - 1] == sb[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return int(dp[m])


def subtree_hashes(expr: str) -> set:
    s = normalize_expr(expr)
    hs = set()
    if not s:
        return hs
    hs.add(hashlib.md5(s.encode("utf-8")).hexdigest())
    # Lightweight subtree extraction by bracket spans + product/log heads.
    stack = []
    for i, ch in enumerate(s):
        if ch == "[":
            stack.append(i)
        elif ch == "]" and stack:
            j = stack.pop()
            start = max(0, j - 1)
            sub = s[start : i + 1]
            if len(sub) >= 4:
                hs.add(hashlib.md5(sub.encode("utf-8")).hexdigest())
    for m in re.finditer(r"(P\[|Log\[|E\^)", s):
        hs.add(hashlib.md5(s[m.start() : min(len(s), m.start() + 24)].encode("utf-8")).hexdigest())
    return hs


def format_markdown_output(payload_out: Dict) -> str:
    core_motifs = payload_out["morphology_summary"]["detected_core_motifs"]
    provisional_motifs = payload_out["morphology_summary"]["detected_provisional_motifs"]
    completion_names = payload_out["morphology_summary"]["h_completion_indicators"]
    failure_names = payload_out["morphology_summary"]["h_failure_obstruction_indicators"]
    bridge_corridor = payload_out["morphology_summary"]["bridge_corridor_motifs"]
    compf = payload_out["morphology_summary"]["compression_features"]
    basin = payload_out["basin_forecast"]
    hvf = payload_out["h_vs_failed_h_analysis"]
    rec = payload_out["steering_recommendation"]
    rank_rows = payload_out["candidate_next_move_ranking"]

    lines = []
    lines.append("# EML Rewrite GPS Example Output")
    lines.append("")
    lines.append("## 1) Morphology summary")
    lines.append(f"- Core motifs: {', '.join(core_motifs) if core_motifs else 'none'}")
    lines.append(f"- Provisional motifs: {', '.join(provisional_motifs) if provisional_motifs else 'none'}")
    lines.append(f"- H completion indicators: {', '.join(completion_names) if completion_names else 'none'}")
    lines.append(f"- H failure/obstruction indicators: {', '.join(failure_names) if failure_names else 'none'}")
    lines.append(f"- Bridge/corridor motifs: {', '.join(bridge_corridor) if bridge_corridor else 'none'}")
    lines.append(
        f"- Compression features: p_node_compression={f(compf.get('p_node_compression')):.3f}, depth_cleanup={f(compf.get('depth_cleanup')):.3f}, branch_imbalance={f(compf.get('branch_imbalance')):.3f}"
    )
    lines.append("")
    lines.append("## 2) Basin forecast")
    lines.append(f"- Predicted proxy basin identity: `{basin['predicted_proxy_basin_identity']}`")
    lines.append(f"- Confidence: `{f(basin['confidence']):.4f}`")
    lines.append(f"- Visibility tier: `{basin['visibility_tier']}`")
    lines.append(f"- Calibrated probability (H_family): `{f(basin['calibrated_probability_h_family']):.4f}`")
    lines.append("")
    lines.append("## 3) H vs failed-H analysis")
    lines.append(f"- true_H likelihood: `{f(hvf['true_H_likelihood']):.4f}`")
    lines.append(f"- Other_failed_H risk: `{f(hvf['Other_failed_H_risk']):.4f}`")
    lines.append(f"- Top completion indicators: {', '.join(hvf['top_completion_indicators']) if hvf['top_completion_indicators'] else 'none'}")
    lines.append(f"- Top failure/obstruction indicators: {', '.join(hvf['top_failure_obstruction_indicators']) if hvf['top_failure_obstruction_indicators'] else 'none'}")
    lines.append(f"- Plain-English explanation: {hvf['plain_english_explanation']}")
    lines.append("")
    lines.append("## 4) Steering recommendation")
    lines.append(f"- Risk profile: `{rec['risk_profile']}`")
    lines.append(f"- Recommended policy: `{rec['recommended_policy']}`")
    lines.append(f"- Reason: {rec['reason']}")
    lines.append(f"- Expected tradeoff: {rec['expected_tradeoff']}")
    lines.append(f"- Caveat: {rec['caveat']}")
    lines.append("")
    lines.append("## 5) Candidate next-move ranking")
    rows_sorted = sorted(
        rank_rows,
        key=lambda x: (f(x.get("rank"), 999999.0), -f(x.get("policy_score"), 0.0)),
    )
    for r in rows_sorted:
        lines.append(
            f"- Candidate {r['candidate_index']}: score={f(r['policy_score']):.8f}, basin={r['predicted_basin']}, failed_H_risk={f(r['Other_failed_H_risk']):.6f}, tier={r['visibility_tier']}, recommended={bool(r['recommended_next_move'])}"
        )
        lines.append(f"  - Local move effect: {r.get('local_move_effect', 'n/a')}")
        lines.append(f"  - Short-horizon trajectory effect: {r.get('short_horizon_trajectory_effect', 'n/a')}")
        lines.append(f"  - Terminal forecast: {r.get('terminal_forecast', 'n/a')}")
        lines.append(f"  - Caveat: {r.get('explanation_caveat', payload_out.get('safe_note', 'n/a'))}")
    unavailable = payload_out.get("unavailable_candidates", [])
    if unavailable:
        lines.append("")
        lines.append("Unavailable candidates (filtered from ranking):")
        for u in unavailable:
            lines.append(f"- {u}")
    lines.append("")
    lines.append("## 6) Output artifacts")
    lines.append(f"- JSON: `{OUT_JSON}`")
    lines.append(f"- CSV: `{OUT_CSV}`")
    lines.append("")
    lines.append("## Important")
    lines.append(payload_out["safe_note"])
    return "\n".join(lines).strip() + "\n"


def write_readme(out_path: Path):
    sv = {}
    if SECOND_VAL_JSON.exists():
        sv = json.loads(SECOND_VAL_JSON.read_text(encoding="utf-8"))
    readme = []
    readme.append("# EML Rewrite GPS")
    readme.append("")
    readme.append("`eml_rewrite_gps.py` is a user-facing diagnostic and experimental steering helper for a single EML expression or chain state.")
    readme.append("")
    readme.append("## Inputs")
    readme.append("- expression string or chain prefix")
    readme.append("- optional candidate next rewrites")
    readme.append("- V4 grammar indicator stack")
    readme.append("- calibrated basin forecast components (class-prior + confidence calibration)")
    readme.append("- calibrated visibility tiers")
    readme.append("- calibrated true_H vs failed_H threshold (0.15)")
    readme.append("- calibrated Pareto selector recommendations")
    readme.append("")
    readme.append("## Usage")
    readme.append("```bash")
    readme.append("python eml_rewrite_gps.py --risk-profile balanced")
    readme.append("python eml_rewrite_gps.py --expression \"P[Log[x],E^y]\" --candidates-json \"[\\\"P[Log[x],E^y]\\\",\\\"P[E^y,Log[x]]\\\"]\" --risk-profile aggressive_H")
    readme.append("python eml_rewrite_gps.py --chain-prefix-json \"[\\\"<parent>\\\",\\\"<current>\\\"]\" --risk-profile conservative")
    readme.append("python eml_rewrite_gps.py --risk-profile balanced --enable-lookahead --ranking-mode lookahead3")
    readme.append("python eml_rewrite_gps.py --risk-profile balanced --ranking-mode safe_geometry")
    readme.append("python eml_rewrite_gps.py --risk-profile balanced --ranking-mode combined")
    readme.append("python eml_rewrite_gps.py --risk-profile balanced --enable-lookahead --enable-geometry-layer --ranking-mode geometry")
    readme.append("python eml_rewrite_gps.py --risk-profile balanced --enable-logsign-geometry-layer")
    readme.append("python eml_rewrite_gps.py --expression \"P[Log[x],E^y]\" --auto-rewrite --ranking-mode safe_geometry --max-steps 10 --stop-when terminal")
    readme.append("python eml_rewrite_gps.py --expression \"P[Log[x],E^y]\" --auto-rewrite --ranking-mode safe_geometry --strict-operator ExpMinusLog --max-steps 10")
    readme.append("```")
    readme.append("")
    readme.append("## Outputs")
    readme.append(f"- `{OUT_MD.name}`")
    readme.append(f"- `{OUT_JSON.name}`")
    readme.append(f"- `{OUT_CSV.name}`")
    readme.append("- auto-rewrite outputs:")
    readme.append(f"  - `{AUTO_OUT_JSON}`")
    readme.append(f"  - `{AUTO_OUT_CSV}`")
    readme.append(f"  - `{AUTO_OUT_MD}`")
    readme.append("")
    readme.append("## Notes")
    readme.append("- This is a diagnostic and experimental steering assistant, not a theorem prover.")
    readme.append("- It is empirical and calibrated for external deployment behavior.")
    readme.append("- Advanced ranking supports `current|lookahead3|graph|safe_geometry|combined` modes.")
    readme.append("- `safe_geometry` uses only validated compact features: `basin_margin_delta` and `distance_to_h_candidate`.")
    readme.append("- Safe geometry validation note: lens_00014225 achieved top1 true_H 0.8838, MRR 0.9307, AUC 0.8992 with stable external splits and zero post-child/lookahead-removal drop.")
    readme.append("- Auto-rewrite mode applies top-ranked legal rewrite candidates step-by-step and stops on a selected terminal condition or max-step budget.")
    readme.append("- Optional strict operator filter: `--strict-operator ExpMinusLog|ExpPlusLog|XMinusLog|none|default`.")
    readme.append("- Optional experimental geometry layer adds `geometry` mode and geometry-aware `combined` ranking.")
    readme.append("- Optional log-sign geometry layer adds a lightweight seven-feature operator-sector diagnostic (`--enable-logsign-geometry-layer`).")
    readme.append("- External fork validation context: current GPS top-1 true_H=0.516, 3-step lookahead=0.854, graph-context=0.854 over 6,202 fork states and 68,975 candidate moves.")
    readme.append("- No Lean core or theorem-stack changes are made.")
    if sv:
        readme.append("")
        readme.append("## Calibration context")
        readme.append(f"- Second external validation decision: `{sv.get('decision_label', 'n/a')}`")
        readme.append("- This tool reuses the same calibration framing used in external validation runs.")
    out_path.write_text("\n".join(readme).strip() + "\n", encoding="utf-8")


def run_gps_analysis(
    expression: str = "",
    candidates: List[str] = None,
    chain_prefix: List[str] = None,
    risk_profile: str = "balanced",
    parent_expression: str = "",
    enable_lookahead: bool = False,
    ranking_mode: str = "current",
    enable_geometry_layer: bool = False,
    enable_logsign_geometry_layer: bool = False,
) -> Dict:
    requested_mode = str(ranking_mode or "current").strip().lower()

    if enable_logsign_geometry_layer:
        from eml_rewrite_gps_logsign_geometry import run_gps_logsign_geometry_analysis

        return run_gps_logsign_geometry_analysis(
            expression=expression,
            candidates=candidates or [],
            chain_prefix=chain_prefix or [],
            risk_profile=risk_profile,
            enable_lookahead=bool(enable_lookahead),
            ranking_mode=ranking_mode,
            enable_logsign_geometry_layer=True,
        )

    if enable_geometry_layer:
        from eml_rewrite_gps_geometry import run_gps_geometry_analysis

        return run_gps_geometry_analysis(
            expression=expression,
            candidates=candidates or [],
            chain_prefix=chain_prefix or [],
            risk_profile=risk_profile,
            enable_lookahead=bool(enable_lookahead),
            ranking_mode=ranking_mode,
            enable_geometry_layer=True,
        )

    if enable_lookahead:
        from eml_rewrite_gps_lookahead import run_gps_lookahead_analysis

        return run_gps_lookahead_analysis(
            expression=expression,
            candidates=candidates or [],
            chain_prefix=chain_prefix or [],
            risk_profile=risk_profile,
            enable_lookahead=True,
            use_graph_context=True,
            ranking_mode=ranking_mode,
        )

    if requested_mode in {"lookahead3", "graph", "safe_geometry", "combined"}:
        from eml_rewrite_gps_lookahead import run_gps_lookahead_analysis

        auto_enable_lookahead = requested_mode in {"lookahead3", "graph", "combined"}
        return run_gps_lookahead_analysis(
            expression=expression,
            candidates=candidates or [],
            chain_prefix=chain_prefix or [],
            risk_profile=risk_profile,
            enable_lookahead=bool(auto_enable_lookahead),
            use_graph_context=True,
            ranking_mode=ranking_mode,
        )

    if candidates is None:
        candidates = []
    if chain_prefix is None:
        chain_prefix = []

    required = [RISK_RECS_CSV, REFINED_WEIGHTS_CSV, COMP_RANKED_CSV, FAIL_RANKED_CSV, CHAIN_JSON]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    risk_profile = risk_profile if risk_profile in PROFILE_SET else "balanced"
    risk_rows = read_csv(RISK_RECS_CSV)
    risk_map = {str(r["risk_profile"]): r for r in risk_rows if str(r.get("risk_profile", "")) in PROFILE_SET}
    if risk_profile not in risk_map:
        raise RuntimeError(f"Risk profile {risk_profile} not present in {RISK_RECS_CSV}")

    comp_w = build_indicator_weights(read_csv(COMP_RANKED_CSV))
    fail_w = build_indicator_weights(read_csv(FAIL_RANKED_CSV))
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)
    weight_sets = load_weight_sets(read_csv(REFINED_WEIGHTS_CSV))
    phase_weights = load_phase_weights(read_csv(PHASE_WEIGHTS_CSV)) if PHASE_WEIGHTS_CSV.exists() else {}
    if "global" not in phase_weights and "single_global_weight_control" in weight_sets:
        phase_weights["global"] = dict(weight_sets["single_global_weight_control"])

    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    h1_expr, r_exprs = bp.load_prototypes()

    # Build calibration dataset (same deterministic split used in second external validation)
    rows = []
    graph = defaultdict(list)
    raw_expr = {}
    for r in records:
        cid = str(r.get("chain_id", ""))
        p = str(r.get("parent_expr", ""))
        i = str(r.get("intermediate_expr", ""))
        c = str(r.get("child_expr", ""))
        if not cid or not p or not i or not c:
            continue
        mod = int(hashlib.md5(cid.encode("utf-8")).hexdigest(), 16) % 5
        split = "external02" if mod == 1 else "base"
        feat = parse_features(p, i, c, comp_w, fail_w)
        fine = bp.classify_fine(c, h1_expr, r_exprs)
        main = "H_family" if fine in {"H1", "H_family"} else ("R_family" if fine in {"R1", "R_family"} else "Other")
        failed_h = int(main == "Other" and f(feat["failure_score"]) > 0 and (f(feat["denominator_log_obstruction"]) > 0 or f(feat["mixed_h_r_conflict"]) > 0))
        rows.append(
            {
                "split": split,
                "main_label": main,
                "is_true_h": int(main == "H_family"),
                "is_other_failed_h": failed_h,
                **{k: f(feat.get(k), 0.0) for k in FEATURES},
            }
        )
        pn, in_, cn = normalize_expr(p), normalize_expr(i), normalize_expr(c)
        raw_expr[pn] = p
        raw_expr[in_] = i
        raw_expr[cn] = c
        graph[pn].append(c)
        graph[in_].append(c)
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No rows available to calibrate basin predictor.")
    d_base = df[df["split"] == "base"].copy()
    d_ext2 = df[df["split"] == "external02"].copy()
    idx = np.arange(len(d_ext2))
    strat = d_ext2["main_label"].astype(str) + "::" + d_ext2["is_other_failed_h"].astype(str)
    cal_idx, _ = train_test_split(idx, test_size=0.6, random_state=20260426, stratify=strat)
    d_cal = d_ext2.iloc[cal_idx].copy()

    # Locked + calibrated basin predictor components
    X_tr = d_base[FEATURES].fillna(0.0).to_numpy(dtype=float)
    y_tr = d_base["main_label"].astype(str).to_numpy()
    X_cal = d_cal[FEATURES].fillna(0.0).to_numpy(dtype=float)
    y_cal = d_cal["main_label"].astype(str).to_numpy()
    base = RandomForestClassifier(n_estimators=400, random_state=2028, class_weight="balanced_subsample", min_samples_leaf=2)
    base.fit(X_tr, y_tr)
    prior_true = d_cal["main_label"].value_counts(normalize=True).to_dict()
    prior_pred = pd.Series(base.predict(X_cal)).value_counts(normalize=True).to_dict()
    prior_ratio = {c: (prior_true.get(c, 1e-9) / max(prior_pred.get(c, 1e-9), 1e-9)) for c in ["H_family", "R_family", "Other"]}
    cal_sig = CalibratedClassifierCV(estimator=base, method="sigmoid", cv="prefit")
    cal_sig.fit(X_cal, y_cal)

    # Input resolution
    parent_expr = parent_expression or ""
    current_expr = expression or ""
    if len(chain_prefix) >= 2:
        parent_expr = str(chain_prefix[-2])
        current_expr = str(chain_prefix[-1])
    if not parent_expr and current_expr:
        parent_expr = current_expr
    if not current_expr:
        # Demo fallback: first record from external02 split
        for r in records:
            cid = str(r.get("chain_id", ""))
            mod = int(hashlib.md5(cid.encode("utf-8")).hexdigest(), 16) % 5 if cid else -1
            if mod == 1:
                parent_expr = str(r.get("parent_expr", ""))
                current_expr = str(r.get("intermediate_expr", ""))
                break
    if not current_expr:
        raise RuntimeError("Could not resolve input expression/current chain state.")

    # Candidate resolution
    raw_candidate_exprs = [str(x) for x in candidates if str(x).strip()]
    unavailable_candidates = [x for x in raw_candidate_exprs if is_missing_expression(x)]
    candidate_exprs = [x for x in raw_candidate_exprs if not is_missing_expression(x)]
    if not candidate_exprs:
        auto_cands = sorted(set(graph.get(normalize_expr(current_expr), [])))[:8]
        unavailable_candidates.extend([x for x in auto_cands if is_missing_expression(x)])
        candidate_exprs = [x for x in auto_cands if not is_missing_expression(x)]
        if not candidate_exprs:
            # fallback candidate from known graph root
            any_keys = list(graph.keys())
            fallback = sorted(set(graph.get(any_keys[0], [])))[:3] if any_keys else []
            unavailable_candidates.extend([x for x in fallback if is_missing_expression(x)])
            candidate_exprs = [x for x in fallback if not is_missing_expression(x)]
    if not candidate_exprs:
        candidate_exprs = [current_expr]
    candidate_exprs = list(dict.fromkeys(candidate_exprs))
    unavailable_candidates = list(dict.fromkeys(unavailable_candidates))

    # Current-state morphology summary uses no-op child=current
    cur_feat = parse_features(parent_expr, current_expr, current_expr, comp_w, fail_w)
    completion_names = cur_feat["comp_indicators"]
    failure_names = cur_feat["fail_indicators"]
    core_motifs = [m for m in completion_names if m in {"log_mass_conservation_inside_shape", "branch_symmetry_increase", "collapsed_two_arm_exp_log_form", "organized_exp_log_tower_formation"}]
    provisional_motifs = [m for m in completion_names if m not in core_motifs]
    bridge_corridor = sorted(set([m for m in completion_names + failure_names if "bridge" in m or "tower" in m or "corridor" in m]))

    # Basin forecast (calibrated)
    x_cur = np.array([[f(cur_feat.get(k), 0.0) for k in FEATURES]], dtype=float)
    p_locked = base.predict_proba(x_cur)[0]
    cls_locked = list(base.classes_)
    p_prior = p_locked.copy()
    for j, c in enumerate(cls_locked):
        p_prior[j] *= prior_ratio.get(c, 1.0)
    p_prior = p_prior / max(float(np.sum(p_prior)), 1e-12)
    p_conf = cal_sig.predict_proba(x_cur)[0]
    cls_conf = list(cal_sig.classes_)
    pred_idx = int(np.argmax(p_prior))
    pred_label = cls_locked[pred_idx]
    pred_conf = float(p_prior[pred_idx])
    tier = tier_from_conf(pred_conf)
    calibrated_h_prob = float(p_conf[cls_conf.index("H_family")]) if "H_family" in cls_conf else 0.0

    # H vs failed-H analysis
    true_h_likelihood = calibrated_h_prob
    failed_h_risk = sigmoid((f(cur_feat.get("failure_score"), 0.0) - CALIBRATED_FAILED_H_TAU) * 6.0)
    completion_strengths = {m: comp_w.get(m, 0.0) for m in completion_names}
    failure_strengths = {m: fail_w.get(m, 0.0) for m in failure_names}
    top_completion = top_names(completion_strengths, n=3, reverse=True)
    top_failure = top_names(failure_strengths, n=3, reverse=True)
    plain_expl = (
        "Current state shows "
        + ("strong completion pressure" if true_h_likelihood >= 0.50 else "mixed completion/failure pressure")
        + f", with calibrated true_H likelihood {true_h_likelihood:.3f} and failed_H risk {failed_h_risk:.3f}."
    )

    # Steering recommendation from calibrated Pareto selector map
    rr = risk_map[risk_profile]
    rec_policy = str(rr.get("recommended_policy", "current_learned_weighted_reward"))
    rec_reason = str(rr.get("rationale", "profile-aligned Pareto recommendation"))
    expected_tradeoff = safe_tradeoff_text(rr)
    rec_caveat = "Calibrated external-deployment recommendation; empirical assistant behavior, not theorem-level control."

    # Candidate ranking (profile-aware, delta-aware, with tie-breakers)
    rank_rows = []
    current_policy_score = score_policy(rec_policy, cur_feat, weight_sets, phase_weights)
    current_true_h_prob = true_h_likelihood
    current_failed_h = failed_h_risk
    current_tier = tier
    current_hashes = subtree_hashes(current_expr)
    why_rank_1 = {}

    for idx_c, cand in enumerate(candidate_exprs, start=1):
        feat = parse_features(parent_expr, current_expr, cand, comp_w, fail_w)
        x = np.array([[f(feat.get(k), 0.0) for k in FEATURES]], dtype=float)
        p_l = base.predict_proba(x)[0]
        p_p = p_l.copy()
        for j, c in enumerate(cls_locked):
            p_p[j] *= prior_ratio.get(c, 1.0)
        p_p = p_p / max(float(np.sum(p_p)), 1e-12)
        cand_pred = cls_locked[int(np.argmax(p_p))]
        cand_conf = float(np.max(p_p))
        cand_tier = tier_from_conf(cand_conf)
        cand_true_h_prob = float(p_p[cls_locked.index("H_family")]) if "H_family" in cls_locked else 0.0
        cand_failed_h = sigmoid((f(feat.get("failure_score"), 0.0) - CALIBRATED_FAILED_H_TAU) * 6.0)
        s = score_policy(rec_policy, feat, weight_sets, phase_weights)

        delta_score = float(s - current_policy_score)
        delta_completion = float(f(feat.get("completion_score"), 0.0) - f(cur_feat.get("completion_score"), 0.0))
        delta_failure = float(f(feat.get("failure_score"), 0.0) - f(cur_feat.get("failure_score"), 0.0))
        delta_true_h = float(cand_true_h_prob - current_true_h_prob)
        delta_failed_h = float(cand_failed_h - current_failed_h)
        delta_tier = int(tier_rank(cand_tier) - tier_rank(current_tier))
        delta_branch_sym = float(f(feat.get("branch_symmetry"), 0.0) - f(cur_feat.get("branch_symmetry"), 0.0))
        delta_branch_imb = float(f(feat.get("branch_imbalance"), 0.0) - f(cur_feat.get("branch_imbalance"), 0.0))
        delta_denom_obs = float(f(feat.get("denominator_log_obstruction"), 0.0) - f(cur_feat.get("denominator_log_obstruction"), 0.0))
        delta_tower = float(f(feat.get("exp_log_tower_count"), 0.0) - f(cur_feat.get("exp_log_tower_count"), 0.0))
        layered = build_layered_explanation_fields(
            feat=feat,
            cur_feat=cur_feat,
            delta_branch_sym=delta_branch_sym,
            delta_branch_imb=delta_branch_imb,
            delta_denom_obs=delta_denom_obs,
            delta_tower=delta_tower,
            delta_true_h=delta_true_h,
            delta_failed_h=delta_failed_h,
            cand_true_h_prob=cand_true_h_prob,
            cand_failed_h=cand_failed_h,
            use_v61_scoped_rules=True,
        )
        expr_compression_ratio = float(len(normalize_expr(current_expr)) / max(1, len(normalize_expr(cand))))
        expr_len = int(len(normalize_expr(cand)))
        edit_dist = int(simple_edit_distance(current_expr, cand))
        cand_hashes = subtree_hashes(cand)
        new_hash_count = int(len(cand_hashes - current_hashes))
        retained_hash_count = int(len(cand_hashes & current_hashes))
        cand_joint = float(cand_true_h_prob - cand_failed_h)

        if risk_profile == "aggressive_H":
            profile_pref = (3.0 * delta_true_h) + (2.0 * delta_completion) + (1.0 * delta_tier) - (0.8 * delta_failed_h)
            profile_reason = "aggressive_H prioritizes true_H, completion, and visibility; failed-H is tie-breaker."
            tie_break_score = (
                3.0 * cand_true_h_prob
                + 2.0 * f(feat.get("completion_score"), 0.0)
                + 0.8 * f(feat.get("exp_log_tower_count"), 0.0)
                + 0.6 * tier_rank(cand_tier)
                - 1.1 * cand_failed_h
                - 0.4 * f(feat.get("branch_imbalance"), 0.0)
            )
        elif risk_profile == "conservative":
            profile_pref = (-3.0 * delta_failed_h) + (-2.0 * delta_failure) + (1.0 * delta_true_h) + (0.7 * cand_joint)
            profile_reason = "conservative prioritizes failed-H avoidance and lower obstruction with non-degrading true_H."
            tie_break_score = (
                -3.0 * cand_failed_h
                - 2.0 * f(feat.get("failure_score"), 0.0)
                + 1.5 * cand_true_h_prob
                - 0.8 * f(feat.get("branch_imbalance"), 0.0)
                - 0.7 * f(feat.get("denominator_log_obstruction_count"), 0.0)
                - 0.4 * f(feat.get("max_depth"), 0.0)
                - 0.05 * expr_len
            )
        elif risk_profile in {"balanced", "short_horizon", "long_horizon"}:
            profile_pref = (-2.5 * delta_failed_h) + (-1.8 * delta_failure) + (1.2 * delta_true_h) + (1.0 * cand_joint)
            profile_reason = "balanced-style profile prioritizes lower failed-H risk and obstruction while preserving/improving true_H."
            tie_break_score = (
                -2.8 * cand_failed_h
                - 2.0 * f(feat.get("failure_score"), 0.0)
                + 1.7 * cand_true_h_prob
                - 0.9 * f(feat.get("branch_imbalance"), 0.0)
                - 0.8 * f(feat.get("denominator_log_obstruction_count"), 0.0)
                - 0.4 * f(feat.get("max_depth"), 0.0)
                - 0.05 * expr_len
                + 0.2 * expr_compression_ratio
            )
        else:  # fastest_terminal
            profile_pref = (1.5 * f(feat.get("p_node_compression"), 0.0)) + (1.0 * f(feat.get("depth_cleanup"), 0.0)) - (1.0 * delta_failed_h)
            profile_reason = "fastest_terminal prioritizes compression/cleanup while avoiding failed-H inflation."
            tie_break_score = (
                1.5 * f(feat.get("p_node_compression"), 0.0)
                + 1.2 * f(feat.get("depth_cleanup"), 0.0)
                - 1.2 * cand_failed_h
                - 0.5 * f(feat.get("max_depth"), 0.0)
            )

        primary_rank = float(profile_pref + (0.05 * s))
        final_score = float(primary_rank + (1e-3 * tie_break_score))

        rank_rows.append(
            {
                "candidate_index": idx_c,
                "candidate_expr": cand,
                "policy_score": float(s),
                "h_completion_score": float(feat.get("completion_score", 0.0)),
                "h_failure_obstruction_score": float(feat.get("failure_score", 0.0)),
                "predicted_basin": cand_pred,
                "predicted_confidence": cand_conf,
                "visibility_tier": cand_tier,
                "true_H_likelihood": cand_true_h_prob,
                "Other_failed_H_risk": cand_failed_h,
                "delta_policy_score_vs_current": delta_score,
                "delta_completion_vs_current": delta_completion,
                "delta_failure_vs_current": delta_failure,
                "delta_true_H_likelihood_vs_current": delta_true_h,
                "delta_failed_H_risk_vs_current": delta_failed_h,
                "delta_visibility_tier_rank_vs_current": delta_tier,
                "delta_h_completion_score": delta_completion,
                "delta_h_failure_score": delta_failure,
                "delta_true_H_likelihood": delta_true_h,
                "delta_failed_H_risk": delta_failed_h,
                "delta_visibility_rank": delta_tier,
                "delta_branch_symmetry": delta_branch_sym,
                "delta_branch_imbalance": delta_branch_imb,
                "delta_denominator_log_obstruction": delta_denom_obs,
                "delta_exp_log_tower_count": delta_tower,
                "candidate_rank_primary": primary_rank,
                "primary_score": float(s),
                "tie_break_score": float(tie_break_score),
                "final_score": final_score,
                "candidate_rank_profile_reason": profile_reason,
                "expression_length": expr_len,
                "branch_count": float(feat.get("branch_count", 0.0)),
                "denominator_log_obstruction_count": float(feat.get("denominator_log_obstruction_count", 0.0)),
                "nested_p_ladder_count": float(feat.get("nested_p_ladder_count", 0.0)),
                "unresolved_log_anchored_branch_count": float(feat.get("unresolved_log_anchored_branch_count", 0.0)),
                "compression_ratio_vs_current": expr_compression_ratio,
                "edit_distance_vs_current": edit_dist,
                "new_subtree_hash_count": new_hash_count,
                "retained_subtree_hash_count": retained_hash_count,
                "parsed_ok": int(not is_missing_expression(cand)),
                "node_count": float(feat.get("node_count", 0.0)),
                "max_depth": float(feat.get("max_depth", 0.0)),
                "p_node_count": float(feat.get("p_node_count", 0.0)),
                "exp_count": float(feat.get("exp_count", 0.0)),
                "log_count": float(feat.get("log_count", 0.0)),
                "exp_log_tower_count_debug": float(feat.get("exp_log_tower_count", 0.0)),
                "denominator_log_structures": float(feat.get("denominator_log_structures", 0.0)),
                "nested_p_ladders": float(feat.get("nested_p_ladders", 0.0)),
                "branch_symmetry": float(feat.get("branch_symmetry", 0.0)),
                "branch_imbalance": float(feat.get("branch_imbalance", 0.0)),
                "basin_margin_delta": float("nan"),
                "distance_to_h_candidate": float("nan"),
                "safe_geometry_score": float("nan"),
                "safe_geometry_explanation": "",
                "ranking_mode_used": "current",
                "recommended_next_move": 0,
                "local_move_effect": layered["local_move_effect"],
                "short_horizon_trajectory_effect": layered["short_horizon_trajectory_effect"],
                "terminal_forecast": layered["terminal_forecast"],
                "explanation_caveat": layered["explanation_caveat"],
                "explanation_scope": layered["explanation_scope"],
                "expression_compression_ratio": expr_compression_ratio,
                "exact_tie_key": (
                    round(float(s), 6),
                    round(float(feat.get("completion_score", 0.0)), 6),
                    round(float(feat.get("failure_score", 0.0)), 6),
                    round(float(cand_true_h_prob), 6),
                    round(float(cand_failed_h), 6),
                    str(cand_tier),
                ),
            }
        )

    if risk_profile == "aggressive_H":
        tie_sort_cols = [
            ("true_H_likelihood", "desc"),
            ("h_completion_score", "desc"),
            ("exp_log_tower_count_debug", "desc"),
            ("delta_visibility_rank", "desc"),
            ("Other_failed_H_risk", "asc"),
            ("branch_imbalance", "asc"),
        ]
    elif risk_profile in {"balanced", "conservative", "short_horizon", "long_horizon"}:
        tie_sort_cols = [
            ("Other_failed_H_risk", "asc"),
            ("h_failure_obstruction_score", "asc"),
            ("true_H_likelihood", "desc"),
            ("branch_imbalance", "asc"),
            ("denominator_log_obstruction_count", "asc"),
            ("max_depth", "asc"),
            ("expression_length", "asc"),
        ]
    else:
        tie_sort_cols = [
            ("Other_failed_H_risk", "asc"),
            ("max_depth", "asc"),
            ("expression_length", "asc"),
        ]

    rank_rows = sorted(
        rank_rows,
        key=lambda r: (
            -f(r.get("candidate_rank_primary"), 0.0),
            -f(r.get("tie_break_score"), 0.0),
            # explicit profile-tie-break chain
            *[
                (f(r.get(col), 0.0) if direction == "asc" else -f(r.get(col), 0.0))
                for col, direction in tie_sort_cols
            ],
        ),
    )
    tie_counts = Counter([tuple(r.get("exact_tie_key", ())) for r in rank_rows])
    tie_group_name = {}
    tg_idx = 0
    for tk, cnt in tie_counts.items():
        if cnt > 1:
            tg_idx += 1
            tie_group_name[tk] = f"T{tg_idx:02d}"
    tie_groups_rows = defaultdict(list)
    for r in rank_rows:
        tie_groups_rows[tuple(r.get("exact_tie_key", ()))].append(r)
    for tk, rs in tie_groups_rows.items():
        if len(rs) > 1:
            # genuine tie if even tie-break vector is identical across tied rows
            vectors = {
                (
                    round(f(rr.get("tie_break_score"), 0.0), 8),
                    round(f(rr.get("branch_imbalance"), 0.0), 8),
                    round(f(rr.get("denominator_log_obstruction_count"), 0.0), 8),
                    round(f(rr.get("max_depth"), 0.0), 8),
                    int(f(rr.get("expression_length"), 0.0)),
                    int(f(rr.get("edit_distance_vs_current"), 0.0)),
                    int(f(rr.get("new_subtree_hash_count"), 0.0)),
                    int(f(rr.get("retained_subtree_hash_count"), 0.0)),
                )
                for rr in rs
            }
            genuine = len(vectors) == 1
            for rr in rs:
                rr["genuinely_tied_after_tiebreak"] = int(genuine)
                if genuine:
                    rr["tie_break_reason"] = "These candidates are genuinely tied under current morphology features."
                else:
                    rr["genuinely_tied_after_tiebreak"] = 0
            if not genuine:
                # Add candidate-specific tie explanation using strongest differentiator inside tie group.
                avg_branch_imb = float(np.mean([f(x.get("branch_imbalance"), 0.0) for x in rs]))
                avg_depth = float(np.mean([f(x.get("max_depth"), 0.0) for x in rs]))
                avg_ladder = float(np.mean([f(x.get("nested_p_ladder_count"), 0.0) for x in rs]))
                for rr in rs:
                    reasons = []
                    if f(rr.get("branch_imbalance"), 0.0) < avg_branch_imb:
                        reasons.append("lower branch imbalance")
                    if f(rr.get("max_depth"), 0.0) < avg_depth:
                        reasons.append("shallower depth")
                    if f(rr.get("nested_p_ladder_count"), 0.0) < avg_ladder:
                        reasons.append("fewer nested P remnants")
                    if not reasons:
                        reasons.append("tie-break structural profile")
                    rr["terminal_forecast"] = (
                        f"Candidate {rr.get('candidate_index')} ties on primary score, "
                        f"but is ordered by {', '.join(reasons)}."
                    )

    for i, r in enumerate(rank_rows, start=1):
        r["rank"] = i
        r["final_rank_after_tiebreak"] = i
        r["recommended_next_move"] = int(i == 1)
        tk = tuple(r.get("exact_tie_key", ()))
        r["exact_tie_group_id"] = tie_group_name.get(tk, "")
        if r["exact_tie_group_id"]:
            first_tb = tie_sort_cols[0][0] if tie_sort_cols else "profile_tie_break"
            r["tie_break_reason"] = f"tied on primary morphology score; ordered by tie_break_score then {first_tb} structural tie-break chain"
        else:
            r["tie_break_reason"] = "no primary tie"

    if rank_rows:
        top = rank_rows[0]
        top_feat = parse_features(parent_expr, current_expr, str(top["candidate_expr"]), comp_w, fail_w)
        improved_motifs = sorted(set(top_feat["comp_indicators"]) - set(completion_names))
        reduced_obstructions = sorted(set(failure_names) - set(top_feat["fail_indicators"]))
        strongest_improvement = max(
            [
                ("delta_true_H_likelihood", f(top.get("delta_true_H_likelihood"), 0.0)),
                ("delta_h_completion_score", f(top.get("delta_h_completion_score"), 0.0)),
                ("delta_visibility_rank", f(top.get("delta_visibility_rank"), 0.0)),
                ("-delta_failed_H_risk", -f(top.get("delta_failed_H_risk"), 0.0)),
            ],
            key=lambda kv: kv[1],
        )
        strongest_remaining_risk = max(
            [
                ("Other_failed_H_risk", f(top.get("Other_failed_H_risk"), 0.0)),
                ("h_failure_obstruction_score", f(top.get("h_failure_obstruction_score"), 0.0)),
                ("branch_imbalance", f(top.get("branch_imbalance"), 0.0)),
            ],
            key=lambda kv: kv[1],
        )
        why_rank_1 = {
            "improved_motifs": improved_motifs,
            "decreased_obstruction_indicators": reduced_obstructions,
            "failed_H_risk_improved": bool(f(top.get("delta_failed_H_risk"), 0.0) < 0),
            "visibility_tier_improved": bool(f(top.get("delta_visibility_rank"), 0.0) > 0),
            "strongest_improvement": {"metric": strongest_improvement[0], "value": strongest_improvement[1]},
            "strongest_remaining_risk": {"metric": strongest_remaining_risk[0], "value": strongest_remaining_risk[1]},
            "profile_preference_reason": str(top.get("candidate_rank_profile_reason", "")),
            "top_tie_break_reason": str(top.get("tie_break_reason", "")),
            "genuinely_tied_after_tiebreak": int(top.get("genuinely_tied_after_tiebreak", 0)),
            "summary": (
                f"Rank 1 chosen for profile `{risk_profile}` with primary rank {f(top.get('candidate_rank_primary'), 0.0):+.6f}; "
                f"delta true_H {f(top.get('delta_true_H_likelihood'), 0.0):+.6f}, "
                f"delta failed-H {f(top.get('delta_failed_H_risk'), 0.0):+.6f}, "
                f"delta completion {f(top.get('delta_h_completion_score'), 0.0):+.6f}, "
                f"delta failure {f(top.get('delta_h_failure_score'), 0.0):+.6f}."
            ),
        }
        if top.get("exact_tie_group_id"):
            why_rank_1["summary"] += " Candidate ties on primary score, but wins tie-break due to stronger structural ordering signals."
    payload_out = {
        "input": {
            "parent_expression": parent_expr,
            "current_expression": current_expr,
            "risk_profile": risk_profile,
            "candidate_count": len(candidate_exprs),
        },
        "morphology_summary": {
            "detected_core_motifs": core_motifs,
            "detected_provisional_motifs": provisional_motifs,
            "h_completion_indicators": completion_names,
            "h_failure_obstruction_indicators": failure_names,
            "bridge_corridor_motifs": bridge_corridor,
            "compression_features": {
                "p_node_compression": f(cur_feat.get("p_node_compression")),
                "depth_cleanup": f(cur_feat.get("depth_cleanup")),
                "branch_imbalance": f(cur_feat.get("branch_imbalance")),
            },
        },
        "basin_forecast": {
            "predicted_proxy_basin_identity": pred_label,
            "confidence": pred_conf,
            "visibility_tier": tier,
            "calibrated_probability_h_family": calibrated_h_prob,
        },
        "h_vs_failed_h_analysis": {
            "true_H_likelihood": true_h_likelihood,
            "Other_failed_H_risk": failed_h_risk,
            "top_completion_indicators": top_completion,
            "top_failure_obstruction_indicators": top_failure,
            "plain_english_explanation": plain_expl,
        },
        "steering_recommendation": {
            "risk_profile": risk_profile,
            "recommended_policy": rec_policy,
            "reason": rec_reason,
            "expected_tradeoff": expected_tradeoff,
            "caveat": rec_caveat,
        },
        "candidate_next_move_ranking": rank_rows,
        "has_primary_score_ties": bool(any((Counter([tuple(r.get("exact_tie_key", ())) for r in rank_rows])[k] > 1) for k in Counter([tuple(r.get("exact_tie_key", ())) for r in rank_rows]))),
        "candidate_feature_debug_table": [
            {
                "candidate_index": r.get("candidate_index"),
                "candidate_expr": r.get("candidate_expr"),
                "exact_tie_group_id": r.get("exact_tie_group_id"),
                "tie_break_reason": r.get("tie_break_reason"),
                "final_rank_after_tiebreak": r.get("final_rank_after_tiebreak"),
                "primary_score": r.get("primary_score"),
                "tie_break_score": r.get("tie_break_score"),
                "final_score": r.get("final_score"),
                "genuinely_tied_after_tiebreak": r.get("genuinely_tied_after_tiebreak"),
                "parsed_ok": r.get("parsed_ok"),
                "node_count": r.get("node_count"),
                "max_depth": r.get("max_depth"),
                "p_node_count": r.get("p_node_count"),
                "exp_count": r.get("exp_count"),
                "log_count": r.get("log_count"),
                "exp_log_tower_count": r.get("exp_log_tower_count_debug"),
                "denominator_log_structures": r.get("denominator_log_structures"),
                "nested_p_ladders": r.get("nested_p_ladders"),
                "branch_count": r.get("branch_count"),
                "denominator_log_obstruction_count": r.get("denominator_log_obstruction_count"),
                "nested_p_ladder_count": r.get("nested_p_ladder_count"),
                "unresolved_log_anchored_branch_count": r.get("unresolved_log_anchored_branch_count"),
                "expression_length": r.get("expression_length"),
                "compression_ratio_vs_current": r.get("compression_ratio_vs_current"),
                "edit_distance_vs_current": r.get("edit_distance_vs_current"),
                "new_subtree_hash_count": r.get("new_subtree_hash_count"),
                "retained_subtree_hash_count": r.get("retained_subtree_hash_count"),
                "branch_symmetry": r.get("branch_symmetry"),
                "branch_imbalance": r.get("branch_imbalance"),
                "h_completion_score": r.get("h_completion_score"),
                "h_failure_score": r.get("h_failure_obstruction_score"),
                "true_H_likelihood": r.get("true_H_likelihood"),
                "Other_failed_H_risk": r.get("Other_failed_H_risk"),
                "visibility_tier": r.get("visibility_tier"),
                "policy_score": r.get("policy_score"),
            }
            for r in rank_rows
        ],
        "unavailable_candidates": unavailable_candidates,
        "why_rank_1": why_rank_1,
        "safe_note": "Diagnostic and experimental steering assistant only. Not a theorem prover. No Lean core or theorem-stack changes.",
    }
    payload_out["markdown_report"] = format_markdown_output(payload_out)
    return payload_out


def run_gps_auto_rewrite(
    expression: str,
    risk_profile: str = "balanced",
    ranking_mode: str = "safe_geometry",
    max_steps: int = 10,
    stop_when: str = "terminal",
    strict_operator: str = "",
) -> Dict[str, Any]:
    if not str(expression or "").strip():
        raise ValueError("Auto-rewrite requires a non-empty input expression.")
    allowed_modes = {"safe_geometry", "lookahead3", "graph", "combined", "current"}
    mode = str(ranking_mode or "safe_geometry").strip().lower()
    if mode not in allowed_modes:
        mode = "safe_geometry"
    stop_rule = str(stop_when or "terminal").strip().lower()
    if stop_rule not in {"terminal", "hard_visible", "no_improvement", "h_region"}:
        stop_rule = "terminal"
    max_steps = max(1, int(max_steps))
    strict_op = _normalize_strict_operator(strict_operator)

    steps: List[Dict[str, Any]] = []
    current_expr = str(expression).strip()
    prev_best_score = None
    stop_reason = "max_steps_reached"

    for step_i in range(1, max_steps + 1):
        legal_rows = legal_next_rewrite_candidates(current_expr)
        candidates_before_filter = int(len(legal_rows))
        operator_filter_applied = bool(strict_op)
        operator_filter_stop_reason = ""
        if strict_op:
            legal_rows = [r for r in legal_rows if str(r.get("selected_rewrite_rule_operator", "")) == strict_op]
        candidates_after_filter = int(len(legal_rows))
        if operator_filter_applied and candidates_after_filter == 0:
            stop_reason = "no_legal_candidates_for_operator"
            operator_filter_stop_reason = stop_reason
            steps.append(
                {
                    "step_number": step_i,
                    "current_expression": current_expr,
                    "selected_candidate": "",
                    "selected_rewrite_rule_operator": "",
                    "selected_rewrite_rule_label": "",
                    "strict_operator": strict_op or "none",
                    "candidates_before_operator_filter": candidates_before_filter,
                    "candidates_after_operator_filter": candidates_after_filter,
                    "operator_filter_applied": int(operator_filter_applied),
                    "operator_filter_stop_reason": operator_filter_stop_reason,
                    "basin_margin_delta": float("nan"),
                    "distance_to_h_candidate": float("nan"),
                    "safe_geometry_score": float("nan"),
                    "ranking_mode_used": mode,
                    "reason_selected": "No legal candidates remain after strict operator filtering.",
                    "alternate_candidates_and_scores": "[]",
                    "stop_reason": stop_reason,
                }
            )
            break

        legal_candidates = [r.get("candidate_expr", "") for r in legal_rows if str(r.get("candidate_expr", "")).strip()]
        if not legal_candidates:
            stop_reason = "no_legal_candidates"
            steps.append(
                {
                    "step_number": step_i,
                    "current_expression": current_expr,
                    "selected_candidate": "",
                    "selected_rewrite_rule_operator": "",
                    "selected_rewrite_rule_label": "",
                    "strict_operator": strict_op or "none",
                    "candidates_before_operator_filter": candidates_before_filter,
                    "candidates_after_operator_filter": candidates_after_filter,
                    "operator_filter_applied": int(operator_filter_applied),
                    "operator_filter_stop_reason": operator_filter_stop_reason,
                    "basin_margin_delta": float("nan"),
                    "distance_to_h_candidate": float("nan"),
                    "safe_geometry_score": float("nan"),
                    "ranking_mode_used": mode,
                    "reason_selected": "No legal candidates available from rewrite engine index.",
                    "alternate_candidates_and_scores": "[]",
                    "stop_reason": stop_reason,
                }
            )
            break

        result = run_gps_analysis(
            expression=current_expr,
            candidates=legal_candidates,
            chain_prefix=[],
            risk_profile=risk_profile,
            enable_lookahead=False,
            ranking_mode=mode,
            enable_geometry_layer=False,
            enable_logsign_geometry_layer=False,
        )
        ranking = list(result.get("candidate_next_move_ranking", []))
        if not ranking:
            stop_reason = "no_ranked_candidates"
            break

        top = ranking[0]
        top_norm = normalize_expr(str(top.get("candidate_expr", "")))
        legal_by_norm = {normalize_expr(str(r.get("candidate_expr", ""))): r for r in legal_rows}
        top_meta = legal_by_norm.get(top_norm, {})
        best_score = _ranking_score_for_mode(top, mode)
        reason_selected = _auto_reason_selected(top, mode)
        alt_payload = []
        for r in ranking[:5]:
            c_norm = normalize_expr(str(r.get("candidate_expr", "")))
            c_meta = legal_by_norm.get(c_norm, {})
            alt_payload.append(
                {
                    "candidate_expr": str(r.get("candidate_expr", "")),
                    "selected_rewrite_rule_operator": str(c_meta.get("selected_rewrite_rule_operator", "unknown")),
                    "selected_rewrite_rule_label": str(c_meta.get("selected_rewrite_rule_label", "unknown")),
                    "score": _ranking_score_for_mode(r, mode),
                    "safe_geometry_score": float(f(r.get("safe_geometry_score"), float("nan"))),
                }
            )

        row = {
            "step_number": step_i,
            "current_expression": current_expr,
            "selected_candidate": str(top.get("candidate_expr", "")),
            "selected_rewrite_rule_operator": str(top_meta.get("selected_rewrite_rule_operator", "unknown")),
            "selected_rewrite_rule_label": str(top_meta.get("selected_rewrite_rule_label", "unknown")),
            "strict_operator": strict_op or "none",
            "candidates_before_operator_filter": candidates_before_filter,
            "candidates_after_operator_filter": candidates_after_filter,
            "operator_filter_applied": int(operator_filter_applied),
            "operator_filter_stop_reason": operator_filter_stop_reason,
            "basin_margin_delta": float(f(top.get("basin_margin_delta"), float("nan"))),
            "distance_to_h_candidate": float(f(top.get("distance_to_h_candidate"), float("nan"))),
            "safe_geometry_score": float(f(top.get("safe_geometry_score"), float("nan"))),
            "ranking_mode_used": str(top.get("ranking_mode_used", mode)),
            "reason_selected": reason_selected,
            "alternate_candidates_and_scores": json.dumps(alt_payload, ensure_ascii=True),
            "stop_reason": "",
        }
        steps.append(row)

        hit_stop = False
        if stop_rule == "terminal":
            hit_stop = _terminal_stop_hit(top)
            if hit_stop:
                stop_reason = "terminal_condition_met"
        elif stop_rule == "hard_visible":
            hit_stop = str(top.get("visibility_tier", "")) == "hard"
            if hit_stop:
                stop_reason = "hard_visible_reached"
        elif stop_rule == "h_region":
            hit_stop = _h_region_stop_hit(top)
            if hit_stop:
                stop_reason = "h_region_reached"
        elif stop_rule == "no_improvement":
            if prev_best_score is not None and best_score <= prev_best_score + 1e-12:
                hit_stop = True
                stop_reason = "no_improvement"

        prev_best_score = best_score
        current_expr = str(top.get("candidate_expr", current_expr))
        if hit_stop:
            steps[-1]["stop_reason"] = stop_reason
            break
    else:
        stop_reason = "max_steps_reached"
        if steps:
            steps[-1]["stop_reason"] = stop_reason

    if steps and not steps[-1].get("stop_reason", ""):
        steps[-1]["stop_reason"] = stop_reason

    final_expression = steps[-1]["selected_candidate"] if steps and steps[-1].get("selected_candidate") else current_expr
    lines = []
    lines.append("# GPS Auto-rewrite Report")
    lines.append("")
    lines.append(f"- Input expression: `{expression}`")
    lines.append(f"- Ranking mode: `{mode}`")
    lines.append(f"- Stop condition: `{stop_rule}`")
    lines.append(f"- Strict operator: `{strict_op or 'none'}`")
    lines.append(f"- Max steps: `{max_steps}`")
    lines.append(f"- Steps executed: `{len(steps)}`")
    lines.append(f"- Final expression: `{final_expression}`")
    lines.append(f"- Stop reason: `{stop_reason}`")
    lines.append("")
    lines.append("## Trace")
    for s in steps:
        lines.append(
            f"- step {s.get('step_number')}: selected `{s.get('selected_candidate', '')}` "
            f"(rule/operator: `{s.get('selected_rewrite_rule_operator', '')}`), "
            f"safe_geometry_score={f(s.get('safe_geometry_score'), float('nan')):.6f}, "
            f"ranking_mode=`{s.get('ranking_mode_used', mode)}`"
        )
        lines.append(
            f"  - operator filter: strict_operator=`{s.get('strict_operator', strict_op or 'none')}`, "
            f"before={s.get('candidates_before_operator_filter', 0)}, "
            f"after={s.get('candidates_after_operator_filter', 0)}, "
            f"applied={bool(s.get('operator_filter_applied', 0))}"
        )
        lines.append(f"  - reason: {s.get('reason_selected', '')}")
        if s.get("operator_filter_stop_reason"):
            lines.append(f"  - operator_filter_stop_reason: `{s.get('operator_filter_stop_reason')}`")
        if s.get("stop_reason"):
            lines.append(f"  - stop_reason: `{s.get('stop_reason')}`")

    return {
        "input_expression": expression,
        "risk_profile": risk_profile,
        "ranking_mode": mode,
        "stop_when": stop_rule,
        "strict_operator": strict_op or "none",
        "max_steps": max_steps,
        "steps_executed": len(steps),
        "stop_reason": stop_reason,
        "final_expression": final_expression,
        "steps": steps,
        "auto_rewrite_report_md": "\n".join(lines).strip() + "\n",
        "safe_note": "Only legal rewrite candidates from rewrite engine records are used; no invented algebraic rewrites are applied.",
    }


def save_auto_rewrite_outputs(result: Dict[str, Any], out_dir: Path = AUTO_OUT_DIR) -> Tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "auto_rewrite_trace.json"
    out_csv = out_dir / "auto_rewrite_trace.csv"
    out_md = out_dir / "auto_rewrite_report.md"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(out_csv, list(result.get("steps", [])))
    out_md.write_text(str(result.get("auto_rewrite_report_md", "")), encoding="utf-8")
    return out_json, out_csv, out_md


def save_gps_outputs(result: Dict, out_dir: Path = OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "gps_example_outputs.json"
    out_md = out_dir / "gps_example_outputs.md"
    out_csv = out_dir / "gps_candidate_rankings.csv"
    out_readme = out_dir / "EML_REWRITE_GPS_README.md"
    write_csv(out_csv, result.get("candidate_next_move_ranking", []))
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    out_md.write_text(result.get("markdown_report", ""), encoding="utf-8")
    write_readme(out_readme)
    return out_json, out_md, out_csv, out_readme


def main():
    parser = argparse.ArgumentParser(description="EML Rewrite GPS diagnostic/steering helper")
    parser.add_argument("--expression", type=str, default="", help="Single expression string (used as current state)")
    parser.add_argument("--parent-expression", type=str, default="", help="Optional parent expression")
    parser.add_argument("--chain-prefix-json", type=str, default="", help='Optional JSON array: ["parent_expr","current_expr"]')
    parser.add_argument("--candidates-json", type=str, default="", help='Optional JSON array of candidate next expressions')
    parser.add_argument("--risk-profile", type=str, default="balanced", help="aggressive_H|balanced|conservative|short_horizon|long_horizon|fastest_terminal")
    parser.add_argument("--enable-lookahead", action="store_true", help="Enable advanced 3-step lookahead ranking")
    parser.add_argument("--enable-geometry-layer", action="store_true", help="Enable experimental morphology-space geometry layer")
    parser.add_argument("--enable-logsign-geometry-layer", action="store_true", help="Enable lightweight original seven-feature log-sign geometry diagnostic layer")
    parser.add_argument("--ranking-mode", type=str, default="current", help="current|lookahead3|graph|safe_geometry|combined")
    parser.add_argument("--auto-rewrite", action="store_true", help="Run step-by-step GPS-guided auto-rewrite using legal candidates")
    parser.add_argument("--max-steps", type=int, default=10, help="Max auto-rewrite steps")
    parser.add_argument("--stop-when", type=str, default="terminal", help="terminal|hard_visible|no_improvement|h_region")
    parser.add_argument("--strict-operator", type=str, default="none", help="ExpMinusLog|ExpPlusLog|XMinusLog|none|default")
    args = parser.parse_args()

    chain_prefix = []
    if args.chain_prefix_json:
        arr = json.loads(args.chain_prefix_json)
        if isinstance(arr, list):
            chain_prefix = [str(x) for x in arr]
    candidates = []
    if args.candidates_json:
        c = json.loads(args.candidates_json)
        if isinstance(c, list):
            candidates = [str(x) for x in c]

    if bool(args.auto_rewrite):
        auto_result = run_gps_auto_rewrite(
            expression=str(args.expression),
            risk_profile=str(args.risk_profile),
            ranking_mode=str(args.ranking_mode),
            max_steps=int(args.max_steps),
            stop_when=str(args.stop_when),
            strict_operator=str(args.strict_operator),
        )
        out_json, out_csv, out_md = save_auto_rewrite_outputs(auto_result, AUTO_OUT_DIR)
        write_readme(OUT_README)
        print(auto_result.get("auto_rewrite_report_md", ""))
        print(f"Wrote {out_json}")
        print(f"Wrote {out_csv}")
        print(f"Wrote {out_md}")
        print(f"Wrote {OUT_README}")
    else:
        result = run_gps_analysis(
            expression=args.expression,
            candidates=candidates,
            chain_prefix=chain_prefix,
            risk_profile=args.risk_profile,
            parent_expression=args.parent_expression,
            enable_lookahead=bool(args.enable_lookahead),
            ranking_mode=str(args.ranking_mode),
            enable_geometry_layer=bool(args.enable_geometry_layer),
            enable_logsign_geometry_layer=bool(args.enable_logsign_geometry_layer),
        )
        _, _, _, out_readme = save_gps_outputs(result, OUT_DIR)
        if bool(args.enable_logsign_geometry_layer):
            from eml_rewrite_gps_logsign_geometry import save_logsign_outputs

            save_logsign_outputs(result)
        print(result.get("markdown_report", ""))
        print(f"Wrote {out_readme}")


if __name__ == "__main__":
    main()

