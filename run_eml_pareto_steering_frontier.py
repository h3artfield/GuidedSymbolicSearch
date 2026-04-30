import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import run_eml_basin_predictor as bp
from run_eml_h_completion_failure_dictionary import expression_indicators


OUT_DIR = Path("phase2_outputs") / "pareto_steering_frontier"
POINTS_CSV = OUT_DIR / "pareto_policy_points.csv"
FRONTIER_CSV = OUT_DIR / "pareto_frontier.csv"
HORIZON_FRONTIER_CSV = OUT_DIR / "horizon_pareto_frontiers.csv"
START_TIER_FRONTIER_CSV = OUT_DIR / "start_tier_pareto_frontiers.csv"
DOMINANCE_CSV = OUT_DIR / "policy_dominance_table.csv"
RISK_PROFILE_CSV = OUT_DIR / "risk_profile_recommendations.csv"
BOOTSTRAP_CSV = OUT_DIR / "pareto_bootstrap_stability.csv"
RESULTS_JSON = OUT_DIR / "pareto_steering_frontier_results.json"
REPORT_MD = OUT_DIR / "EML_PARETO_STEERING_FRONTIER_REPORT.md"

GLOBAL_SCORES_CSV = Path("phase2_outputs") / "global_reward_refinement" / "global_reward_policy_scores.csv"
LAMBDA_SWEEP_CSV = Path("phase2_outputs") / "global_reward_refinement" / "lambda_sweep_scores.csv"
REFINED_WEIGHTS_CSV = Path("phase2_outputs") / "global_reward_refinement" / "refined_reward_weights.csv"
GLOBAL_RESULTS_JSON = Path("phase2_outputs") / "global_reward_refinement" / "global_reward_refinement_results.json"

LEARNED_ROLLOUT_RESULTS_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "learned_reward_rollout_results.csv"
MULTIHOP_POLICY_CSV = Path("phase2_outputs") / "multihop_grammar_steering" / "multihop_policy_scores.csv"
MULTIHOP_TRAJ_CSV = Path("phase2_outputs") / "multihop_grammar_steering" / "multihop_trajectory_features.csv"
PHASE_POLICY_BY_H_CSV = Path("phase2_outputs") / "phase_aware_reward_controller" / "phase_policy_by_horizon.csv"
PHASE_TRAJ_CSV = Path("phase2_outputs") / "phase_aware_reward_controller" / "phase_policy_trajectory_features.csv"
PHASE_WEIGHTS_CSV = Path("phase2_outputs") / "phase_aware_reward_controller" / "phase_specific_reward_weights.csv"
COMP_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_completion_indicators_ranked.csv"
FAIL_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_failure_indicators_ranked.csv"
NATIVE_CHAIN_CSV = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
TRAIN_EXAMPLES_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "trajectory_training_examples.csv"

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

HORIZONS = ["1", "2", "3", "4", "until_terminal"]
LAMBDA_VALUES = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
RANDOM_SEEDS = [11, 29, 47, 89, 133]
UNTIL_MAX = 8
CONF_SCALE = 4.0
FAMILY_PRI = {"A": 0, "B": 1, "H": 2, "C": 3}
TIER_RANK = {
    "ambiguous": 0,
    "emerging basin-visible": 1,
    "soft basin-visible": 2,
    "likely basin-visible": 3,
    "hard basin-visible": 4,
}
BOOTSTRAP_N = 200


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


def normalize_expr(expr: str) -> str:
    return re.sub(r"\s+", "", str(expr or ""))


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


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else 0.0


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


def start_tier_group(tier: str) -> str:
    if tier in {"hard basin-visible", "likely basin-visible"}:
        return "visible"
    if tier in {"soft basin-visible", "emerging basin-visible"}:
        return "emerging"
    return "ambiguous"


def map_phase(visibility_conf: float, lead_to_terminal: int, step: int, bridge_state_flag: int) -> str:
    if visibility_conf >= 0.80 or lead_to_terminal <= 2:
        return "hard_visible_or_near_terminal"
    if visibility_conf >= 0.75:
        return "likely_visible"
    if visibility_conf >= 0.60:
        return "emerging_visibility"
    if bridge_state_flag == 1 or step <= 2:
        return "early_bridge"
    return "early_bridge"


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


def move_components(prev_expr: str, cur_expr: str, nxt_expr: str, comp_w: Dict[str, float], fail_w: Dict[str, float]) -> Dict[str, float]:
    comp_inds, fail_inds = expression_indicators(prev_expr, cur_expr, nxt_expr)
    comp_slug = [slugify(x) for x in comp_inds]
    fail_slug = [slugify(x) for x in fail_inds]
    comp_score = sum(comp_w.get(k, 0.0) for k in comp_slug)
    fail_score = sum(fail_w.get(k, 0.0) for k in fail_slug)
    curf = bp.expr_features(cur_expr)
    nxtf = bp.expr_features(nxt_expr)

    branch_sym = f(nxtf.get("branch_symmetry"), 0.0)
    branch_imb = f(nxtf.get("branch_size_imbalance"), 0.0)
    exp_towers = f(nxtf.get("exp_log_towers"), 0.0)
    denom_logs = f(nxtf.get("denominator_log_structures"), 0.0)
    depth_cleanup = max(0.0, f(curf.get("max_depth"), 0.0) - f(nxtf.get("max_depth"), 0.0))
    pnode_compress = max(0.0, f(curf.get("p_node_count"), 0.0) - f(nxtf.get("p_node_count"), 0.0))
    log_mass_cons = 1.0 if abs(f(nxtf.get("total_log_count"), 0.0) - f(curf.get("total_log_count"), 0.0)) < 1e-9 else 0.0
    collapsed = 1.0 if "collapsed_two_arm_exp_log_form" in comp_slug else 0.0
    mixed = 1.0 if "mixed_h_r_motif_conflict" in fail_slug else 0.0
    denom_obs = 1.0 if "denominator_log_obstruction" in fail_slug else 0.0
    loganch_obs = 1.0 if "log_anchored_branch_not_resolved" in fail_slug else 0.0
    comp_minus_fail = comp_score - fail_score
    visibility_conf = sigmoid(CONF_SCALE * (comp_minus_fail + 0.10 * branch_sym - 0.06 * denom_logs - 0.03 * branch_imb))
    bridge_flag = int((visibility_conf < 0.60) and ((denom_obs > 0) or (exp_towers > 0)))
    return {
        "completion_score": float(comp_score),
        "failure_score": float(fail_score),
        "completion_minus_failure": float(comp_minus_fail),
        "branch_symmetry": float(branch_sym),
        "branch_imbalance": float(branch_imb),
        "collapsed_two_arm_exp_log_form": float(collapsed),
        "exp_log_tower_count": float(exp_towers),
        "denominator_log_obstruction": float(denom_obs),
        "denominator_log_structures_raw": float(denom_logs),
        "log_anchored_obstruction": float(loganch_obs),
        "mixed_h_r_conflict": float(mixed),
        "graded_h_visibility_confidence": float(visibility_conf),
        "depth_cleanup": float(depth_cleanup),
        "p_node_compression": float(pnode_compress),
        "log_mass_conservation": float(log_mass_cons),
        "bridge_state_flag": float(bridge_flag),
    }


def reward_from_weights(comp: Dict[str, float], weights: Dict[str, float], subset: List[str] = FEATURES) -> float:
    s = f(weights.get("intercept"), 0.0)
    for k in subset:
        s += f(weights.get(k), 0.0) * f(comp.get(k), 0.0)
    return float(s)


def build_graph_from_multihop(traj_rows: List[Dict[str, str]], train_rows: List[Dict[str, str]]) -> Tuple[Dict[str, List[Dict]], Dict[str, Counter], List[str], Dict[str, str]]:
    out_edges = defaultdict(list)
    raw_expr = {}
    parents = set()
    for r in traj_rows:
        fr = str(r.get("from_expr", ""))
        to = str(r.get("to_expr", ""))
        if not fr or not to:
            continue
        s = normalize_expr(fr)
        d = normalize_expr(to)
        if not s or not d:
            continue
        fam = str(r.get("family", "Z"))
        raw_expr.setdefault(s, fr)
        raw_expr.setdefault(d, to)
        out_edges[s].append({"dst": d, "family": fam})
        parents.add(s)

    dedup = {}
    for src, edges in out_edges.items():
        best = {}
        for e in edges:
            dst = str(e["dst"])
            cur = best.get(dst)
            if cur is None or FAMILY_PRI.get(str(e["family"]), 99) < FAMILY_PRI.get(str(cur["family"]), 99):
                best[dst] = e
        dedup[src] = list(best.values())
    out_edges = dedup

    expr_outcomes = defaultdict(Counter)
    h1_expr, r_exprs = bp.load_prototypes()
    for r in train_rows:
        texpr = str(r.get("terminal_expr", ""))
        tlab = str(r.get("terminal_label", ""))
        if texpr and tlab:
            expr_outcomes[normalize_expr(texpr)][tlab] += 1
    for k, raw in raw_expr.items():
        if k in expr_outcomes:
            continue
        fine = bp.classify_fine(raw, h1_expr, r_exprs)
        if fine in {"H_family", "H1"}:
            expr_outcomes[k]["true_H"] += 1
        elif fine in {"R_family", "R1"}:
            expr_outcomes[k]["R_family"] += 1
        else:
            expr_outcomes[k]["Other_non_failed_H"] += 1

    starts = []
    for s in sorted(parents):
        edges = out_edges.get(s, [])
        if len(edges) < 2:
            continue
        if any(len(out_edges.get(str(e["dst"]), [])) > 0 for e in edges):
            starts.append(s)
    if not starts:
        starts = [s for s, e in out_edges.items() if len(e) >= 2]
    return out_edges, expr_outcomes, starts, raw_expr


def terminal_from_expr(expr_key: str, expr_outcomes: Dict[str, Counter], raw_expr: Dict[str, str]) -> str:
    cnt = expr_outcomes.get(expr_key)
    if cnt and sum(cnt.values()) > 0:
        return cnt.most_common(1)[0][0]
    h1_expr, r_exprs = bp.load_prototypes()
    fine = bp.classify_fine(raw_expr.get(expr_key, expr_key), h1_expr, r_exprs)
    if fine in {"H_family", "H1"}:
        return "true_H"
    if fine in {"R_family", "R1"}:
        return "R_family"
    return "Other_non_failed_H"


def load_weight_sets(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    out = defaultdict(dict)
    for r in rows:
        p = str(r.get("policy_weight_set", ""))
        feat = str(r.get("feature", ""))
        if not p or not feat:
            continue
        if p == "":  # skip stability rows
            continue
        out[p][feat] = f(r.get("weight"), 0.0)
    return dict(out)


def load_phase_weights(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    out = defaultdict(dict)
    for r in rows:
        ph = str(r.get("phase", ""))
        feat = str(r.get("feature", ""))
        if not ph or not feat:
            continue
        out[ph][feat] = f(r.get("weight"), 0.0)
    return dict(out)


def policy_score(
    policy: str,
    comp: Dict[str, float],
    family: str,
    rng: random.Random,
    weight_sets: Dict[str, Dict[str, float]],
    phase_weights: Dict[str, Dict[str, float]],
    lam: float,
    lead_to_terminal: int,
    step: int,
    prev_phase: str,
    prev_conf: float,
) -> Tuple[float, str, float]:
    if policy == "random":
        return rng.random(), prev_phase, prev_conf
    if policy == "baseline_default":
        return -float(FAMILY_PRI.get(str(family), 99)), prev_phase, prev_conf
    if policy == "static_completion_minus_failure":
        return f(comp.get("completion_minus_failure"), 0.0), prev_phase, prev_conf

    if policy == "current_learned_weighted_reward":
        return reward_from_weights(comp, weight_sets.get("current_learned_weighted_reward", {})), prev_phase, prev_conf
    if policy == "single_global_weight_control":
        return reward_from_weights(comp, weight_sets.get("single_global_weight_control", {})), prev_phase, prev_conf
    if policy == "true_H_optimized_reward":
        return reward_from_weights(comp, weight_sets.get("true_H_optimized_reward", {})), prev_phase, prev_conf
    if policy == "failed_H_avoidance_reward":
        return reward_from_weights(comp, weight_sets.get("failed_H_avoidance_reward", {})), prev_phase, prev_conf
    if policy == "conservative_global_reward":
        return reward_from_weights(comp, weight_sets.get("conservative_global_reward", {})), prev_phase, prev_conf

    if policy == "joint_reward":
        s_true = reward_from_weights(comp, weight_sets.get("true_H_optimized_reward", {}))
        s_fail = reward_from_weights(comp, weight_sets.get("failed_H_risk_reward", {}))
        return s_true - lam * s_fail, prev_phase, prev_conf

    if policy == "global_reward_plus_small_phase_bonus":
        base = reward_from_weights(comp, weight_sets.get("single_global_weight_control", {}))
        phase = map_phase(f(comp.get("graded_h_visibility_confidence"), 0.0), lead_to_terminal, step, int(f(comp.get("bridge_state_flag"), 0.0)))
        bonus = 0.0
        if phase == "early_bridge":
            bonus += 0.05 * f(comp.get("exp_log_tower_count"), 0.0)
            bonus += 0.03 * f(comp.get("log_mass_conservation"), 0.0)
        if phase == "hard_visible_or_near_terminal":
            bonus += 0.04 * f(comp.get("branch_symmetry"), 0.0)
            bonus -= 0.06 * f(comp.get("denominator_log_obstruction"), 0.0)
        return base + bonus, phase, f(comp.get("graded_h_visibility_confidence"), 0.0)

    if policy == "phase_aware_greedy":
        phase = map_phase(f(comp.get("graded_h_visibility_confidence"), 0.0), lead_to_terminal, step, int(f(comp.get("bridge_state_flag"), 0.0)))
        return reward_from_weights(comp, phase_weights.get(phase, phase_weights.get("global", {}))), phase, f(comp.get("graded_h_visibility_confidence"), 0.0)

    if policy == "phase_aware_with_hysteresis":
        phase = map_phase(f(comp.get("graded_h_visibility_confidence"), 0.0), lead_to_terminal, step, int(f(comp.get("bridge_state_flag"), 0.0)))
        conf = f(comp.get("graded_h_visibility_confidence"), 0.0)
        use_phase = phase
        if abs(conf - prev_conf) < 0.05 and prev_phase:
            use_phase = prev_phase
        return reward_from_weights(comp, phase_weights.get(use_phase, phase_weights.get("global", {}))), use_phase, conf

    return reward_from_weights(comp, weight_sets.get("single_global_weight_control", {})), prev_phase, prev_conf


def rollout(
    policy: str,
    horizon: str,
    seed: int,
    lam: float,
    out_edges: Dict[str, List[Dict]],
    starts: List[str],
    raw_expr: Dict[str, str],
    expr_outcomes: Dict[str, Counter],
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    weight_sets: Dict[str, Dict[str, float]],
    phase_weights: Dict[str, Dict[str, float]],
) -> List[Dict]:
    max_steps = UNTIL_MAX if horizon == "until_terminal" else int(horizon)
    rng = random.Random(9900 + seed + len(policy) + int(100 * lam) + len(horizon))
    episodes = []
    for s in starts:
        prev = s
        cur = s
        trail = []
        phase_state = "early_bridge"
        conf_state = 0.0
        for step in range(1, max_steps + 1):
            cand = []
            for e in out_edges.get(cur, []):
                dst = str(e["dst"])
                comp = move_components(raw_expr.get(prev, prev), raw_expr.get(cur, cur), raw_expr.get(dst, dst), comp_w, fail_w)
                sc, next_phase, next_conf = policy_score(
                    policy=policy,
                    comp=comp,
                    family=str(e.get("family", "Z")),
                    rng=rng,
                    weight_sets=weight_sets,
                    phase_weights=phase_weights,
                    lam=lam,
                    lead_to_terminal=max_steps - step + 1,
                    step=step,
                    prev_phase=phase_state,
                    prev_conf=conf_state,
                )
                sc += 1e-9 * rng.random()
                cand.append({**e, "comp": comp, "score": sc, "phase": next_phase, "conf": next_conf})
            if not cand:
                break
            ch = max(cand, key=lambda x: f(x["score"]))
            comp = dict(ch["comp"])
            comp["step"] = step
            comp["phase"] = str(ch["phase"])
            trail.append(comp)
            phase_state = str(ch["phase"])
            conf_state = f(ch["conf"])
            prev, cur = cur, str(ch["dst"])
            if horizon == "until_terminal" and len(out_edges.get(cur, [])) == 0:
                break

        term = terminal_from_expr(cur, expr_outcomes, raw_expr)
        start_tier = tier5(f(trail[0].get("graded_h_visibility_confidence"), 0.0)) if trail else "ambiguous"
        episodes.append(
            {
                "policy": policy if policy != "joint_reward" else f"joint_reward_lambda_{lam}",
                "base_policy": policy,
                "lambda": lam,
                "horizon": horizon,
                "seed": seed,
                "start_state_id": s,
                "terminal_label": term,
                "steps_to_terminal": len(trail),
                "start_visibility_tier": start_tier,
                "start_tier_group": start_tier_group(start_tier),
                "phase_trajectory": " > ".join([str(t.get("phase", "")) for t in trail]),
                "mean_completion_score": mean([f(t["completion_score"]) for t in trail]) if trail else 0.0,
                "mean_failure_score": mean([f(t["failure_score"]) for t in trail]) if trail else 0.0,
                "mean_branch_symmetry": mean([f(t["branch_symmetry"]) for t in trail]) if trail else 0.0,
                "mean_visibility_confidence": mean([f(t["graded_h_visibility_confidence"]) for t in trail]) if trail else 0.0,
                "mean_denominator_log_obstruction": mean([f(t["denominator_log_obstruction"]) for t in trail]) if trail else 0.0,
            }
        )
    return episodes


def summarize_episode_df(df: pd.DataFrame, scope: str, group_cols: List[str], lam_eval: float = 1.0) -> List[Dict]:
    rows = []
    if df.empty:
        return rows
    work = df.copy()
    for col in ["steps_to_terminal"]:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    grouper = group_cols[0] if len(group_cols) == 1 else group_cols
    grouped = work.groupby(grouper)
    for keys, d in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {group_cols[i]: keys[i] for i in range(len(group_cols))}
        n = len(d)
        cnt = Counter(d["terminal_label"].astype(str).tolist())
        true_rate = safe_div(cnt.get("true_H", 0), n)
        fail_rate = safe_div(cnt.get("Other_failed_H", 0), n)
        other_rate = safe_div(cnt.get("Other_non_failed_H", 0) + cnt.get("R_family", 0), n)
        row.update(
            {
                "scope": scope,
                "n_rollouts": int(n),
                "true_H_rate": true_rate,
                "Other_failed_H_rate": fail_rate,
                "other_terminal_rate": other_rate,
                "avg_steps": float(d["steps_to_terminal"].mean()),
                "joint_score": float(true_rate - lam_eval * fail_rate),
            }
        )
        rows.append(row)
    return rows


def pareto_mask(points: pd.DataFrame, x_col: str = "Other_failed_H_rate", y_col: str = "true_H_rate") -> pd.Series:
    if points.empty:
        return pd.Series([], dtype=bool)
    xs = points[x_col].to_numpy(dtype=float)
    ys = points[y_col].to_numpy(dtype=float)
    m = np.ones(len(points), dtype=bool)
    for i in range(len(points)):
        dominated = (
            (xs <= xs[i]) &
            (ys >= ys[i]) &
            ((xs < xs[i]) | (ys > ys[i]))
        )
        if np.any(dominated):
            m[i] = False
    return pd.Series(m, index=points.index)


def knee_point(frontier: pd.DataFrame) -> str:
    if frontier.empty:
        return ""
    d = frontier.sort_values("Other_failed_H_rate")
    if len(d) <= 2:
        return str(d.iloc[0]["policy"])
    x = d["Other_failed_H_rate"].to_numpy(dtype=float)
    y = d["true_H_rate"].to_numpy(dtype=float)
    x1, y1 = x[0], y[0]
    x2, y2 = x[-1], y[-1]
    denom = math.hypot(x2 - x1, y2 - y1)
    if denom <= 1e-12:
        return str(d.iloc[len(d) // 2]["policy"])
    dist = np.abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / denom
    idx = int(np.argmax(dist))
    return str(d.iloc[idx]["policy"])


def dominance_table(points: pd.DataFrame) -> List[Dict]:
    rows = []
    if points.empty:
        return rows
    pts = points[["policy", "Other_failed_H_rate", "true_H_rate"]].drop_duplicates()
    ps = pts["policy"].tolist()
    for p in ps:
        p_row = pts[pts["policy"] == p].iloc[0]
        dominated_by = []
        dominates = []
        for q in ps:
            if p == q:
                continue
            q_row = pts[pts["policy"] == q].iloc[0]
            q_dominates_p = (
                f(q_row["Other_failed_H_rate"]) <= f(p_row["Other_failed_H_rate"]) and
                f(q_row["true_H_rate"]) >= f(p_row["true_H_rate"]) and
                (
                    f(q_row["Other_failed_H_rate"]) < f(p_row["Other_failed_H_rate"]) or
                    f(q_row["true_H_rate"]) > f(p_row["true_H_rate"])
                )
            )
            p_dominates_q = (
                f(p_row["Other_failed_H_rate"]) <= f(q_row["Other_failed_H_rate"]) and
                f(p_row["true_H_rate"]) >= f(q_row["true_H_rate"]) and
                (
                    f(p_row["Other_failed_H_rate"]) < f(q_row["Other_failed_H_rate"]) or
                    f(p_row["true_H_rate"]) > f(q_row["true_H_rate"])
                )
            )
            if q_dominates_p:
                dominated_by.append(q)
            if p_dominates_q:
                dominates.append(q)
        rows.append(
            {
                "policy": p,
                "dominated_by_count": int(len(dominated_by)),
                "dominates_count": int(len(dominates)),
                "dominated_by": "|".join(sorted(dominated_by)),
                "dominates": "|".join(sorted(dominates)),
                "is_pareto_optimal": int(len(dominated_by) == 0),
            }
        )
    return rows


def bootstrap_frontier_stability(ep_df: pd.DataFrame, policy_col: str = "policy") -> List[Dict]:
    rows = []
    if ep_df.empty:
        return rows
    policies = sorted(ep_df[policy_col].unique().tolist())
    by_policy = {p: ep_df[ep_df[policy_col] == p].copy() for p in policies}
    pareto_hits = Counter()
    metric_samples = defaultdict(list)
    rng = np.random.default_rng(20260424)

    for _ in range(BOOTSTRAP_N):
        boot_rows = []
        for p, d in by_policy.items():
            if d.empty:
                continue
            idx = rng.integers(0, len(d), len(d))
            s = d.iloc[idx]
            n = len(s)
            cnt = Counter(s["terminal_label"].astype(str).tolist())
            true_rate = safe_div(cnt.get("true_H", 0), n)
            fail_rate = safe_div(cnt.get("Other_failed_H", 0), n)
            joint = true_rate - fail_rate
            boot_rows.append({"policy": p, "true_H_rate": true_rate, "Other_failed_H_rate": fail_rate, "joint_score": joint})
            metric_samples[(p, "true_H_rate")].append(true_rate)
            metric_samples[(p, "Other_failed_H_rate")].append(fail_rate)
            metric_samples[(p, "joint_score")].append(joint)
        bdf = pd.DataFrame(boot_rows)
        if bdf.empty:
            continue
        pm = pareto_mask(bdf)
        for p in bdf[pm]["policy"].tolist():
            pareto_hits[p] += 1

    for p in policies:
        row = {"policy": p, "pareto_membership_rate": safe_div(pareto_hits.get(p, 0), BOOTSTRAP_N)}
        for metric in ["true_H_rate", "Other_failed_H_rate", "joint_score"]:
            arr = np.array(metric_samples.get((p, metric), []), dtype=float)
            if len(arr) == 0:
                row[f"{metric}_ci_low"] = float("nan")
                row[f"{metric}_ci_high"] = float("nan")
            else:
                row[f"{metric}_ci_low"] = float(np.quantile(arr, 0.025))
                row[f"{metric}_ci_high"] = float(np.quantile(arr, 0.975))
        rows.append(row)
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        GLOBAL_SCORES_CSV,
        LAMBDA_SWEEP_CSV,
        REFINED_WEIGHTS_CSV,
        LEARNED_ROLLOUT_RESULTS_CSV,
        MULTIHOP_POLICY_CSV,
        MULTIHOP_TRAJ_CSV,
        COMP_RANKED_CSV,
        FAIL_RANKED_CSV,
        NATIVE_CHAIN_CSV,
        TRAIN_EXAMPLES_CSV,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    _ = GLOBAL_RESULTS_JSON.exists()

    global_score_rows = read_csv(GLOBAL_SCORES_CSV)
    lambda_rows = read_csv(LAMBDA_SWEEP_CSV)
    weight_rows = read_csv(REFINED_WEIGHTS_CSV)
    learned_rollout_rows = read_csv(LEARNED_ROLLOUT_RESULTS_CSV)
    multihop_rows = read_csv(MULTIHOP_POLICY_CSV)
    multihop_traj_rows = read_csv(MULTIHOP_TRAJ_CSV)
    phase_by_h_rows = read_csv(PHASE_POLICY_BY_H_CSV) if PHASE_POLICY_BY_H_CSV.exists() else []
    phase_traj_rows = read_csv(PHASE_TRAJ_CSV) if PHASE_TRAJ_CSV.exists() else []
    phase_weight_rows = read_csv(PHASE_WEIGHTS_CSV) if PHASE_WEIGHTS_CSV.exists() else []
    comp_ranked = read_csv(COMP_RANKED_CSV)
    fail_ranked = read_csv(FAIL_RANKED_CSV)
    train_rows = read_csv(TRAIN_EXAMPLES_CSV)

    comp_w = build_indicator_weights(comp_ranked)
    fail_w = build_indicator_weights(fail_ranked)
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)

    out_edges, expr_outcomes, starts, raw_expr = build_graph_from_multihop(multihop_traj_rows, train_rows)
    if not starts:
        raise RuntimeError("No valid starts for Pareto steering frontier.")

    weight_sets = load_weight_sets(weight_rows)
    phase_weights = load_phase_weights(phase_weight_rows)
    if "global" not in phase_weights and "single_global_weight_control" in weight_sets:
        phase_weights["global"] = dict(weight_sets["single_global_weight_control"])

    # 1) episode-level rerun for global and requested lambda sweep
    policies_core = [
        "baseline_default",
        "random",
        "static_completion_minus_failure",
        "current_learned_weighted_reward",
        "single_global_weight_control",
        "true_H_optimized_reward",
        "failed_H_avoidance_reward",
        "global_reward_plus_small_phase_bonus",
        "conservative_global_reward",
    ]
    policies_phase = []
    if phase_weights:
        policies_phase.extend(["phase_aware_greedy", "phase_aware_with_hysteresis"])

    episode_rows = []
    for pol in policies_core + policies_phase:
        for h in HORIZONS:
            for sd in RANDOM_SEEDS:
                episode_rows.extend(
                    rollout(
                        policy=pol,
                        horizon=h,
                        seed=sd,
                        lam=1.0,
                        out_edges=out_edges,
                        starts=starts,
                        raw_expr=raw_expr,
                        expr_outcomes=expr_outcomes,
                        comp_w=comp_w,
                        fail_w=fail_w,
                        weight_sets=weight_sets,
                        phase_weights=phase_weights,
                    )
                )
    for lam in LAMBDA_VALUES:
        for h in HORIZONS:
            for sd in RANDOM_SEEDS:
                episode_rows.extend(
                    rollout(
                        policy="joint_reward",
                        horizon=h,
                        seed=sd,
                        lam=lam,
                        out_edges=out_edges,
                        starts=starts,
                        raw_expr=raw_expr,
                        expr_outcomes=expr_outcomes,
                        comp_w=comp_w,
                        fail_w=fail_w,
                        weight_sets=weight_sets,
                        phase_weights=phase_weights,
                    )
                )
    ep_df = pd.DataFrame(episode_rows)

    # Add available phase-aware beam episode rows if available
    if phase_traj_rows:
        ph_df = pd.DataFrame(phase_traj_rows)
        if not ph_df.empty:
            needed = {
                "policy": "policy",
                "horizon": "horizon",
                "seed": "seed",
                "start_state_id": "start_state_id",
                "terminal_label": "terminal_label",
                "steps_to_terminal": "steps_to_terminal",
                "start_visibility_tier": "start_visibility_tier",
                "start_tier_group": "start_tier_group",
                "mean_completion_score": "mean_completion_score",
                "mean_failure_score": "mean_failure_score",
                "mean_branch_symmetry": "mean_branch_symmetry",
                "mean_visibility_confidence": "mean_visibility_confidence",
                "denominator_log_persistence": "mean_denominator_log_obstruction",
            }
            for k in needed.keys():
                if k not in ph_df.columns:
                    ph_df[k] = np.nan
            ph_df = ph_df.rename(columns={k: v for k, v in needed.items()})
            ph_df["base_policy"] = ph_df["policy"]
            ph_df["lambda"] = 1.0
            ph_df["start_tier_group"] = ph_df["start_tier_group"].fillna(ph_df["start_visibility_tier"].astype(str).map(start_tier_group))
            ph_df["mean_denominator_log_obstruction"] = ph_df["mean_denominator_log_obstruction"].fillna(0.0)
            keep_cols = [
                "policy",
                "base_policy",
                "lambda",
                "horizon",
                "seed",
                "start_state_id",
                "terminal_label",
                "steps_to_terminal",
                "start_visibility_tier",
                "start_tier_group",
                "mean_completion_score",
                "mean_failure_score",
                "mean_branch_symmetry",
                "mean_visibility_confidence",
                "mean_denominator_log_obstruction",
            ]
            ep_df = pd.concat([ep_df, ph_df[keep_cols]], ignore_index=True, sort=False)

    # incorporate historical available policy points (source-only policies)
    external_points = []

    # from multihop policy scores include beam variants and guided/anti if available
    if multihop_rows:
        mh = pd.DataFrame(multihop_rows)
        if not mh.empty:
            for _, r in mh.iterrows():
                policy = str(r.get("policy", ""))
                h = str(r.get("horizon", ""))
                true_rate = f(r.get("true_H_completion_rate"), f(r.get("true_H_rate"), 0.0))
                fail_rate = f(r.get("Other_failed_H_rate"), 0.0)
                other_rate = f(r.get("Other_non_failed_H_rate"), 0.0) + f(r.get("R_family_rate"), 0.0)
                external_points.append(
                    {
                        "scope": "horizon",
                        "source": "multihop_policy_scores",
                        "policy": policy,
                        "horizon": h,
                        "start_tier_group": "all",
                        "true_H_rate": true_rate,
                        "Other_failed_H_rate": fail_rate,
                        "other_terminal_rate": other_rate,
                        "avg_steps": f(r.get("mean_steps_to_terminal"), 0.0),
                        "joint_score": float(true_rate - fail_rate),
                        "n_rollouts": int(f(r.get("n_rollouts"), 0.0)),
                    }
                )

    # from learned reward rollout results include legacy ablation policies
    if learned_rollout_rows:
        lr = pd.DataFrame(learned_rollout_rows)
        if not lr.empty:
            for (policy, horizon), d in lr.groupby(["policy", "horizon"]):
                n = len(d)
                cnt = Counter(d["terminal_label"].astype(str).tolist())
                true_rate = safe_div(cnt.get("true_H", 0), n)
                fail_rate = safe_div(cnt.get("Other_failed_H", 0), n)
                other_rate = safe_div(cnt.get("Other_non_failed_H", 0) + cnt.get("R_family", 0), n)
                external_points.append(
                    {
                        "scope": "horizon",
                        "source": "learned_reward_rollout_results",
                        "policy": str(policy),
                        "horizon": str(horizon),
                        "start_tier_group": "all",
                        "true_H_rate": true_rate,
                        "Other_failed_H_rate": fail_rate,
                        "other_terminal_rate": other_rate,
                        "avg_steps": float(d["steps_to_terminal"].mean()),
                        "joint_score": float(true_rate - fail_rate),
                        "n_rollouts": int(n),
                    }
                )

    # summarize episode-based points
    point_rows = []
    point_rows.extend(summarize_episode_df(ep_df, scope="horizon", group_cols=["policy", "horizon"], lam_eval=1.0))
    point_rows.extend(summarize_episode_df(ep_df, scope="overall", group_cols=["policy"], lam_eval=1.0))
    point_rows.extend(summarize_episode_df(ep_df, scope="start_tier", group_cols=["policy", "start_tier_group"], lam_eval=1.0))

    for r in point_rows:
        r["source"] = "pareto_rerun"
        if "horizon" not in r:
            r["horizon"] = "overall"
        if "start_tier_group" not in r:
            r["start_tier_group"] = "all"

    # add requested lambda sweep points directly from rerun
    for lam in LAMBDA_VALUES:
        p = f"joint_reward_lambda_{lam}"
        d = ep_df[ep_df["policy"] == p]
        if d.empty:
            continue
        point_rows.extend(
            summarize_episode_df(d, scope="overall", group_cols=["policy"], lam_eval=lam)
        )
        point_rows.extend(
            summarize_episode_df(d, scope="horizon", group_cols=["policy", "horizon"], lam_eval=lam)
        )

    # add external points only if policy/horizon missing
    idx_existing = {(str(r.get("policy")), str(r.get("horizon")), str(r.get("scope")), str(r.get("source", ""))) for r in point_rows}
    for r in external_points:
        key = (str(r.get("policy")), str(r.get("horizon")), str(r.get("scope")), "pareto_rerun")
        if key in idx_existing:
            continue
        point_rows.append(r)

    points_df = pd.DataFrame(point_rows)
    if points_df.empty:
        raise RuntimeError("No policy points computed.")

    # keep one overall point per policy preferring rerun
    overall_df = points_df[points_df["scope"] == "overall"].copy()
    if not overall_df.empty:
        overall_df["source_rank"] = overall_df["source"].astype(str).map({"pareto_rerun": 0}).fillna(1)
        overall_df = overall_df.sort_values(["policy", "source_rank"]).drop_duplicates(["policy"], keep="first")

    # Pareto computations
    frontier_rows = []
    dom_rows = []

    if not overall_df.empty:
        mask = pareto_mask(overall_df)
        for _, r in overall_df.iterrows():
            frontier_rows.append(
                {
                    "scope": "overall",
                    "horizon": "overall",
                    "start_tier_group": "all",
                    "policy": str(r["policy"]),
                    "true_H_rate": f(r["true_H_rate"], 0.0),
                    "Other_failed_H_rate": f(r["Other_failed_H_rate"], 0.0),
                    "other_terminal_rate": f(r["other_terminal_rate"], 0.0),
                    "avg_steps": f(r["avg_steps"], 0.0),
                    "joint_score": f(r["joint_score"], 0.0),
                    "is_pareto_optimal": int(bool(mask.loc[r.name])),
                    "is_dominated": int(not bool(mask.loc[r.name])),
                }
            )
        dom_rows.extend(dominance_table(overall_df))

    # horizon-specific frontier
    hfront_rows = []
    hdf = points_df[points_df["scope"] == "horizon"].copy()
    if not hdf.empty:
        for h, d in hdf.groupby("horizon"):
            # dedupe policy per horizon prefer rerun
            d = d.copy()
            d["source_rank"] = d["source"].astype(str).map({"pareto_rerun": 0}).fillna(1)
            d = d.sort_values(["policy", "source_rank"]).drop_duplicates(["policy"], keep="first")
            m = pareto_mask(d)
            for _, r in d.iterrows():
                hfront_rows.append(
                    {
                        "horizon": str(h),
                        "policy": str(r["policy"]),
                        "true_H_rate": f(r["true_H_rate"], 0.0),
                        "Other_failed_H_rate": f(r["Other_failed_H_rate"], 0.0),
                        "other_terminal_rate": f(r["other_terminal_rate"], 0.0),
                        "avg_steps": f(r["avg_steps"], 0.0),
                        "joint_score": f(r["joint_score"], 0.0),
                        "is_pareto_optimal": int(bool(m.loc[r.name])),
                    }
                )

    # start-tier frontier (only policies where start tiers exist)
    st_rows = []
    sdf = points_df[points_df["scope"] == "start_tier"].copy()
    if not sdf.empty:
        for t, d in sdf.groupby("start_tier_group"):
            m = pareto_mask(d)
            for _, r in d.iterrows():
                st_rows.append(
                    {
                        "start_tier_group": str(t),
                        "policy": str(r["policy"]),
                        "true_H_rate": f(r["true_H_rate"], 0.0),
                        "Other_failed_H_rate": f(r["Other_failed_H_rate"], 0.0),
                        "other_terminal_rate": f(r["other_terminal_rate"], 0.0),
                        "avg_steps": f(r["avg_steps"], 0.0),
                        "joint_score": f(r["joint_score"], 0.0),
                        "is_pareto_optimal": int(bool(m.loc[r.name])),
                    }
                )

    # knee / best selections
    fdf = pd.DataFrame(frontier_rows)
    pareto_overall = fdf[(fdf["scope"] == "overall") & (fdf["is_pareto_optimal"] == 1)] if not fdf.empty else pd.DataFrame()
    knee = knee_point(pareto_overall) if not pareto_overall.empty else ""
    best_true = ""
    best_failed = ""
    best_bal = ""
    if not overall_df.empty:
        best_true = str(overall_df.sort_values("true_H_rate", ascending=False).iloc[0]["policy"])
        best_failed = str(overall_df.sort_values("Other_failed_H_rate", ascending=True).iloc[0]["policy"])
        overall_df["balanced"] = overall_df["true_H_rate"] - overall_df["Other_failed_H_rate"]
        best_bal = str(overall_df.sort_values("balanced", ascending=False).iloc[0]["policy"])

    # risk profiles / selection rules
    risk_rows = []
    if not overall_df.empty:
        def pick(df: pd.DataFrame, key: str, asc: bool = False) -> Tuple[str, Dict]:
            if df.empty:
                return "", {}
            row = df.sort_values(key, ascending=asc).iloc[0].to_dict()
            return str(row.get("policy", "")), row

        p_aggr, r_aggr = pick(overall_df, "true_H_rate", asc=False)
        p_cons, r_cons = pick(overall_df, "Other_failed_H_rate", asc=True)
        p_bal, r_bal = pick(overall_df.assign(bal=overall_df["true_H_rate"] - overall_df["Other_failed_H_rate"]), "bal", asc=False)
        p_fast, r_fast = pick(overall_df, "avg_steps", asc=True)
        p_safe, r_safe = p_cons, r_cons

        # short / long horizon from horizon points
        hpoints = pd.DataFrame(hfront_rows)
        short_pick = ""
        long_pick = ""
        if not hpoints.empty:
            sh = hpoints[hpoints["horizon"].isin(["1", "2"])].copy()
            lg = hpoints[hpoints["horizon"].isin(["3", "4", "until_terminal"])].copy()
            if not sh.empty:
                sh_agg = sh.groupby("policy", as_index=False).agg(true_H_rate=("true_H_rate", "mean"), Other_failed_H_rate=("Other_failed_H_rate", "mean"))
                sh_agg["bal"] = sh_agg["true_H_rate"] - sh_agg["Other_failed_H_rate"]
                short_pick = str(sh_agg.sort_values("bal", ascending=False).iloc[0]["policy"])
            if not lg.empty:
                lg_agg = lg.groupby("policy", as_index=False).agg(true_H_rate=("true_H_rate", "mean"), Other_failed_H_rate=("Other_failed_H_rate", "mean"))
                lg_agg["bal"] = lg_agg["true_H_rate"] - lg_agg["Other_failed_H_rate"]
                long_pick = str(lg_agg.sort_values("bal", ascending=False).iloc[0]["policy"])

        profiles = [
            ("aggressive_H", p_aggr, r_aggr, "maximize true_H"),
            ("balanced", p_bal, r_bal, "maximize true_H - Other_failed_H"),
            ("conservative", p_cons, r_cons, "minimize Other_failed_H"),
            ("short_horizon", short_pick, {}, "optimize horizons 1/2"),
            ("long_horizon", long_pick, {}, "optimize horizons 3/4/until_terminal"),
            ("maximize_true_H", p_aggr, r_aggr, "policy selection rule"),
            ("avoid_failed_H", p_cons, r_cons, "policy selection rule"),
            ("balanced_tradeoff", p_bal, r_bal, "policy selection rule"),
            ("fastest_terminal", p_fast, r_fast, "policy selection rule"),
            ("safest_least_failed_H", p_safe, r_safe, "policy selection rule"),
        ]
        for profile, pol, row, rationale in profiles:
            risk_rows.append(
                {
                    "risk_profile": profile,
                    "recommended_policy": pol,
                    "true_H_rate": f(row.get("true_H_rate"), float("nan")) if row else float("nan"),
                    "Other_failed_H_rate": f(row.get("Other_failed_H_rate"), float("nan")) if row else float("nan"),
                    "avg_steps": f(row.get("avg_steps"), float("nan")) if row else float("nan"),
                    "rationale": rationale,
                }
            )

    # bootstrap CIs and Pareto stability (episode-level rerun policies)
    boot_rows = bootstrap_frontier_stability(ep_df)

    # required Q answers
    dominated = [str(r["policy"]) for r in dom_rows if int(r["is_pareto_optimal"]) == 0]
    pareto_policies = [str(r["policy"]) for r in dom_rows if int(r["is_pareto_optimal"]) == 1]
    horizon_dependency = False
    if hfront_rows:
        hdf2 = pd.DataFrame(hfront_rows)
        set_by_h = {h: tuple(sorted(d[d["is_pareto_optimal"] == 1]["policy"].astype(str).tolist())) for h, d in hdf2.groupby("horizon")}
        horizon_dependency = len(set(set_by_h.values())) > 1

    # promotion decision
    promote_pareto = False
    if boot_rows and pareto_policies:
        bdf = pd.DataFrame(boot_rows)
        top_members = bdf[bdf["policy"].isin(pareto_policies)]["pareto_membership_rate"]
        promote_pareto = bool((top_members >= 0.55).any())
    control_recommendation = "remain_experimental"
    if promote_pareto:
        control_recommendation = "promote_pareto_controller_selection_layer"

    results = {
        "safe_target_claim_tested": "EML steering is currently best understood as a Pareto tradeoff between H completion and failed-H avoidance. Learned rewards outperform weak baselines, but controller choice depends on risk preference rather than a single universally dominant policy.",
        "which_policies_are_pareto_optimal": pareto_policies,
        "which_policies_are_dominated": dominated,
        "stable_knee_point_policy": knee,
        "best_true_H_policy": best_true,
        "best_failed_H_avoidance_policy": best_failed,
        "best_balanced_policy": best_bal,
        "optimal_policy_depends_on_horizon": horizon_dependency,
        "control_promotion_recommendation": control_recommendation,
        "caveat": "Empirical exploratory evidence over the tested EML rewrite corpus; no causal proof, no universality claim, no theorem, and no Lean core or theorem-stack changes.",
    }

    lines = []
    lines.append("# EML Pareto Steering Frontier Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("Map the tradeoff frontier between maximizing true_H and minimizing Other_failed_H.")
    lines.append("")
    lines.append("## Required questions")
    lines.append(f"1. Which policies are Pareto-optimal? {', '.join(pareto_policies) if pareto_policies else 'none'}")
    lines.append(f"2. Which policies are dominated? {', '.join(dominated) if dominated else 'none'}")
    lines.append(f"3. Is there a stable knee point? {knee if knee else 'not resolved'}")
    lines.append(f"4. Which policy maximizes true_H? {best_true if best_true else 'not resolved'}")
    lines.append(f"5. Which policy minimizes Other_failed_H? {best_failed if best_failed else 'not resolved'}")
    lines.append(f"6. Which policy is best balanced? {best_bal if best_bal else 'not resolved'}")
    lines.append(f"7. Does the optimal policy depend on horizon? {horizon_dependency}")
    lines.append(f"8. Should control remain experimental or can a Pareto controller be promoted? {control_recommendation}")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append(results["safe_target_claim_tested"])
    lines.append("")
    lines.append("## Caveats")
    lines.append(results["caveat"])
    lines.append("")
    lines.append("## Artifacts")
    for p in [
        POINTS_CSV,
        FRONTIER_CSV,
        HORIZON_FRONTIER_CSV,
        START_TIER_FRONTIER_CSV,
        DOMINANCE_CSV,
        RISK_PROFILE_CSV,
        BOOTSTRAP_CSV,
        RESULTS_JSON,
    ]:
        lines.append(f"- `{p.as_posix()}`")
    lines.append("")

    write_csv(POINTS_CSV, point_rows)
    write_csv(FRONTIER_CSV, frontier_rows)
    write_csv(HORIZON_FRONTIER_CSV, hfront_rows)
    write_csv(START_TIER_FRONTIER_CSV, st_rows)
    write_csv(DOMINANCE_CSV, dom_rows)
    write_csv(RISK_PROFILE_CSV, risk_rows)
    write_csv(BOOTSTRAP_CSV, boot_rows)
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    REPORT_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {POINTS_CSV}")
    print(f"Wrote {FRONTIER_CSV}")
    print(f"Wrote {HORIZON_FRONTIER_CSV}")
    print(f"Wrote {START_TIER_FRONTIER_CSV}")
    print(f"Wrote {DOMINANCE_CSV}")
    print(f"Wrote {RISK_PROFILE_CSV}")
    print(f"Wrote {BOOTSTRAP_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

