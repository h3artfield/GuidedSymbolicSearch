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


OUT_DIR = Path("phase2_outputs") / "pareto_controller_selector_validation"
TRAIN_FRONTIERS_CSV = OUT_DIR / "selector_train_frontiers.csv"
HELDOUT_SCORES_CSV = OUT_DIR / "selector_heldout_scores.csv"
PROFILE_RECS_CSV = OUT_DIR / "selector_profile_recommendations.csv"
REGRET_CSV = OUT_DIR / "selector_regret_vs_oracle.csv"
BOOTSTRAP_CSV = OUT_DIR / "selector_bootstrap_stability.csv"
RESULTS_JSON = OUT_DIR / "pareto_controller_selector_validation_results.json"
REPORT_MD = OUT_DIR / "EML_PARETO_CONTROLLER_SELECTOR_VALIDATION_REPORT.md"

PARETO_FRONTIER_CSV = Path("phase2_outputs") / "pareto_steering_frontier" / "pareto_frontier.csv"
RISK_RECS_CSV = Path("phase2_outputs") / "pareto_steering_frontier" / "risk_profile_recommendations.csv"
PARETO_BOOT_CSV = Path("phase2_outputs") / "pareto_steering_frontier" / "pareto_bootstrap_stability.csv"
REFINED_WEIGHTS_CSV = Path("phase2_outputs") / "global_reward_refinement" / "refined_reward_weights.csv"
TRAIN_EXAMPLES_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "trajectory_training_examples.csv"
PHASE_WEIGHTS_CSV = Path("phase2_outputs") / "phase_aware_reward_controller" / "phase_specific_reward_weights.csv"
MULTIHOP_TRAJ_CSV = Path("phase2_outputs") / "multihop_grammar_steering" / "multihop_trajectory_features.csv"
COMP_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_completion_indicators_ranked.csv"
FAIL_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_failure_indicators_ranked.csv"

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
RANDOM_SEEDS = [11, 29, 47, 89, 133]
UNTIL_MAX = 8
CONF_SCALE = 4.0
TRAIN_FRAC = 0.7
SPLIT_SEED = 20260424
BOOTSTRAP_SPLITS = 150
FAMILY_PRI = {"A": 0, "B": 1, "H": 2, "C": 3}

PROFILES = [
    ("aggressive_H", "maximize true_H", "phase_aware_beam_w5"),
    ("balanced", "maximize true_H - Other_failed_H", "joint_reward_lambda_1.25"),
    ("conservative", "minimize Other_failed_H", "joint_reward_lambda_1.25"),
    ("short_horizon", "best horizon 1/2 tradeoff", "joint_reward_lambda_0.5"),
    ("long_horizon", "best horizon 3/4/until tradeoff", "joint_reward_lambda_1.5"),
    ("fastest_terminal", "minimize rollout length while avoiding bad failed_H inflation", "phase_aware_beam_w3"),
]

POLICIES = [
    "baseline_default",
    "random",
    "static_completion_minus_failure",
    "current_learned_weighted_reward",
    "single_global_weight_control",
    "true_H_optimized_reward",
    "failed_H_avoidance_reward",
    "conservative_global_reward",
    "global_reward_plus_small_phase_bonus",
    "phase_aware_greedy",
    "phase_aware_with_hysteresis",
    "phase_aware_beam_w3",
    "phase_aware_beam_w5",
]
JOINT_LAMBDAS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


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


def load_weight_sets(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    out = defaultdict(dict)
    for r in rows:
        p = str(r.get("policy_weight_set", ""))
        feat = str(r.get("feature", ""))
        if not p or not feat:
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


def tier_group_from_conf(conf: float) -> str:
    if conf >= 0.75:
        return "visible"
    if conf >= 0.60:
        return "emerging"
    return "ambiguous"


def policy_score(
    policy: str,
    comp: Dict[str, float],
    family: str,
    rng: random.Random,
    weights: Dict[str, Dict[str, float]],
    phase_weights: Dict[str, Dict[str, float]],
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
    if policy.startswith("joint_reward_lambda_"):
        lam = f(policy.split("_")[-1], 1.0)
        s_true = reward_from_weights(comp, weights.get("true_H_optimized_reward", {}))
        s_fail = reward_from_weights(comp, weights.get("failed_H_risk_reward", {}))
        return s_true - lam * s_fail, prev_phase, prev_conf
    if policy in {"current_learned_weighted_reward", "single_global_weight_control", "true_H_optimized_reward", "failed_H_avoidance_reward", "conservative_global_reward"}:
        return reward_from_weights(comp, weights.get(policy, {})), prev_phase, prev_conf
    if policy == "global_reward_plus_small_phase_bonus":
        base = reward_from_weights(comp, weights.get("single_global_weight_control", {}))
        phase = map_phase(f(comp.get("graded_h_visibility_confidence"), 0.0), lead_to_terminal, step, int(f(comp.get("bridge_state_flag"), 0.0)))
        bonus = 0.0
        if phase == "early_bridge":
            bonus += 0.05 * f(comp.get("exp_log_tower_count"), 0.0)
            bonus += 0.03 * f(comp.get("log_mass_conservation"), 0.0)
        if phase == "hard_visible_or_near_terminal":
            bonus += 0.04 * f(comp.get("branch_symmetry"), 0.0)
            bonus -= 0.06 * f(comp.get("denominator_log_obstruction"), 0.0)
        return base + bonus, phase, f(comp.get("graded_h_visibility_confidence"), 0.0)
    if policy in {"phase_aware_greedy", "phase_aware_with_hysteresis"}:
        phase = map_phase(f(comp.get("graded_h_visibility_confidence"), 0.0), lead_to_terminal, step, int(f(comp.get("bridge_state_flag"), 0.0)))
        conf = f(comp.get("graded_h_visibility_confidence"), 0.0)
        use_phase = phase
        if policy == "phase_aware_with_hysteresis" and abs(conf - prev_conf) < 0.05 and prev_phase:
            use_phase = prev_phase
        return reward_from_weights(comp, phase_weights.get(use_phase, phase_weights.get("global", {}))), use_phase, conf
    return reward_from_weights(comp, weights.get("single_global_weight_control", {})), prev_phase, prev_conf


def rollout_greedy(
    policy: str,
    horizon: str,
    seed: int,
    starts: List[str],
    out_edges: Dict[str, List[Dict]],
    expr_outcomes: Dict[str, Counter],
    raw_expr: Dict[str, str],
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    weights: Dict[str, Dict[str, float]],
    phase_weights: Dict[str, Dict[str, float]],
) -> List[Dict]:
    max_steps = UNTIL_MAX if horizon == "until_terminal" else int(horizon)
    rng = random.Random(13000 + seed + len(policy) + len(horizon))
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
                sc, ph, cf = policy_score(
                    policy=policy,
                    comp=comp,
                    family=str(e.get("family", "Z")),
                    rng=rng,
                    weights=weights,
                    phase_weights=phase_weights,
                    lead_to_terminal=max_steps - step + 1,
                    step=step,
                    prev_phase=phase_state,
                    prev_conf=conf_state,
                )
                sc += 1e-9 * rng.random()
                cand.append({**e, "comp": comp, "score": sc, "phase": ph, "conf": cf})
            if not cand:
                break
            ch = max(cand, key=lambda x: f(x["score"]))
            comp = dict(ch["comp"])
            trail.append(comp)
            phase_state = str(ch["phase"])
            conf_state = f(ch["conf"])
            prev, cur = cur, str(ch["dst"])
            if horizon == "until_terminal" and len(out_edges.get(cur, [])) == 0:
                break
        term = terminal_from_expr(cur, expr_outcomes, raw_expr)
        start_conf = f(trail[0]["graded_h_visibility_confidence"], 0.0) if trail else 0.0
        episodes.append(
            {
                "policy": policy,
                "horizon": horizon,
                "seed": seed,
                "start_state_id": s,
                "terminal_label": term,
                "steps_to_terminal": len(trail),
                "start_tier_group": tier_group_from_conf(start_conf),
            }
        )
    return episodes


def rollout_beam(
    policy: str,
    beam_width: int,
    horizon: str,
    starts: List[str],
    out_edges: Dict[str, List[Dict]],
    expr_outcomes: Dict[str, Counter],
    raw_expr: Dict[str, str],
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    weights: Dict[str, Dict[str, float]],
    phase_weights: Dict[str, Dict[str, float]],
) -> List[Dict]:
    max_steps = UNTIL_MAX if horizon == "until_terminal" else int(horizon)
    episodes = []
    for s in starts:
        beams = [{"prev": s, "cur": s, "score": 0.0, "trail": []}]
        for step in range(1, max_steps + 1):
            nxt = []
            for b in beams:
                cur = str(b["cur"])
                prev = str(b["prev"])
                cand = []
                for e in out_edges.get(cur, []):
                    dst = str(e["dst"])
                    comp = move_components(raw_expr.get(prev, prev), raw_expr.get(cur, cur), raw_expr.get(dst, dst), comp_w, fail_w)
                    if policy == "phase_aware_beam_w3" or policy == "phase_aware_beam_w5":
                        phase = map_phase(f(comp.get("graded_h_visibility_confidence"), 0.0), max_steps - step + 1, step, int(f(comp.get("bridge_state_flag"), 0.0)))
                        sc = reward_from_weights(comp, phase_weights.get(phase, phase_weights.get("global", {})))
                    else:
                        sc = reward_from_weights(comp, weights.get("single_global_weight_control", {}))
                    cand.append({**e, "comp": comp, "score": sc})
                if not cand:
                    nxt.append(dict(b))
                    continue
                for c in cand:
                    nxt.append(
                        {
                            "prev": cur,
                            "cur": str(c["dst"]),
                            "score": f(b["score"]) + f(c["score"]),
                            "trail": list(b["trail"]) + [dict(c["comp"])],
                        }
                    )
            nxt = sorted(nxt, key=lambda x: f(x["score"]), reverse=True)[:beam_width]
            beams = nxt if nxt else beams
            if horizon == "until_terminal" and all(len(out_edges.get(str(b["cur"]), [])) == 0 for b in beams):
                break
        best = max(beams, key=lambda x: f(x["score"]))
        trail = best["trail"]
        term = terminal_from_expr(str(best["cur"]), expr_outcomes, raw_expr)
        start_conf = f(trail[0]["graded_h_visibility_confidence"], 0.0) if trail else 0.0
        episodes.append(
            {
                "policy": policy,
                "horizon": horizon,
                "seed": 0,
                "start_state_id": s,
                "terminal_label": term,
                "steps_to_terminal": len(trail),
                "start_tier_group": tier_group_from_conf(start_conf),
            }
        )
    return episodes


def summarize(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    grouped = df.groupby(group_cols[0] if len(group_cols) == 1 else group_cols)
    rows = []
    for keys, d in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {group_cols[i]: keys[i] for i in range(len(group_cols))}
        n = len(d)
        cnt = Counter(d["terminal_label"].astype(str).tolist())
        t = safe_div(cnt.get("true_H", 0), n)
        fh = safe_div(cnt.get("Other_failed_H", 0), n)
        row.update(
            {
                "n_rollouts": int(n),
                "true_H_rate": t,
                "Other_failed_H_rate": fh,
                "other_terminal_rate": safe_div(cnt.get("Other_non_failed_H", 0) + cnt.get("R_family", 0), n),
                "avg_steps": float(pd.to_numeric(d["steps_to_terminal"], errors="coerce").mean()),
                "joint_score": float(t - fh),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def pareto_mask(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series([], dtype=bool)
    x = df["Other_failed_H_rate"].to_numpy(dtype=float)
    y = df["true_H_rate"].to_numpy(dtype=float)
    keep = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        dom = (x <= x[i]) & (y >= y[i]) & ((x < x[i]) | (y > y[i]))
        if np.any(dom):
            keep[i] = False
    return pd.Series(keep, index=df.index)


def choose_policy_for_profile(train_overall: pd.DataFrame, train_horizon: pd.DataFrame, profile: str) -> str:
    if train_overall.empty:
        return ""
    if profile == "aggressive_H":
        return str(train_overall.sort_values("true_H_rate", ascending=False).iloc[0]["policy"])
    if profile == "balanced":
        d = train_overall.assign(obj=train_overall["true_H_rate"] - train_overall["Other_failed_H_rate"])
        return str(d.sort_values("obj", ascending=False).iloc[0]["policy"])
    if profile == "conservative":
        return str(train_overall.sort_values("Other_failed_H_rate", ascending=True).iloc[0]["policy"])
    if profile == "short_horizon":
        d = train_horizon[train_horizon["horizon"].isin(["1", "2"])].copy()
        if d.empty:
            return ""
        a = d.groupby("policy", as_index=False).agg(true_H_rate=("true_H_rate", "mean"), Other_failed_H_rate=("Other_failed_H_rate", "mean"))
        a["obj"] = a["true_H_rate"] - a["Other_failed_H_rate"]
        return str(a.sort_values("obj", ascending=False).iloc[0]["policy"])
    if profile == "long_horizon":
        d = train_horizon[train_horizon["horizon"].isin(["3", "4", "until_terminal"])].copy()
        if d.empty:
            return ""
        a = d.groupby("policy", as_index=False).agg(true_H_rate=("true_H_rate", "mean"), Other_failed_H_rate=("Other_failed_H_rate", "mean"))
        a["obj"] = a["true_H_rate"] - a["Other_failed_H_rate"]
        return str(a.sort_values("obj", ascending=False).iloc[0]["policy"])
    if profile == "fastest_terminal":
        d = train_overall.copy()
        ref = d[d["policy"] == "current_learned_weighted_reward"]
        fail_cap = float(ref.iloc[0]["Other_failed_H_rate"] + 0.03) if len(ref) else 1.0
        d = d[d["Other_failed_H_rate"] <= fail_cap]
        if d.empty:
            d = train_overall
        return str(d.sort_values("avg_steps", ascending=True).iloc[0]["policy"])
    return ""


def metric_for_profile(df: pd.DataFrame, profile: str) -> float:
    if df.empty:
        return float("nan")
    r = df.iloc[0]
    t = f(r["true_H_rate"])
    fh = f(r["Other_failed_H_rate"])
    st = f(r["avg_steps"])
    if profile == "aggressive_H":
        return t
    if profile == "balanced":
        return t - fh
    if profile == "conservative":
        return -fh
    if profile == "short_horizon":
        return t - fh
    if profile == "long_horizon":
        return t - fh
    if profile == "fastest_terminal":
        return -st
    return t - fh


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        PARETO_FRONTIER_CSV,
        RISK_RECS_CSV,
        PARETO_BOOT_CSV,
        REFINED_WEIGHTS_CSV,
        TRAIN_EXAMPLES_CSV,
        PHASE_WEIGHTS_CSV,
        MULTIHOP_TRAJ_CSV,
        COMP_RANKED_CSV,
        FAIL_RANKED_CSV,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    _ = read_csv(PARETO_FRONTIER_CSV)
    _ = read_csv(RISK_RECS_CSV)
    _ = read_csv(PARETO_BOOT_CSV)

    train_rows = read_csv(TRAIN_EXAMPLES_CSV)
    traj_rows = read_csv(MULTIHOP_TRAJ_CSV)
    weight_rows = read_csv(REFINED_WEIGHTS_CSV)
    phase_weight_rows = read_csv(PHASE_WEIGHTS_CSV)
    comp_ranked = read_csv(COMP_RANKED_CSV)
    fail_ranked = read_csv(FAIL_RANKED_CSV)

    comp_w = build_indicator_weights(comp_ranked)
    fail_w = build_indicator_weights(fail_ranked)
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)

    out_edges, expr_outcomes, starts, raw_expr = build_graph_from_multihop(traj_rows, train_rows)
    if not starts:
        raise RuntimeError("No starts for selector validation.")

    rng = random.Random(SPLIT_SEED)
    starts_shuf = list(starts)
    rng.shuffle(starts_shuf)
    n_train = max(1, int(len(starts_shuf) * TRAIN_FRAC))
    train_starts = starts_shuf[:n_train]
    held_starts = starts_shuf[n_train:]
    if not held_starts:
        held_starts = train_starts[-max(1, len(train_starts) // 3):]
        train_starts = train_starts[: max(1, len(train_starts) - len(held_starts))]

    weights = load_weight_sets(weight_rows)
    phase_weights = load_phase_weights(phase_weight_rows)
    if "global" not in phase_weights and "single_global_weight_control" in weights:
        phase_weights["global"] = dict(weights["single_global_weight_control"])

    # rollout all policies on train / heldout
    train_eps = []
    held_eps = []
    all_policies = list(POLICIES) + [f"joint_reward_lambda_{lam}" for lam in JOINT_LAMBDAS]
    for h in HORIZONS:
        for sd in RANDOM_SEEDS:
            for p in all_policies:
                if p == "phase_aware_beam_w3":
                    train_eps.extend(rollout_beam(p, 3, h, train_starts, out_edges, expr_outcomes, raw_expr, comp_w, fail_w, weights, phase_weights))
                    held_eps.extend(rollout_beam(p, 3, h, held_starts, out_edges, expr_outcomes, raw_expr, comp_w, fail_w, weights, phase_weights))
                elif p == "phase_aware_beam_w5":
                    train_eps.extend(rollout_beam(p, 5, h, train_starts, out_edges, expr_outcomes, raw_expr, comp_w, fail_w, weights, phase_weights))
                    held_eps.extend(rollout_beam(p, 5, h, held_starts, out_edges, expr_outcomes, raw_expr, comp_w, fail_w, weights, phase_weights))
                else:
                    train_eps.extend(rollout_greedy(p, h, sd, train_starts, out_edges, expr_outcomes, raw_expr, comp_w, fail_w, weights, phase_weights))
                    held_eps.extend(rollout_greedy(p, h, sd, held_starts, out_edges, expr_outcomes, raw_expr, comp_w, fail_w, weights, phase_weights))

    train_df = pd.DataFrame(train_eps)
    held_df = pd.DataFrame(held_eps)
    if train_df.empty or held_df.empty:
        raise RuntimeError("No episodes produced for selector validation.")

    train_overall = summarize(train_df, ["policy"])
    train_horizon = summarize(train_df, ["policy", "horizon"])
    train_front = train_overall.copy()
    mask = pareto_mask(train_front)
    train_front["is_pareto_optimal"] = mask.astype(int)
    train_front["is_dominated"] = (1 - train_front["is_pareto_optimal"]).astype(int)

    held_overall = summarize(held_df, ["policy"])
    held_horizon = summarize(held_df, ["policy", "horizon"])

    # profile recommendations + heldout eval + oracle regret
    profile_rows = []
    regret_rows = []
    for profile, objective, expected in PROFILES:
        selected = choose_policy_for_profile(train_overall, train_horizon, profile)

        if profile == "short_horizon":
            sel_df = held_horizon[(held_horizon["policy"] == selected) & (held_horizon["horizon"].isin(["1", "2"]))].copy()
            pool = held_horizon[held_horizon["horizon"].isin(["1", "2"])].copy()
            baseline_pool = pool[pool["policy"].isin(["random", "baseline_default", "static_completion_minus_failure", "current_learned_weighted_reward"])]
        elif profile == "long_horizon":
            sel_df = held_horizon[(held_horizon["policy"] == selected) & (held_horizon["horizon"].isin(["3", "4", "until_terminal"]))].copy()
            pool = held_horizon[held_horizon["horizon"].isin(["3", "4", "until_terminal"])].copy()
            baseline_pool = pool[pool["policy"].isin(["random", "baseline_default", "static_completion_minus_failure", "current_learned_weighted_reward"])]
        else:
            sel_df = held_overall[held_overall["policy"] == selected].copy()
            pool = held_overall.copy()
            baseline_pool = pool[pool["policy"].isin(["random", "baseline_default", "static_completion_minus_failure", "current_learned_weighted_reward"])]

        if sel_df.empty:
            continue

        selected_metric = metric_for_profile(sel_df, profile)
        oracle_metric = float("-inf")
        oracle_policy = ""
        for p, d in pool.groupby("policy"):
            m = metric_for_profile(d, profile)
            if np.isnan(m):
                continue
            if m > oracle_metric:
                oracle_metric = m
                oracle_policy = str(p)

        regret = float(oracle_metric - selected_metric) if not np.isnan(selected_metric) and oracle_metric > -1e17 else float("nan")

        row = sel_df.iloc[0]
        profile_rows.append(
            {
                "profile": profile,
                "objective": objective,
                "expected_policy": expected,
                "selected_policy_train": selected,
                "heldout_true_H_rate": f(row["true_H_rate"], 0.0),
                "heldout_Other_failed_H_rate": f(row["Other_failed_H_rate"], 0.0),
                "heldout_other_terminal_rate": f(row["other_terminal_rate"], 0.0),
                "heldout_joint_score": f(row["joint_score"], 0.0),
                "heldout_avg_steps": f(row["avg_steps"], 0.0),
            }
        )
        regret_rows.append(
            {
                "profile": profile,
                "selected_policy": selected,
                "oracle_policy_heldout": oracle_policy,
                "selected_metric": selected_metric,
                "oracle_metric": oracle_metric,
                "regret_vs_oracle": regret,
                "baseline_random_metric": metric_for_profile(baseline_pool[baseline_pool["policy"] == "random"], profile) if not baseline_pool.empty else float("nan"),
                "baseline_default_metric": metric_for_profile(baseline_pool[baseline_pool["policy"] == "baseline_default"], profile) if not baseline_pool.empty else float("nan"),
                "baseline_static_cmf_metric": metric_for_profile(baseline_pool[baseline_pool["policy"] == "static_completion_minus_failure"], profile) if not baseline_pool.empty else float("nan"),
                "baseline_current_learned_metric": metric_for_profile(baseline_pool[baseline_pool["policy"] == "current_learned_weighted_reward"], profile) if not baseline_pool.empty else float("nan"),
            }
        )

    # bootstrap split stability for selector
    boot_counts = defaultdict(Counter)
    starts_all = list(starts)
    rs = random.Random(7007)
    for _ in range(BOOTSTRAP_SPLITS):
        sample = [starts_all[rs.randrange(len(starts_all))] for _ in range(len(starts_all))]
        uniq = sorted(set(sample))
        rs.shuffle(uniq)
        n_tr = max(1, int(len(uniq) * TRAIN_FRAC))
        tr = uniq[:n_tr]
        tr_df = train_df[train_df["start_state_id"].isin(tr)].copy()
        tr_overall = summarize(tr_df, ["policy"])
        tr_h = summarize(tr_df, ["policy", "horizon"])
        for profile, _, _ in PROFILES:
            p = choose_policy_for_profile(tr_overall, tr_h, profile)
            boot_counts[profile][p] += 1

    boot_rows = []
    for profile, ctr in boot_counts.items():
        total = sum(ctr.values())
        for pol, c in sorted(ctr.items(), key=lambda kv: kv[1], reverse=True):
            boot_rows.append(
                {
                    "profile": profile,
                    "policy": pol,
                    "selection_count": int(c),
                    "selection_rate": safe_div(c, total),
                    "is_modal_policy": int(c == max(ctr.values()) if ctr else 0),
                }
            )

    # conclusion decision
    reg_df = pd.DataFrame(regret_rows)
    promote = False
    if not reg_df.empty:
        low_regret_share = float((reg_df["regret_vs_oracle"] <= 0.02).mean())
        beat_current_share = float((reg_df["selected_metric"] >= reg_df["baseline_current_learned_metric"]).mean())
        modal_stability = 0.0
        if boot_rows:
            bdf = pd.DataFrame(boot_rows)
            modal_stability = float(bdf[bdf["is_modal_policy"] == 1]["selection_rate"].mean())
        promote = (low_regret_share >= 0.6) and (beat_current_share >= 0.5) and (modal_stability >= 0.45)

    decision = "B_keep_experimental"
    if promote:
        decision = "A_promote_pareto_controller_selection_layer"
    elif not reg_df.empty and float((reg_df["selected_metric"] < reg_df["baseline_current_learned_metric"]).mean()) >= 0.8:
        decision = "C_reject_and_return_to_single_learned_reward"

    results = {
        "safe_target_claim_tested": "Controller selection validation tests whether Pareto-guided steering generalizes beyond the data used to construct the frontier.",
        "n_starts_total": len(starts),
        "n_train_starts": len(train_starts),
        "n_heldout_starts": len(held_starts),
        "selected_policy_by_profile": {r["profile"]: r["selected_policy_train"] for r in profile_rows},
        "decision": decision,
        "selector_generalizes": decision == "A_promote_pareto_controller_selection_layer",
        "caveat": "Empirical exploratory evidence over the tested EML rewrite corpus; no causal proof, no universality claim, no theorem, and no Lean core or theorem-stack changes.",
    }

    lines = []
    lines.append("# EML Pareto Controller Selector Validation Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("Validate whether Pareto-guided risk-profile controller selection generalizes on held-out starts.")
    lines.append("")
    lines.append("## Required conclusion")
    lines.append(f"- decision: {decision}")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append(results["safe_target_claim_tested"])
    lines.append("")
    lines.append("## Caveat")
    lines.append(results["caveat"])
    lines.append("")
    lines.append("## Artifacts")
    for p in [TRAIN_FRONTIERS_CSV, HELDOUT_SCORES_CSV, PROFILE_RECS_CSV, REGRET_CSV, BOOTSTRAP_CSV, RESULTS_JSON]:
        lines.append(f"- `{p.as_posix()}`")
    lines.append("")

    write_csv(TRAIN_FRONTIERS_CSV, train_front.to_dict(orient="records"))
    write_csv(HELDOUT_SCORES_CSV, held_overall.to_dict(orient="records") + held_horizon.to_dict(orient="records"))
    write_csv(PROFILE_RECS_CSV, profile_rows)
    write_csv(REGRET_CSV, regret_rows)
    write_csv(BOOTSTRAP_CSV, boot_rows)
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    REPORT_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {TRAIN_FRONTIERS_CSV}")
    print(f"Wrote {HELDOUT_SCORES_CSV}")
    print(f"Wrote {PROFILE_RECS_CSV}")
    print(f"Wrote {REGRET_CSV}")
    print(f"Wrote {BOOTSTRAP_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

