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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import run_eml_basin_predictor as bp
from run_eml_h_completion_failure_dictionary import expression_indicators


OUT_DIR = Path("phase2_outputs") / "phase_aware_reward_controller"
WEIGHTS_CSV = OUT_DIR / "phase_specific_reward_weights.csv"
SIGN_CHANGES_CSV = OUT_DIR / "phase_weight_sign_changes.csv"
POLICY_SCORES_CSV = OUT_DIR / "phase_policy_scores.csv"
TERMINAL_OUTCOMES_CSV = OUT_DIR / "phase_policy_terminal_outcomes.csv"
TRAJ_FEATURES_CSV = OUT_DIR / "phase_policy_trajectory_features.csv"
BY_START_TIER_CSV = OUT_DIR / "phase_policy_by_start_tier.csv"
BY_HORIZON_CSV = OUT_DIR / "phase_policy_by_horizon.csv"
SANITY_CSV = OUT_DIR / "phase_sanity_controls.csv"
RESULTS_JSON = OUT_DIR / "phase_aware_reward_controller_results.json"
REPORT_MD = OUT_DIR / "EML_PHASE_AWARE_REWARD_CONTROLLER_REPORT.md"

TRAIN_EXAMPLES_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "trajectory_training_examples.csv"
PHASE_TABLE_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "phase_aware_feature_table.csv"
LEARNED_ROLLOUTS_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "learned_reward_rollout_results.csv"
LEARNED_WEIGHTS_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "learned_reward_weights.csv"
PHASE_ROLES_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "phase_dependent_motif_roles.csv"
RECOMMENDED_JSON = Path("phase2_outputs") / "steering_reward_alignment" / "recommended_reward_function.json"
MULTIHOP_TRAJ_CSV = Path("phase2_outputs") / "multihop_grammar_steering" / "multihop_trajectory_features.csv"
MULTIHOP_TERMINAL_CSV = Path("phase2_outputs") / "multihop_grammar_steering" / "multihop_terminal_outcomes.csv"
COMP_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_completion_indicators_ranked.csv"
FAIL_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_failure_indicators_ranked.csv"
GRAMMAR_MD = Path("phase2_outputs") / "h_completion_failure_dictionary" / "EML_SHAPE_GRAMMAR_DICTIONARY_V4.md"

PHASES = [
    "early_bridge",
    "emerging_visibility",
    "likely_visible",
    "hard_visible_or_near_terminal",
]
HORIZONS = ["1", "2", "3", "4", "until_terminal"]
RANDOM_SEEDS = [11, 29, 47, 89, 133]
UNTIL_MAX = 8
CONF_SCALE = 4.0
HYSTERESIS_MARGIN = 0.05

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

PHASE_RANK = {p: i for i, p in enumerate(PHASES)}
TIER_RANK = {
    "ambiguous": 0,
    "emerging basin-visible": 1,
    "soft basin-visible": 2,
    "likely basin-visible": 3,
    "hard basin-visible": 4,
}
FAMILY_PRI = {"A": 0, "B": 1, "H": 2, "C": 3}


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


def visibility_rank(tier: str) -> int:
    return TIER_RANK.get(str(tier), 0)


def map_phase(
    visibility_conf: float,
    visibility_tier: str,
    lead_to_terminal: int,
    step: int,
    bridge_state_flag: int,
) -> str:
    vr = visibility_rank(visibility_tier)
    conf = visibility_conf
    if conf <= 0 and vr > 0:
        conf = [0.50, 0.65, 0.72, 0.775, 0.85][vr]
    if conf >= 0.80 or lead_to_terminal <= 2:
        return "hard_visible_or_near_terminal"
    if conf >= 0.75 or vr >= 3:
        return "likely_visible"
    if conf >= 0.60 or vr >= 1:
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


def reward_from_weights(comp: Dict[str, float], weights: Dict[str, float]) -> float:
    s = f(weights.get("intercept"), 0.0)
    for k in FEATURES:
        s += f(weights.get(k), 0.0) * f(comp.get(k), 0.0)
    return float(s)


def fit_logit_weights(df: pd.DataFrame, features: List[str], target_col: str, regularized: bool = True) -> Tuple[Dict[str, float], Dict[str, float]]:
    if df.empty:
        return {"intercept": 0.0}, {"auc": float("nan"), "n": 0}
    X = df[features].fillna(0.0).to_numpy(dtype=float)
    y = df[target_col].fillna(0).to_numpy(dtype=int)
    if len(set(y.tolist())) < 2:
        return {"intercept": 0.0}, {"auc": float("nan"), "n": int(len(y))}
    penalty = "l1" if regularized else "l2"
    solver = "liblinear" if regularized else "lbfgs"
    c_val = 0.2 if regularized else 1.0
    clf = LogisticRegression(max_iter=4000, class_weight="balanced", penalty=penalty, solver=solver, C=c_val)
    clf.fit(X, y)
    p = clf.predict_proba(X)[:, 1]
    auc = float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else float("nan")
    w = {"intercept": float(clf.intercept_[0])}
    for i, k in enumerate(features):
        w[k] = float(clf.coef_[0][i])
    return w, {"auc": auc, "n": int(len(y))}


def build_graph_from_multihop(
    traj_rows: List[Dict[str, str]],
    train_rows: List[Dict[str, str]],
) -> Tuple[Dict[str, List[Dict]], Dict[str, Counter], List[str], Dict[str, str], bool]:
    out_edges = defaultdict(list)
    raw_expr = {}
    parent_nodes = set()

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
        parent_nodes.add(s)

    dedup = {}
    for src, edges in out_edges.items():
        by_dst = {}
        for e in edges:
            dst = str(e["dst"])
            cur = by_dst.get(dst)
            if cur is None or FAMILY_PRI.get(str(e["family"]), 99) < FAMILY_PRI.get(str(cur["family"]), 99):
                by_dst[dst] = e
        dedup[src] = list(by_dst.values())
    out_edges = dedup

    expr_outcomes = defaultdict(Counter)
    h1_expr, r_exprs = bp.load_prototypes()
    for r in train_rows:
        texpr = str(r.get("terminal_expr", ""))
        tlab = str(r.get("terminal_label", ""))
        if not texpr or not tlab:
            continue
        k = normalize_expr(texpr)
        expr_outcomes[k][tlab] += 1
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
    for s in sorted(parent_nodes):
        edges = out_edges.get(s, [])
        if len(edges) < 2:
            continue
        if any(len(out_edges.get(str(e["dst"]), [])) > 0 for e in edges):
            starts.append(s)
    fallback = False
    if not starts:
        starts = [s for s, edges in out_edges.items() if len(edges) >= 2]
        fallback = True
    return out_edges, expr_outcomes, starts, raw_expr, fallback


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


def dynamic_phase(comp: Dict[str, float], lead_to_terminal: int, step: int) -> str:
    conf = f(comp.get("graded_h_visibility_confidence"), 0.0)
    tier = tier5(conf)
    bridge = int(f(comp.get("bridge_state_flag"), 0.0) > 0.0)
    return map_phase(conf, tier, lead_to_terminal, step, bridge)


def choose_next(
    policy: str,
    edges: List[Dict],
    rng: random.Random,
    static_weights: Dict[str, float],
    phase_weights: Dict[str, Dict[str, float]],
    phase_weights_hyst: Dict[str, Dict[str, float]],
    current_phase: str,
    current_conf: float,
    lead_to_terminal: int,
    step: int,
    random_phase: bool = False,
    force_baseline: bool = False,
) -> Tuple[Dict, str, float]:
    if not edges:
        return {}, current_phase, current_conf

    if policy == "random":
        ch = rng.choice(edges)
        ph = dynamic_phase(ch["comp"], lead_to_terminal, step)
        return ch, ph, f(ch["comp"]["graded_h_visibility_confidence"])

    if policy == "static_completion_minus_failure":
        ch = max(edges, key=lambda e: f(e["comp"]["completion_minus_failure"]))
        ph = dynamic_phase(ch["comp"], lead_to_terminal, step)
        return ch, ph, f(ch["comp"]["graded_h_visibility_confidence"])

    if force_baseline or policy == "baseline_default":
        ch = sorted(edges, key=lambda e: (FAMILY_PRI.get(str(e.get("family", "")), 99), str(e.get("dst", ""))))[0]
        ph = dynamic_phase(ch["comp"], lead_to_terminal, step)
        return ch, ph, f(ch["comp"]["graded_h_visibility_confidence"])

    if policy == "static_learned_reward":
        ch = max(edges, key=lambda e: reward_from_weights(e["comp"], static_weights))
        ph = dynamic_phase(ch["comp"], lead_to_terminal, step)
        return ch, ph, f(ch["comp"]["graded_h_visibility_confidence"])

    if policy in {"phase_aware_greedy", "phase_aware_with_hysteresis", "random_phase_policy", "shuffled_phase_labels"}:
        scored = []
        for e in edges:
            ph_raw = dynamic_phase(e["comp"], lead_to_terminal, step)
            use_phase = ph_raw
            if policy == "random_phase_policy" or random_phase:
                use_phase = rng.choice(PHASES)
            if policy == "phase_aware_with_hysteresis":
                candidate_conf = f(e["comp"]["graded_h_visibility_confidence"])
                if abs(candidate_conf - current_conf) < HYSTERESIS_MARGIN and PHASE_RANK.get(ph_raw, 0) != PHASE_RANK.get(current_phase, 0):
                    use_phase = current_phase
            w = phase_weights_hyst.get(use_phase, phase_weights_hyst.get("global", {"intercept": 0.0}))
            scored.append((reward_from_weights(e["comp"], w), e, ph_raw, use_phase))
        scored.sort(key=lambda x: x[0], reverse=True)
        _, ch, ph_raw, _ = scored[0]
        return ch, ph_raw, f(ch["comp"]["graded_h_visibility_confidence"])

    ch = max(edges, key=lambda e: reward_from_weights(e["comp"], static_weights))
    ph = dynamic_phase(ch["comp"], lead_to_terminal, step)
    return ch, ph, f(ch["comp"]["graded_h_visibility_confidence"])


def rollout_greedy(
    policy: str,
    out_edges: Dict[str, List[Dict]],
    starts: List[str],
    raw_expr: Dict[str, str],
    expr_outcomes: Dict[str, Counter],
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    static_weights: Dict[str, float],
    phase_weights: Dict[str, Dict[str, float]],
    horizon: str,
    seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(5000 + seed + len(policy) + len(horizon))
    max_steps = UNTIL_MAX if horizon == "until_terminal" else int(horizon)
    episodes = []
    steps = []
    for s in starts:
        prev = s
        cur = s
        trail = []
        phase_trail = []
        reward_trail = []
        phase_state = "early_bridge"
        conf_state = 0.0
        for step in range(1, max_steps + 1):
            cand = []
            for e in out_edges.get(cur, []):
                dst = str(e["dst"])
                comp = move_components(raw_expr.get(prev, prev), raw_expr.get(cur, cur), raw_expr.get(dst, dst), comp_w, fail_w)
                cand.append({**e, "comp": comp})
            if not cand:
                break

            ch, phase_now, conf_now = choose_next(
                policy=policy,
                edges=cand,
                rng=rng,
                static_weights=static_weights,
                phase_weights=phase_weights,
                phase_weights_hyst=phase_weights,
                current_phase=phase_state,
                current_conf=conf_state,
                lead_to_terminal=max_steps - step + 1,
                step=step,
                random_phase=(policy == "random_phase_policy"),
                force_baseline=(policy == "baseline_default"),
            )
            comp = dict(ch["comp"])
            phase_state = phase_now
            conf_state = conf_now
            tier = tier5(conf_now)
            w_use = phase_weights.get(phase_state, phase_weights.get("global", {"intercept": 0.0}))
            local_reward = (
                reward_from_weights(comp, static_weights)
                if policy == "static_learned_reward"
                else reward_from_weights(comp, w_use)
            )

            row = {
                "policy": policy,
                "horizon": horizon,
                "seed": seed,
                "start_state_id": s,
                "step": step,
                "from_expr": raw_expr.get(cur, cur),
                "to_expr": raw_expr.get(str(ch["dst"]), str(ch["dst"])),
                "visibility_tier": tier,
                "local_phase": phase_state,
                "learned_reward_value": local_reward,
                **comp,
            }
            steps.append(row)
            trail.append(row)
            phase_trail.append(phase_state)
            reward_trail.append(local_reward)
            prev, cur = cur, str(ch["dst"])
            if horizon == "until_terminal" and len(out_edges.get(cur, [])) == 0:
                break

        term = terminal_from_expr(cur, expr_outcomes, raw_expr)
        start_tier = trail[0]["visibility_tier"] if trail else "ambiguous"
        best_tier = "ambiguous"
        if trail:
            best_tier = max([str(t["visibility_tier"]) for t in trail], key=lambda t: TIER_RANK.get(t, 0))
        episodes.append(
            {
                "policy": policy,
                "horizon": horizon,
                "seed": seed,
                "start_state_id": s,
                "start_expr": raw_expr.get(s, s),
                "terminal_expr": raw_expr.get(cur, cur),
                "terminal_label": term,
                "steps_to_terminal": len(trail),
                "start_visibility_tier": start_tier,
                "best_visibility_tier": best_tier,
                "phase_transition_trajectory": " > ".join(phase_trail),
                "visibility_tier_trajectory": " > ".join([str(t["visibility_tier"]) for t in trail]),
                "learned_reward_trajectory": " | ".join([f"{x:.6f}" for x in reward_trail]),
                "completion_trajectory": " | ".join([f"{f(t['completion_score']):.6f}" for t in trail]),
                "failure_trajectory": " | ".join([f"{f(t['failure_score']):.6f}" for t in trail]),
                "branch_symmetry_trajectory": " | ".join([f"{f(t['branch_symmetry']):.6f}" for t in trail]),
                "mean_completion_score": mean([f(t["completion_score"]) for t in trail]) if trail else 0.0,
                "mean_failure_score": mean([f(t["failure_score"]) for t in trail]) if trail else 0.0,
                "mean_branch_symmetry": mean([f(t["branch_symmetry"]) for t in trail]) if trail else 0.0,
                "mean_visibility_confidence": mean([f(t["graded_h_visibility_confidence"]) for t in trail]) if trail else 0.0,
                "mean_learned_reward": mean(reward_trail) if reward_trail else 0.0,
                "completion_monotonic_non_decreasing": int(all(f(trail[i]["completion_score"]) <= f(trail[i + 1]["completion_score"]) for i in range(len(trail) - 1))) if len(trail) > 1 else 1,
                "branch_symmetry_monotonic_non_decreasing": int(all(f(trail[i]["branch_symmetry"]) <= f(trail[i + 1]["branch_symmetry"]) for i in range(len(trail) - 1))) if len(trail) > 1 else 1,
                "denominator_log_persistence": float(mean([1.0 if f(t["denominator_log_obstruction"]) > 0 else 0.0 for t in trail])) if trail else 0.0,
                "log_anchored_obstruction_persistence": float(mean([1.0 if f(t["log_anchored_obstruction"]) > 0 else 0.0 for t in trail])) if trail else 0.0,
            }
        )
    return episodes, steps


def rollout_beam(
    policy: str,
    beam_width: int,
    out_edges: Dict[str, List[Dict]],
    starts: List[str],
    raw_expr: Dict[str, str],
    expr_outcomes: Dict[str, Counter],
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    static_weights: Dict[str, float],
    phase_weights: Dict[str, Dict[str, float]],
    horizon: str,
) -> Tuple[List[Dict], List[Dict]]:
    max_steps = UNTIL_MAX if horizon == "until_terminal" else int(horizon)
    episodes = []
    steps = []
    for s in starts:
        beams = [
            {
                "prev": s,
                "cur": s,
                "score": 0.0,
                "trail": [],
                "phase_state": "early_bridge",
                "conf_state": 0.0,
            }
        ]
        for step in range(1, max_steps + 1):
            nxt_beams = []
            for b in beams:
                cand = []
                for e in out_edges.get(str(b["cur"]), []):
                    dst = str(e["dst"])
                    comp = move_components(raw_expr.get(str(b["prev"]), str(b["prev"])), raw_expr.get(str(b["cur"]), str(b["cur"])), raw_expr.get(dst, dst), comp_w, fail_w)
                    cand.append({**e, "comp": comp})
                if not cand:
                    nxt_beams.append(dict(b))
                    continue
                for e in cand:
                    lead = max_steps - step + 1
                    ph = dynamic_phase(e["comp"], lead, step)
                    w = phase_weights.get(ph, phase_weights.get("global", {"intercept": 0.0}))
                    rv = reward_from_weights(e["comp"], w)
                    row = {
                        "step": step,
                        "from_expr": raw_expr.get(str(b["cur"]), str(b["cur"])),
                        "to_expr": raw_expr.get(str(e["dst"]), str(e["dst"])),
                        "local_phase": ph,
                        "visibility_tier": tier5(f(e["comp"]["graded_h_visibility_confidence"])),
                        "learned_reward_value": rv,
                        **e["comp"],
                    }
                    trail = list(b["trail"]) + [row]
                    nxt_beams.append(
                        {
                            "prev": str(b["cur"]),
                            "cur": str(e["dst"]),
                            "score": f(b["score"]) + rv,
                            "trail": trail,
                            "phase_state": ph,
                            "conf_state": f(e["comp"]["graded_h_visibility_confidence"]),
                        }
                    )
            nxt_beams = sorted(nxt_beams, key=lambda x: f(x["score"]), reverse=True)[:beam_width]
            beams = nxt_beams if nxt_beams else beams
            if horizon == "until_terminal" and all(len(out_edges.get(str(b["cur"]), [])) == 0 for b in beams):
                break

        best = max(beams, key=lambda b: f(b["score"]))
        trail = list(best["trail"])
        for t in trail:
            steps.append(
                {
                    "policy": policy,
                    "horizon": horizon,
                    "seed": 0,
                    "start_state_id": s,
                    **t,
                }
            )
        term = terminal_from_expr(str(best["cur"]), expr_outcomes, raw_expr)
        start_tier = trail[0]["visibility_tier"] if trail else "ambiguous"
        best_tier = max([str(t["visibility_tier"]) for t in trail], key=lambda x: TIER_RANK.get(x, 0)) if trail else "ambiguous"
        episodes.append(
            {
                "policy": policy,
                "horizon": horizon,
                "seed": 0,
                "start_state_id": s,
                "start_expr": raw_expr.get(s, s),
                "terminal_expr": raw_expr.get(str(best["cur"]), str(best["cur"])),
                "terminal_label": term,
                "steps_to_terminal": len(trail),
                "start_visibility_tier": start_tier,
                "best_visibility_tier": best_tier,
                "phase_transition_trajectory": " > ".join([str(t["local_phase"]) for t in trail]),
                "visibility_tier_trajectory": " > ".join([str(t["visibility_tier"]) for t in trail]),
                "learned_reward_trajectory": " | ".join([f"{f(t['learned_reward_value']):.6f}" for t in trail]),
                "completion_trajectory": " | ".join([f"{f(t['completion_score']):.6f}" for t in trail]),
                "failure_trajectory": " | ".join([f"{f(t['failure_score']):.6f}" for t in trail]),
                "branch_symmetry_trajectory": " | ".join([f"{f(t['branch_symmetry']):.6f}" for t in trail]),
                "mean_completion_score": mean([f(t["completion_score"]) for t in trail]) if trail else 0.0,
                "mean_failure_score": mean([f(t["failure_score"]) for t in trail]) if trail else 0.0,
                "mean_branch_symmetry": mean([f(t["branch_symmetry"]) for t in trail]) if trail else 0.0,
                "mean_visibility_confidence": mean([f(t["graded_h_visibility_confidence"]) for t in trail]) if trail else 0.0,
                "mean_learned_reward": mean([f(t["learned_reward_value"]) for t in trail]) if trail else 0.0,
                "completion_monotonic_non_decreasing": int(all(f(trail[i]["completion_score"]) <= f(trail[i + 1]["completion_score"]) for i in range(len(trail) - 1))) if len(trail) > 1 else 1,
                "branch_symmetry_monotonic_non_decreasing": int(all(f(trail[i]["branch_symmetry"]) <= f(trail[i + 1]["branch_symmetry"]) for i in range(len(trail) - 1))) if len(trail) > 1 else 1,
                "denominator_log_persistence": float(mean([1.0 if f(t["denominator_log_obstruction"]) > 0 else 0.0 for t in trail])) if trail else 0.0,
                "log_anchored_obstruction_persistence": float(mean([1.0 if f(t["log_anchored_obstruction"]) > 0 else 0.0 for t in trail])) if trail else 0.0,
            }
        )
    return episodes, steps


def aggregate_policy_rows(episodes_df: pd.DataFrame, group_cols: List[str]) -> List[Dict]:
    rows = []
    if episodes_df.empty:
        return rows
    grouper = group_cols[0] if len(group_cols) == 1 else group_cols
    for keys, d in episodes_df.groupby(grouper):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {group_cols[i]: keys[i] for i in range(len(group_cols))}
        n = len(d)
        cnt = Counter(d["terminal_label"].astype(str).tolist())
        row.update(
            {
                "n_rollouts": int(n),
                "true_H_rate": safe_div(cnt.get("true_H", 0), n),
                "Other_failed_H_rate": safe_div(cnt.get("Other_failed_H", 0), n),
                "other_terminal_rate": safe_div(cnt.get("Other_non_failed_H", 0) + cnt.get("R_family", 0), n),
                "avg_steps": float(d["steps_to_terminal"].mean()),
                "avg_visibility_confidence": float(d["mean_visibility_confidence"].mean()),
                "avg_learned_reward": float(d["mean_learned_reward"].mean()),
                "completion_monotonic_rate": float(d["completion_monotonic_non_decreasing"].mean()),
                "branch_symmetry_monotonic_rate": float(d["branch_symmetry_monotonic_non_decreasing"].mean()),
                "avg_denominator_log_persistence": float(d["denominator_log_persistence"].mean()),
                "avg_log_anchored_obstruction_persistence": float(d["log_anchored_obstruction_persistence"].mean()),
            }
        )
        rows.append(row)
    return rows


def sign(v: float, eps: float = 1e-6) -> int:
    if v > eps:
        return 1
    if v < -eps:
        return -1
    return 0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        TRAIN_EXAMPLES_CSV,
        PHASE_TABLE_CSV,
        LEARNED_ROLLOUTS_CSV,
        LEARNED_WEIGHTS_CSV,
        PHASE_ROLES_CSV,
        RECOMMENDED_JSON,
        MULTIHOP_TRAJ_CSV,
        MULTIHOP_TERMINAL_CSV,
        COMP_RANKED_CSV,
        FAIL_RANKED_CSV,
        GRAMMAR_MD,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    train_rows = read_csv(TRAIN_EXAMPLES_CSV)
    phase_rows = read_csv(PHASE_TABLE_CSV)
    traj_rows = read_csv(MULTIHOP_TRAJ_CSV)
    comp_ranked = read_csv(COMP_RANKED_CSV)
    fail_ranked = read_csv(FAIL_RANKED_CSV)
    static_json = json.loads(RECOMMENDED_JSON.read_text(encoding="utf-8"))

    comp_w = build_indicator_weights(comp_ranked)
    fail_w = build_indicator_weights(fail_ranked)
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)

    out_edges, expr_outcomes, starts, raw_expr, fallback = build_graph_from_multihop(traj_rows, train_rows)
    if not starts:
        raise RuntimeError("No valid rollout starts found for phase-aware controller.")

    phase_df = pd.DataFrame(phase_rows)
    if phase_df.empty:
        raise RuntimeError("Phase-aware feature table is empty.")

    if "is_successful_H" not in phase_df.columns:
        raise RuntimeError("Phase-aware feature table missing is_successful_H.")

    phase_df["step"] = phase_df["step"].fillna(1).astype(int)
    phase_df["lead_to_terminal"] = phase_df["lead_to_terminal"].fillna(phase_df["max_step"]).fillna(1).astype(int)
    phase_df["bridge_state_flag"] = phase_df["bridge_state_flag"].fillna(0).astype(int)
    phase_df["visibility_tier"] = phase_df["visibility_tier"].fillna("ambiguous").astype(str)
    phase_df["graded_h_visibility_confidence"] = phase_df["graded_h_visibility_confidence"].fillna(0.0).astype(float)

    phase_df["phase4"] = phase_df.apply(
        lambda r: map_phase(
            visibility_conf=f(r.get("graded_h_visibility_confidence"), 0.0),
            visibility_tier=str(r.get("visibility_tier", "ambiguous")),
            lead_to_terminal=int(f(r.get("lead_to_terminal"), 1.0)),
            step=int(f(r.get("step"), 1.0)),
            bridge_state_flag=int(f(r.get("bridge_state_flag"), 0.0)),
        ),
        axis=1,
    )

    for c in FEATURES:
        if c not in phase_df.columns:
            phase_df[c] = 0.0

    global_weights, global_metrics = fit_logit_weights(phase_df, FEATURES, "is_successful_H", regularized=True)
    phase_weights: Dict[str, Dict[str, float]] = {"global": global_weights}
    weight_rows = []
    for ph in PHASES:
        d = phase_df[phase_df["phase4"] == ph].copy()
        w, m = fit_logit_weights(d, FEATURES, "is_successful_H", regularized=True)
        fallback_to_global = bool(int(m.get("n", 0)) < 50 or np.isnan(f(m.get("auc"), float("nan"))))
        w_use = global_weights if fallback_to_global else w
        phase_weights[ph] = w_use
        for feat in ["intercept"] + FEATURES:
            weight_rows.append(
                {
                    "phase": ph,
                    "feature": feat,
                    "weight": f(w_use.get(feat), 0.0),
                    "raw_phase_weight": f(w.get(feat), 0.0),
                    "phase_auc": f(m.get("auc"), float("nan")),
                    "n_rows": int(m.get("n", 0)),
                    "fallback_to_global": int(fallback_to_global),
                }
            )

    for feat in ["intercept"] + FEATURES:
        weight_rows.append(
            {
                "phase": "global",
                "feature": feat,
                "weight": f(global_weights.get(feat), 0.0),
                "raw_phase_weight": f(global_weights.get(feat), 0.0),
                "phase_auc": f(global_metrics.get("auc"), float("nan")),
                "n_rows": int(global_metrics.get("n", 0)),
                "fallback_to_global": 0,
            }
        )

    shuffled = phase_df.copy()
    rng = random.Random(4242)
    phase_labels = shuffled["phase4"].tolist()
    rng.shuffle(phase_labels)
    shuffled["phase4_shuffled"] = phase_labels
    shuffled_weights = {}
    for ph in PHASES:
        d = shuffled[shuffled["phase4_shuffled"] == ph].copy()
        w, _ = fit_logit_weights(d, FEATURES, "is_successful_H", regularized=True)
        shuffled_weights[ph] = w
    shuffled_weights["global"] = global_weights

    no_motif_features = [x for x in FEATURES if x not in {"log_mass_conservation", "exp_log_tower_count", "denominator_log_obstruction", "log_anchored_obstruction", "collapsed_two_arm_exp_log_form", "mixed_h_r_conflict"}]
    no_visibility_features = [x for x in FEATURES if x not in {"graded_h_visibility_confidence"}]

    no_motif_weights = {"global": fit_logit_weights(phase_df, no_motif_features, "is_successful_H", regularized=True)[0]}
    no_visibility_weights = {"global": fit_logit_weights(phase_df, no_visibility_features, "is_successful_H", regularized=True)[0]}
    for ph in PHASES:
        d = phase_df[phase_df["phase4"] == ph].copy()
        no_motif_weights[ph] = fit_logit_weights(d, no_motif_features, "is_successful_H", regularized=True)[0]
        no_visibility_weights[ph] = fit_logit_weights(d, no_visibility_features, "is_successful_H", regularized=True)[0]

    sign_rows = []
    for feat in FEATURES:
        vals = [f(phase_weights.get(ph, {}).get(feat), 0.0) for ph in PHASES]
        sgn = [sign(v) for v in vals]
        role = "mixed_or_weak"
        if sgn[0] > 0 and sgn[-1] < 0:
            role = "useful_early_harmful_late"
        elif sgn[0] < 0 and sgn[-1] > 0:
            role = "harmful_early_useful_late"
        elif all(x > 0 for x in sgn):
            role = "consistently_useful"
        elif all(x < 0 for x in sgn):
            role = "consistently_harmful"
        sign_rows.append(
            {
                "feature": feat,
                "early_bridge_weight": vals[0],
                "emerging_visibility_weight": vals[1],
                "likely_visible_weight": vals[2],
                "hard_visible_or_near_terminal_weight": vals[3],
                "weight_range": float(max(vals) - min(vals)),
                "sign_change_count": int(sum(1 for i in range(len(sgn) - 1) if sgn[i] != sgn[i + 1])),
                "phase_role": role,
            }
        )

    static_weights = {
        "intercept": f(static_json.get("intercept"), 0.0),
        **{k: f(v, 0.0) for k, v in dict(static_json.get("weights", {})).items()},
    }

    available_policies = {
        "static_learned_reward",
        "phase_aware_greedy",
        "phase_aware_beam_w3",
        "phase_aware_beam_w5",
        "phase_aware_with_hysteresis",
        "random",
        "static_completion_minus_failure",
    }
    if any(str(r.get("policy", "")) == "baseline_default" for r in traj_rows):
        available_policies.add("baseline_default")

    episodes_all = []
    steps_all = []
    for horizon in HORIZONS:
        for policy in sorted(available_policies):
            seeds = RANDOM_SEEDS if policy == "random" else [0]
            if policy == "phase_aware_beam_w3":
                ep, st = rollout_beam(policy, 3, out_edges, starts, raw_expr, expr_outcomes, comp_w, fail_w, static_weights, phase_weights, horizon)
                episodes_all.extend(ep)
                steps_all.extend(st)
                continue
            if policy == "phase_aware_beam_w5":
                ep, st = rollout_beam(policy, 5, out_edges, starts, raw_expr, expr_outcomes, comp_w, fail_w, static_weights, phase_weights, horizon)
                episodes_all.extend(ep)
                steps_all.extend(st)
                continue
            for seed in seeds:
                ep, st = rollout_greedy(
                    policy=policy,
                    out_edges=out_edges,
                    starts=starts,
                    raw_expr=raw_expr,
                    expr_outcomes=expr_outcomes,
                    comp_w=comp_w,
                    fail_w=fail_w,
                    static_weights=static_weights,
                    phase_weights=phase_weights,
                    horizon=horizon,
                    seed=seed,
                )
                episodes_all.extend(ep)
                steps_all.extend(st)

    episodes_df = pd.DataFrame(episodes_all)
    steps_df = pd.DataFrame(steps_all)
    if episodes_df.empty:
        raise RuntimeError("No phase-aware episodes generated.")

    outcome_rows = aggregate_policy_rows(episodes_df, ["policy", "horizon"])
    score_rows = aggregate_policy_rows(episodes_df, ["policy"])
    by_start_rows = aggregate_policy_rows(episodes_df, ["policy", "start_visibility_tier"])
    by_h_rows = outcome_rows

    terminal_rows = []
    for (policy, horizon, terminal_label), d in episodes_df.groupby(["policy", "horizon", "terminal_label"]):
        n_all = len(episodes_df[(episodes_df["policy"] == policy) & (episodes_df["horizon"] == horizon)])
        terminal_rows.append(
            {
                "policy": policy,
                "horizon": horizon,
                "terminal_label": terminal_label,
                "count": int(len(d)),
                "rate": safe_div(len(d), n_all),
            }
        )

    sanity_specs = [
        ("shuffled_phase_labels", shuffled_weights),
        ("random_phase_policy", phase_weights),
        ("single_global_weight_control", {"global": global_weights, **{p: global_weights for p in PHASES}}),
        ("phase_aware_without_motif_features", no_motif_weights),
        ("phase_aware_without_visibility_features", no_visibility_weights),
    ]
    sanity_rows = []
    for name, wset in sanity_specs:
        ep_all = []
        for horizon in HORIZONS:
            if name == "random_phase_policy":
                for seed in RANDOM_SEEDS:
                    ep, _ = rollout_greedy(
                        policy="random_phase_policy",
                        out_edges=out_edges,
                        starts=starts,
                        raw_expr=raw_expr,
                        expr_outcomes=expr_outcomes,
                        comp_w=comp_w,
                        fail_w=fail_w,
                        static_weights=static_weights,
                        phase_weights=wset,
                        horizon=horizon,
                        seed=seed,
                    )
                    ep_all.extend(ep)
            else:
                ep, _ = rollout_greedy(
                    policy="phase_aware_greedy",
                    out_edges=out_edges,
                    starts=starts,
                    raw_expr=raw_expr,
                    expr_outcomes=expr_outcomes,
                    comp_w=comp_w,
                    fail_w=fail_w,
                    static_weights=static_weights,
                    phase_weights=wset,
                    horizon=horizon,
                    seed=0,
                )
                ep_all.extend(ep)
        df = pd.DataFrame(ep_all)
        if df.empty:
            continue
        n = len(df)
        cnt = Counter(df["terminal_label"].astype(str).tolist())
        sanity_rows.append(
            {
                "control_name": name,
                "n_rollouts": int(n),
                "true_H_rate": safe_div(cnt.get("true_H", 0), n),
                "Other_failed_H_rate": safe_div(cnt.get("Other_failed_H", 0), n),
                "other_terminal_rate": safe_div(cnt.get("Other_non_failed_H", 0) + cnt.get("R_family", 0), n),
                "avg_steps": float(df["steps_to_terminal"].mean()),
            }
        )

    def get_policy_row(name: str, horizon: str = "until_terminal") -> Dict[str, float]:
        d = pd.DataFrame(outcome_rows)
        x = d[(d["policy"] == name) & (d["horizon"] == horizon)]
        return x.iloc[0].to_dict() if len(x) else {}

    phase_greedy = get_policy_row("phase_aware_greedy")
    static_learned = get_policy_row("static_learned_reward")
    random_row = get_policy_row("random")

    success_true = f(phase_greedy.get("true_H_rate"), 0.0) > f(static_learned.get("true_H_rate"), 0.0)
    success_fail = f(phase_greedy.get("Other_failed_H_rate"), 1.0) < f(static_learned.get("Other_failed_H_rate"), 1.0)
    success_steps = f(phase_greedy.get("avg_steps"), 0.0) <= f(static_learned.get("avg_steps"), 0.0) + 1e-9
    sane_phase_labels = False
    shuffled_row = next((r for r in sanity_rows if r["control_name"] == "shuffled_phase_labels"), None)
    if shuffled_row:
        sane_phase_labels = f(phase_greedy.get("true_H_rate"), 0.0) > f(shuffled_row.get("true_H_rate"), 0.0)

    rollout_improves_over_static = success_true and success_fail
    rollout_improves_over_random = f(phase_greedy.get("true_H_rate"), 0.0) > f(random_row.get("true_H_rate"), 0.0) and f(phase_greedy.get("Other_failed_H_rate"), 1.0) < f(random_row.get("Other_failed_H_rate"), 1.0)
    recommendation = "keep_experimental"
    if rollout_improves_over_static and sane_phase_labels and success_steps:
        recommendation = "promote_next_control_model_candidate"

    role_map = defaultdict(list)
    for r in sign_rows:
        role_map[str(r["phase_role"])].append(str(r["feature"]))

    results = {
        "safe_target_claim_tested": "Phase-aware reward control tests whether EML grammar motifs have phase-dependent control roles. A motif that predicts failure near terminal may still be useful as an early bridge, so steering requires different reward weights at different trajectory phases.",
        "questions": {
            "weights_change_meaningfully_by_phase": any(int(r["sign_change_count"]) > 0 or f(r["weight_range"]) > 0.1 for r in sign_rows),
            "early_bridges_vs_late_obstructions": role_map.get("useful_early_harmful_late", []),
            "phase_aware_outperforms_static_learned": rollout_improves_over_static,
            "phase_aware_reduces_other_failed_h": success_fail,
            "sanity_controls_support_phase_labels": sane_phase_labels,
            "more_interpretable_than_static": len(role_map.get("useful_early_harmful_late", [])) + len(role_map.get("harmful_early_useful_late", [])) > 0,
            "promotion_recommendation": recommendation,
        },
        "success_criteria": {
            "improves_true_H_over_static": success_true,
            "reduces_Other_failed_H_over_static": success_fail,
            "improves_or_preserves_avg_steps": success_steps,
            "improves_over_random": rollout_improves_over_random,
        },
        "n_starts": len(starts),
        "graph_fallback_used": fallback,
        "phase_specific_roles": {k: v[:10] for k, v in role_map.items()},
        "caveat": "Empirical exploratory evidence over the tested EML rewrite corpus. Do not claim causal proof. Do not claim universality. Do not call it a theorem. No Lean core or theorem-stack changes.",
    }

    lines = []
    lines.append("# EML Phase-Aware Reward Controller Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("Test whether phase-specific reward functions improve multi-hop steering beyond a single static learned reward.")
    lines.append("")
    lines.append("## Policies")
    lines.append("- static_learned_reward")
    lines.append("- phase_aware_greedy")
    lines.append("- phase_aware_beam_w3")
    lines.append("- phase_aware_beam_w5")
    lines.append("- phase_aware_with_hysteresis")
    lines.append("- random")
    lines.append("- static_completion_minus_failure")
    if "baseline_default" in available_policies:
        lines.append("- baseline_default")
    lines.append("")
    lines.append("## Required report questions")
    lines.append(f"1. Do reward weights change meaningfully by phase? {results['questions']['weights_change_meaningfully_by_phase']}")
    lines.append(f"2. Which motifs are early bridges versus late obstructions? early->late flips: {', '.join(results['questions']['early_bridges_vs_late_obstructions'][:8]) or 'none strong'}")
    lines.append(f"3. Does phase-aware steering outperform the static learned reward? {results['questions']['phase_aware_outperforms_static_learned']}")
    lines.append(f"4. Does phase-aware steering reduce Other_failed_H? {results['questions']['phase_aware_reduces_other_failed_h']}")
    lines.append(f"5. Do sanity controls show that phase labels matter? {results['questions']['sanity_controls_support_phase_labels']}")
    lines.append(f"6. Is the controller more interpretable than the static learned reward? {results['questions']['more_interpretable_than_static']}")
    lines.append(f"7. Promote as next control model or keep experimental? {results['questions']['promotion_recommendation']}")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append(results["safe_target_claim_tested"])
    lines.append("")
    lines.append("## Caveat")
    lines.append(results["caveat"])
    lines.append("")
    lines.append("## Artifacts")
    for p in [
        WEIGHTS_CSV,
        SIGN_CHANGES_CSV,
        POLICY_SCORES_CSV,
        TERMINAL_OUTCOMES_CSV,
        TRAJ_FEATURES_CSV,
        BY_START_TIER_CSV,
        BY_HORIZON_CSV,
        SANITY_CSV,
        RESULTS_JSON,
    ]:
        lines.append(f"- `{p.as_posix()}`")
    lines.append("")

    write_csv(WEIGHTS_CSV, weight_rows)
    write_csv(SIGN_CHANGES_CSV, sign_rows)
    write_csv(POLICY_SCORES_CSV, score_rows)
    write_csv(TERMINAL_OUTCOMES_CSV, terminal_rows)
    write_csv(TRAJ_FEATURES_CSV, episodes_all)
    write_csv(BY_START_TIER_CSV, by_start_rows)
    write_csv(BY_HORIZON_CSV, by_h_rows)
    write_csv(SANITY_CSV, sanity_rows)
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    REPORT_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {WEIGHTS_CSV}")
    print(f"Wrote {SIGN_CHANGES_CSV}")
    print(f"Wrote {POLICY_SCORES_CSV}")
    print(f"Wrote {TERMINAL_OUTCOMES_CSV}")
    print(f"Wrote {TRAJ_FEATURES_CSV}")
    print(f"Wrote {BY_START_TIER_CSV}")
    print(f"Wrote {BY_HORIZON_CSV}")
    print(f"Wrote {SANITY_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

