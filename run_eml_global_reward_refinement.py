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

import run_eml_basin_predictor as bp
from run_eml_h_completion_failure_dictionary import expression_indicators


OUT_DIR = Path("phase2_outputs") / "global_reward_refinement"
POLICY_SCORES_CSV = OUT_DIR / "global_reward_policy_scores.csv"
LAMBDA_SWEEP_CSV = OUT_DIR / "lambda_sweep_scores.csv"
REFINED_WEIGHTS_CSV = OUT_DIR / "refined_reward_weights.csv"
ABLATION_CSV = OUT_DIR / "global_reward_ablation.csv"
ROLLOUT_EXAMPLES_CSV = OUT_DIR / "global_reward_rollout_examples.csv"
RESULTS_JSON = OUT_DIR / "global_reward_refinement_results.json"
REPORT_MD = OUT_DIR / "EML_GLOBAL_REWARD_REFINEMENT_REPORT.md"

TRAIN_EXAMPLES_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "trajectory_training_examples.csv"
PHASE_TABLE_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "phase_aware_feature_table.csv"
LEARNED_WEIGHTS_CSV = Path("phase2_outputs") / "steering_reward_alignment" / "learned_reward_weights.csv"
MULTIHOP_TRAJ_CSV = Path("phase2_outputs") / "multihop_grammar_steering" / "multihop_trajectory_features.csv"
PHASE_SIGN_CSV = Path("phase2_outputs") / "phase_aware_reward_controller" / "phase_weight_sign_changes.csv"
PHASE_POLICY_SCORES_CSV = Path("phase2_outputs") / "phase_aware_reward_controller" / "phase_policy_scores.csv"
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
LAMBDA_VALUES = [0.25, 0.5, 1.0, 1.5, 2.0]
UNTIL_MAX = 8
CONF_SCALE = 4.0
FAMILY_PRI = {"A": 0, "B": 1, "H": 2, "C": 3}
PHASE_PRI = {
    "early_bridge": 0,
    "emerging_visibility": 1,
    "likely_visible": 2,
    "hard_visible_or_near_terminal": 3,
}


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


def reward_from_weights(comp: Dict[str, float], weights: Dict[str, float], feature_subset: List[str] = FEATURES) -> float:
    s = f(weights.get("intercept"), 0.0)
    for k in feature_subset:
        s += f(weights.get(k), 0.0) * f(comp.get(k), 0.0)
    return float(s)


def fit_logit_weights(df: pd.DataFrame, features: List[str], target_col: str, regularized: bool = True) -> Tuple[Dict[str, float], Dict[str, float]]:
    if df.empty:
        return {"intercept": 0.0}, {"n": 0, "auc": float("nan")}
    X = df[features].fillna(0.0).to_numpy(dtype=float)
    y = df[target_col].fillna(0).to_numpy(dtype=int)
    if len(set(y.tolist())) < 2:
        return {"intercept": 0.0}, {"n": int(len(y)), "auc": float("nan")}
    penalty = "l1" if regularized else "l2"
    solver = "liblinear" if regularized else "lbfgs"
    c_val = 0.2 if regularized else 1.0
    clf = LogisticRegression(max_iter=4000, class_weight="balanced", penalty=penalty, solver=solver, C=c_val)
    clf.fit(X, y)
    p = clf.predict_proba(X)[:, 1]
    auc = float("nan")
    try:
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(y, p))
    except Exception:
        pass
    w = {"intercept": float(clf.intercept_[0])}
    for i, k in enumerate(features):
        w[k] = float(clf.coef_[0][i])
    return w, {"n": int(len(y)), "auc": auc}


def build_graph_from_multihop(traj_rows: List[Dict[str, str]], train_rows: List[Dict[str, str]]) -> Tuple[Dict[str, List[Dict]], Dict[str, Counter], List[str], Dict[str, str]]:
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
    if not starts:
        starts = [s for s, edges in out_edges.items() if len(edges) >= 2]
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


def policy_score(
    policy: str,
    comp: Dict[str, float],
    family: str,
    rng: random.Random,
    weights: Dict[str, Dict[str, float]],
    lambda_value: float,
    lead_to_terminal: int,
    step: int,
) -> float:
    if policy == "random":
        return rng.random()
    if policy == "baseline_default":
        return -float(FAMILY_PRI.get(str(family), 99))
    if policy == "static_completion_minus_failure":
        return f(comp.get("completion_minus_failure"), 0.0)
    if policy == "current_learned_weighted_reward":
        return reward_from_weights(comp, weights["current_learned_weighted_reward"])
    if policy == "single_global_weight_control":
        return reward_from_weights(comp, weights["single_global_weight_control"])
    if policy == "true_H_optimized_reward":
        return reward_from_weights(comp, weights["true_H_optimized_reward"])
    if policy == "failed_H_avoidance_reward":
        return reward_from_weights(comp, weights["failed_H_avoidance_reward"])
    if policy == "conservative_global_reward":
        return reward_from_weights(comp, weights["conservative_global_reward"])
    if policy == "joint_reward":
        s_true = reward_from_weights(comp, weights["true_H_optimized_reward"])
        s_fail = reward_from_weights(comp, weights["failed_H_risk_reward"])
        return s_true - lambda_value * s_fail
    if policy == "global_reward_plus_small_phase_bonus":
        base = reward_from_weights(comp, weights["single_global_weight_control"])
        phase = map_phase(f(comp.get("graded_h_visibility_confidence"), 0.0), lead_to_terminal, step, int(f(comp.get("bridge_state_flag"), 0.0)))
        bonus = 0.0
        if phase == "early_bridge":
            bonus += 0.05 * f(comp.get("exp_log_tower_count"), 0.0)
            bonus += 0.03 * f(comp.get("log_mass_conservation"), 0.0)
        if phase == "hard_visible_or_near_terminal":
            bonus += 0.04 * f(comp.get("branch_symmetry"), 0.0)
            bonus -= 0.06 * f(comp.get("denominator_log_obstruction"), 0.0)
        return base + bonus
    if policy == "global_reward_plus_phase_penalty":
        base = reward_from_weights(comp, weights["single_global_weight_control"])
        phase = map_phase(f(comp.get("graded_h_visibility_confidence"), 0.0), lead_to_terminal, step, int(f(comp.get("bridge_state_flag"), 0.0)))
        pen = 0.0
        if phase in {"likely_visible", "hard_visible_or_near_terminal"}:
            pen += 0.12 * f(comp.get("denominator_log_obstruction"), 0.0)
            pen += 0.08 * f(comp.get("branch_imbalance"), 0.0)
            pen += 0.04 * f(comp.get("failure_score"), 0.0)
        return base - pen
    return reward_from_weights(comp, weights["single_global_weight_control"])


def rollout_policy(
    policy: str,
    horizon: str,
    seed: int,
    lambda_value: float,
    out_edges: Dict[str, List[Dict]],
    starts: List[str],
    raw_expr: Dict[str, str],
    expr_outcomes: Dict[str, Counter],
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    weights: Dict[str, Dict[str, float]],
) -> List[Dict]:
    rng = random.Random(7100 + seed + len(policy) + len(horizon))
    max_steps = UNTIL_MAX if horizon == "until_terminal" else int(horizon)
    episodes = []
    for s in starts:
        prev = s
        cur = s
        trail = []
        for step in range(1, max_steps + 1):
            cand = []
            for e in out_edges.get(cur, []):
                dst = str(e["dst"])
                comp = move_components(raw_expr.get(prev, prev), raw_expr.get(cur, cur), raw_expr.get(dst, dst), comp_w, fail_w)
                score = policy_score(
                    policy=policy,
                    comp=comp,
                    family=str(e.get("family", "Z")),
                    rng=rng,
                    weights=weights,
                    lambda_value=lambda_value,
                    lead_to_terminal=max_steps - step + 1,
                    step=step,
                )
                score += 1e-9 * rng.random()
                cand.append({**e, "comp": comp, "score": score})
            if not cand:
                break
            ch = max(cand, key=lambda x: f(x["score"]))
            comp = dict(ch["comp"])
            comp["step"] = step
            trail.append(comp)
            prev, cur = cur, str(ch["dst"])
            if horizon == "until_terminal" and len(out_edges.get(cur, [])) == 0:
                break
        term = terminal_from_expr(cur, expr_outcomes, raw_expr)
        episodes.append(
            {
                "policy": policy,
                "horizon": horizon,
                "seed": seed,
                "lambda": lambda_value,
                "start_state_id": s,
                "terminal_label": term,
                "steps_to_terminal": len(trail),
                "mean_completion_score": mean([f(t["completion_score"]) for t in trail]) if trail else 0.0,
                "mean_failure_score": mean([f(t["failure_score"]) for t in trail]) if trail else 0.0,
                "mean_branch_symmetry": mean([f(t["branch_symmetry"]) for t in trail]) if trail else 0.0,
                "mean_visibility_confidence": mean([f(t["graded_h_visibility_confidence"]) for t in trail]) if trail else 0.0,
                "mean_denominator_log_obstruction": mean([f(t["denominator_log_obstruction"]) for t in trail]) if trail else 0.0,
                "mean_log_anchored_obstruction": mean([f(t["log_anchored_obstruction"]) for t in trail]) if trail else 0.0,
            }
        )
    return episodes


def aggregate_rows(rows: List[Dict], lambda_values: List[float]) -> List[Dict]:
    if not rows:
        return []
    df = pd.DataFrame(rows)
    out = []
    for keys, d in df.groupby(["policy", "horizon", "seed", "lambda"]):
        policy, horizon, seed, lam = keys
        n = len(d)
        cnt = Counter(d["terminal_label"].astype(str).tolist())
        true_rate = safe_div(cnt.get("true_H", 0), n)
        fail_rate = safe_div(cnt.get("Other_failed_H", 0), n)
        other_rate = safe_div(cnt.get("Other_non_failed_H", 0) + cnt.get("R_family", 0), n)
        for lv in lambda_values:
            out.append(
                {
                    "policy": policy,
                    "horizon": horizon,
                    "seed": seed,
                    "lambda": lam,
                    "eval_lambda": lv,
                    "n_rollouts": int(n),
                    "true_H_rate": true_rate,
                    "Other_failed_H_rate": fail_rate,
                    "other_terminal_rate": other_rate,
                    "avg_steps": float(d["steps_to_terminal"].mean()),
                    "joint_score": float(true_rate - lv * fail_rate),
                    "mean_completion_score": float(d["mean_completion_score"].mean()),
                    "mean_failure_score": float(d["mean_failure_score"].mean()),
                    "mean_branch_symmetry": float(d["mean_branch_symmetry"].mean()),
                    "mean_visibility_confidence": float(d["mean_visibility_confidence"].mean()),
                    "mean_denominator_log_obstruction": float(d["mean_denominator_log_obstruction"].mean()),
                    "mean_log_anchored_obstruction": float(d["mean_log_anchored_obstruction"].mean()),
                }
            )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        TRAIN_EXAMPLES_CSV,
        PHASE_TABLE_CSV,
        LEARNED_WEIGHTS_CSV,
        MULTIHOP_TRAJ_CSV,
        COMP_RANKED_CSV,
        FAIL_RANKED_CSV,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    train_rows = read_csv(TRAIN_EXAMPLES_CSV)
    phase_rows = read_csv(PHASE_TABLE_CSV)
    learned_rows = read_csv(LEARNED_WEIGHTS_CSV)
    traj_rows = read_csv(MULTIHOP_TRAJ_CSV)
    sign_rows = read_csv(PHASE_SIGN_CSV) if PHASE_SIGN_CSV.exists() else []
    phase_policy_rows = read_csv(PHASE_POLICY_SCORES_CSV) if PHASE_POLICY_SCORES_CSV.exists() else []
    comp_ranked = read_csv(COMP_RANKED_CSV)
    fail_ranked = read_csv(FAIL_RANKED_CSV)

    comp_w = build_indicator_weights(comp_ranked)
    fail_w = build_indicator_weights(fail_ranked)
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)

    out_edges, expr_outcomes, starts, raw_expr = build_graph_from_multihop(traj_rows, train_rows)
    if not starts:
        raise RuntimeError("No rollout starts for global reward refinement.")

    phase_df = pd.DataFrame(phase_rows)
    if phase_df.empty:
        raise RuntimeError("Phase table is empty.")
    for k in FEATURES:
        if k not in phase_df.columns:
            phase_df[k] = 0.0
    phase_df["is_successful_H"] = phase_df["is_successful_H"].fillna(0).astype(int)
    phase_df["is_failed_H"] = (phase_df["trajectory_label"].astype(str) == "failed_H").astype(int) if "trajectory_label" in phase_df.columns else 0
    phase_df["is_avoid_failed_H"] = 1 - phase_df["is_failed_H"]

    current_learned = {"intercept": 0.0}
    for r in learned_rows:
        feat = str(r.get("feature", ""))
        current_learned[feat] = f(r.get("weight_learned_reward"), 0.0)

    single_global, m_global = fit_logit_weights(phase_df, FEATURES, "is_successful_H", regularized=True)
    trueh_opt, m_trueh = fit_logit_weights(phase_df, FEATURES, "is_successful_H", regularized=False)
    fail_avoid, m_avoid = fit_logit_weights(phase_df, FEATURES, "is_avoid_failed_H", regularized=False)
    fail_risk, m_risk = fit_logit_weights(phase_df, FEATURES, "is_failed_H", regularized=False)

    noisy = set()
    for r in sign_rows:
        if str(r.get("phase_role", "")) == "mixed_or_weak" or f(r.get("sign_change_count"), 0.0) >= 2:
            noisy.add(str(r.get("feature", "")))
    if not noisy:
        noisy = {"collapsed_two_arm_exp_log_form", "mixed_h_r_conflict", "depth_cleanup"}
    conservative = dict(single_global)
    for k in noisy:
        if k in conservative:
            conservative[k] = 0.0

    weights = {
        "current_learned_weighted_reward": current_learned,
        "single_global_weight_control": single_global,
        "true_H_optimized_reward": trueh_opt,
        "failed_H_avoidance_reward": fail_avoid,
        "failed_H_risk_reward": fail_risk,
        "conservative_global_reward": conservative,
    }

    policies = [
        "current_learned_weighted_reward",
        "single_global_weight_control",
        "true_H_optimized_reward",
        "failed_H_avoidance_reward",
        "joint_reward",
        "conservative_global_reward",
        "global_reward_plus_small_phase_bonus",
        "global_reward_plus_phase_penalty",
        "random",
        "static_completion_minus_failure",
        "baseline_default",
    ]

    rollout_rows = []
    for policy in policies:
        for horizon in HORIZONS:
            for seed in RANDOM_SEEDS:
                if policy == "joint_reward":
                    continue
                rollout_rows.extend(
                    rollout_policy(
                        policy=policy,
                        horizon=horizon,
                        seed=seed,
                        lambda_value=1.0,
                        out_edges=out_edges,
                        starts=starts,
                        raw_expr=raw_expr,
                        expr_outcomes=expr_outcomes,
                        comp_w=comp_w,
                        fail_w=fail_w,
                        weights=weights,
                    )
                )

    lambda_rows = []
    for lam in LAMBDA_VALUES:
        for horizon in HORIZONS:
            for seed in RANDOM_SEEDS:
                lambda_rows.extend(
                    rollout_policy(
                        policy="joint_reward",
                        horizon=horizon,
                        seed=seed,
                        lambda_value=lam,
                        out_edges=out_edges,
                        starts=starts,
                        raw_expr=raw_expr,
                        expr_outcomes=expr_outcomes,
                        comp_w=comp_w,
                        fail_w=fail_w,
                        weights=weights,
                    )
                )
    rollout_rows.extend(lambda_rows)

    agg_all = aggregate_rows(rollout_rows, LAMBDA_VALUES)
    agg_df = pd.DataFrame(agg_all)

    policy_scores = []
    if not agg_df.empty:
        d = agg_df[agg_df["eval_lambda"] == 1.0].copy()
        for keys, g in d.groupby(["policy", "horizon"]):
            policy, horizon = keys
            policy_scores.append(
                {
                    "policy": policy,
                    "horizon": horizon,
                    "true_H_rate": float(g["true_H_rate"].mean()),
                    "Other_failed_H_rate": float(g["Other_failed_H_rate"].mean()),
                    "other_terminal_rate": float(g["other_terminal_rate"].mean()),
                    "avg_steps": float(g["avg_steps"].mean()),
                    "joint_score_lambda1": float(g["joint_score"].mean()),
                    "true_H_rate_std_across_seeds": float(g["true_H_rate"].std(ddof=0)),
                    "Other_failed_H_rate_std_across_seeds": float(g["Other_failed_H_rate"].std(ddof=0)),
                }
            )
        for policy, g in d.groupby("policy"):
            policy_scores.append(
                {
                    "policy": policy,
                    "horizon": "overall",
                    "true_H_rate": float(g["true_H_rate"].mean()),
                    "Other_failed_H_rate": float(g["Other_failed_H_rate"].mean()),
                    "other_terminal_rate": float(g["other_terminal_rate"].mean()),
                    "avg_steps": float(g["avg_steps"].mean()),
                    "joint_score_lambda1": float(g["joint_score"].mean()),
                    "true_H_rate_std_across_seeds": float(g["true_H_rate"].std(ddof=0)),
                    "Other_failed_H_rate_std_across_seeds": float(g["Other_failed_H_rate"].std(ddof=0)),
                }
            )

    lambda_scores = []
    if not agg_df.empty:
        j = agg_df[(agg_df["policy"] == "joint_reward") & (agg_df["horizon"] == "overall")]
        _ = j  # just for lint calm
        d = agg_df[agg_df["policy"] == "joint_reward"].copy()
        for (lam, horizon), g in d.groupby(["lambda", "horizon"]):
            lambda_scores.append(
                {
                    "lambda": float(lam),
                    "horizon": horizon,
                    "true_H_rate": float(g["true_H_rate"].mean()),
                    "Other_failed_H_rate": float(g["Other_failed_H_rate"].mean()),
                    "other_terminal_rate": float(g["other_terminal_rate"].mean()),
                    "avg_steps": float(g["avg_steps"].mean()),
                    "joint_score": float((g["true_H_rate"] - lam * g["Other_failed_H_rate"]).mean()),
                    "joint_score_std_across_seeds": float((g["true_H_rate"] - lam * g["Other_failed_H_rate"]).std(ddof=0)),
                }
            )
        for lam, g in d.groupby("lambda"):
            lambda_scores.append(
                {
                    "lambda": float(lam),
                    "horizon": "overall",
                    "true_H_rate": float(g["true_H_rate"].mean()),
                    "Other_failed_H_rate": float(g["Other_failed_H_rate"].mean()),
                    "other_terminal_rate": float(g["other_terminal_rate"].mean()),
                    "avg_steps": float(g["avg_steps"].mean()),
                    "joint_score": float((g["true_H_rate"] - lam * g["Other_failed_H_rate"]).mean()),
                    "joint_score_std_across_seeds": float((g["true_H_rate"] - lam * g["Other_failed_H_rate"]).std(ddof=0)),
                }
            )

    best_lambda = 1.0
    if lambda_scores:
        ldf = pd.DataFrame(lambda_scores)
        lo = ldf[ldf["horizon"] == "overall"].copy()
        if not lo.empty:
            lo = lo.sort_values("joint_score", ascending=False)
            best_lambda = float(lo.iloc[0]["lambda"])

    if not agg_df.empty:
        d = agg_df[(agg_df["policy"] == "joint_reward") & (agg_df["lambda"] == best_lambda) & (agg_df["eval_lambda"] == 1.0)].copy()
        for keys, g in d.groupby("horizon"):
            policy_scores.append(
                {
                    "policy": "joint_reward",
                    "horizon": keys,
                    "lambda": best_lambda,
                    "true_H_rate": float(g["true_H_rate"].mean()),
                    "Other_failed_H_rate": float(g["Other_failed_H_rate"].mean()),
                    "other_terminal_rate": float(g["other_terminal_rate"].mean()),
                    "avg_steps": float(g["avg_steps"].mean()),
                    "joint_score_lambda1": float((g["true_H_rate"] - g["Other_failed_H_rate"]).mean()),
                    "true_H_rate_std_across_seeds": float(g["true_H_rate"].std(ddof=0)),
                    "Other_failed_H_rate_std_across_seeds": float(g["Other_failed_H_rate"].std(ddof=0)),
                }
            )

    weight_rows = []
    for pname, w in weights.items():
        for feat in ["intercept"] + FEATURES:
            weight_rows.append(
                {
                    "policy_weight_set": pname,
                    "feature": feat,
                    "weight": f(w.get(feat), 0.0),
                }
            )

    def eval_policy_overall(policy_name: str, lam: float = 1.0) -> Dict[str, float]:
        df = pd.DataFrame(policy_scores)
        if df.empty:
            return {}
        d = df[(df["policy"] == policy_name) & (df["horizon"] == "overall")]
        if d.empty:
            if policy_name == "joint_reward":
                d = df[(df["policy"] == "joint_reward") & (df.get("lambda", lam) == lam) & (df["horizon"] == "until_terminal")]
            if d.empty:
                return {}
        return d.iloc[0].to_dict()

    cur = eval_policy_overall("current_learned_weighted_reward")
    glb = eval_policy_overall("single_global_weight_control")
    cns = eval_policy_overall("conservative_global_reward")
    phb = eval_policy_overall("global_reward_plus_small_phase_bonus")
    php = eval_policy_overall("global_reward_plus_phase_penalty")
    jnt = eval_policy_overall("joint_reward")

    ablation_rows = []
    for name, row in [
        ("current", cur),
        ("single_global", glb),
        ("conservative", cns),
        ("global_plus_small_phase_bonus", phb),
        ("global_plus_phase_penalty", php),
        ("joint_reward_best_lambda", jnt),
    ]:
        if not row:
            continue
        ablation_rows.append(
            {
                "variant": name,
                "true_H_rate": f(row.get("true_H_rate"), 0.0),
                "Other_failed_H_rate": f(row.get("Other_failed_H_rate"), 0.0),
                "joint_score_lambda1": f(row.get("joint_score_lambda1"), 0.0),
                "avg_steps": f(row.get("avg_steps"), 0.0),
            }
        )

    examples = []
    rollout_df = pd.DataFrame(rollout_rows)
    if not rollout_df.empty:
        d = rollout_df[rollout_df["horizon"] == "until_terminal"].copy()
        if not d.empty:
            for p in [
                "current_learned_weighted_reward",
                "single_global_weight_control",
                "conservative_global_reward",
                "global_reward_plus_small_phase_bonus",
                "joint_reward",
            ]:
                x = d[d["policy"] == p].head(15)
                examples.extend(x.to_dict(orient="records"))

    best_controller = "E_keep_control_experimental"
    candidates = []
    for name in [
        "current_learned_weighted_reward",
        "single_global_weight_control",
        "conservative_global_reward",
        "global_reward_plus_small_phase_bonus",
        "global_reward_plus_phase_penalty",
        "joint_reward",
    ]:
        r = eval_policy_overall(name)
        if r:
            candidates.append((name, f(r.get("true_H_rate"), 0.0) - f(r.get("Other_failed_H_rate"), 0.0), f(r.get("Other_failed_H_rate"), 1.0), f(r.get("true_H_rate"), 0.0)))
    if candidates:
        candidates = sorted(candidates, key=lambda x: (x[1], x[3], -x[2]), reverse=True)
        best_name = candidates[0][0]
        if best_name == "current_learned_weighted_reward":
            best_controller = "A_current_learned_global_reward"
        elif best_name == "single_global_weight_control" or best_name == "conservative_global_reward":
            best_controller = "B_refined_global_reward"
        elif best_name == "global_reward_plus_small_phase_bonus" or best_name == "global_reward_plus_phase_penalty":
            best_controller = "C_global_reward_with_small_phase_adjustment"

    phase_aware_best = {}
    if phase_policy_rows:
        pp = pd.DataFrame(phase_policy_rows)
        if not pp.empty and "policy" in pp.columns:
            x = pp.sort_values("true_H_rate", ascending=False).iloc[0].to_dict()
            phase_aware_best = {
                "policy": x.get("policy"),
                "true_H_rate": f(x.get("true_H_rate"), 0.0),
                "Other_failed_H_rate": f(x.get("Other_failed_H_rate"), 0.0),
            }

    if phase_aware_best:
        current_best = eval_policy_overall("single_global_weight_control")
        if current_best:
            if f(phase_aware_best.get("true_H_rate"), 0.0) > f(current_best.get("true_H_rate"), 0.0) and f(phase_aware_best.get("Other_failed_H_rate"), 1.0) < f(current_best.get("Other_failed_H_rate"), 1.0):
                best_controller = "D_phase_aware_controller"

    if best_controller == "B_refined_global_reward":
        rbest = eval_policy_overall("single_global_weight_control")
        rcur = eval_policy_overall("current_learned_weighted_reward")
        if rbest and rcur:
            if not (f(rbest.get("true_H_rate"), 0.0) >= f(rcur.get("true_H_rate"), 0.0) and f(rbest.get("Other_failed_H_rate"), 1.0) <= f(rcur.get("Other_failed_H_rate"), 1.0)):
                best_controller = "E_keep_control_experimental"

    if best_controller == "C_global_reward_with_small_phase_adjustment":
        rb = eval_policy_overall("global_reward_plus_small_phase_bonus")
        rg = eval_policy_overall("single_global_weight_control")
        if rb and rg:
            if not (f(rb.get("true_H_rate"), 0.0) >= f(rg.get("true_H_rate"), 0.0) and f(rb.get("Other_failed_H_rate"), 1.0) <= f(rg.get("Other_failed_H_rate"), 1.0)):
                best_controller = "E_keep_control_experimental"

    stability_rows = []
    for feat in FEATURES:
        vals = [f(weights[p].get(feat), 0.0) for p in ["single_global_weight_control", "true_H_optimized_reward", "failed_H_avoidance_reward", "conservative_global_reward"]]
        stability_rows.append(
            {
                "feature": feat,
                "weight_mean": float(np.mean(vals)),
                "weight_std": float(np.std(vals)),
                "weight_min": float(np.min(vals)),
                "weight_max": float(np.max(vals)),
            }
        )

    results = {
        "safe_target_claim_tested": "Global reward refinement tests whether the strongest current steering signal comes from a stable learned global morphology reward, rather than explicit phase switching.",
        "best_lambda_for_joint_reward": best_lambda,
        "best_next_controller_decision": best_controller,
        "model_fit_metrics": {
            "single_global": m_global,
            "true_H_optimized": m_trueh,
            "failed_H_avoidance": m_avoid,
            "failed_H_risk": m_risk,
        },
        "policy_overall": {str(r.get("policy")): r for r in policy_scores if str(r.get("horizon")) == "overall"},
        "phase_aware_best_reference": phase_aware_best,
        "feature_weight_stability": stability_rows,
        "caveat": "Empirical exploratory evidence over the tested EML rewrite corpus only; not causal proof, not universality claim, not theorem, and no Lean core or theorem-stack changes.",
    }

    lines = []
    lines.append("# EML Global Reward Refinement Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("Improve the learned global reward model with conservative refinements and objective-specific tuning.")
    lines.append("")
    lines.append("## Policy Set")
    for p in policies:
        lines.append(f"- {p}")
    lines.append("")
    lines.append("## Lambda Sweep")
    lines.append(f"- tested lambda values: {LAMBDA_VALUES}")
    lines.append(f"- best lambda by overall joint score: {best_lambda}")
    lines.append("")
    lines.append("## Required conclusion")
    lines.append(f"- selected next controller: {best_controller}")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append(results["safe_target_claim_tested"])
    lines.append("")
    lines.append("## Caveat")
    lines.append(results["caveat"])
    lines.append("")
    lines.append("## Artifacts")
    for p in [POLICY_SCORES_CSV, LAMBDA_SWEEP_CSV, REFINED_WEIGHTS_CSV, ABLATION_CSV, ROLLOUT_EXAMPLES_CSV, RESULTS_JSON]:
        lines.append(f"- `{p.as_posix()}`")
    lines.append("")

    write_csv(POLICY_SCORES_CSV, policy_scores)
    write_csv(LAMBDA_SWEEP_CSV, lambda_scores)
    write_csv(REFINED_WEIGHTS_CSV, weight_rows + stability_rows)
    write_csv(ABLATION_CSV, ablation_rows)
    write_csv(ROLLOUT_EXAMPLES_CSV, examples)
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    REPORT_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {POLICY_SCORES_CSV}")
    print(f"Wrote {LAMBDA_SWEEP_CSV}")
    print(f"Wrote {REFINED_WEIGHTS_CSV}")
    print(f"Wrote {ABLATION_CSV}")
    print(f"Wrote {ROLLOUT_EXAMPLES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

