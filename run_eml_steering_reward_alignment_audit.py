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

try:
    from scipy.stats import pointbiserialr  # type: ignore
except Exception:  # pragma: no cover
    pointbiserialr = None


OUT_DIR = Path("phase2_outputs") / "steering_reward_alignment"
TRAIN_EXAMPLES_CSV = OUT_DIR / "trajectory_training_examples.csv"
PHASE_AWARE_TABLE_CSV = OUT_DIR / "phase_aware_feature_table.csv"
MODEL_SCORES_CSV = OUT_DIR / "learned_reward_model_scores.csv"
PAIRWISE_SCORES_CSV = OUT_DIR / "pairwise_ranking_scores.csv"
CORR_CSV = OUT_DIR / "reward_signal_correlations.csv"
AUC_CSV = OUT_DIR / "reward_component_auc.csv"
ABLATION_SCORES_CSV = OUT_DIR / "reward_ablation_policy_scores.csv"
LEARNED_WEIGHTS_CSV = OUT_DIR / "learned_reward_weights.csv"
ROLLOUT_RESULTS_CSV = OUT_DIR / "learned_reward_rollout_results.csv"
PHASE_ROLES_CSV = OUT_DIR / "phase_dependent_motif_roles.csv"
RECOMMENDED_JSON = OUT_DIR / "recommended_reward_function.json"
REPORT_MD = OUT_DIR / "EML_STEERING_REWARD_ALIGNMENT_REPORT.md"

MULTIHOP_TRAJ_CSV = Path("phase2_outputs") / "multihop_grammar_steering" / "multihop_trajectory_features.csv"
MULTIHOP_TERMINAL_CSV = Path("phase2_outputs") / "multihop_grammar_steering" / "multihop_terminal_outcomes.csv"
MULTIHOP_POLICY_CSV = Path("phase2_outputs") / "multihop_grammar_steering" / "multihop_policy_scores.csv"
COMP_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_completion_indicators_ranked.csv"
FAIL_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_failure_indicators_ranked.csv"
NATIVE_CSV = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
OTHER_SUB_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "other_subtypes.csv"

HORIZONS = ["1", "2", "3", "4", "until_terminal"]
UNTIL_MAX = 8
RANDOM_SEEDS = [11, 29, 47, 89, 133]
CONF_SCALE = 4.0
MIN_MULTI_HOP_STARTS = 20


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
    return re.sub(r"\s+", "", expr or "")


def slugify(s: str) -> str:
    s = s.lower().replace("/", " ")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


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


def tier_group(t: str) -> str:
    if t in {"hard basin-visible", "likely basin-visible"}:
        return "visible_or_hard_visible"
    if t in {"soft basin-visible", "emerging basin-visible"}:
        return "emerging"
    return "ambiguous"


def safe_div(a: float, b: float) -> float:
    if b <= 0:
        return 0.0
    return float(a / b)


def corr_safe(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def build_indicator_weights(rows: List[Dict[str, str]]) -> Dict[str, float]:
    out = defaultdict(float)
    for r in rows:
        out[slugify(str(r.get("category", "")))] += max(0.0, f(r.get("aggregate_score"), 0.0))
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


def parse_chain_id(chain_id: str) -> Tuple[str, str, str]:
    parts = str(chain_id).split("::")
    if len(parts) < 5:
        return "", "", ""
    return parts[1], parts[2], parts[3]


def terminal_label(native_label: str, subtype: str, fine_label_fallback: str) -> str:
    if native_label == "H_family":
        return "true_H"
    if subtype == "Other_failed_H":
        return "Other_failed_H"
    if native_label == "R_family":
        return "R_family"
    if fine_label_fallback in {"H_family", "H1"}:
        return "true_H"
    if fine_label_fallback in {"R_family", "R1"}:
        return "R_family"
    return "Other_non_failed_H"


def build_graph_and_outcomes(native_rows: List[Dict[str, str]], other_sub_rows: List[Dict[str, str]]) -> Tuple[Dict[str, List[Dict]], Dict[str, Counter], List[str], Dict[str, str], bool]:
    recs = json.loads(bp.CHAIN_JSON.read_text(encoding="utf-8")).get("records", [])
    native_by_chain = {str(r.get("chain_id", "")): r for r in native_rows}
    subtype_by_chain = {str(r.get("chain_id", "")): str(r.get("subtype_label", "")) for r in other_sub_rows}
    h1_expr, r_exprs = bp.load_prototypes()

    out_edges = defaultdict(list)
    expr_outcomes = defaultdict(Counter)
    raw_expr_example = {}
    parent_nodes = set()

    for r in recs:
        cid = str(r.get("chain_id", ""))
        fam, _, _ = parse_chain_id(cid)
        p_raw = str(r.get("parent_expr", ""))
        i_raw = str(r.get("intermediate_expr", ""))
        c_raw = str(r.get("child_expr", ""))
        p = normalize_expr(p_raw)
        i = normalize_expr(i_raw)
        c = normalize_expr(c_raw)
        if not p or not i or not c:
            continue
        raw_expr_example.setdefault(p, p_raw)
        raw_expr_example.setdefault(i, i_raw)
        raw_expr_example.setdefault(c, c_raw)
        out_edges[p].append({"dst": i, "family": fam, "step_kind": "step1", "chain_id": cid})
        out_edges[i].append({"dst": c, "family": fam, "step_kind": "step2", "chain_id": cid})
        parent_nodes.add(p)

        nr = native_by_chain.get(cid, {})
        nlab = str(nr.get("label", "Other"))
        st = subtype_by_chain.get(cid, "")
        fine = bp.classify_fine(c_raw, h1_expr, r_exprs)
        tl = terminal_label(nlab, st, fine)
        expr_outcomes[c][tl] += 1

    # dedup outgoing by destination
    pri = {"A": 0, "B": 1, "H": 2, "C": 3}
    dedup = {}
    for src, edges in out_edges.items():
        best = {}
        for e in edges:
            d = str(e["dst"])
            cur = best.get(d)
            if cur is None or pri.get(str(e["family"]), 99) < pri.get(str(cur["family"]), 99):
                best[d] = e
        dedup[src] = list(best.values())
    out_edges = dedup

    starts = []
    for s in sorted(parent_nodes):
        if len(out_edges.get(s, [])) < 2:
            continue
        if any(len(out_edges.get(str(e["dst"]), [])) > 0 for e in out_edges.get(s, [])):
            starts.append(s)

    fallback = False
    if len(starts) < MIN_MULTI_HOP_STARTS:
        starts = [s for s, edges in out_edges.items() if len(edges) >= 2 and any(len(out_edges.get(str(e["dst"]), [])) > 0 for e in edges)]
        fallback = True
    return out_edges, expr_outcomes, starts, raw_expr_example, fallback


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
    log_anch = f(nxtf.get("log_anchored_branches"), 0.0)

    depth_cleanup = max(0.0, f(curf.get("max_depth"), 0.0) - f(nxtf.get("max_depth"), 0.0))
    pnode_compress = max(0.0, f(curf.get("p_node_count"), 0.0) - f(nxtf.get("p_node_count"), 0.0))
    log_mass_cons = 1.0 if abs(f(nxtf.get("total_log_count"), 0.0) - f(curf.get("total_log_count"), 0.0)) < 1e-9 else 0.0

    collapsed = 1.0 if "collapsed_two_arm_exp_log_form" in comp_slug else 0.0
    mixed = 1.0 if "mixed_h_r_motif_conflict" in fail_slug else 0.0
    denom_obs = 1.0 if "denominator_log_obstruction" in fail_slug else 0.0
    loganch_obs = 1.0 if "log_anchored_branch_not_resolved" in fail_slug else 0.0

    comp_minus_fail = comp_score - fail_score
    visibility_conf = sigmoid(CONF_SCALE * (comp_minus_fail + 0.10 * branch_sym - 0.06 * denom_logs - 0.03 * branch_imb))

    return {
        "completion_score": float(comp_score),
        "failure_score": float(fail_score),
        "completion_minus_failure": float(comp_minus_fail),
        "branch_symmetry": float(branch_sym),
        "branch_imbalance": float(branch_imb),
        "collapsed_two_arm_exp_log_form": float(collapsed),
        "exp_log_tower_count": float(exp_towers),
        "denominator_log_obstruction": float(denom_obs),
        "log_anchored_obstruction": float(loganch_obs),
        "mixed_h_r_conflict": float(mixed),
        "graded_h_visibility_confidence": float(visibility_conf),
        "depth_cleanup": float(depth_cleanup),
        "p_node_compression": float(pnode_compress),
        "log_mass_conservation": float(log_mass_cons),
        "denominator_log_structures_raw": float(denom_logs),
        "log_anchored_branches_raw": float(log_anch),
    }


def choose_next(policy: str, edges: List[Dict], rng: random.Random, learned_w: Dict[str, float], learned_w_reg: Dict[str, float]) -> Dict:
    if not edges:
        return {}
    if policy == "random":
        return rng.choice(edges)
    if policy == "completion_only":
        return max(edges, key=lambda e: f(e["comp"]["completion_score"]))
    if policy == "failure_avoidance_only":
        return max(edges, key=lambda e: -f(e["comp"]["failure_score"]))
    if policy == "visibility_only":
        return max(edges, key=lambda e: f(e["comp"]["graded_h_visibility_confidence"]))
    if policy == "branch_symmetry_only":
        return max(edges, key=lambda e: f(e["comp"]["branch_symmetry"]))
    if policy == "depth_cleanup_only":
        return max(edges, key=lambda e: f(e["comp"]["depth_cleanup"]))
    if policy == "compression_only":
        return max(edges, key=lambda e: f(e["comp"]["p_node_compression"]))
    if policy == "completion_minus_failure":
        return max(edges, key=lambda e: f(e["comp"]["completion_minus_failure"]))
    if policy == "learned_weighted_reward":
        return max(edges, key=lambda e: reward_from_weights(e["comp"], learned_w))
    if policy == "learned_weighted_reward_regularized":
        return max(edges, key=lambda e: reward_from_weights(e["comp"], learned_w_reg))
    return max(edges, key=lambda e: f(e["comp"]["completion_minus_failure"]))


def reward_from_weights(comp: Dict[str, float], weights: Dict[str, float]) -> float:
    s = f(weights.get("intercept"), 0.0)
    for k, v in comp.items():
        s += f(weights.get(k), 0.0) * f(v, 0.0)
    return float(s)


def terminal_from_expr(expr: str, expr_outcomes: Dict[str, Counter], h1_expr: str, r_exprs: List[str]) -> str:
    k = normalize_expr(expr)
    cnt = expr_outcomes.get(k)
    if cnt and sum(cnt.values()) > 0:
        return cnt.most_common(1)[0][0]
    fine = bp.classify_fine(expr, h1_expr, r_exprs)
    if fine in {"H_family", "H1"}:
        return "true_H"
    if fine in {"R_family", "R1"}:
        return "R_family"
    return "Other_non_failed_H"


def run_rollouts(
    out_edges: Dict[str, List[Dict]],
    starts: List[str],
    raw_expr_example: Dict[str, str],
    expr_outcomes: Dict[str, Counter],
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    learned_w: Dict[str, float],
    learned_w_reg: Dict[str, float],
) -> Tuple[List[Dict], List[Dict]]:
    h1_expr, r_exprs = bp.load_prototypes()
    policies = [
        "completion_only",
        "failure_avoidance_only",
        "visibility_only",
        "branch_symmetry_only",
        "depth_cleanup_only",
        "compression_only",
        "completion_minus_failure",
        "learned_weighted_reward",
        "learned_weighted_reward_regularized",
        "random",
    ]

    episodes = []
    steps = []
    for horizon in HORIZONS:
        max_steps = UNTIL_MAX if horizon == "until_terminal" else int(horizon)
        for policy in policies:
            seeds = RANDOM_SEEDS if policy == "random" else [0]
            for seed in seeds:
                rng = random.Random(1000 + seed + len(policy) + len(horizon))
                for s in starts:
                    prev = s
                    cur = s
                    trail = []
                    for step in range(1, max_steps + 1):
                        cand = []
                        for e in out_edges.get(cur, []):
                            c = move_components(prev, cur, str(e["dst"]), comp_w, fail_w)
                            cand.append({**e, "comp": c})
                        if not cand:
                            break
                        ch = choose_next(policy, cand, rng, learned_w, learned_w_reg)
                        c = dict(ch["comp"])
                        c["policy"] = policy
                        c["horizon"] = horizon
                        c["seed"] = seed
                        c["start_state_id"] = s
                        c["step"] = step
                        c["from_expr"] = raw_expr_example.get(cur, cur)
                        c["to_expr"] = raw_expr_example.get(str(ch["dst"]), str(ch["dst"]))
                        c["visibility_tier"] = tier5(f(c["graded_h_visibility_confidence"], 0.0))
                        steps.append(c)
                        trail.append(c)
                        prev, cur = cur, str(ch["dst"])
                        if horizon == "until_terminal" and len(out_edges.get(cur, [])) == 0:
                            break
                    term = terminal_from_expr(cur, expr_outcomes, h1_expr, r_exprs)
                    start_t = trail[0]["visibility_tier"] if trail else "ambiguous"
                    best_t = max([x["visibility_tier"] for x in trail], key=lambda t: {"ambiguous": 0, "emerging basin-visible": 1, "soft basin-visible": 2, "likely basin-visible": 3, "hard basin-visible": 4}.get(t, 0)) if trail else "ambiguous"
                    episodes.append(
                        {
                            "policy": policy,
                            "horizon": horizon,
                            "seed": seed,
                            "start_state_id": s,
                            "start_expr": raw_expr_example.get(s, s),
                            "terminal_expr": raw_expr_example.get(cur, cur),
                            "terminal_label": term,
                            "steps_to_terminal": len(trail),
                            "start_visibility_tier": start_t,
                            "start_tier_group": tier_group(start_t),
                            "best_visibility_tier": best_t,
                            "mean_completion_score": mean([f(x["completion_score"]) for x in trail]) if trail else 0.0,
                            "mean_failure_score": mean([f(x["failure_score"]) for x in trail]) if trail else 0.0,
                            "mean_completion_minus_failure": mean([f(x["completion_minus_failure"]) for x in trail]) if trail else 0.0,
                            "mean_branch_symmetry": mean([f(x["branch_symmetry"]) for x in trail]) if trail else 0.0,
                            "mean_visibility_confidence": mean([f(x["graded_h_visibility_confidence"]) for x in trail]) if trail else 0.0,
                            "mean_depth_cleanup": mean([f(x["depth_cleanup"]) for x in trail]) if trail else 0.0,
                            "mean_p_node_compression": mean([f(x["p_node_compression"]) for x in trail]) if trail else 0.0,
                            "completion_monotonic_non_decreasing": int(all(f(trail[i]["completion_score"]) <= f(trail[i + 1]["completion_score"]) for i in range(len(trail) - 1))) if len(trail) > 1 else 1,
                            "failure_monotonic_non_decreasing": int(all(f(trail[i]["failure_score"]) <= f(trail[i + 1]["failure_score"]) for i in range(len(trail) - 1))) if len(trail) > 1 else 1,
                            "branch_symmetry_monotonic_non_decreasing": int(all(f(trail[i]["branch_symmetry"]) <= f(trail[i + 1]["branch_symmetry"]) for i in range(len(trail) - 1))) if len(trail) > 1 else 1,
                        }
                    )
    return episodes, steps


def fit_learned_weights(out_edges: Dict[str, List[Dict]], starts: List[str], expr_outcomes: Dict[str, Counter], comp_w: Dict[str, float], fail_w: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    h1_expr, r_exprs = bp.load_prototypes()
    rows = []
    for src, edges in out_edges.items():
        prev = src
        cur = src
        for e in edges:
            dst = str(e["dst"])
            comp = move_components(prev, cur, dst, comp_w, fail_w)
            tl = terminal_from_expr(dst, expr_outcomes, h1_expr, r_exprs)
            y = 1 if tl == "true_H" else 0
            rows.append((comp, y))
    if not rows:
        return {"intercept": 0.0}, {"intercept": 0.0}

    feature_names = sorted(rows[0][0].keys())
    X = np.array([[f(r[0].get(k), 0.0) for k in feature_names] for r in rows], dtype=float)
    y = np.array([int(r[1]) for r in rows], dtype=int)
    if len(set(y.tolist())) < 2:
        return {"intercept": 0.0}, {"intercept": 0.0}

    def fit(penalty: str, c_val: float, solver: str) -> Dict[str, float]:
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", penalty=penalty, C=c_val, solver=solver)
        clf.fit(X, y)
        out = {"intercept": float(clf.intercept_[0])}
        for i, k in enumerate(feature_names):
            out[k] = float(clf.coef_[0][i])
        return out

    w = fit("l2", 1.0, "lbfgs")
    w_reg = fit("l1", 0.2, "liblinear")
    return w, w_reg


def compute_correlations(episodes_df: pd.DataFrame, components: List[str]) -> Tuple[List[Dict], List[Dict]]:
    corr_rows = []
    auc_rows = []
    for h in HORIZONS:
        d = episodes_df[episodes_df["horizon"] == h].copy()
        if d.empty:
            continue
        y_true = (d["terminal_label"] == "true_H").astype(int).values
        y_failed = (d["terminal_label"] == "Other_failed_H").astype(int).values
        y_other = (d["terminal_label"] == "Other_non_failed_H").astype(int).values
        y_avoid_failed = (d["terminal_label"] != "Other_failed_H").astype(int).values
        steps = d["steps_to_terminal"].astype(float).values
        for comp in components:
            x = d[comp].astype(float).values
            if np.std(x) <= 1e-12:
                continue
            corr_true = corr_safe(x, y_true)
            corr_failed = corr_safe(x, y_failed)
            corr_other = corr_safe(x, y_other)
            corr_steps = corr_safe(x, steps)
            p_val = float(pointbiserialr(x, y_true).pvalue) if pointbiserialr is not None and len(set(y_true.tolist())) > 1 else float("nan")

            auc_true = float("nan")
            auc_avoid = float("nan")
            if len(set(y_true.tolist())) > 1:
                try:
                    a = roc_auc_score(y_true, x)
                    auc_true = max(float(a), 1.0 - float(a))
                except Exception:
                    pass
            if len(set(y_avoid_failed.tolist())) > 1:
                try:
                    a = roc_auc_score(y_avoid_failed, x)
                    auc_avoid = max(float(a), 1.0 - float(a))
                except Exception:
                    pass

            # single-feature logistic coefficient
            coef_true = float("nan")
            coef_failed = float("nan")
            try:
                if len(set(y_true.tolist())) > 1:
                    lt = LogisticRegression(max_iter=2000, class_weight="balanced").fit(x.reshape(-1, 1), y_true)
                    coef_true = float(lt.coef_[0][0])
                if len(set(y_failed.tolist())) > 1:
                    lf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(x.reshape(-1, 1), y_failed)
                    coef_failed = float(lf.coef_[0][0])
            except Exception:
                pass

            eff = "supports_true_H" if (not np.isnan(corr_true) and corr_true > 0) else "opposes_true_H"
            corr_rows.append(
                {
                    "horizon": h,
                    "component": comp,
                    "corr_terminal_true_H": corr_true,
                    "corr_terminal_Other_failed_H": corr_failed,
                    "corr_terminal_Other": corr_other,
                    "corr_steps_to_terminal": corr_steps,
                    "pointbiserial_p_value_true_H": p_val,
                    "effect_direction": eff,
                    "logistic_coef_true_H": coef_true,
                    "logistic_coef_Other_failed_H": coef_failed,
                }
            )
            auc_rows.append(
                {
                    "horizon": h,
                    "component": comp,
                    "auc_terminal_true_H": auc_true,
                    "auc_avoid_Other_failed_H": auc_avoid,
                    "supports_true_H": int(corr_true > 0),
                }
            )
    return corr_rows, auc_rows


def visibility_rank(t: str) -> int:
    return {"ambiguous": 0, "emerging basin-visible": 1, "soft basin-visible": 2, "likely basin-visible": 3, "hard basin-visible": 4}.get(str(t), 0)


def local_phase_from_row(lead_to_terminal: int, tier: str, bridge_flag: int) -> str:
    tr = visibility_rank(tier)
    if lead_to_terminal >= 3 and bridge_flag == 1:
        return "early_bridge"
    if tr <= 1:
        return "emerging_visibility"
    if tr in {2, 3}:
        return "likely_visibility"
    if lead_to_terminal <= 2 or tr >= 4:
        return "near_terminal_cleanup"
    return "mid_trajectory"


def fit_simple_logit(X: np.ndarray, y: np.ndarray, feature_names: List[str], regularized: bool = False) -> Tuple[Dict[str, float], Dict[str, float]]:
    if len(X) == 0 or len(set(y.tolist())) < 2:
        return {"intercept": 0.0}, {"auc": float("nan"), "n": int(len(y))}
    penalty = "l1" if regularized else "l2"
    solver = "liblinear" if regularized else "lbfgs"
    C = 0.2 if regularized else 1.0
    clf = LogisticRegression(max_iter=4000, class_weight="balanced", penalty=penalty, C=C, solver=solver)
    clf.fit(X, y)
    prob = clf.predict_proba(X)[:, 1]
    auc = float(roc_auc_score(y, prob)) if len(set(y.tolist())) > 1 else float("nan")
    w = {"intercept": float(clf.intercept_[0])}
    for i, k in enumerate(feature_names):
        w[k] = float(clf.coef_[0][i])
    return w, {"auc": auc, "n": int(len(y))}


def off_policy_eval(out_edges: Dict[str, List[Dict]], expr_outcomes: Dict[str, Counter], comp_w: Dict[str, float], fail_w: Dict[str, float], learned_w: Dict[str, float], learned_w_reg: Dict[str, float]) -> List[Dict]:
    h1_expr, r_exprs = bp.load_prototypes()
    variants = [
        "completion_only",
        "failure_avoidance_only",
        "visibility_only",
        "branch_symmetry_only",
        "depth_cleanup_only",
        "compression_only",
        "completion_minus_failure",
        "learned_weighted_reward",
        "learned_weighted_reward_regularized",
    ]
    rows = []
    for src, edges in out_edges.items():
        if len(edges) < 2:
            continue
        prev = src
        cur = src
        cand = []
        for e in edges:
            dst = str(e["dst"])
            c = move_components(prev, cur, dst, comp_w, fail_w)
            tl = terminal_from_expr(dst, expr_outcomes, h1_expr, r_exprs)
            p_true = 1.0 if tl == "true_H" else 0.0
            p_failed = 1.0 if tl == "Other_failed_H" else 0.0
            cand.append({"dst": dst, "comp": c, "p_true": p_true, "p_failed": p_failed})
        for v in variants:
            scores = []
            for c in cand:
                if v == "completion_only":
                    s = f(c["comp"]["completion_score"])
                elif v == "failure_avoidance_only":
                    s = -f(c["comp"]["failure_score"])
                elif v == "visibility_only":
                    s = f(c["comp"]["graded_h_visibility_confidence"])
                elif v == "branch_symmetry_only":
                    s = f(c["comp"]["branch_symmetry"])
                elif v == "depth_cleanup_only":
                    s = f(c["comp"]["depth_cleanup"])
                elif v == "compression_only":
                    s = f(c["comp"]["p_node_compression"])
                elif v == "completion_minus_failure":
                    s = f(c["comp"]["completion_minus_failure"])
                elif v == "learned_weighted_reward":
                    s = reward_from_weights(c["comp"], learned_w)
                else:
                    s = reward_from_weights(c["comp"], learned_w_reg)
                scores.append(s)
            order = np.argsort(np.array(scores))[::-1]
            top = cand[int(order[0])]
            rest = [cand[int(i)] for i in order[1:]]
            rows.append(
                {
                    "state": src,
                    "variant": v,
                    "top_true_H": top["p_true"],
                    "top_Other_failed_H": top["p_failed"],
                    "rest_true_H_mean": mean([r["p_true"] for r in rest]) if rest else 0.0,
                    "rest_Other_failed_H_mean": mean([r["p_failed"] for r in rest]) if rest else 0.0,
                    "delta_true_H_top_minus_rest": top["p_true"] - (mean([r["p_true"] for r in rest]) if rest else 0.0),
                    "delta_failed_H_top_minus_rest": top["p_failed"] - (mean([r["p_failed"] for r in rest]) if rest else 0.0),
                }
            )
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # lineage inputs
    _ = MULTIHOP_TRAJ_CSV.exists()
    _ = MULTIHOP_TERMINAL_CSV.exists()
    _ = MULTIHOP_POLICY_CSV.exists()

    comp_ranked = read_csv(COMP_RANKED_CSV)
    fail_ranked = read_csv(FAIL_RANKED_CSV)
    native = read_csv(NATIVE_CSV)
    other_sub = read_csv(OTHER_SUB_CSV)
    if not comp_ranked or not fail_ranked or not native:
        raise FileNotFoundError("Missing required inputs for reward alignment audit.")

    comp_w = build_indicator_weights(comp_ranked)
    fail_w = build_indicator_weights(fail_ranked)
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)

    out_edges, expr_outcomes, starts, raw_expr_example, fallback = build_graph_and_outcomes(native, other_sub)
    if not starts:
        raise RuntimeError("No valid starts for reward alignment rollout.")

    learned_w, learned_w_reg = fit_learned_weights(out_edges, starts, expr_outcomes, comp_w, fail_w)

    episodes, steps = run_rollouts(
        out_edges=out_edges,
        starts=starts,
        raw_expr_example=raw_expr_example,
        expr_outcomes=expr_outcomes,
        comp_w=comp_w,
        fail_w=fail_w,
        learned_w=learned_w,
        learned_w_reg=learned_w_reg,
    )
    episodes_df = pd.DataFrame(episodes)
    steps_df = pd.DataFrame(steps)
    if episodes_df.empty:
        raise RuntimeError("No episodes generated.")

    # 1) trajectory training examples
    train_examples = episodes_df.copy()
    def traj_label(t: str) -> str:
        if t == "true_H":
            return "successful_H"
        if t == "Other_failed_H":
            return "failed_H"
        if t in {"Other_non_failed_H", "R_family"}:
            return "other_terminal"
        return "ambiguous"
    train_examples["trajectory_label"] = train_examples["terminal_label"].astype(str).map(traj_label)
    train_examples["is_successful_H"] = (train_examples["trajectory_label"] == "successful_H").astype(int)

    # 2) phase-aware feature table (step-level)
    step_key = ["policy", "horizon", "seed", "start_state_id", "step"]
    trail_max = steps_df.groupby(["policy", "horizon", "seed", "start_state_id"], as_index=False)["step"].max().rename(columns={"step": "max_step"})
    phase_df = steps_df.merge(trail_max, on=["policy", "horizon", "seed", "start_state_id"], how="left")
    phase_df["lead_to_terminal"] = phase_df["max_step"] - phase_df["step"] + 1
    phase_df["bridge_state_flag"] = (
        (phase_df["visibility_tier"].astype(str).isin(["ambiguous", "emerging basin-visible"])) &
        ((phase_df["denominator_log_obstruction"] > 0) | (phase_df["exp_log_tower_count"] > 0))
    ).astype(int)
    phase_df["visibility_rank"] = phase_df["visibility_tier"].astype(str).map(visibility_rank).astype(int)
    phase_df["local_phase"] = phase_df.apply(
        lambda r: local_phase_from_row(int(r["lead_to_terminal"]), str(r["visibility_tier"]), int(r["bridge_state_flag"])), axis=1
    )
    # next-step improvement/degradation
    phase_df = phase_df.sort_values(["policy", "horizon", "seed", "start_state_id", "step"]).copy()
    phase_df["next_completion_minus_failure"] = phase_df.groupby(["policy", "horizon", "seed", "start_state_id"])["completion_minus_failure"].shift(-1)
    phase_df["next_step_improvement"] = (phase_df["next_completion_minus_failure"] - phase_df["completion_minus_failure"]).fillna(0.0)
    phase_df["next_step_degradation"] = (-phase_df["next_step_improvement"]).clip(lower=0.0)
    # interactions
    phase_df["completion_x_visibility"] = phase_df["completion_score"] * phase_df["visibility_rank"]
    phase_df["failure_x_visibility"] = phase_df["failure_score"] * phase_df["visibility_rank"]
    phase_df["completion_x_lead"] = phase_df["completion_score"] * phase_df["lead_to_terminal"]
    phase_df["failure_x_lead"] = phase_df["failure_score"] * phase_df["lead_to_terminal"]
    phase_df["completion_x_bridge"] = phase_df["completion_score"] * phase_df["bridge_state_flag"]
    phase_df["failure_x_bridge"] = phase_df["failure_score"] * phase_df["bridge_state_flag"]

    # attach trajectory success label to steps
    phase_df = phase_df.merge(
        train_examples[["policy", "horizon", "seed", "start_state_id", "is_successful_H", "trajectory_label"]],
        on=["policy", "horizon", "seed", "start_state_id"],
        how="left",
    )

    components = [
        "mean_completion_score",
        "mean_failure_score",
        "mean_completion_minus_failure",
        "mean_branch_symmetry",
        "mean_visibility_confidence",
        "mean_depth_cleanup",
        "mean_p_node_compression",
    ]
    corr_rows, auc_rows = compute_correlations(episodes_df, components)

    # 3) learned reward models
    model_scores = []
    # terminal-success model from trajectory state features
    term_features = [
        "mean_completion_score",
        "mean_failure_score",
        "mean_completion_minus_failure",
        "mean_branch_symmetry",
        "mean_visibility_confidence",
        "mean_depth_cleanup",
        "mean_p_node_compression",
    ]
    X_term = train_examples[term_features].fillna(0.0).to_numpy(dtype=float)
    y_term = train_examples["is_successful_H"].to_numpy(dtype=int)
    w_term, m_term = fit_simple_logit(X_term, y_term, term_features, regularized=False)
    model_scores.append({"model": "logistic_terminal_success_model", **m_term})

    # transition advantage model from step features
    trans_features = [
        "completion_score",
        "failure_score",
        "completion_minus_failure",
        "branch_symmetry",
        "branch_imbalance",
        "graded_h_visibility_confidence",
        "depth_cleanup",
        "p_node_compression",
        "log_mass_conservation",
    ]
    X_trans = phase_df[trans_features].fillna(0.0).to_numpy(dtype=float)
    y_trans = phase_df["is_successful_H"].fillna(0).to_numpy(dtype=int)
    w_trans, m_trans = fit_simple_logit(X_trans, y_trans, trans_features, regularized=False)
    model_scores.append({"model": "transition_advantage_model", **m_trans})

    # pairwise ranking model: successful branch > failed branch from same start/horizon
    pair_rows = []
    for (h, s), d in train_examples.groupby(["horizon", "start_state_id"]):
        succ = d[d["trajectory_label"] == "successful_H"]
        fail = d[d["trajectory_label"] == "failed_H"]
        if succ.empty or fail.empty:
            continue
        succ_u = succ.iloc[0]
        fail_u = fail.iloc[0]
        row = {"horizon": h, "start_state_id": s}
        for k in term_features:
            row[f"diff_{k}"] = f(succ_u[k]) - f(fail_u[k])
        row["label"] = 1
        pair_rows.append(row)
        row2 = {"horizon": h, "start_state_id": s}
        for k in term_features:
            row2[f"diff_{k}"] = -row[f"diff_{k}"]
        row2["label"] = 0
        pair_rows.append(row2)
    pairwise_scores = []
    if pair_rows:
        pair_df = pd.DataFrame(pair_rows)
        p_feats = [c for c in pair_df.columns if c.startswith("diff_")]
        X_pair = pair_df[p_feats].fillna(0.0).to_numpy(dtype=float)
        y_pair = pair_df["label"].to_numpy(dtype=int)
        w_pair, m_pair = fit_simple_logit(X_pair, y_pair, p_feats, regularized=False)
        model_scores.append({"model": "pairwise_ranking_model", **m_pair})
        for h, d in pair_df.groupby("horizon"):
            if len(set(d["label"].tolist())) < 2:
                continue
            _, m_h = fit_simple_logit(d[p_feats].to_numpy(dtype=float), d["label"].to_numpy(dtype=int), p_feats, regularized=False)
            pairwise_scores.append({"horizon": h, "pair_count": int(len(d)), "auc": m_h["auc"]})
    else:
        pair_df = pd.DataFrame(columns=["horizon"])

    # phase-aware model with interaction terms
    phase_features = [
        "completion_score",
        "failure_score",
        "completion_minus_failure",
        "branch_symmetry",
        "branch_imbalance",
        "graded_h_visibility_confidence",
        "depth_cleanup",
        "p_node_compression",
        "log_mass_conservation",
        "lead_to_terminal",
        "bridge_state_flag",
        "visibility_rank",
        "completion_x_visibility",
        "failure_x_visibility",
        "completion_x_lead",
        "failure_x_lead",
        "completion_x_bridge",
        "failure_x_bridge",
    ]
    X_phase = phase_df[phase_features].fillna(0.0).to_numpy(dtype=float)
    y_phase = phase_df["is_successful_H"].fillna(0).to_numpy(dtype=int)
    w_phase, m_phase = fit_simple_logit(X_phase, y_phase, phase_features, regularized=False)
    model_scores.append({"model": "phase_aware_model", **m_phase})

    # regularized phase-aware model (for rollout policy)
    w_phase_reg, m_phase_reg = fit_simple_logit(X_phase, y_phase, phase_features, regularized=True)
    model_scores.append({"model": "phase_aware_model_regularized", **m_phase_reg})

    # policy score aggregation
    score_rows = []
    for (pol, h, sd), d in episodes_df.groupby(["policy", "horizon", "seed"]):
        n = len(d)
        cnt = Counter(d["terminal_label"].tolist())
        score_rows.append(
            {
                "policy_variant": pol,
                "horizon": h,
                "seed": sd,
                "n_rollouts": n,
                "true_H_rate": safe_div(cnt.get("true_H", 0), n),
                "Other_failed_H_rate": safe_div(cnt.get("Other_failed_H", 0), n),
                "Other_rate": safe_div(cnt.get("Other_non_failed_H", 0), n),
                "R_family_rate": safe_div(cnt.get("R_family", 0), n),
                "avg_steps": float(d["steps_to_terminal"].mean()),
                "avg_visibility_confidence": float(d["mean_visibility_confidence"].mean()),
                "completion_monotonic_rate": float(d["completion_monotonic_non_decreasing"].mean()),
                "failure_monotonic_rate": float(d["failure_monotonic_non_decreasing"].mean()),
                "branch_symmetry_monotonic_rate": float(d["branch_symmetry_monotonic_non_decreasing"].mean()),
            }
        )

    # add explicit averages over random seeds for convenience
    score_df = pd.DataFrame(score_rows)
    if not score_df.empty:
        rand_df = score_df[score_df["policy_variant"] == "random"]
        if not rand_df.empty:
            for h, d in rand_df.groupby("horizon"):
                score_rows.append(
                    {
                        "policy_variant": "random_mean",
                        "horizon": h,
                        "seed": "mean",
                        "n_rollouts": int(d["n_rollouts"].sum()),
                        "true_H_rate": float(d["true_H_rate"].mean()),
                        "Other_failed_H_rate": float(d["Other_failed_H_rate"].mean()),
                        "Other_rate": float(d["Other_rate"].mean()),
                        "R_family_rate": float(d["R_family_rate"].mean()),
                        "avg_steps": float(d["avg_steps"].mean()),
                        "avg_visibility_confidence": float(d["avg_visibility_confidence"].mean()),
                        "completion_monotonic_rate": float(d["completion_monotonic_rate"].mean()),
                        "failure_monotonic_rate": float(d["failure_monotonic_rate"].mean()),
                        "branch_symmetry_monotonic_rate": float(d["branch_symmetry_monotonic_rate"].mean()),
                    }
                )

    # off-policy evaluation
    ope_rows = off_policy_eval(out_edges, expr_outcomes, comp_w, fail_w, learned_w, learned_w_reg)
    ope_df = pd.DataFrame(ope_rows)
    ope_summary = []
    if not ope_df.empty:
        for v, d in ope_df.groupby("variant"):
            ope_summary.append(
                {
                    "variant": v,
                    "states_evaluated": int(len(d)),
                    "mean_delta_true_H_top_minus_rest": float(d["delta_true_H_top_minus_rest"].mean()),
                    "mean_delta_failed_H_top_minus_rest": float(d["delta_failed_H_top_minus_rest"].mean()),
                    "top_beats_rest_true_H_share": float((d["delta_true_H_top_minus_rest"] > 0).mean()),
                    "top_reduces_failed_H_share": float((d["delta_failed_H_top_minus_rest"] < 0).mean()),
                }
            )

    # learned weights table
    learned_rows = []
    all_keys = sorted(set(learned_w.keys()) | set(learned_w_reg.keys()))
    for k in all_keys:
        learned_rows.append(
            {
                "feature": k,
                "weight_learned_reward": f(learned_w.get(k), 0.0),
                "weight_learned_reward_regularized": f(learned_w_reg.get(k), 0.0),
            }
        )

    # phase-dependent motif roles
    role_rows = []
    role_features = [
        "completion_score",
        "failure_score",
        "completion_minus_failure",
        "branch_symmetry",
        "branch_imbalance",
        "graded_h_visibility_confidence",
        "depth_cleanup",
        "p_node_compression",
        "log_mass_conservation",
        "collapsed_two_arm_exp_log_form",
        "exp_log_tower_count",
        "denominator_log_obstruction",
        "log_anchored_obstruction",
        "mixed_h_r_conflict",
    ]
    for feat in role_features:
        if feat not in phase_df.columns:
            continue
        by_phase = {}
        for ph, d in phase_df.groupby("local_phase"):
            x = d[feat].to_numpy(dtype=float)
            y = d["is_successful_H"].fillna(0).to_numpy(dtype=float)
            by_phase[ph] = corr_safe(x, y)
            role_rows.append(
                {
                    "feature": feat,
                    "phase": ph,
                    "corr_with_successful_H": by_phase[ph],
                    "mean_value": float(np.mean(x)) if len(x) else 0.0,
                    "n_rows": int(len(d)),
                }
            )
        early = by_phase.get("early_bridge", float("nan"))
        late = by_phase.get("near_terminal_cleanup", float("nan"))
        if not np.isnan(early) and not np.isnan(late):
            if early > 0 and late < 0:
                role = "good_early_bad_late"
            elif early < 0 and late > 0:
                role = "bad_early_good_late"
            elif early > 0 and late > 0:
                role = "consistently_success_predictive"
            elif early < 0 and late < 0:
                role = "consistently_failure_predictive"
            else:
                role = "mixed_or_weak"
            role_rows.append(
                {
                    "feature": feat,
                    "phase": "summary_role",
                    "corr_with_successful_H": float("nan"),
                    "mean_value": float("nan"),
                    "n_rows": 0,
                    "role": role,
                }
            )

    # recommended reward: sparse from regularized model
    include = [k for k, w in learned_w_reg.items() if k != "intercept" and abs(f(w)) >= 0.03]
    exclude = [k for k in learned_w_reg.keys() if k not in include and k != "intercept"]
    recommended = {
        "name": "recommended_reward_v1_from_alignment_audit",
        "intercept": f(learned_w_reg.get("intercept"), 0.0),
        "weights": {k: f(learned_w_reg.get(k), 0.0) for k in include},
        "included_features": include,
        "excluded_features": sorted(exclude),
        "explanation": "Regularized learned reward keeps only components with stable non-trivial contribution to terminal true_H separation in the tested rollout graph.",
    }

    # alignment conclusion for current guided reward proxy = completion_minus_failure
    pivot = pd.DataFrame(score_rows)
    gd = pivot[pivot["policy_variant"] == "completion_minus_failure"]
    rm = pivot[pivot["policy_variant"] == "random"].groupby("horizon", as_index=False).agg(true_H_rate=("true_H_rate", "mean"), Other_failed_H_rate=("Other_failed_H_rate", "mean"))
    bs = pivot[pivot["policy_variant"] == "completion_only"]
    hh = "until_terminal"
    def at(df, h, col):
        d = df[df["horizon"] == h]
        return float(d.iloc[0][col]) if len(d) else 0.0

    g_true_ut = at(gd, hh, "true_H_rate")
    g_fail_ut = at(gd, hh, "Other_failed_H_rate")
    r_true_ut = float(rm[rm["horizon"] == hh]["true_H_rate"].iloc[0]) if len(rm[rm["horizon"] == hh]) else 0.0
    r_fail_ut = float(rm[rm["horizon"] == hh]["Other_failed_H_rate"].iloc[0]) if len(rm[rm["horizon"] == hh]) else 0.0
    b_true_ut = at(bs, hh, "true_H_rate")
    b_fail_ut = at(bs, hh, "Other_failed_H_rate")

    better_vs_random = (g_true_ut > r_true_ut) and (g_fail_ut < r_fail_ut)
    better_vs_baseline = (g_true_ut > b_true_ut) and (g_fail_ut < b_fail_ut)
    if better_vs_random and better_vs_baseline:
        alignment = "aligned"
    elif better_vs_random or better_vs_baseline:
        alignment = "partially_aligned"
    else:
        alignment = "misaligned"

    write_csv(TRAIN_EXAMPLES_CSV, train_examples.to_dict(orient="records"))
    write_csv(PHASE_AWARE_TABLE_CSV, phase_df.to_dict(orient="records"))
    write_csv(MODEL_SCORES_CSV, model_scores)
    write_csv(PAIRWISE_SCORES_CSV, pairwise_scores)
    write_csv(CORR_CSV, corr_rows)
    write_csv(AUC_CSV, auc_rows)
    write_csv(ABLATION_SCORES_CSV, score_rows)
    write_csv(LEARNED_WEIGHTS_CSV, learned_rows)
    write_csv(ROLLOUT_RESULTS_CSV, episodes)
    write_csv(PHASE_ROLES_CSV, role_rows)
    RECOMMENDED_JSON.write_text(json.dumps(recommended, indent=2), encoding="utf-8")

    results = {
        "safe_target_claim_tested": "Reward alignment audit tests whether grammar features that classify H vs failed-H also function as valid stepwise control rewards. Prediction features may not automatically be good steering rewards.",
        "alignment_conclusion_current_guided_reward": alignment,
        "graph_fallback_used": fallback,
        "n_starts": len(starts),
        "off_policy_summary": ope_summary,
        "recommended_reward_function": recommended,
        "learned_reward_model_scores": model_scores,
        "pairwise_ranking_scores": pairwise_scores,
        "caveat": "Empirical exploratory evidence only over the tested EML rewrite corpus; not causal proof, not universality claim, not theorem, and no Lean core or theorem-stack changes.",
    }

    lines = []
    lines.append("# EML Steering Reward Alignment Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("Determine which stepwise grammar-derived reward signals correlate with terminal true_H completion and reduced Other_failed_H in multi-hop rollouts.")
    lines.append("")
    lines.append("## Core finding")
    lines.append(f"- alignment status for current guided reward proxy (`completion_minus_failure`): **{alignment}**")
    lines.append("")
    lines.append("## Why this audit")
    lines.append("Prediction features and discriminative morphology features do not automatically imply well-aligned long-horizon control rewards.")
    lines.append("")
    lines.append("## Reward-signal correlation and AUC outputs")
    lines.append(f"- `{CORR_CSV}`")
    lines.append(f"- `{AUC_CSV}`")
    lines.append("")
    lines.append("## Trajectory and phase-aware tables")
    lines.append(f"- `{TRAIN_EXAMPLES_CSV}`")
    lines.append(f"- `{PHASE_AWARE_TABLE_CSV}`")
    lines.append("")
    lines.append("## Model and ranking outputs")
    lines.append(f"- `{MODEL_SCORES_CSV}`")
    lines.append(f"- `{PAIRWISE_SCORES_CSV}`")
    lines.append("")
    lines.append("## Reward ablation and rollout comparison outputs")
    lines.append(f"- `{ABLATION_SCORES_CSV}`")
    lines.append(f"- `{ROLLOUT_RESULTS_CSV}`")
    lines.append("")
    lines.append("## Learned reward outputs")
    lines.append(f"- `{LEARNED_WEIGHTS_CSV}`")
    lines.append(f"- `{PHASE_ROLES_CSV}`")
    lines.append(f"- `{RECOMMENDED_JSON}`")
    lines.append("## Phase-dependent motif roles")
    lines.append("- `good_early_bad_late`, `bad_early_good_late`, and consistent roles are exported in `phase_dependent_motif_roles.csv`.")
    lines.append("")
    lines.append("")
    lines.append("## Off-policy evaluation summary")
    if ope_summary:
        for r in ope_summary[:12]:
            lines.append(
                f"- {r['variant']}: mean delta true_H(top-rest)={r['mean_delta_true_H_top_minus_rest']:+.4f}, "
                f"mean delta failed_H(top-rest)={r['mean_delta_failed_H_top_minus_rest']:+.4f}"
            )
    else:
        lines.append("- No off-policy rows available in this pass.")
    lines.append("")
    lines.append("## Required conclusion")
    lines.append(f"Current guided reward is **{alignment}** with terminal true_H in this tested rollout graph.")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append("Reward alignment audit tests whether grammar features that classify H vs failed-H also function as valid stepwise control rewards. Prediction features may not automatically be good steering rewards.")
    lines.append("")
    lines.append("## Caveat")
    lines.append("This is empirical exploratory evidence over the tested EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.")

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "steering_reward_alignment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Wrote {TRAIN_EXAMPLES_CSV}")
    print(f"Wrote {PHASE_AWARE_TABLE_CSV}")
    print(f"Wrote {MODEL_SCORES_CSV}")
    print(f"Wrote {PAIRWISE_SCORES_CSV}")
    print(f"Wrote {CORR_CSV}")
    print(f"Wrote {AUC_CSV}")
    print(f"Wrote {ABLATION_SCORES_CSV}")
    print(f"Wrote {LEARNED_WEIGHTS_CSV}")
    print(f"Wrote {ROLLOUT_RESULTS_CSV}")
    print(f"Wrote {PHASE_ROLES_CSV}")
    print(f"Wrote {RECOMMENDED_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
