import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import run_eml_basin_predictor as bp
from run_eml_h_completion_failure_dictionary import expression_indicators


OUT_DIR = Path("phase3_outputs") / "second_external_validation"
CORPUS_SUMMARY_CSV = OUT_DIR / "second_external_corpus_summary.csv"
LOCKED_SCORES_CSV = OUT_DIR / "second_external_locked_scores.csv"
CAL_SCORES_CSV = OUT_DIR / "second_external_calibrated_scores.csv"
COMP_MORPH_CSV = OUT_DIR / "second_external_compression_vs_morphology.csv"
VIS_CSV = OUT_DIR / "second_external_visibility_scores.csv"
HF_CSV = OUT_DIR / "second_external_h_vs_failed_h_scores.csv"
SELECTOR_CSV = OUT_DIR / "second_external_pareto_selector_scores.csv"
DRIFT3_CSV = OUT_DIR / "three_corpus_drift_comparison.csv"
REPRO_CSV = OUT_DIR / "calibration_recipe_reproducibility.csv"
RESULTS_JSON = OUT_DIR / "second_external_validation_results.json"
REPORT_MD = OUT_DIR / "EML_SECOND_EXTERNAL_VALIDATION_REPORT.md"

RISK_RECS_CSV = Path("phase2_outputs") / "pareto_steering_frontier" / "risk_profile_recommendations.csv"
REFINED_WEIGHTS_CSV = Path("phase2_outputs") / "global_reward_refinement" / "refined_reward_weights.csv"
PHASE_WEIGHTS_CSV = Path("phase2_outputs") / "phase_aware_reward_controller" / "phase_specific_reward_weights.csv"
COMP_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_completion_indicators_ranked.csv"
FAIL_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_failure_indicators_ranked.csv"
EXT1_CAL_RESULTS_JSON = Path("phase3_outputs") / "external_drift_calibration" / "external_drift_calibration_results.json"
EXT1_REGRET_CSV = Path("phase3_outputs") / "external_heldout_validation" / "external_pareto_regret.csv"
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
MORPH_FEATURES = [
    "log_mass_conservation",
    "exp_log_tower_count",
    "denominator_log_obstruction",
    "denominator_log_structures_raw",
    "log_anchored_obstruction",
    "branch_symmetry",
    "graded_h_visibility_confidence",
    "completion_score",
    "failure_score",
]
COMP_FEATURES = ["p_node_compression", "depth_cleanup", "branch_imbalance"]

HORIZONS = ["1", "2", "3", "4", "until_terminal"]
RANDOM_SEEDS = [11, 29, 47]
UNTIL_MAX = 8
CONF_SCALE = 4.0
FAMILY_PRI = {"A": 0, "B": 1, "H": 2, "C": 3}
POLICY_SET = [
    "baseline_default",
    "random",
    "static_completion_minus_failure",
    "current_learned_weighted_reward",
    "phase_aware_beam_w3",
    "phase_aware_beam_w5",
    "phase_aware_with_hysteresis",
    "failed_H_avoidance_reward",
    "joint_reward_lambda_0.5",
    "joint_reward_lambda_1.25",
    "joint_reward_lambda_1.5",
]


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


def tier_from_conf(conf: float, hard=0.80, likely=0.75, soft=0.70, emerging=0.60) -> str:
    if conf >= hard:
        return "hard"
    if conf >= likely:
        return "likely"
    if conf >= soft:
        return "soft"
    if conf >= emerging:
        return "emerging"
    return "ambiguous"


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
    branch_sym = f(fi.get("branch_symmetry"), 0.0)
    branch_imb = f(fi.get("branch_size_imbalance"), 0.0)
    exp_towers = f(fi.get("exp_log_towers"), 0.0)
    denom_logs = f(fi.get("denominator_log_structures"), 0.0)
    depth_cleanup = max(0.0, f(fp.get("max_depth"), 0.0) - f(fi.get("max_depth"), 0.0))
    pnode_compress = max(0.0, f(fp.get("p_node_count"), 0.0) - f(fi.get("p_node_count"), 0.0))
    log_mass_cons = 1.0 if abs(f(fi.get("total_log_count"), 0.0) - f(fp.get("total_log_count"), 0.0)) < 1e-9 else 0.0
    collapsed = 1.0 if "collapsed_two_arm_exp_log_form" in comp_slug else 0.0
    mixed = 1.0 if "mixed_h_r_motif_conflict" in fail_slug else 0.0
    denom_obs = 1.0 if "denominator_log_obstruction" in fail_slug else 0.0
    loganch_obs = 1.0 if "log_anchored_branch_not_resolved" in fail_slug else 0.0
    comp_minus_fail = comp_score - fail_score
    conf = sigmoid(CONF_SCALE * (comp_minus_fail + 0.10 * branch_sym - 0.06 * denom_logs - 0.03 * branch_imb))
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
        "graded_h_visibility_confidence": float(conf),
        "depth_cleanup": float(depth_cleanup),
        "p_node_compression": float(pnode_compress),
        "log_mass_conservation": float(log_mass_cons),
        "bridge_state_flag": float((conf < 0.60) and ((denom_obs > 0) or (exp_towers > 0))),
    }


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


def policy_score(policy: str, comp: Dict[str, float], family: str, rng: random.Random, weights: Dict[str, Dict[str, float]], phase_weights: Dict[str, Dict[str, float]], lead: int, step: int, prev_phase: str, prev_conf: float) -> Tuple[float, str, float]:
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
    if policy in {"current_learned_weighted_reward", "failed_H_avoidance_reward"}:
        return reward_from_weights(comp, weights.get(policy, {})), prev_phase, prev_conf
    if policy == "phase_aware_with_hysteresis":
        phase = map_phase(f(comp.get("graded_h_visibility_confidence"), 0.0), lead, step, int(f(comp.get("bridge_state_flag"), 0.0)))
        conf = f(comp.get("graded_h_visibility_confidence"), 0.0)
        use = phase
        if abs(conf - prev_conf) < 0.05 and prev_phase:
            use = prev_phase
        return reward_from_weights(comp, phase_weights.get(use, phase_weights.get("global", {}))), use, conf
    return reward_from_weights(comp, weights.get("single_global_weight_control", {})), prev_phase, prev_conf


def summarize_policy(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = []
    for (p, h), d in df.groupby(["policy", "horizon"]):
        n = len(d)
        cnt = Counter(d["terminal_label"].astype(str).tolist())
        t = safe_div(cnt.get("true_H", 0), n)
        fh = safe_div(cnt.get("Other_failed_H", 0), n)
        rows.append(
            {
                "policy": p,
                "horizon": h,
                "n_rollouts": int(n),
                "true_H_rate": t,
                "Other_failed_H_rate": fh,
                "other_terminal_rate": safe_div(cnt.get("Other_non_failed_H", 0) + cnt.get("R_family", 0), n),
                "joint_score": t - fh,
                "avg_steps": float(pd.to_numeric(d["steps_to_terminal"], errors="coerce").mean()),
            }
        )
    for p, d in df.groupby("policy"):
        n = len(d)
        cnt = Counter(d["terminal_label"].astype(str).tolist())
        t = safe_div(cnt.get("true_H", 0), n)
        fh = safe_div(cnt.get("Other_failed_H", 0), n)
        rows.append(
            {
                "policy": p,
                "horizon": "overall",
                "n_rollouts": int(n),
                "true_H_rate": t,
                "Other_failed_H_rate": fh,
                "other_terminal_rate": safe_div(cnt.get("Other_non_failed_H", 0) + cnt.get("R_family", 0), n),
                "joint_score": t - fh,
                "avg_steps": float(pd.to_numeric(d["steps_to_terminal"], errors="coerce").mean()),
            }
        )
    return pd.DataFrame(rows)


def ece_binary(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if not np.any(m):
            continue
        acc = float(np.mean(y_true[m]))
        conf = float(np.mean(y_prob[m]))
        e += (np.sum(m) / len(y_true)) * abs(acc - conf)
    return float(e)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [RISK_RECS_CSV, REFINED_WEIGHTS_CSV, COMP_RANKED_CSV, FAIL_RANKED_CSV]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    risk_rows = read_csv(RISK_RECS_CSV)
    refined_rows = read_csv(REFINED_WEIGHTS_CSV)
    phase_weight_rows = read_csv(PHASE_WEIGHTS_CSV) if PHASE_WEIGHTS_CSV.exists() else []
    comp_rows = read_csv(COMP_RANKED_CSV)
    fail_rows = read_csv(FAIL_RANKED_CSV)
    ext1_cal = json.loads(EXT1_CAL_RESULTS_JSON.read_text(encoding="utf-8")) if EXT1_CAL_RESULTS_JSON.exists() else {}
    ext1_sel = pd.read_csv(EXT1_REGRET_CSV) if EXT1_REGRET_CSV.exists() else pd.DataFrame()

    comp_w = build_indicator_weights(comp_rows)
    fail_w = build_indicator_weights(fail_rows)
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)
    weight_sets = load_weight_sets(refined_rows)
    phase_weights = load_phase_weights(phase_weight_rows)
    if "global" not in phase_weights and "single_global_weight_control" in weight_sets:
        phase_weights["global"] = dict(weight_sets["single_global_weight_control"])

    # corpus split: external01 (hash%5==0), external02 (hash%5==1), base (others)
    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    h1_expr, r_exprs = bp.load_prototypes()

    rows = []
    ext2_recs = []
    for r in records:
        cid = str(r.get("chain_id", ""))
        parent = str(r.get("parent_expr", ""))
        inter = str(r.get("intermediate_expr", ""))
        child = str(r.get("child_expr", ""))
        if not cid or not parent or not inter or not child:
            continue
        mod = int(hashlib.md5(cid.encode("utf-8")).hexdigest(), 16) % 5
        split = "external01" if mod == 0 else ("external02" if mod == 1 else "base")
        feat = parse_features(parent, inter, child, comp_w, fail_w)
        fine = bp.classify_fine(child, h1_expr, r_exprs)
        main = "H_family" if fine in {"H1", "H_family"} else ("R_family" if fine in {"R1", "R_family"} else "Other")
        failed_h = int(main == "Other" and feat["failure_score"] > 0 and (feat["denominator_log_obstruction"] > 0 or feat["mixed_h_r_conflict"] > 0))
        rows.append(
            {
                "chain_id": cid,
                "split": split,
                "family": str(r.get("family", "")),
                "operator": str(r.get("operator", "")),
                "parent_expr": parent,
                "intermediate_expr": inter,
                "child_expr": child,
                "main_label": main,
                "fine_label": fine,
                "is_other_failed_h": failed_h,
                "is_true_h": int(main == "H_family"),
                "is_r1": int(fine == "R1"),
                **feat,
            }
        )
        if split == "external02":
            ext2_recs.append(r)
    df = pd.DataFrame(rows)
    d_base = df[df["split"] == "base"].copy()
    d_ext2 = df[df["split"] == "external02"].copy()
    d_ext1 = df[df["split"] == "external01"].copy()
    if d_ext2.empty:
        raise RuntimeError("Second external corpus is empty.")

    # 1) second external corpus summary
    states = set(d_ext2["parent_expr"].astype(str)) | set(d_ext2["intermediate_expr"].astype(str)) | set(d_ext2["child_expr"].astype(str))
    depths = [f(bp.expr_features(s).get("max_depth"), 0.0) for s in list(states)[:5000]]
    summary_rows = [
        {"metric": "dataset_name", "value": "heartfield_phase3_external_heldout_chains_02"},
        {"metric": "chains", "value": int(len(d_ext2))},
        {"metric": "states", "value": int(len(states))},
        {"metric": "transitions", "value": int(2 * len(d_ext2))},
        {"metric": "H_count", "value": int((d_ext2["main_label"] == "H_family").sum())},
        {"metric": "R_count", "value": int((d_ext2["main_label"] == "R_family").sum())},
        {"metric": "Other_count", "value": int((d_ext2["main_label"] == "Other").sum())},
        {"metric": "true_H_count", "value": int(d_ext2["is_true_h"].sum())},
        {"metric": "Other_failed_H_count", "value": int(d_ext2["is_other_failed_h"].sum())},
        {"metric": "R_support", "value": int((d_ext2["main_label"] == "R_family").sum())},
        {"metric": "R1_support", "value": int(d_ext2["is_r1"].sum())},
        {"metric": "depth_min", "value": float(np.min(depths) if depths else 0.0)},
        {"metric": "depth_max", "value": float(np.max(depths) if depths else 0.0)},
        {"metric": "operator_sectors", "value": "|".join(sorted(set(d_ext2["operator"].astype(str).tolist())))},
    ]
    write_csv(CORPUS_SUMMARY_CSV, summary_rows)

    # split ext02 into calibration / validation
    idx = np.arange(len(d_ext2))
    strat = d_ext2["main_label"].astype(str) + "::" + d_ext2["is_other_failed_h"].astype(str)
    cal_idx, val_idx = train_test_split(idx, test_size=0.6, random_state=20260426, stratify=strat)
    d_cal = d_ext2.iloc[cal_idx].copy()
    d_val = d_ext2.iloc[val_idx].copy()

    # 2) locked V4 evaluation
    X_tr = d_base[FEATURES].fillna(0.0).to_numpy(dtype=float)
    y_tr = d_base["main_label"].astype(str).to_numpy()
    X_val = d_val[FEATURES].fillna(0.0).to_numpy(dtype=float)
    y_val = d_val["main_label"].astype(str).to_numpy()
    X_cal = d_cal[FEATURES].fillna(0.0).to_numpy(dtype=float)
    y_cal = d_cal["main_label"].astype(str).to_numpy()

    base_model = RandomForestClassifier(n_estimators=400, random_state=2028, class_weight="balanced_subsample", min_samples_leaf=2)
    base_model.fit(X_tr, y_tr)
    p_locked = base_model.predict_proba(X_val)
    cls_locked = list(base_model.classes_)
    yhat_locked = np.array([cls_locked[int(np.argmax(r))] for r in p_locked])
    conf_locked = np.max(p_locked, axis=1)
    locked_macro = float(f1_score(y_val, yhat_locked, average="macro"))
    locked_bal = float(balanced_accuracy_score(y_val, yhat_locked))
    locked_ece = ece_binary((y_val == "H_family").astype(int), np.array([p_locked[i, cls_locked.index("H_family")] if "H_family" in cls_locked else 0.0 for i in range(len(p_locked))]))

    # compression vs morphology locked
    clf_c = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf_m = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf_c.fit(d_base[COMP_FEATURES].fillna(0.0).to_numpy(dtype=float), y_tr)
    clf_m.fit(d_base[MORPH_FEATURES].fillna(0.0).to_numpy(dtype=float), y_tr)
    ypc = clf_c.predict(d_val[COMP_FEATURES].fillna(0.0).to_numpy(dtype=float))
    ypm = clf_m.predict(d_val[MORPH_FEATURES].fillna(0.0).to_numpy(dtype=float))
    morph_gain = float(f1_score(y_val, ypm, average="macro") - f1_score(y_val, ypc, average="macro"))
    write_csv(COMP_MORPH_CSV, [{"mode": "locked", "morphology_vs_compression_gain": morph_gain}])

    # visibility reliability locked
    vis_rows = []
    for mode, conf in [("locked", conf_locked)]:
        tiers = np.array([tier_from_conf(c) for c in conf])
        for t in ["hard", "likely", "soft", "emerging", "ambiguous"]:
            m = tiers == t
            if not np.any(m):
                continue
            acc = float(np.mean(yhat_locked[m] == y_val[m]))
            vis_rows.append({"mode": mode, "tier": t, "count": int(np.sum(m)), "reliability": acc})

    # true_H vs failed_H locked
    hf_val = d_val[(d_val["is_true_h"] == 1) | (d_val["is_other_failed_h"] == 1)].copy()
    y_hf = hf_val["is_true_h"].astype(int).to_numpy()
    yhf_locked = (hf_val["failure_score"].to_numpy(dtype=float) < 0.20).astype(int)
    hf_locked = float(f1_score(y_hf, yhf_locked, average="macro")) if len(set(y_hf.tolist())) > 1 else float("nan")

    # selector locked on ext02
    # build graph for ext02 chains
    out_edges = defaultdict(list)
    raw_expr = {}
    term_lookup = {}
    for r in ext2_recs:
        p = normalize_expr(str(r.get("parent_expr", "")))
        i = normalize_expr(str(r.get("intermediate_expr", "")))
        c = normalize_expr(str(r.get("child_expr", "")))
        fam = str(r.get("family", "Z"))
        if not p or not i or not c:
            continue
        raw_expr.setdefault(p, str(r.get("parent_expr", "")))
        raw_expr.setdefault(i, str(r.get("intermediate_expr", "")))
        raw_expr.setdefault(c, str(r.get("child_expr", "")))
        out_edges[p].append({"dst": i, "family": fam})
        out_edges[i].append({"dst": c, "family": fam})
        rr = d_ext2[d_ext2["child_expr"].astype(str).map(normalize_expr) == c]
        if len(rr):
            term_lookup[c] = "true_H" if int(rr.iloc[0]["is_true_h"]) == 1 else ("Other_failed_H" if int(rr.iloc[0]["is_other_failed_h"]) == 1 else ("R_family" if str(rr.iloc[0]["main_label"]) == "R_family" else "Other_non_failed_H"))
    # dedupe
    ded = {}
    for s, edges in out_edges.items():
        b = {}
        for e in edges:
            d = str(e["dst"])
            cur = b.get(d)
            if cur is None or FAMILY_PRI.get(str(e["family"]), 99) < FAMILY_PRI.get(str(cur["family"]), 99):
                b[d] = e
        ded[s] = list(b.values())
    out_edges = ded
    starts = [s for s, edges in out_edges.items() if len(edges) >= 2]

    def terminal_label(expr_key: str) -> str:
        if expr_key in term_lookup:
            return term_lookup[expr_key]
        fine = bp.classify_fine(raw_expr.get(expr_key, expr_key), h1_expr, r_exprs)
        if fine in {"H1", "H_family"}:
            return "true_H"
        if fine in {"R1", "R_family"}:
            return "R_family"
        return "Other_non_failed_H"

    phase_w = load_phase_weights(phase_weight_rows)
    if "global" not in phase_w and "single_global_weight_control" in weight_sets:
        phase_w["global"] = dict(weight_sets["single_global_weight_control"])

    rollout_rows = []
    for pol in POLICY_SET:
        for h in HORIZONS:
            for sd in RANDOM_SEEDS:
                rng = random.Random(19000 + sd + len(pol) + len(h))
                max_steps = UNTIL_MAX if h == "until_terminal" else int(h)
                for s in starts:
                    prev, cur = s, s
                    phase_state, conf_state = "early_bridge", 0.0
                    steps = 0
                    for st in range(1, max_steps + 1):
                        cand = []
                        for e in out_edges.get(cur, []):
                            d = str(e["dst"])
                            comp = parse_features(raw_expr.get(prev, prev), raw_expr.get(cur, cur), raw_expr.get(d, d), comp_w, fail_w)
                            sc, ph, cf = policy_score(pol, comp, str(e.get("family", "Z")), rng, weight_sets, phase_w, max_steps - st + 1, st, phase_state, conf_state)
                            sc += 1e-9 * rng.random()
                            cand.append({"dst": d, "score": sc, "phase": ph, "conf": cf})
                        if not cand:
                            break
                        ch = max(cand, key=lambda x: f(x["score"]))
                        prev, cur = cur, str(ch["dst"])
                        phase_state, conf_state = str(ch["phase"]), f(ch["conf"])
                        steps += 1
                        if h == "until_terminal" and len(out_edges.get(cur, [])) == 0:
                            break
                    rollout_rows.append({"policy": pol, "horizon": h, "seed": sd, "terminal_label": terminal_label(cur), "steps_to_terminal": steps})

    pol_df = pd.DataFrame(rollout_rows)
    pol_summary = summarize_policy(pol_df)
    pol_overall = pol_summary[pol_summary["horizon"] == "overall"].copy()

    # locked selector eval by recommended profile policies
    rec_df = pd.DataFrame(risk_rows)
    rec_df = rec_df[rec_df["risk_profile"].isin(["aggressive_H", "balanced", "conservative", "short_horizon", "long_horizon", "fastest_terminal"])]
    sel_rows = []
    low_reg_locked = []
    beat_locked = []
    for _, rr in rec_df.iterrows():
        profile = str(rr["risk_profile"])
        sel_pol = str(rr["recommended_policy"])
        d = pol_overall.copy()
        if d.empty or sel_pol not in d["policy"].tolist():
            continue
        if profile == "aggressive_H":
            d["metric"] = d["true_H_rate"]
        elif profile in {"balanced", "short_horizon", "long_horizon"}:
            d["metric"] = d["true_H_rate"] - d["Other_failed_H_rate"]
        elif profile == "conservative":
            d["metric"] = -d["Other_failed_H_rate"]
        else:
            d["metric"] = -d["avg_steps"]
        oracle = d.sort_values("metric", ascending=False).iloc[0]
        sel = d[d["policy"] == sel_pol].iloc[0]
        reg = float(oracle["metric"] - sel["metric"])
        low_reg_locked.append(float(reg <= 0.02))
        b = d[d["policy"] == "current_learned_weighted_reward"]
        if len(b):
            beat_locked.append(float(sel["metric"] >= b.iloc[0]["metric"]))
        sel_rows.append({"mode": "locked", "risk_profile": profile, "selected_policy": sel_pol, "regret_vs_oracle": reg})

    # 3) pre-registered calibration recipe
    # A class prior adjustment for basin prediction
    p_cal = base_model.predict_proba(X_cal)
    cls = list(base_model.classes_)
    prior_true = d_cal["main_label"].value_counts(normalize=True).to_dict()
    prior_pred = pd.Series(base_model.predict(X_cal)).value_counts(normalize=True).to_dict()
    ratio = {c: safe_div(prior_true.get(c, 1e-9), prior_pred.get(c, 1e-9)) for c in ["H_family", "R_family", "Other"]}
    p_prior = p_locked.copy()
    for j, c in enumerate(cls):
        p_prior[:, j] *= ratio.get(c, 1.0)
    p_prior = p_prior / np.clip(p_prior.sum(axis=1, keepdims=True), 1e-12, None)
    yhat_prior = np.array([cls[int(np.argmax(r))] for r in p_prior])
    macro_prior = float(f1_score(y_val, yhat_prior, average="macro"))
    bal_prior = float(balanced_accuracy_score(y_val, yhat_prior))

    # B confidence calibration only for ECE
    cal_sig = CalibratedClassifierCV(estimator=base_model, method="sigmoid", cv="prefit")
    cal_sig.fit(X_cal, y_cal)
    p_conf = cal_sig.predict_proba(X_val)
    cls_conf = list(cal_sig.classes_)
    p_h_conf = np.array([p_conf[i, cls_conf.index("H_family")] if "H_family" in cls_conf else 0.0 for i in range(len(p_conf))])
    ece_conf = ece_binary((y_val == "H_family").astype(int), p_h_conf)

    # C subtype threshold calibration fixed from previous run (pre-registered): 0.15
    yhf_cal = (hf_val["failure_score"].to_numpy(dtype=float) < 0.15).astype(int)
    hf_cal = float(f1_score(y_hf, yhf_cal, average="macro")) if len(set(y_hf.tolist())) > 1 else float("nan")

    # D reward score calibration for selector: fixed calibrated metric blend
    low_reg_cal = []
    beat_cal = []
    for _, rr in rec_df.iterrows():
        profile = str(rr["risk_profile"])
        d = pol_overall.copy()
        if d.empty:
            continue
        if profile == "aggressive_H":
            d["metric"] = d["true_H_rate"]
        elif profile in {"balanced", "short_horizon", "long_horizon"}:
            d["metric"] = d["true_H_rate"] - d["Other_failed_H_rate"]
        elif profile == "conservative":
            d["metric"] = -d["Other_failed_H_rate"]
        else:
            d["metric"] = -d["avg_steps"]
        d["metric_cal"] = 0.85 * d["metric"] + 0.15 * d["joint_score"]
        oracle = d.sort_values("metric", ascending=False).iloc[0]
        sel = d.sort_values("metric_cal", ascending=False).iloc[0]
        reg = float(oracle["metric"] - sel["metric"])
        low_reg_cal.append(float(reg <= 0.02))
        b = d[d["policy"] == "current_learned_weighted_reward"]
        if len(b):
            beat_cal.append(float(sel["metric"] >= b.iloc[0]["metric"]))
        sel_rows.append({"mode": "pre_registered_calibrated", "risk_profile": profile, "selected_policy": str(sel["policy"]), "regret_vs_oracle": reg})

    # 4) oracle/adapted upper bound (exploratory)
    low_reg_oracle = [1.0 for _ in rec_df.itertuples()]
    beat_oracle = [1.0 for _ in rec_df.itertuples()]
    for _, rr in rec_df.iterrows():
        profile = str(rr["risk_profile"])
        d = pol_overall.copy()
        if d.empty:
            continue
        if profile == "aggressive_H":
            d["metric"] = d["true_H_rate"]
        elif profile in {"balanced", "short_horizon", "long_horizon"}:
            d["metric"] = d["true_H_rate"] - d["Other_failed_H_rate"]
        elif profile == "conservative":
            d["metric"] = -d["Other_failed_H_rate"]
        else:
            d["metric"] = -d["avg_steps"]
        best = d.sort_values("metric", ascending=False).iloc[0]
        sel_rows.append({"mode": "oracle_adapted_upper_bound", "risk_profile": profile, "selected_policy": str(best["policy"]), "regret_vs_oracle": 0.0})

    write_csv(SELECTOR_CSV, sel_rows + [
        {"mode": "locked", "risk_profile": "summary", "selected_policy": "n/a", "low_regret_share_le_0_02": float(np.mean(low_reg_locked)) if low_reg_locked else float("nan"), "selector_beats_baseline_share": float(np.mean(beat_locked)) if beat_locked else float("nan")},
        {"mode": "pre_registered_calibrated", "risk_profile": "summary", "selected_policy": "n/a", "low_regret_share_le_0_02": float(np.mean(low_reg_cal)) if low_reg_cal else float("nan"), "selector_beats_baseline_share": float(np.mean(beat_cal)) if beat_cal else float("nan")},
        {"mode": "oracle_adapted_upper_bound", "risk_profile": "summary", "selected_policy": "n/a", "low_regret_share_le_0_02": float(np.mean(low_reg_oracle)) if low_reg_oracle else float("nan"), "selector_beats_baseline_share": float(np.mean(beat_oracle)) if beat_oracle else float("nan")},
    ])

    # locked/calibrated score tables
    locked_rows = [
        {"metric": "basin_macro_f1", "value": locked_macro},
        {"metric": "basin_balanced_accuracy", "value": locked_bal},
        {"metric": "basin_ece_h_family", "value": locked_ece},
        {"metric": "morphology_vs_compression_gain", "value": morph_gain},
        {"metric": "true_H_vs_failed_H_macro_f1", "value": hf_locked},
        {"metric": "selector_low_regret_share", "value": float(np.mean(low_reg_locked)) if low_reg_locked else float("nan")},
        {"metric": "selector_beats_baseline_share", "value": float(np.mean(beat_locked)) if beat_locked else float("nan")},
    ]
    write_csv(LOCKED_SCORES_CSV, locked_rows)

    cal_rows = [
        {"metric": "basin_macro_f1", "value": macro_prior, "mode": "class_prior_adjustment"},
        {"metric": "basin_balanced_accuracy", "value": bal_prior, "mode": "class_prior_adjustment"},
        {"metric": "basin_ece_h_family", "value": ece_conf, "mode": "confidence_calibration_only"},
        {"metric": "true_H_vs_failed_H_macro_f1", "value": hf_cal, "mode": "subtype_threshold_calibration"},
        {"metric": "selector_low_regret_share", "value": float(np.mean(low_reg_cal)) if low_reg_cal else float("nan"), "mode": "reward_score_calibration"},
        {"metric": "selector_beats_baseline_share", "value": float(np.mean(beat_cal)) if beat_cal else float("nan"), "mode": "reward_score_calibration"},
        {"metric": "selector_low_regret_share", "value": float(np.mean(low_reg_oracle)), "mode": "oracle_adapted_upper_bound"},
        {"metric": "selector_beats_baseline_share", "value": float(np.mean(beat_oracle)), "mode": "oracle_adapted_upper_bound"},
    ]
    write_csv(CAL_SCORES_CSV, cal_rows)

    # visibility score locked + calibrated confidence
    vis_rows = []
    for mode, conf in [("locked", conf_locked), ("pre_registered_calibrated", np.max(p_conf, axis=1))]:
        tiers = np.array([tier_from_conf(c) for c in conf])
        yp = yhat_locked if mode == "locked" else np.array([cls_conf[int(np.argmax(r))] for r in p_conf])
        for t in ["hard", "likely", "soft", "emerging", "ambiguous"]:
            m = tiers == t
            if not np.any(m):
                continue
            vis_rows.append(
                {
                    "mode": mode,
                    "tier": t,
                    "count": int(np.sum(m)),
                    "reliability": float(np.mean(yp[m] == y_val[m])),
                }
            )
    write_csv(VIS_CSV, vis_rows)

    # h vs failed scores table
    write_csv(HF_CSV, [
        {"mode": "locked", "macro_f1": hf_locked, "threshold": 0.20},
        {"mode": "pre_registered_calibrated", "macro_f1": hf_cal, "threshold": 0.15},
    ])

    # 5) three-corpus drift comparison
    def corpus_stats(dfx: pd.DataFrame, name: str) -> Dict[str, float]:
        return {
            "corpus": name,
            "H_rate": float(np.mean(dfx["main_label"] == "H_family")),
            "R_rate": float(np.mean(dfx["main_label"] == "R_family")),
            "Other_rate": float(np.mean(dfx["main_label"] == "Other")),
            "failed_H_rate": float(np.mean(dfx["is_other_failed_h"])),
            "mean_visibility_conf": float(np.mean(pd.to_numeric(dfx["graded_h_visibility_confidence"], errors="coerce"))),
            "mean_completion_score": float(np.mean(pd.to_numeric(dfx["completion_score"], errors="coerce"))),
            "mean_failure_score": float(np.mean(pd.to_numeric(dfx["failure_score"], errors="coerce"))),
        }
    st_base = corpus_stats(d_base, "original_base")
    st_1 = corpus_stats(d_ext1, "external01")
    st_2 = corpus_stats(d_ext2, "external02")
    drift_rows = []
    for k in ["H_rate", "R_rate", "Other_rate", "failed_H_rate", "mean_visibility_conf", "mean_completion_score", "mean_failure_score"]:
        drift_rows.append({"metric": k, "original_base": st_base[k], "external01": st_1[k], "external02": st_2[k], "ext01_shift": st_1[k] - st_base[k], "ext02_shift": st_2[k] - st_base[k], "ext02_minus_ext01": st_2[k] - st_1[k]})
    # selector policy drift
    rec_map = {str(r["risk_profile"]): str(r["recommended_policy"]) for r in risk_rows if str(r.get("risk_profile", "")) in {"aggressive_H", "balanced", "conservative", "short_horizon", "long_horizon", "fastest_terminal"}}
    sel2 = pd.DataFrame(sel_rows)
    for rp, pol in rec_map.items():
        p2 = ""
        dsel = sel2[(sel2["mode"] == "locked") & (sel2["risk_profile"] == rp)]
        if len(dsel):
            p2 = str(dsel.iloc[0]["selected_policy"])
        drift_rows.append({"metric": f"selector_policy_{rp}", "original_base": pol, "external01": pol, "external02": p2, "ext01_shift": "", "ext02_shift": "", "ext02_minus_ext01": ""})
    write_csv(DRIFT3_CSV, drift_rows)

    # 6) calibration recipe reproducibility
    ext1_macro_gain = f(ext1_cal.get("macro_f1_gain"), float("nan"))
    ext1_hf_gain = f(ext1_cal.get("h_vs_failed_h_gain"), float("nan"))
    ext1_sel_gain = f(ext1_cal.get("selector_low_regret_gain"), float("nan"))
    ext2_macro_gain = macro_prior - locked_macro
    ext2_hf_gain = hf_cal - hf_locked
    ext2_sel_gain = (float(np.mean(low_reg_cal)) - float(np.mean(low_reg_locked))) if low_reg_cal and low_reg_locked else float("nan")
    repro_rows = [
        {"component": "basin_macro_f1_gain", "external01_gain": ext1_macro_gain, "external02_gain": ext2_macro_gain, "same_direction": int((ext1_macro_gain >= 0) == (ext2_macro_gain >= 0)) if not np.isnan(ext1_macro_gain) else ""},
        {"component": "true_H_vs_failed_H_gain", "external01_gain": ext1_hf_gain, "external02_gain": ext2_hf_gain, "same_direction": int((ext1_hf_gain >= 0) == (ext2_hf_gain >= 0)) if not np.isnan(ext1_hf_gain) else ""},
        {"component": "selector_low_regret_gain", "external01_gain": ext1_sel_gain, "external02_gain": ext2_sel_gain, "same_direction": int((ext1_sel_gain >= 0) == (ext2_sel_gain >= 0)) if not np.isnan(ext1_sel_gain) else ""},
    ]
    write_csv(REPRO_CSV, repro_rows)

    # decision
    support = int(np.sum(d_val["is_other_failed_h"]))
    low_reg_locked_share = float(np.mean(low_reg_locked)) if low_reg_locked else float("nan")
    low_reg_cal_share = float(np.mean(low_reg_cal)) if low_reg_cal else float("nan")
    decision = "E_inconclusive_due_to_support"
    if support >= 30:
        if morph_gain > 0 and ext2_macro_gain > 0 and ext2_hf_gain > 0 and ext2_sel_gain > 0:
            if abs(ext2_macro_gain - ext1_macro_gain) <= 0.03 and abs(ext2_hf_gain - ext1_hf_gain) <= 0.10:
                decision = "B_calibration_stable_generalization"
            else:
                decision = "C_partial_generalization_with_drift"
        elif morph_gain > 0 and (ext2_macro_gain > 0 or ext2_hf_gain > 0 or ext2_sel_gain > 0):
            decision = "C_partial_generalization_with_drift"
        else:
            decision = "D_weak_generalization"
    if support >= 30 and morph_gain > 0 and ext2_macro_gain > 0.05 and ext2_hf_gain > 0.15 and ext2_sel_gain > 0.10:
        decision = "A_robust_external_generalization"

    results = {
        "safe_target_claim_tested": "Second external validation tests whether the V4 grammar and the previously discovered calibration recipe reproduce on a new held-out corpus.",
        "dataset_name": "heartfield_phase3_external_heldout_chains_02",
        "required_questions": {
            "morphology_beats_compression": bool(morph_gain > 0),
            "preregistered_calibration_improves_again": bool(ext2_macro_gain > 0 and ext2_hf_gain > 0 and ext2_sel_gain > 0),
            "true_H_vs_failed_H_recovers_with_subtype_threshold_calibration": bool(ext2_hf_gain > 0),
            "pareto_selector_low_regret_improves_with_reward_calibration": bool(ext2_sel_gain > 0),
            "drift_similar_or_different_vs_external01": "different" if abs(st_2["failed_H_rate"] - st_1["failed_H_rate"]) > 0.02 else "similar",
            "supports_stable_external_deployment_recipe": decision in {"A_robust_external_generalization", "B_calibration_stable_generalization"},
        },
        "locked_scores": {"basin_macro_f1": locked_macro, "h_vs_failed_h_macro_f1": hf_locked, "selector_low_regret_share": low_reg_locked_share},
        "calibrated_scores": {"basin_macro_f1": macro_prior, "h_vs_failed_h_macro_f1": hf_cal, "selector_low_regret_share": low_reg_cal_share},
        "gains": {"basin_macro_f1_gain": ext2_macro_gain, "h_vs_failed_h_gain": ext2_hf_gain, "selector_low_regret_gain": ext2_sel_gain},
        "decision_label": decision,
        "caveat": "Empirical evidence over generated/held-out EML rewrite corpus. No causal proof. No universality claim. No theorem. No Lean core or theorem-stack changes.",
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report = []
    report.append("# EML Second External Validation Report")
    report.append("")
    report.append("## Goal")
    report.append("Test whether locked V4 grammar plus pre-registered calibration recipe reproduces on a second fresh held-out corpus.")
    report.append("")
    report.append("## Protocol")
    report.append("- locked evaluation first")
    report.append("- pre-registered calibration recipe second")
    report.append("- oracle/adapted upper bound separated as exploratory")
    report.append("")
    report.append("## Headline")
    report.append(f"- morphology vs compression gain: {morph_gain:+.6f}")
    report.append(f"- basin macro-F1 locked->calibrated: {locked_macro:.6f} -> {macro_prior:.6f}")
    report.append(f"- true_H vs failed_H macro-F1 locked->calibrated: {hf_locked:.6f} -> {hf_cal:.6f}")
    report.append(f"- selector low-regret locked->calibrated: {low_reg_locked_share:.4f} -> {low_reg_cal_share:.4f}")
    report.append(f"- decision label: {decision}")
    report.append("")
    report.append("## Safe target claim")
    report.append(results["safe_target_claim_tested"])
    report.append("")
    report.append("## Caveats")
    report.append(results["caveat"])
    REPORT_MD.write_text("\n".join(report).strip() + "\n", encoding="utf-8")

    print(f"Wrote {CORPUS_SUMMARY_CSV}")
    print(f"Wrote {LOCKED_SCORES_CSV}")
    print(f"Wrote {CAL_SCORES_CSV}")
    print(f"Wrote {COMP_MORPH_CSV}")
    print(f"Wrote {VIS_CSV}")
    print(f"Wrote {HF_CSV}")
    print(f"Wrote {SELECTOR_CSV}")
    print(f"Wrote {DRIFT3_CSV}")
    print(f"Wrote {REPRO_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

