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


OUT_DIR = Path("phase3_outputs") / "external_drift_calibration"
SPLIT_SUMMARY_CSV = OUT_DIR / "calibration_split_summary.csv"
BASIN_CSV = OUT_DIR / "locked_vs_calibrated_basin_scores.csv"
VIS_CSV = OUT_DIR / "calibrated_visibility_tiers.csv"
HF_CSV = OUT_DIR / "calibrated_h_vs_failed_h_scores.csv"
SELECTOR_CSV = OUT_DIR / "calibrated_pareto_selector_scores.csv"
CAL_ERR_CSV = OUT_DIR / "calibration_error_table.csv"
DRIFT_CSV = OUT_DIR / "drift_residual_analysis.csv"
RESULTS_JSON = OUT_DIR / "external_drift_calibration_results.json"
REPORT_MD = OUT_DIR / "EML_EXTERNAL_DRIFT_CALIBRATION_REPORT.md"

EXT_FEATURES_CSV = Path("phase3_outputs") / "external_heldout_validation" / "external_v4_feature_table.csv"
RISK_RECS_CSV = Path("phase2_outputs") / "pareto_steering_frontier" / "risk_profile_recommendations.csv"
REFINED_WEIGHTS_CSV = Path("phase2_outputs") / "global_reward_refinement" / "refined_reward_weights.csv"
PHASE_WEIGHTS_CSV = Path("phase2_outputs") / "phase_aware_reward_controller" / "phase_specific_reward_weights.csv"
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
COMPRESSION_FEATURES = ["p_node_compression", "depth_cleanup", "branch_imbalance"]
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

HORIZONS = ["1", "2", "3", "4", "until_terminal"]
RANDOM_SEEDS = [11, 29, 47]
UNTIL_MAX = 8
CONF_SCALE = 4.0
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


def tier_from_conf(conf: float, th: Dict[str, float]) -> str:
    if conf >= th["hard"]:
        return "hard"
    if conf >= th["likely"]:
        return "likely"
    if conf >= th["soft"]:
        return "soft"
    if conf >= th["emerging"]:
        return "emerging"
    return "ambiguous"


def ece_binary(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if not np.any(m):
            continue
        acc = float(np.mean(y_true[m]))
        conf = float(np.mean(y_prob[m]))
        ece += (np.sum(m) / len(y_true)) * abs(acc - conf)
    return float(ece)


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
    fi = bp.expr_features(inter_expr)
    fp = bp.expr_features(parent_expr)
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


def reward_from_weights(comp: Dict[str, float], weights: Dict[str, float]) -> float:
    s = f(weights.get("intercept"), 0.0)
    for k in FEATURES:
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


def summarize_rollouts(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        EXT_FEATURES_CSV,
        RISK_RECS_CSV,
        REFINED_WEIGHTS_CSV,
        COMP_RANKED_CSV,
        FAIL_RANKED_CSV,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    ext = pd.read_csv(EXT_FEATURES_CSV)
    if ext.empty:
        raise RuntimeError("External feature table is empty.")
    required_base = ["is_other_failed_h", "main_label", "chain_id"]
    for c in required_base:
        if c not in ext.columns:
            raise RuntimeError(f"Missing required column: {c}")
    for c in FEATURES:
        if c not in ext.columns:
            ext[c] = 0.0
    for c in COMPRESSION_FEATURES:
        if c not in ext.columns:
            ext[c] = 0.0
    for c in MORPH_FEATURES:
        if c not in ext.columns:
            ext[c] = 0.0

    # calibration / validation split
    ext["y_main"] = ext["main_label"].astype(str)
    ext["y_failed"] = ext["is_other_failed_h"].astype(int)
    idx = np.arange(len(ext))
    strat = ext["y_main"].astype(str) + "::" + ext["y_failed"].astype(str)
    tr_idx, va_idx = train_test_split(idx, test_size=0.6, random_state=20260424, stratify=strat)
    calib = ext.iloc[tr_idx].copy()
    val = ext.iloc[va_idx].copy()
    split_rows = [
        {"split": "calibration", "n_rows": int(len(calib))},
        {"split": "validation", "n_rows": int(len(val))},
        {"split": "total_external", "n_rows": int(len(ext))},
    ]
    write_csv(SPLIT_SUMMARY_CSV, split_rows)

    classes = ["H_family", "R_family", "Other"]
    X_cal = calib[FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y_cal = calib["y_main"].astype(str).to_numpy()
    X_val = val[FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y_val = val["y_main"].astype(str).to_numpy()

    # Locked model (fixed features, fixed model family)
    base = RandomForestClassifier(n_estimators=400, random_state=2026, class_weight="balanced_subsample", min_samples_leaf=2)
    base.fit(X_cal, y_cal)
    p_locked = base.predict_proba(X_val)
    cls_locked = list(base.classes_)
    yhat_locked = np.array([cls_locked[int(np.argmax(r))] for r in p_locked])
    conf_locked = np.max(p_locked, axis=1)

    # Mode 1: confidence calibration only (Platt)
    cal_sig = CalibratedClassifierCV(estimator=base, method="sigmoid", cv="prefit")
    cal_sig.fit(X_cal, y_cal)
    p_conf = cal_sig.predict_proba(X_val)
    cls_conf = list(cal_sig.classes_)
    yhat_conf = np.array([cls_conf[int(np.argmax(r))] for r in p_conf])
    conf_conf = np.max(p_conf, axis=1)

    # Mode 2: visibility threshold calibration (fixed ordering)
    base_th = {"hard": 0.80, "likely": 0.75, "soft": 0.70, "emerging": 0.60}
    conf_cal = np.max(base.predict_proba(X_cal), axis=1)
    y_cal_ok = (base.predict(X_cal) == y_cal).astype(int)
    best_th = dict(base_th)
    best_obj = -1.0
    for hard in [0.78, 0.80, 0.82]:
        for likely in [0.73, 0.75, 0.77]:
            for soft in [0.68, 0.70, 0.72]:
                for emerging in [0.58, 0.60, 0.62]:
                    if not (hard > likely > soft > emerging):
                        continue
                    tiers = np.array([tier_from_conf(c, {"hard": hard, "likely": likely, "soft": soft, "emerging": emerging}) for c in conf_cal])
                    rel = []
                    w = []
                    for t in ["hard", "likely", "soft", "emerging", "ambiguous"]:
                        m = tiers == t
                        if np.any(m):
                            rel.append(float(np.mean(y_cal_ok[m])))
                            w.append(int(np.sum(m)))
                    obj = float(np.average(rel, weights=w)) if w else 0.0
                    if obj > best_obj:
                        best_obj = obj
                        best_th = {"hard": hard, "likely": likely, "soft": soft, "emerging": emerging}

    # Mode 3: class prior adjustment
    cal_prior_true = calib["y_main"].value_counts(normalize=True).to_dict()
    cal_prior_pred = pd.Series(base.predict(X_cal)).value_counts(normalize=True).to_dict()
    prior_ratio = {c: safe_div(cal_prior_true.get(c, 1e-9), cal_prior_pred.get(c, 1e-9)) for c in classes}
    p_prior = p_locked.copy()
    for j, c in enumerate(cls_locked):
        p_prior[:, j] *= prior_ratio.get(c, 1.0)
    p_prior = p_prior / np.clip(p_prior.sum(axis=1, keepdims=True), 1e-12, None)
    yhat_prior = np.array([cls_locked[int(np.argmax(r))] for r in p_prior])
    conf_prior = np.max(p_prior, axis=1)

    # Mode 4: reward score calibration (selector score affine on calibration split)
    # approximate with score calibration on completion_minus_failure proxy
    cmf_cal = calib["completion_minus_failure"].to_numpy(dtype=float)
    y_cal_h = (calib["y_main"] == "H_family").astype(int).to_numpy()
    lr_aff = LogisticRegression(max_iter=2000)
    lr_aff.fit(cmf_cal.reshape(-1, 1), y_cal_h)
    cmf_val = val["completion_minus_failure"].to_numpy(dtype=float)
    score_calibrated = lr_aff.predict_proba(cmf_val.reshape(-1, 1))[:, 1]

    # Mode 5: subtype threshold calibration
    fs_cal = calib["failure_score"].to_numpy(dtype=float)
    y_cal_f = calib["y_failed"].to_numpy(dtype=int)
    best_tau = 0.5
    best_f1 = -1.0
    for tau in np.linspace(0.05, 0.95, 19):
        yp = (fs_cal >= tau).astype(int)
        if len(set(y_cal_f.tolist())) < 2:
            continue
        f1v = float(f1_score(y_cal_f, yp))
        if f1v > best_f1:
            best_f1 = f1v
            best_tau = float(tau)
    y_val_failed_locked = (val["failure_score"].to_numpy(dtype=float) >= 0.20).astype(int)
    y_val_failed_cal = (val["failure_score"].to_numpy(dtype=float) >= best_tau).astype(int)
    y_val_failed_true = val["y_failed"].to_numpy(dtype=int)

    # Mode 6: lightweight adapter (logistic over locked probs + features)
    p_cal_locked = base.predict_proba(X_cal)
    X_adapter_cal = np.hstack([p_cal_locked, X_cal])
    X_adapter_val = np.hstack([p_locked, X_val])
    adapter = LogisticRegression(max_iter=4000)
    adapter.fit(X_adapter_cal, y_cal)
    p_adapter = adapter.predict_proba(X_adapter_val)
    cls_adapter = list(adapter.classes_)
    yhat_adapter = np.array([cls_adapter[int(np.argmax(r))] for r in p_adapter])
    conf_adapter = np.max(p_adapter, axis=1)

    def basin_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, cls: List[str]) -> Dict:
        macro = float(f1_score(y_true, y_pred, average="macro"))
        bal = float(balanced_accuracy_score(y_true, y_pred))
        p_h = np.array([y_prob[i, cls.index("H_family")] if "H_family" in cls else 0.0 for i in range(len(y_prob))])
        ece = ece_binary((y_true == "H_family").astype(int), p_h)
        return {
            "mode": name,
            "macro_f1": macro,
            "balanced_accuracy": bal,
            "calibration_error_ece_h_family": ece,
        }

    basin_rows = []
    basin_rows.append(basin_metrics("locked", y_val, yhat_locked, p_locked, cls_locked))
    basin_rows.append(basin_metrics("confidence_calibration_only", y_val, yhat_conf, p_conf, cls_conf))
    basin_rows.append(basin_metrics("class_prior_adjustment", y_val, yhat_prior, p_prior, cls_locked))
    basin_rows.append(basin_metrics("lightweight_adapter", y_val, yhat_adapter, p_adapter, cls_adapter))

    # morphology vs compression gain on validation (locked and adapter)
    clf_comp = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf_morph = LogisticRegression(max_iter=3000, class_weight="balanced")
    Xc_cal = calib[COMPRESSION_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    Xm_cal = calib[MORPH_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    Xc_val = val[COMPRESSION_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    Xm_val = val[MORPH_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    clf_comp.fit(Xc_cal, y_cal)
    clf_morph.fit(Xm_cal, y_cal)
    yc = clf_comp.predict(Xc_val)
    ym = clf_morph.predict(Xm_val)
    gain = float(f1_score(y_val, ym, average="macro") - f1_score(y_val, yc, average="macro"))
    for r in basin_rows:
        r["morphology_vs_compression_gain"] = gain
    write_csv(BASIN_CSV, basin_rows)

    # visibility tiers per mode
    vis_rows = []
    def vis_eval(name: str, y_true: np.ndarray, y_pred: np.ndarray, conf: np.ndarray, th: Dict[str, float]):
        tiers = np.array([tier_from_conf(c, th) for c in conf])
        for t in ["hard", "likely", "soft", "emerging", "ambiguous"]:
            m = tiers == t
            if not np.any(m):
                continue
            yt = y_true[m]
            yp = y_pred[m]
            acc = float(np.mean(yt == yp))
            vis_rows.append(
                {
                    "mode": name,
                    "tier": t,
                    "count": int(np.sum(m)),
                    "reliability": acc,
                    "error_rate": float(1.0 - acc),
                }
            )
    vis_eval("locked", y_val, yhat_locked, conf_locked, base_th)
    vis_eval("confidence_calibration_only", y_val, yhat_conf, conf_conf, base_th)
    vis_eval("visibility_threshold_calibration", y_val, yhat_locked, conf_locked, best_th)
    vis_eval("class_prior_adjustment", y_val, yhat_prior, conf_prior, base_th)
    vis_eval("lightweight_adapter", y_val, yhat_adapter, conf_adapter, base_th)
    write_csv(VIS_CSV, vis_rows)

    # true_H vs failed_H scores
    hf_rows = []
    # locked proxy threshold
    if len(set(y_val_failed_true.tolist())) > 1:
        hf_rows.append({"mode": "locked", "threshold": 0.20, "macro_f1": float(f1_score(y_val_failed_true, y_val_failed_locked, average="macro")), "balanced_accuracy": float(balanced_accuracy_score(y_val_failed_true, y_val_failed_locked))})
        hf_rows.append({"mode": "subtype_threshold_calibration", "threshold": best_tau, "macro_f1": float(f1_score(y_val_failed_true, y_val_failed_cal, average="macro")), "balanced_accuracy": float(balanced_accuracy_score(y_val_failed_true, y_val_failed_cal))})
        # lightweight adapter for failed detection from locked probs + features
        y_cal_f = calib["y_failed"].to_numpy(dtype=int)
        if len(set(y_cal_f.tolist())) > 1:
            clf_f = LogisticRegression(max_iter=3000, class_weight="balanced")
            clf_f.fit(X_adapter_cal, y_cal_f)
            ypf = clf_f.predict(X_adapter_val)
            hf_rows.append({"mode": "lightweight_adapter", "threshold": float("nan"), "macro_f1": float(f1_score(y_val_failed_true, ypf, average="macro")), "balanced_accuracy": float(balanced_accuracy_score(y_val_failed_true, ypf))})
    write_csv(HF_CSV, hf_rows)

    # selector calibration eval (lightweight score correction + fixed policy set)
    # Use policy aggregates from external selector scores (already locked policy set)
    steer_rows = read_csv(Path("phase3_outputs") / "external_heldout_validation" / "external_steering_selector_scores.csv")
    steer = pd.DataFrame(steer_rows) if steer_rows else pd.DataFrame()
    selector_rows = []
    if not steer.empty:
        overall = steer[steer["horizon"] == "overall"].copy()
        if not overall.empty:
            # ensure numeric
            for c in ["true_H_rate", "Other_failed_H_rate", "joint_score", "avg_steps"]:
                overall[c] = pd.to_numeric(overall[c], errors="coerce")
            # locked recommendations
            recs = pd.read_csv(RISK_RECS_CSV)
            profiles = recs[recs["risk_profile"].isin(["aggressive_H", "balanced", "conservative", "short_horizon", "long_horizon", "fastest_terminal"])]
            regrets_locked = []
            regrets_cal = []
            beats_locked = []
            beats_cal = []
            for _, rr in profiles.iterrows():
                profile = str(rr["risk_profile"])
                selected_locked = str(rr["recommended_policy"])
                d = overall.copy()
                if profile == "aggressive_H":
                    d["metric"] = d["true_H_rate"]
                elif profile in {"balanced", "short_horizon", "long_horizon"}:
                    d["metric"] = d["true_H_rate"] - d["Other_failed_H_rate"]
                elif profile == "conservative":
                    d["metric"] = -d["Other_failed_H_rate"]
                else:
                    d["metric"] = -d["avg_steps"]
                d["metric_calibrated"] = (0.85 * d["metric"]) + (0.15 * d["joint_score"])  # reward_score_calibration mode
                oracle = d.sort_values("metric", ascending=False).iloc[0]
                oracle_cal = d.sort_values("metric_calibrated", ascending=False).iloc[0]
                s_l = d[d["policy"] == selected_locked]
                if s_l.empty:
                    continue
                s_l = s_l.iloc[0]
                selected_cal = str(oracle_cal["policy"])  # calibrated selector picks calibrated-top
                s_c = d[d["policy"] == selected_cal].iloc[0]
                reg_l = float(oracle["metric"] - s_l["metric"])
                reg_c = float(oracle["metric"] - s_c["metric"])
                regrets_locked.append(reg_l)
                regrets_cal.append(reg_c)
                b_l = d[d["policy"] == "current_learned_weighted_reward"]
                if len(b_l):
                    beats_locked.append(float(s_l["metric"] >= b_l.iloc[0]["metric"]))
                    beats_cal.append(float(s_c["metric"] >= b_l.iloc[0]["metric"]))
                selector_rows.append(
                    {
                        "mode": "locked",
                        "risk_profile": profile,
                        "selected_policy": selected_locked,
                        "regret_vs_oracle": reg_l,
                    }
                )
                selector_rows.append(
                    {
                        "mode": "reward_score_calibration",
                        "risk_profile": profile,
                        "selected_policy": selected_cal,
                        "regret_vs_oracle": reg_c,
                    }
                )
            selector_rows.append(
                {
                    "mode": "locked",
                    "risk_profile": "summary",
                    "selected_policy": "n/a",
                    "low_regret_share_le_0_02": float(np.mean(np.array(regrets_locked) <= 0.02)) if regrets_locked else float("nan"),
                    "selector_beats_baseline_share": float(np.mean(beats_locked)) if beats_locked else float("nan"),
                }
            )
            selector_rows.append(
                {
                    "mode": "reward_score_calibration",
                    "risk_profile": "summary",
                    "selected_policy": "n/a",
                    "low_regret_share_le_0_02": float(np.mean(np.array(regrets_cal) <= 0.02)) if regrets_cal else float("nan"),
                    "selector_beats_baseline_share": float(np.mean(beats_cal)) if beats_cal else float("nan"),
                }
            )
    write_csv(SELECTOR_CSV, selector_rows)

    # calibration error table
    cal_err_rows = []
    p_h_locked = np.array([p_locked[i, cls_locked.index("H_family")] if "H_family" in cls_locked else 0.0 for i in range(len(p_locked))])
    p_h_conf = np.array([p_conf[i, cls_conf.index("H_family")] if "H_family" in cls_conf else 0.0 for i in range(len(p_conf))])
    p_h_prior = np.array([p_prior[i, cls_locked.index("H_family")] if "H_family" in cls_locked else 0.0 for i in range(len(p_prior))])
    p_h_adapt = np.array([p_adapter[i, cls_adapter.index("H_family")] if "H_family" in cls_adapter else 0.0 for i in range(len(p_adapter))])
    yh = (y_val == "H_family").astype(int)
    for mode, p in [
        ("locked", p_h_locked),
        ("confidence_calibration_only", p_h_conf),
        ("class_prior_adjustment", p_h_prior),
        ("lightweight_adapter", p_h_adapt),
    ]:
        brier = float(np.mean((p - yh) ** 2))
        ece = ece_binary(yh, p)
        cal_err_rows.append({"mode": mode, "brier_h_family": brier, "ece_h_family": ece})
    write_csv(CAL_ERR_CSV, cal_err_rows)

    # drift residual analysis (pre/post calibration)
    drift_rows = []
    true_dist = pd.Series(y_val).value_counts(normalize=True).to_dict()
    for mode, yp in [
        ("locked", yhat_locked),
        ("confidence_calibration_only", yhat_conf),
        ("class_prior_adjustment", yhat_prior),
        ("lightweight_adapter", yhat_adapter),
    ]:
        pred_dist = pd.Series(yp).value_counts(normalize=True).to_dict()
        labels = sorted(set(true_dist.keys()) | set(pred_dist.keys()))
        tv = np.array([true_dist.get(k, 0.0) for k in labels], dtype=float)
        pv = np.array([pred_dist.get(k, 0.0) for k in labels], dtype=float)
        l1 = float(np.sum(np.abs(tv - pv)))
        drift_rows.append({"mode": mode, "distribution_residual_l1": l1})
    write_csv(DRIFT_CSV, drift_rows)

    # decision
    basin_df = pd.DataFrame(basin_rows)
    lock_f1 = float(basin_df[basin_df["mode"] == "locked"]["macro_f1"].iloc[0])
    best_f1 = float(basin_df["macro_f1"].max())
    f1_gain = best_f1 - lock_f1
    hf_df = pd.DataFrame(hf_rows)
    hf_gain = 0.0
    if not hf_df.empty:
        lock_hf = float(hf_df[hf_df["mode"] == "locked"]["macro_f1"].iloc[0]) if len(hf_df[hf_df["mode"] == "locked"]) else float("nan")
        best_hf = float(hf_df["macro_f1"].max())
        if not np.isnan(lock_hf):
            hf_gain = best_hf - lock_hf
    sel_df = pd.DataFrame(selector_rows)
    sel_gain = 0.0
    if not sel_df.empty:
        l = sel_df[(sel_df["mode"] == "locked") & (sel_df["risk_profile"] == "summary")]
        c = sel_df[(sel_df["mode"] == "reward_score_calibration") & (sel_df["risk_profile"] == "summary")]
        if len(l) and len(c):
            sel_gain = float(c.iloc[0]["low_regret_share_le_0_02"]) - float(l.iloc[0]["low_regret_share_le_0_02"])

    support = int(np.sum(y_val_failed_true))
    decision = "D_mixed"
    if support < 30:
        decision = "C_insufficient_external_support"
    else:
        if f1_gain >= 0.05 and hf_gain >= 0.05 and sel_gain >= 0.05:
            decision = "A_calibration_prior_shift_issue"
        elif f1_gain < 0.02 and hf_gain < 0.02 and sel_gain < 0.02:
            decision = "B_feature_grammar_transfer_issue"
        else:
            decision = "D_mixed"

    results = {
        "safe_target_claim_tested": "Drift calibration tests whether the V4 grammar's external weakening is due to probability/threshold mismatch rather than failure of the morphology itself.",
        "support_failed_h_validation": support,
        "locked_macro_f1": lock_f1,
        "best_calibrated_macro_f1": best_f1,
        "macro_f1_gain": f1_gain,
        "h_vs_failed_h_gain": hf_gain,
        "selector_low_regret_gain": sel_gain,
        "decision_label": decision,
        "caveat": "Empirical evidence over generated/held-out EML rewrite corpus. No causal proof. No universality claim. No theorem. No Lean core or theorem-stack changes.",
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report = []
    report.append("# EML External Drift Calibration Report")
    report.append("")
    report.append("## Goal")
    report.append("Evaluate whether partial external weakening improves under lightweight calibration with V4 grammar fixed.")
    report.append("")
    report.append("## Calibration modes")
    report.append("- confidence_calibration_only")
    report.append("- visibility_threshold_calibration")
    report.append("- class_prior_adjustment")
    report.append("- reward_score_calibration")
    report.append("- subtype_threshold_calibration")
    report.append("- lightweight_adapter")
    report.append("")
    report.append("## Headline results")
    report.append(f"- locked macro-F1: {lock_f1:.6f}")
    report.append(f"- best calibrated macro-F1: {best_f1:.6f}")
    report.append(f"- macro-F1 gain: {f1_gain:.6f}")
    report.append(f"- H-vs-failed_H gain: {hf_gain:.6f}")
    report.append(f"- selector low-regret gain: {sel_gain:.6f}")
    report.append(f"- decision: {decision}")
    report.append("")
    report.append("## Safe target claim")
    report.append(results["safe_target_claim_tested"])
    report.append("")
    report.append("## Caveats")
    report.append(results["caveat"])
    REPORT_MD.write_text("\n".join(report).strip() + "\n", encoding="utf-8")

    print(f"Wrote {SPLIT_SUMMARY_CSV}")
    print(f"Wrote {BASIN_CSV}")
    print(f"Wrote {VIS_CSV}")
    print(f"Wrote {HF_CSV}")
    print(f"Wrote {SELECTOR_CSV}")
    print(f"Wrote {CAL_ERR_CSV}")
    print(f"Wrote {DRIFT_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

