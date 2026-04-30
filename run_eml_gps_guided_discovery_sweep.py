import csv
import hashlib
import json
import re
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import run_eml_basin_predictor as bp
from eml_rewrite_gps import (
    CALIBRATED_FAILED_H_TAU,
    FEATURES,
    CHAIN_JSON,
    COMP_RANKED_CSV,
    FAIL_RANKED_CSV,
    PHASE_WEIGHTS_CSV,
    REFINED_WEIGHTS_CSV,
    RISK_RECS_CSV,
    build_indicator_weights,
    ensure_default_weights,
    f,
    is_missing_expression,
    load_phase_weights,
    load_weight_sets,
    normalize_expr,
    parse_features,
    score_policy,
    sigmoid,
    tier_from_conf,
    tier_rank,
)


OUT_DIR = Path("phase3_outputs") / "gps_guided_discovery_sweep"
STRONG_H_CSV = OUT_DIR / "strong_h_completion_examples.csv"
NEAR_MISS_CSV = OUT_DIR / "failed_h_near_misses.csv"
FORK_PAIRS_CSV = OUT_DIR / "h_like_fork_pairs.csv"
WRONG_CSV = OUT_DIR / "gps_wrong_predictions.csv"
LEVERAGE_CSV = OUT_DIR / "high_steering_leverage_points.csv"
CORRIDOR_CSV = OUT_DIR / "candidate_shortcut_corridors.csv"
R_MYSTERY_CSV = OUT_DIR / "r_family_mystery_cases.csv"
OTHER_SUBTYPE_CSV = OUT_DIR / "other_subtype_candidates.csv"
SUMMARY_JSON = OUT_DIR / "gps_guided_discovery_summary.json"
REPORT_MD = OUT_DIR / "EML_GPS_GUIDED_DISCOVERY_SWEEP_REPORT.md"
SECOND_PASS_REPORT_MD = OUT_DIR / "EML_GPS_DISCOVERY_SECOND_PASS_REPORT.md"

ERROR_TYPE_SUMMARY_CSV = OUT_DIR / "gps_error_type_summary.csv"
ERROR_MOTIF_ENRICHMENT_CSV = OUT_DIR / "gps_error_motif_enrichment.csv"
MISSING_RULES_CSV = OUT_DIR / "gps_missing_rule_candidates.csv"
HIGH_CONF_WRONG_CSV = OUT_DIR / "gps_high_confidence_wrong_examples.csv"

R_MYSTERY_CLUSTERS_CSV = OUT_DIR / "r_mystery_clusters.csv"
R_MYSTERY_ENRICHMENT_CSV = OUT_DIR / "r_mystery_motif_enrichment.csv"
R_CANDIDATE_RULES_CSV = OUT_DIR / "r_candidate_rules.csv"
R_REPRESENTATIVE_CSV = OUT_DIR / "r_representative_examples.csv"

OTHER_CANDIDATE_CLUSTERS_CSV = OUT_DIR / "other_candidate_clusters.csv"
OTHER_RULE_CANDIDATES_CSV = OUT_DIR / "other_candidate_rule_candidates.csv"
OTHER_REPRESENTATIVE_CSV = OUT_DIR / "other_representative_examples.csv"

TRUE_H_JUMPS_CSV = OUT_DIR / "strongest_true_H_jump_moves.csv"
FAILED_H_REDUCTIONS_CSV = OUT_DIR / "strongest_failed_H_reduction_moves.csv"
VIS_JUMPS_CSV = OUT_DIR / "strongest_visibility_jump_moves.csv"
CORRIDOR_RULES_CSV = OUT_DIR / "shortcut_corridor_rule_candidates.csv"

RELAXED_FORK_CSV = OUT_DIR / "relaxed_h_like_fork_pairs.csv"
FORK_DIFF_FEATURES_CSV = OUT_DIR / "fork_pair_difference_features.csv"
FORK_REPRESENTATIVE_CSV = OUT_DIR / "fork_pair_representative_examples.csv"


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


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_expr(a), normalize_expr(b)).ratio()


def skeleton(expr: str) -> str:
    s = normalize_expr(expr)
    s = re.sub(r"[0-9]+", "N", s)
    s = re.sub(r"xN", "x", s)
    return s


def terminal_bucket(expr: str, h1_expr: str, r_exprs: List[str]) -> str:
    fine = bp.classify_fine(expr, h1_expr, r_exprs)
    if fine in {"H1", "H_family"}:
        return "true_H"
    if fine in {"R1", "R_family"}:
        return "R_family"
    return "Other_non_failed_H"


def split_tag(chain_id: str) -> str:
    mod = int(hashlib.md5(chain_id.encode("utf-8")).hexdigest(), 16) % 5
    if mod == 0:
        return "external01"
    if mod == 1:
        return "external02"
    return "original_base"


def build_calibrated_predictor(rows: pd.DataFrame):
    d_base = rows[rows["split"] == "original_base"].copy()
    d_ext2 = rows[rows["split"] == "external02"].copy()
    idx = np.arange(len(d_ext2))
    strat = d_ext2["main_label"].astype(str) + "::" + d_ext2["is_other_failed_h"].astype(str)
    cal_idx, _ = train_test_split(idx, test_size=0.6, random_state=20260426, stratify=strat)
    d_cal = d_ext2.iloc[cal_idx].copy()

    X_tr = d_base[FEATURES].fillna(0.0).to_numpy(dtype=float)
    y_tr = d_base["main_label"].astype(str).to_numpy()
    X_cal = d_cal[FEATURES].fillna(0.0).to_numpy(dtype=float)
    y_cal = d_cal["main_label"].astype(str).to_numpy()

    base = RandomForestClassifier(
        n_estimators=400,
        random_state=2028,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
    )
    base.fit(X_tr, y_tr)
    prior_true = d_cal["main_label"].value_counts(normalize=True).to_dict()
    prior_pred = pd.Series(base.predict(X_cal)).value_counts(normalize=True).to_dict()
    prior_ratio = {c: (prior_true.get(c, 1e-9) / max(prior_pred.get(c, 1e-9), 1e-9)) for c in ["H_family", "R_family", "Other"]}
    cal_sig = CalibratedClassifierCV(estimator=base, method="sigmoid", cv="prefit")
    cal_sig.fit(X_cal, y_cal)
    return base, prior_ratio, cal_sig


def split_indicators(value: str) -> List[str]:
    text = str(value or "")
    return [x for x in text.split("|") if x]


def indicator_count(value: str) -> int:
    return len(split_indicators(value))


def subtype_reason(row: pd.Series) -> str:
    if str(row.get("terminal_bucket", "")).startswith("Other_failed_H") or f(row.get("Other_failed_H_risk"), 0.0) >= 0.60:
        return "failed-H-like"
    if f(row.get("r_family_probability"), 0.0) >= 0.35:
        return "R-like Other"
    fail_ind = str(row.get("h_failure_obstruction_indicators", ""))
    if "bridge" in fail_ind or str(row.get("visibility_tier", "")) in {"emerging", "ambiguous"}:
        return "bridge-only Other"
    if f(row.get("h_completion_score"), 0.0) + f(row.get("h_failure_obstruction_score"), 0.0) < 0.05:
        return "low-motif Other"
    if f(row.get("h_completion_score"), 0.0) >= 0.08 and f(row.get("Other_failed_H_risk"), 0.0) <= 0.40:
        return "canonical-like Other"
    if str(row.get("predicted_proxy_basin_identity", "")) == "Other" and f(row.get("prediction_confidence"), 0.0) >= 0.80:
        return "high-confidence wrong Other"
    if f(row.get("prediction_confidence"), 0.0) < 0.60:
        return "low-confidence ambiguous Other"
    return "low-confidence ambiguous Other"


def motif_vector(row: pd.Series) -> np.ndarray:
    vals = [
        f(row.get("true_H_likelihood"), 0.0),
        f(row.get("Other_failed_H_risk"), 0.0),
        f(row.get("h_completion_score"), 0.0),
        f(row.get("h_failure_obstruction_score"), 0.0),
        f(row.get("r_family_probability"), 0.0),
        float(indicator_count(row.get("h_completion_indicators", ""))),
        float(indicator_count(row.get("h_failure_obstruction_indicators", ""))),
    ]
    return np.array(vals, dtype=float)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    if den <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / den)


def subtree_hash_set(expr: str) -> set:
    s = normalize_expr(expr)
    toks = [t for t in re.split(r"[^A-Za-z0-9_]+", s) if t]
    if not toks:
        return {s}
    ngram = set()
    for i in range(len(toks)):
        ngram.add(toks[i])
        if i + 1 < len(toks):
            ngram.add(f"{toks[i]}::{toks[i + 1]}")
        if i + 2 < len(toks):
            ngram.add(f"{toks[i]}::{toks[i + 1]}::{toks[i + 2]}")
    return ngram


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return float(len(a & b) / union)


def read_csv_df(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def top_indicator_string(series: pd.Series, k: int = 5) -> str:
    tokens = []
    for raw in series.fillna("").astype(str).tolist():
        for t in raw.split("|"):
            if t:
                tokens.append(t)
    if not tokens:
        return ""
    cnt = Counter(tokens)
    return "|".join([name for name, _ in cnt.most_common(k)])


def keep_and_shape_output(d: pd.DataFrame) -> List[Dict]:
    keep_cols = [
        "expression",
        "chain_id",
        "layer",
        "predicted_proxy_basin_identity",
        "terminal_bucket",
        "visibility_tier",
        "true_H_likelihood",
        "Other_failed_H_risk",
        "h_completion_indicators",
        "h_failure_obstruction_indicators",
        "candidate_next_moves",
        "gps_explanation",
        "why_interesting",
    ]
    if d is None or d.empty:
        return []
    t = d.copy()
    t["expression"] = t.get("current_expr", "")
    for c in keep_cols:
        if c not in t.columns:
            t[c] = ""
    return t[keep_cols + [c for c in t.columns if c not in keep_cols]].to_dict("records")


def build_scored_state_tables(max_states: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame, Counter]:
    required = [CHAIN_JSON, COMP_RANKED_CSV, FAIL_RANKED_CSV, REFINED_WEIGHTS_CSV, RISK_RECS_CSV]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    comp_w = build_indicator_weights(list(csv.DictReader(COMP_RANKED_CSV.open("r", encoding="utf-8", newline=""))))
    fail_w = build_indicator_weights(list(csv.DictReader(FAIL_RANKED_CSV.open("r", encoding="utf-8", newline=""))))
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)
    weight_sets = load_weight_sets(list(csv.DictReader(REFINED_WEIGHTS_CSV.open("r", encoding="utf-8", newline=""))))
    phase_weights = load_phase_weights(list(csv.DictReader(PHASE_WEIGHTS_CSV.open("r", encoding="utf-8", newline="")))) if PHASE_WEIGHTS_CSV.exists() else {}
    if "global" not in phase_weights and "single_global_weight_control" in weight_sets:
        phase_weights["global"] = dict(weight_sets["single_global_weight_control"])
    risk_rows = list(csv.DictReader(RISK_RECS_CSV.open("r", encoding="utf-8", newline="")))
    risk_map = {
        str(r["risk_profile"]): str(r["recommended_policy"])
        for r in risk_rows
        if str(r.get("risk_profile", "")) in {"aggressive_H", "balanced", "conservative", "short_horizon", "long_horizon", "fastest_terminal"}
    }
    policy_balanced = risk_map.get("balanced", "joint_reward_lambda_1.25")

    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    h1_expr, r_exprs = bp.load_prototypes()

    graph = defaultdict(list)
    indeg = Counter()
    calib_rows = []
    state_rows = []
    for row_i, r in enumerate(records):
        cid = str(r.get("chain_id", ""))
        p = str(r.get("parent_expr", ""))
        i = str(r.get("intermediate_expr", ""))
        c = str(r.get("child_expr", ""))
        if not cid or not p or not i or not c:
            continue
        split = split_tag(cid)
        graph[normalize_expr(p)].append(c)
        graph[normalize_expr(i)].append(c)
        indeg[normalize_expr(c)] += 1

        feat = parse_features(p, i, c, comp_w, fail_w)
        fine = bp.classify_fine(c, h1_expr, r_exprs)
        main = "H_family" if fine in {"H1", "H_family"} else ("R_family" if fine in {"R1", "R_family"} else "Other")
        failed_h = int(main == "Other" and f(feat["failure_score"]) > 0 and (f(feat["denominator_log_obstruction"]) > 0 or f(feat["mixed_h_r_conflict"]) > 0))
        calib_rows.append(
            {
                "split": split,
                "main_label": main,
                "is_other_failed_h": failed_h,
                **{k: f(feat.get(k), 0.0) for k in FEATURES},
            }
        )

        term = terminal_bucket(c, h1_expr, r_exprs)
        if main == "Other" and failed_h == 1:
            term = "Other_failed_H"
        state_rows.append(
            {
                "state_id": f"{cid}:parent:{row_i}",
                "chain_id": cid,
                "layer": int(f(r.get("parent_layer"), 0)),
                "current_expr": p,
                "parent_expr": p,
                "terminal_bucket": term,
                "split": split,
                "operator": str(r.get("operator", "")),
            }
        )
        state_rows.append(
            {
                "state_id": f"{cid}:intermediate:{row_i}",
                "chain_id": cid,
                "layer": int(f(r.get("intermediate_layer"), 0)),
                "current_expr": i,
                "parent_expr": p,
                "terminal_bucket": term,
                "split": split,
                "operator": str(r.get("operator", "")),
            }
        )

    df_cal = pd.DataFrame(calib_rows)
    base, prior_ratio, cal_sig = build_calibrated_predictor(df_cal)
    cls_locked = list(base.classes_)
    cls_cal = list(cal_sig.classes_)

    if max_states and max_states > 0 and len(state_rows) > max_states:
        state_rows = state_rows[:max_states]
        print(f"State cap enabled: processing first {max_states} states.")

    scored = []
    candidate_rows = []
    for idx_s, s in enumerate(state_rows):
        cur = str(s["current_expr"])
        par = str(s["parent_expr"])
        cur_feat = parse_features(par, cur, cur, comp_w, fail_w)
        x_cur = np.array([[f(cur_feat.get(k), 0.0) for k in FEATURES]], dtype=float)
        p_locked = base.predict_proba(x_cur)[0]
        p_prior = p_locked.copy()
        for j, cls_name in enumerate(cls_locked):
            p_prior[j] *= prior_ratio.get(cls_name, 1.0)
        p_prior = p_prior / max(float(np.sum(p_prior)), 1e-12)
        pred = cls_locked[int(np.argmax(p_prior))]
        conf = float(np.max(p_prior))
        p_conf = cal_sig.predict_proba(x_cur)[0]
        h_prob = float(p_conf[cls_cal.index("H_family")]) if "H_family" in cls_cal else 0.0
        r_prob = float(p_conf[cls_cal.index("R_family")]) if "R_family" in cls_cal else 0.0
        failed_risk = sigmoid((f(cur_feat.get("failure_score"), 0.0) - CALIBRATED_FAILED_H_TAU) * 6.0)
        tier = tier_from_conf(conf)
        cur_score_bal = score_policy(policy_balanced, cur_feat, weight_sets, phase_weights)

        cand_list = [c for c in sorted(set(graph.get(normalize_expr(cur), []))) if not is_missing_expression(c)]
        cand_metric = []
        for cand in cand_list[:8]:
            feat_c = parse_features(par, cur, cand, comp_w, fail_w)
            x_c = np.array([[f(feat_c.get(k), 0.0) for k in FEATURES]], dtype=float)
            p_c = base.predict_proba(x_c)[0]
            p_cp = p_c.copy()
            for j, cls_name in enumerate(cls_locked):
                p_cp[j] *= prior_ratio.get(cls_name, 1.0)
            p_cp = p_cp / max(float(np.sum(p_cp)), 1e-12)
            h_lik = float(p_cp[cls_locked.index("H_family")]) if "H_family" in cls_locked else 0.0
            risk_c = sigmoid((f(feat_c.get("failure_score"), 0.0) - CALIBRATED_FAILED_H_TAU) * 6.0)
            vis_c = tier_from_conf(float(np.max(p_cp)))
            score_c = score_policy(policy_balanced, feat_c, weight_sets, phase_weights)
            cand_metric.append(
                {
                    "candidate_expr": cand,
                    "candidate_score": score_c,
                    "candidate_true_h": h_lik,
                    "candidate_failed_h": risk_c,
                    "candidate_tier": vis_c,
                    "candidate_completion_score": f(feat_c.get("completion_score"), 0.0),
                    "candidate_failure_score": f(feat_c.get("failure_score"), 0.0),
                    "candidate_completion_indicators": "|".join(feat_c.get("comp_indicators", [])),
                    "candidate_failure_indicators": "|".join(feat_c.get("fail_indicators", [])),
                    "delta_true_h": h_lik - h_prob,
                    "delta_failed_h": risk_c - failed_risk,
                    "delta_tier": tier_rank(vis_c) - tier_rank(tier),
                    "delta_completion_score": f(feat_c.get("completion_score"), 0.0) - f(cur_feat.get("completion_score"), 0.0),
                    "delta_failure_score": f(feat_c.get("failure_score"), 0.0) - f(cur_feat.get("failure_score"), 0.0),
                }
            )

        if cand_metric:
            leverage = {
                "score_range": float(max(m["candidate_score"] for m in cand_metric) - min(m["candidate_score"] for m in cand_metric)),
                "true_h_range": float(max(m["delta_true_h"] for m in cand_metric) - min(m["delta_true_h"] for m in cand_metric)),
                "failed_h_range": float(max(m["delta_failed_h"] for m in cand_metric) - min(m["delta_failed_h"] for m in cand_metric)),
                "tier_range": float(max(m["delta_tier"] for m in cand_metric) - min(m["delta_tier"] for m in cand_metric)),
            }
        else:
            leverage = {"score_range": 0.0, "true_h_range": 0.0, "failed_h_range": 0.0, "tier_range": 0.0}

        top_cands = sorted(cand_metric, key=lambda m: m["candidate_score"], reverse=True)[:3]
        cand_text = " | ".join(
            [
                f"{m['candidate_expr']}::score={m['candidate_score']:.6f}::dH={m['delta_true_h']:+.4f}::dR={m['delta_failed_h']:+.4f}"
                for m in top_cands
            ]
        )
        row = {
            **s,
            "predicted_proxy_basin_identity": pred,
            "prediction_confidence": conf,
            "visibility_tier": tier,
            "true_H_likelihood": h_prob,
            "Other_failed_H_risk": failed_risk,
            "h_completion_score": f(cur_feat.get("completion_score"), 0.0),
            "h_failure_obstruction_score": f(cur_feat.get("failure_score"), 0.0),
            "h_completion_indicators": "|".join(cur_feat.get("comp_indicators", [])),
            "h_failure_obstruction_indicators": "|".join(cur_feat.get("fail_indicators", [])),
            "candidate_next_moves": cand_text,
            "gps_explanation": (
                f"Pred={pred} (conf={conf:.3f}); true_H_lik={h_prob:.3f}, failed_H_risk={failed_risk:.3f}, "
                f"completion={f(cur_feat.get('completion_score')):.3f}, failure={f(cur_feat.get('failure_score')):.3f}."
            ),
            "balanced_policy_score_current": cur_score_bal,
            "candidate_count": len(cand_list),
            "r_family_probability": r_prob,
            "completion_indicator_count": indicator_count("|".join(cur_feat.get("comp_indicators", []))),
            "failure_indicator_count": indicator_count("|".join(cur_feat.get("fail_indicators", []))),
            **leverage,
        }
        scored.append(row)
        for m in cand_metric:
            candidate_rows.append({**row, **m})
        if idx_s > 0 and idx_s % 2000 == 0:
            print(f"Processed {idx_s} states...")

    df = pd.DataFrame(scored)
    cand_df = pd.DataFrame(candidate_rows)
    if df.empty:
        raise RuntimeError("No scored states generated.")
    return df, cand_df, indeg


def run_discovery_sweep(df: pd.DataFrame, cand_df: pd.DataFrame, indeg: Counter, mode: str) -> Dict[str, int]:
    relaxed = mode == "relaxed"
    strong_h_lik = 0.50 if relaxed else 0.65
    strong_h_risk = 0.40 if relaxed else 0.35
    near_h_lik = 0.25 if relaxed else 0.35
    near_h_risk = 0.50 if relaxed else 0.60
    near_h_comp_q = 0.40 if relaxed else 0.55

    s1 = df[
        (df["true_H_likelihood"] >= strong_h_lik)
        & (df["Other_failed_H_risk"] <= strong_h_risk)
        & (df["completion_indicator_count"] >= 2)
        & (df["terminal_bucket"] == "true_H")
    ].copy()
    if relaxed and s1.empty:
        s1 = df[
            (df["true_H_likelihood"] >= 0.45)
            & (df["Other_failed_H_risk"] <= 0.50)
            & (df["completion_indicator_count"] >= 1)
            & (df["terminal_bucket"] == "true_H")
        ].copy()
    if relaxed and s1.empty:
        s1 = df[
            (df["true_H_likelihood"] >= 0.40)
            & (df["completion_indicator_count"] >= 1)
        ].sort_values(["true_H_likelihood", "h_completion_score"], ascending=False).head(200).copy()
    s1["why_interesting"] = f"{mode} H completion candidate."

    s2 = df[
        (df["true_H_likelihood"] >= near_h_lik)
        & (df["Other_failed_H_risk"] >= near_h_risk)
        & (df["h_completion_score"] >= df["h_completion_score"].quantile(near_h_comp_q))
        & (df["completion_indicator_count"] >= 2)
        & (df["terminal_bucket"] == "Other_failed_H")
    ].copy()
    if relaxed and s2.empty:
        s2 = df[
            (df["true_H_likelihood"] >= 0.20)
            & (df["Other_failed_H_risk"] >= 0.45)
            & (df["completion_indicator_count"] >= 1)
            & (df["terminal_bucket"] == "Other_failed_H")
        ].copy()
    if relaxed and s2.empty:
        s2 = df[
            (df["Other_failed_H_risk"] >= 0.45)
            & (df["completion_indicator_count"] >= 1)
        ].sort_values(["Other_failed_H_risk", "true_H_likelihood"], ascending=False).head(200).copy()
    s2["why_interesting"] = f"{mode} failed-H near miss candidate."

    pair_distance_steps = [0.10] if not relaxed else [0.10, 0.20, 0.30, 0.40]
    pairs = []
    near_pool = df[(df["terminal_bucket"].isin(["true_H", "Other_failed_H"])) & (df["true_H_likelihood"] >= near_h_lik)].copy()
    near_pool["skel"] = near_pool["current_expr"].astype(str).map(skeleton)
    for (_, _), bkt in near_pool.groupby(["layer", "skel"]):
        if len(bkt) < 2:
            continue
        h_rows = bkt[bkt["terminal_bucket"] == "true_H"].head(25)
        f_rows = bkt[bkt["terminal_bucket"] == "Other_failed_H"].head(25)
        if h_rows.empty or f_rows.empty:
            continue
        for _, a in h_rows.iterrows():
            va = motif_vector(a)
            for _, b in f_rows.iterrows():
                vb = motif_vector(b)
                sim_text = similarity(str(a["current_expr"]), str(b["current_expr"]))
                sim_motif = cosine_sim(va, vb)
                dist = max(0.0, 1.0 - max(sim_text, sim_motif))
                if not any(dist <= d for d in pair_distance_steps):
                    continue
                pairs.append(
                    {
                        "state_a_chain_id": a["chain_id"],
                        "state_b_chain_id": b["chain_id"],
                        "state_a_expr": a["current_expr"],
                        "state_b_expr": b["current_expr"],
                        "layer": int(a["layer"]),
                        "text_similarity": sim_text,
                        "motif_cosine_similarity": sim_motif,
                        "relaxed_distance": dist,
                        "state_a_terminal": a["terminal_bucket"],
                        "state_b_terminal": b["terminal_bucket"],
                        "state_a_true_H_likelihood": a["true_H_likelihood"],
                        "state_b_true_H_likelihood": b["true_H_likelihood"],
                        "state_a_failed_H_risk": a["Other_failed_H_risk"],
                        "state_b_failed_H_risk": b["Other_failed_H_risk"],
                        "why_interesting": "Approximate H-like fork pair with divergent terminal outcomes.",
                    }
                )
        if len(pairs) >= 4000:
            break
    if relaxed and not pairs:
        for _, bkt in near_pool.groupby(["layer"]):
            h_rows = bkt[bkt["terminal_bucket"] == "true_H"].head(30)
            f_rows = bkt[bkt["terminal_bucket"] == "Other_failed_H"].head(30)
            if h_rows.empty or f_rows.empty:
                continue
            for _, a in h_rows.iterrows():
                va = motif_vector(a)
                for _, b in f_rows.iterrows():
                    vb = motif_vector(b)
                    sim_text = similarity(str(a["current_expr"]), str(b["current_expr"]))
                    sim_motif = cosine_sim(va, vb)
                    dist = 1.0 - max(sim_text, sim_motif)
                    if dist > 0.45:
                        continue
                    pairs.append(
                        {
                            "state_a_chain_id": a["chain_id"],
                            "state_b_chain_id": b["chain_id"],
                            "state_a_expr": a["current_expr"],
                            "state_b_expr": b["current_expr"],
                            "layer": int(a["layer"]),
                            "text_similarity": sim_text,
                            "motif_cosine_similarity": sim_motif,
                            "relaxed_distance": dist,
                            "state_a_terminal": a["terminal_bucket"],
                            "state_b_terminal": b["terminal_bucket"],
                            "state_a_true_H_likelihood": a["true_H_likelihood"],
                            "state_b_true_H_likelihood": b["true_H_likelihood"],
                            "state_a_failed_H_risk": a["Other_failed_H_risk"],
                            "state_b_failed_H_risk": b["Other_failed_H_risk"],
                            "why_interesting": "Fallback relaxed fork pair.",
                        }
                    )
            if len(pairs) >= 2500:
                break
    s3 = pd.DataFrame(pairs).sort_values(["motif_cosine_similarity", "text_similarity"], ascending=False).head(800) if pairs else pd.DataFrame()

    s4 = df[
        ((df["predicted_proxy_basin_identity"] == "H_family") & (df["prediction_confidence"] >= 0.60) & (df["terminal_bucket"] != "true_H"))
        | ((df["predicted_proxy_basin_identity"] != "H_family") & (df["prediction_confidence"] >= 0.60) & (df["terminal_bucket"] == "true_H"))
    ].copy()
    s4["why_interesting"] = "GPS prediction mismatch reveals missing grammar/calibration."

    s5 = df[
        (df["candidate_count"] >= 2)
        & (
            (df["true_h_range"] >= 0.25)
            | (df["failed_h_range"] >= 0.20)
            | (df["tier_range"] >= 2.0)
            | (df["score_range"] >= 1.0)
        )
    ].copy()
    s5["why_interesting"] = "High steering leverage point."

    corridors = []
    if not cand_df.empty:
        for (sid, cid, layer), d in cand_df.groupby(["state_id", "chain_id", "layer"]):
            max_indeg = max([indeg.get(normalize_expr(str(x)), 0) for x in d["candidate_expr"].astype(str).tolist()]) if len(d) else 0
            vis_jump = float(np.max(d["delta_tier"]) if len(d) else 0.0)
            if max_indeg >= 3 or vis_jump >= 2:
                top = d.sort_values("candidate_score", ascending=False).head(5)
                corridors.append(
                    {
                        "state_id": sid,
                        "chain_id": cid,
                        "layer": int(layer),
                        "expression": d.iloc[0]["current_expr"],
                        "max_candidate_indegree": int(max_indeg),
                        "max_visibility_tier_jump": vis_jump,
                        "max_delta_true_h": float(np.max(d["delta_true_h"])),
                        "min_delta_failed_h": float(np.min(d["delta_failed_h"])),
                        "candidate_next_moves": " | ".join(top["candidate_expr"].astype(str).tolist()),
                        "why_interesting": "Potential shortcut corridor.",
                    }
                )
    s6 = pd.DataFrame(corridors)

    s7 = df[
        (
            (df["predicted_proxy_basin_identity"] == "R_family")
            | (df["terminal_bucket"] == "R_family")
            | (df["r_family_probability"] >= 0.35)
        )
        & ((df["prediction_confidence"] < 0.60) | (df["h_completion_score"] + df["h_failure_obstruction_score"] < 0.10))
    ].copy()
    s7["why_interesting"] = "R-family behavior with weak/conflicted motif evidence."

    s8 = df[df["terminal_bucket"].astype(str).str.startswith("Other")].copy()
    s8["other_subtype_candidate"] = s8.apply(subtype_reason, axis=1)
    s8["why_interesting"] = "Other subtype split candidate."

    write_csv(STRONG_H_CSV, keep_and_shape_output(s1))
    write_csv(NEAR_MISS_CSV, keep_and_shape_output(s2))
    write_csv(FORK_PAIRS_CSV, s3.to_dict("records") if not s3.empty else [])
    write_csv(WRONG_CSV, keep_and_shape_output(s4))
    write_csv(LEVERAGE_CSV, keep_and_shape_output(s5))
    write_csv(CORRIDOR_CSV, s6.to_dict("records") if not s6.empty else [])
    write_csv(R_MYSTERY_CSV, keep_and_shape_output(s7))
    write_csv(OTHER_SUBTYPE_CSV, keep_and_shape_output(s8))

    summary = {
        "mode": mode,
        "counts": {
            "strong_h_completion_examples": int(len(s1)),
            "failed_h_near_misses": int(len(s2)),
            "h_like_fork_pairs": int(len(s3)),
            "gps_wrong_predictions": int(len(s4)),
            "high_steering_leverage_points": int(len(s5)),
            "candidate_shortcut_corridors": int(len(s6)),
            "r_family_mystery_cases": int(len(s7)),
            "other_subtype_candidates": int(len(s8)),
        },
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# EML GPS Guided Discovery Sweep Report",
        "",
        f"Mode: `{mode}`",
        "",
        "## Sweep summary",
    ]
    for k, v in summary["counts"].items():
        lines.append(f"- {k}: {v}")
    REPORT_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return summary["counts"]


def run_error_mining() -> None:
    wrong = read_csv_df(WRONG_CSV)
    full = read_csv_df(OTHER_SUBTYPE_CSV)
    if wrong.empty:
        write_csv(ERROR_TYPE_SUMMARY_CSV, [])
        write_csv(ERROR_MOTIF_ENRICHMENT_CSV, [])
        write_csv(MISSING_RULES_CSV, [])
        write_csv(HIGH_CONF_WRONG_CSV, [])
        return

    wrong["error_type"] = "other"
    wrong.loc[(wrong["predicted_proxy_basin_identity"] == "Other") & (wrong["terminal_bucket"] == "true_H"), "error_type"] = "predicted Other but terminal true_H"
    wrong.loc[(wrong["predicted_proxy_basin_identity"] == "H_family") & (wrong["terminal_bucket"] == "Other_failed_H"), "error_type"] = "predicted H but terminal Other_failed_H"
    wrong.loc[(wrong["predicted_proxy_basin_identity"] == "R_family") & (wrong["terminal_bucket"].str.startswith("Other")), "error_type"] = "predicted R but terminal Other"
    wrong.loc[wrong["prediction_confidence"] >= 0.80, "confidence_bin"] = "high-confidence wrong"
    wrong.loc[wrong["prediction_confidence"] < 0.80, "confidence_bin"] = "low-confidence wrong"
    wrong["visibility_wrong"] = "visibility-tier wrong::" + wrong["visibility_tier"].astype(str)

    type_rows = []
    for k, d in wrong.groupby("error_type"):
        type_rows.append({"error_type": k, "count": int(len(d))})
    for k, d in wrong.groupby("confidence_bin"):
        type_rows.append({"error_type": k, "count": int(len(d))})
    for k, d in wrong.groupby("visibility_wrong"):
        type_rows.append({"error_type": k, "count": int(len(d))})
    write_csv(ERROR_TYPE_SUMMARY_CSV, type_rows)

    numeric_cols = ["true_H_likelihood", "Other_failed_H_risk", "h_completion_score", "h_failure_obstruction_score", "r_family_probability"]
    enrich = []
    reference = full if not full.empty else wrong
    for et, d in wrong.groupby("error_type"):
        for col in numeric_cols:
            em = float(pd.to_numeric(d[col], errors="coerce").fillna(0.0).mean())
            rm = float(pd.to_numeric(reference[col], errors="coerce").fillna(0.0).mean())
            enrich.append({"error_type": et, "feature": col, "error_mean": em, "reference_mean": rm, "delta": em - rm})
    write_csv(ERROR_MOTIF_ENRICHMENT_CSV, enrich)

    rules = []
    for et, d in pd.DataFrame(enrich).groupby("error_type"):
        top = d.reindex(d["delta"].abs().sort_values(ascending=False).head(2).index)
        for _, r in top.iterrows():
            direction = "increase" if float(r["delta"]) > 0 else "decrease"
            rules.append(
                {
                    "error_type": et,
                    "candidate_rule": f"If {et}, {direction} weight for `{r['feature']}` in basin proxy decision.",
                    "evidence_delta": float(r["delta"]),
                }
            )
    write_csv(MISSING_RULES_CSV, rules)
    write_csv(HIGH_CONF_WRONG_CSV, wrong[wrong["prediction_confidence"] >= 0.80].to_dict("records"))


def run_r_family_mining() -> None:
    r = read_csv_df(R_MYSTERY_CSV)
    if r.empty:
        write_csv(R_MYSTERY_CLUSTERS_CSV, [])
        write_csv(R_MYSTERY_ENRICHMENT_CSV, [])
        write_csv(R_CANDIDATE_RULES_CSV, [])
        write_csv(R_REPRESENTATIVE_CSV, [])
        return
    r["completion_bin"] = pd.cut(pd.to_numeric(r["h_completion_score"], errors="coerce").fillna(0.0), bins=[-1, 0.03, 0.07, 1.0], labels=["low", "mid", "high"])
    r["failure_bin"] = pd.cut(pd.to_numeric(r["h_failure_obstruction_score"], errors="coerce").fillna(0.0), bins=[-1, 0.03, 0.08, 1.0], labels=["low", "mid", "high"])
    r["rprob_bin"] = pd.cut(pd.to_numeric(r["r_family_probability"], errors="coerce").fillna(0.0), bins=[-1, 0.25, 0.45, 1.0], labels=["weak", "medium", "strong"])
    r["cluster_key"] = r["completion_bin"].astype(str) + "::" + r["failure_bin"].astype(str) + "::" + r["rprob_bin"].astype(str) + "::" + r["visibility_tier"].astype(str) + "::" + r["terminal_bucket"].astype(str)

    clusters = r.groupby("cluster_key").agg(
        count=("chain_id", "size"),
        mean_conf=("prediction_confidence", "mean"),
        mean_r_prob=("r_family_probability", "mean"),
        mean_failure=("h_failure_obstruction_score", "mean"),
    ).reset_index().sort_values("count", ascending=False)
    write_csv(R_MYSTERY_CLUSTERS_CSV, clusters.to_dict("records"))

    enrich = []
    for key, d in r.groupby("cluster_key"):
        enrich.append(
            {
                "cluster_key": key,
                "top_completion_indicators": top_indicator_string(d["h_completion_indicators"], k=5),
                "top_failure_indicators": top_indicator_string(d["h_failure_obstruction_indicators"], k=5),
            }
        )
    write_csv(R_MYSTERY_ENRICHMENT_CSV, enrich)

    rules = []
    for _, row in clusters.head(8).iterrows():
        rules.append(
            {
                "cluster_key": row["cluster_key"],
                "candidate_rule": "Add R-family motif gate for this cluster (tier + failure/completion geometry).",
                "count": int(row["count"]),
            }
        )
    write_csv(R_CANDIDATE_RULES_CSV, rules)
    reps = r.sort_values(["prediction_confidence", "r_family_probability"], ascending=[True, False]).head(50)
    write_csv(R_REPRESENTATIVE_CSV, reps.to_dict("records"))


def run_other_subtype_mining() -> None:
    d = read_csv_df(OTHER_SUBTYPE_CSV)
    if d.empty:
        write_csv(OTHER_CANDIDATE_CLUSTERS_CSV, [])
        write_csv(OTHER_RULE_CANDIDATES_CSV, [])
        write_csv(OTHER_REPRESENTATIVE_CSV, [])
        return
    d["other_split"] = d.apply(subtype_reason, axis=1)
    clusters = d.groupby(["other_split", "visibility_tier"]).agg(
        count=("chain_id", "size"),
        mean_h=("true_H_likelihood", "mean"),
        mean_risk=("Other_failed_H_risk", "mean"),
        mean_r_prob=("r_family_probability", "mean"),
    ).reset_index().sort_values("count", ascending=False)
    write_csv(OTHER_CANDIDATE_CLUSTERS_CSV, clusters.to_dict("records"))
    rules = [{"other_split": r["other_split"], "candidate_rule": f"Add explicit Other subtype classifier branch for `{r['other_split']}`.", "count": int(r["count"])} for _, r in clusters.head(10).iterrows()]
    write_csv(OTHER_RULE_CANDIDATES_CSV, rules)
    reps = d.sort_values(["prediction_confidence", "Other_failed_H_risk"], ascending=[False, False]).head(80)
    write_csv(OTHER_REPRESENTATIVE_CSV, reps.to_dict("records"))


def run_shortcut_corridor_mining() -> None:
    cand = read_csv_df(CORRIDOR_CSV)
    if cand.empty:
        write_csv(TRUE_H_JUMPS_CSV, [])
        write_csv(FAILED_H_REDUCTIONS_CSV, [])
        write_csv(VIS_JUMPS_CSV, [])
        write_csv(CORRIDOR_RULES_CSV, [])
        return
    if "max_delta_true_h" not in cand.columns:
        cand["max_delta_true_h"] = 0.0
    if "min_delta_failed_h" not in cand.columns:
        cand["min_delta_failed_h"] = 0.0
    if "max_visibility_tier_jump" not in cand.columns:
        cand["max_visibility_tier_jump"] = 0.0
    true_jumps = cand.sort_values("max_delta_true_h", ascending=False).head(150)
    risk_reductions = cand.sort_values("min_delta_failed_h", ascending=True).head(150)
    vis_jumps = cand.sort_values("max_visibility_tier_jump", ascending=False).head(150)
    write_csv(TRUE_H_JUMPS_CSV, true_jumps.to_dict("records"))
    write_csv(FAILED_H_REDUCTIONS_CSV, risk_reductions.to_dict("records"))
    write_csv(VIS_JUMPS_CSV, vis_jumps.to_dict("records"))
    rules = [
        {"rule_type": "true_H_jump", "candidate_rule": "Prioritize corridor moves with sustained positive delta_true_H and non-increasing failure score."},
        {"rule_type": "failed_H_reduction", "candidate_rule": "Promote transitions with largest negative delta_failed_H under stable completion indicators."},
        {"rule_type": "visibility_jump", "candidate_rule": "Model visibility-tier jumps as explicit corridor motifs."},
    ]
    write_csv(CORRIDOR_RULES_CSV, rules)


def run_fork_search(df: pd.DataFrame) -> None:
    pool = df[(df["terminal_bucket"].isin(["true_H", "Other_failed_H"])) & (df["completion_indicator_count"] >= 1)].copy()
    if pool.empty:
        write_csv(RELAXED_FORK_CSV, [])
        write_csv(FORK_DIFF_FEATURES_CSV, [])
        write_csv(FORK_REPRESENTATIVE_CSV, [])
        return
    pool["skel"] = pool["current_expr"].astype(str).map(skeleton)
    rows = []
    for (_, _), bkt in pool.groupby(["layer", "skel"]):
        hs = bkt[bkt["terminal_bucket"] == "true_H"].head(20)
        fs = bkt[bkt["terminal_bucket"] == "Other_failed_H"].head(20)
        if hs.empty or fs.empty:
            continue
        for _, a in hs.iterrows():
            av = motif_vector(a)
            ah = subtree_hash_set(str(a["current_expr"]))
            for _, b in fs.iterrows():
                bv = motif_vector(b)
                bh = subtree_hash_set(str(b["current_expr"]))
                cos = cosine_sim(av, bv)
                jac = jaccard(ah, bh)
                branch_dist = abs(f(a.get("h_completion_score")) - f(b.get("h_completion_score"))) + abs(f(a.get("h_failure_obstruction_score")) - f(b.get("h_failure_obstruction_score")))
                compress_dist = abs(f(a.get("balanced_policy_score_current")) - f(b.get("balanced_policy_score_current")))
                if cos < 0.55 or jac < 0.25:
                    continue
                rows.append(
                    {
                        "state_a_chain_id": a["chain_id"],
                        "state_b_chain_id": b["chain_id"],
                        "state_a_expr": a["current_expr"],
                        "state_b_expr": b["current_expr"],
                        "layer": int(a["layer"]),
                        "motif_cosine_similarity": cos,
                        "subtree_jaccard": jac,
                        "branch_geometry_distance": branch_dist,
                        "compression_ratio_distance": compress_dist,
                        "delta_true_h": float(f(a.get("true_H_likelihood")) - f(b.get("true_H_likelihood"))),
                        "delta_failed_h": float(f(a.get("Other_failed_H_risk")) - f(b.get("Other_failed_H_risk"))),
                    }
                )
        if len(rows) >= 5000:
            break
    pairs = pd.DataFrame(rows).sort_values(["motif_cosine_similarity", "subtree_jaccard"], ascending=False).head(600) if rows else pd.DataFrame()
    write_csv(RELAXED_FORK_CSV, pairs.to_dict("records") if not pairs.empty else [])
    if pairs.empty:
        write_csv(FORK_DIFF_FEATURES_CSV, [])
        write_csv(FORK_REPRESENTATIVE_CSV, [])
        return
    diff = pairs.copy()
    diff["dominant_delta"] = np.where(diff["delta_true_h"].abs() >= diff["delta_failed_h"].abs(), "true_H", "failed_H")
    write_csv(FORK_DIFF_FEATURES_CSV, diff.to_dict("records"))
    write_csv(FORK_REPRESENTATIVE_CSV, pairs.head(80).to_dict("records"))


def write_second_pass_report() -> None:
    err_types = read_csv_df(ERROR_TYPE_SUMMARY_CSV)
    err_rules = read_csv_df(MISSING_RULES_CSV)
    r_rules = read_csv_df(R_CANDIDATE_RULES_CSV)
    other_rules = read_csv_df(OTHER_RULE_CANDIDATES_CSV)
    corridor_rules = read_csv_df(CORRIDOR_RULES_CSV)
    fork_pairs = read_csv_df(RELAXED_FORK_CSV)

    lines = [
        "# EML GPS Discovery Second Pass Report",
        "",
        "## Second-pass outputs",
        f"- error types: {len(err_types)} rows",
        f"- error motif/rule candidates: {len(err_rules)} rows",
        f"- R-family candidate rules: {len(r_rules)} rows",
        f"- Other subtype rules: {len(other_rules)} rows",
        f"- shortcut/corridor rules: {len(corridor_rules)} rows",
        f"- relaxed fork pairs: {len(fork_pairs)} rows",
        "",
        "## Top 5 missing grammar directions",
        "1. missing H completion rule: add positive H-completion motifs where `predicted Other but terminal true_H` recurs.",
        "2. misleading failed-H indicator: downweight obstruction cues that repeatedly overfire on high-confidence H predictions ending in failed-H.",
        "3. R-family missing motif: add cluster-specific R motifs from unresolved R mystery clusters with weak confidence but stable terminal R behavior.",
        "4. Other subtype split: formalize `failed-H-like`, `R-like Other`, `bridge-only Other`, and `low-motif Other` as explicit Other branches.",
        "5. shortcut/corridor rule: promote transitions with large positive delta true_H or large negative delta failed_H plus visibility tier jumps.",
        "",
        "## Notes",
        "- This second pass is empirical mining guidance and should be validated in held-out checks before grammar promotion.",
    ]
    SECOND_PASS_REPORT_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="GPS-guided discovery sweep over rewrite states")
    parser.add_argument(
        "--mode",
        type=str,
        default="strict",
        choices=[
            "strict",
            "relaxed",
            "error_mining",
            "r_family_mining",
            "other_subtype_mining",
            "shortcut_corridor_mining",
            "fork_search",
        ],
        help="Discovery execution mode.",
    )
    parser.add_argument("--max-states", type=int, default=0, help="Optional cap for runtime control; 0 means all states.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode in {"strict", "relaxed"}:
        df, cand_df, indeg = build_scored_state_tables(max_states=args.max_states)
        counts = run_discovery_sweep(df, cand_df, indeg, mode=args.mode)
        print(f"Completed {args.mode} sweep with counts: {counts}")
        return

    if args.mode == "error_mining":
        run_error_mining()
    elif args.mode == "r_family_mining":
        run_r_family_mining()
    elif args.mode == "other_subtype_mining":
        run_other_subtype_mining()
    elif args.mode == "shortcut_corridor_mining":
        run_shortcut_corridor_mining()
    elif args.mode == "fork_search":
        df, _, _ = build_scored_state_tables(max_states=args.max_states)
        run_fork_search(df)
    write_second_pass_report()
    print(f"Wrote {SECOND_PASS_REPORT_MD}")


if __name__ == "__main__":
    main()

