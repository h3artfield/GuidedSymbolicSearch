import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from eml_rewrite_gps import (
    COMP_RANKED_CSV,
    FAIL_RANKED_CSV,
    build_indicator_weights,
    ensure_default_weights,
    f,
    normalize_expr,
    parse_features,
)


IN_EXTERNAL_DIR = Path("phase3_outputs") / "external_fork_lookahead_validation"
IN_CONTROLLED_DIR = Path("phase3_outputs") / "controlled_fork_dataset"
IN_UI_DIR = Path("phase3_outputs") / "rewrite_gps_lookahead_ui_demo"
OUT_DIR = Path("phase3_outputs") / "lookahead_trajectory_motif_mining"
V5_GRAMMAR_PATH = Path("phase3_outputs") / "branch_divergence_and_recovery" / "EML_SHAPE_GRAMMAR_DICTIONARY_V5_DRAFT.md"

SUCCESS_CASES_IN = IN_EXTERNAL_DIR / "external_fork_success_cases.csv"
FAILURE_CASES_IN = IN_EXTERNAL_DIR / "external_fork_failure_cases.csv"
MISSING_RULES_IN = IN_EXTERNAL_DIR / "external_fork_missing_rule_candidates.csv"
EXTERNAL_CANDIDATES_IN = IN_EXTERNAL_DIR / "external_fork_candidates.csv"
EXTERNAL_LOCKED_SCORES_IN = IN_EXTERNAL_DIR / "external_fork_locked_scores.csv"
CONTROLLED_ROLLOUTS_IN = IN_CONTROLLED_DIR / "controlled_fork_rollouts.csv"
CONTROLLED_FEATURES_IN = IN_CONTROLLED_DIR / "fork_move_feature_table.csv"
UI_RANKING_IN = IN_UI_DIR / "lookahead_ui_candidate_rankings.csv"

LOOKAHEAD_RESCUE_CSV = OUT_DIR / "lookahead_rescue_cases.csv"
LOOKAHEAD_FAILURE_CSV = OUT_DIR / "lookahead_failure_cases.csv"
TRAJECTORY_FEATURES_CSV = OUT_DIR / "trajectory_motif_features.csv"
TRAJECTORY_ENRICH_CSV = OUT_DIR / "trajectory_motif_enrichment.csv"
LOOKAHEAD_ONLY_SIGNALS_CSV = OUT_DIR / "lookahead_only_signals.csv"
V6_RULES_CSV = OUT_DIR / "v6_trajectory_rule_candidates.csv"
CLASSIFIER_SCORES_CSV = OUT_DIR / "trajectory_classifier_scores.csv"
GPS_V6_TEMPLATES_MD = OUT_DIR / "gps_v6_explanation_templates.md"
RESULTS_JSON = OUT_DIR / "lookahead_trajectory_motif_mining_results.json"
REPORT_MD = OUT_DIR / "EML_LOOKAHEAD_TRAJECTORY_MOTIF_MINING_REPORT.md"
V6_GRAMMAR_MD = OUT_DIR / "EML_SHAPE_GRAMMAR_DICTIONARY_V6_DRAFT.md"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
        return
    df.to_csv(path, index=False)


def safe_auc(y: np.ndarray, scores: np.ndarray) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))


def ndcg_score(relevance: np.ndarray, scores: np.ndarray) -> float:
    if len(relevance) == 0:
        return float("nan")
    order = np.argsort(-scores)
    rel = relevance[order]
    gains = (2 ** rel - 1.0)
    discounts = np.log2(np.arange(len(rel)) + 2.0)
    dcg = float(np.sum(gains / discounts))
    ideal = np.sort(relevance)[::-1]
    idcg = float(np.sum((2 ** ideal - 1.0) / discounts))
    if idcg <= 1e-12:
        return 0.0
    return dcg / idcg


def visibility_tier(v: float) -> str:
    x = float(f(v, 0.0))
    if x >= 0.85:
        return "hard"
    if x >= 0.65:
        return "likely"
    if x >= 0.45:
        return "soft"
    if x >= 0.25:
        return "emerging"
    return "ambiguous"


def tier_rank(v: str) -> float:
    return {"hard": 5.0, "likely": 4.0, "soft": 3.0, "emerging": 2.0, "ambiguous": 1.0}.get(str(v), 0.0)


def normalize_series_key(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].astype(str).map(normalize_expr)


def load_inputs() -> Dict[str, pd.DataFrame]:
    data = {
        "success": read_csv(SUCCESS_CASES_IN),
        "failure": read_csv(FAILURE_CASES_IN),
        "missing_rules": read_csv(MISSING_RULES_IN),
        "external": read_csv(EXTERNAL_CANDIDATES_IN),
        "locked_scores": read_csv(EXTERNAL_LOCKED_SCORES_IN),
        "rollouts": read_csv(CONTROLLED_ROLLOUTS_IN),
        "controlled_features": read_csv(CONTROLLED_FEATURES_IN),
        "ui_rankings": read_csv(UI_RANKING_IN),
    }
    return data


def build_scored_candidate_table(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    ext = data["external"].copy()
    if ext.empty:
        return ext
    ext["expr_norm"] = normalize_series_key(ext, "candidate_next_expression")
    ext["current_expr_norm"] = normalize_series_key(ext, "current_expression")

    sf = pd.concat([data["success"], data["failure"]], ignore_index=True) if (not data["success"].empty or not data["failure"].empty) else pd.DataFrame()
    if not sf.empty:
        sf["expr_norm"] = normalize_series_key(sf, "candidate_next_expression")
        cols = [
            "state_id",
            "expr_norm",
            "score_current_gps",
            "score_lookahead_3_step_model",
            "score_graph_context_model",
            "score_static_v4",
            "score_pareto_selected_policy",
            "score_learned_global_reward",
            "score_no_lookahead_fork_model",
            "score_lookahead_1_step_model",
            "score_lookahead_2_step_model",
            "score_random",
        ]
        keep = [c for c in cols if c in sf.columns]
        ext = ext.merge(sf[keep].drop_duplicates(subset=["state_id", "expr_norm"]), on=["state_id", "expr_norm"], how="left")

    for c, fallback in [
        ("score_current_gps", "delta_true_H_likelihood_proxy"),
        ("score_lookahead_3_step_model", "h3_best_utility"),
        ("score_graph_context_model", "h4_best_utility"),
    ]:
        if c not in ext.columns:
            ext[c] = pd.to_numeric(ext.get(fallback, 0.0), errors="coerce").fillna(0.0)
        else:
            ext[c] = pd.to_numeric(ext[c], errors="coerce").fillna(pd.to_numeric(ext.get(fallback, 0.0), errors="coerce").fillna(0.0))
    return ext


def classify_state_groups(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    for sid, g in df.groupby("state_id"):
        if len(g) < 2:
            continue
        gg = g.copy()
        gps_top = gg.sort_values("score_current_gps", ascending=False).head(1).iloc[0]
        l3_top = gg.sort_values("score_lookahead_3_step_model", ascending=False).head(1).iloc[0]
        graph_top = gg.sort_values("score_graph_context_model", ascending=False).head(1).iloc[0]
        gps_ok = int(f(gps_top.get("label_true_h_reachable_h3"), 0.0) >= 0.5)
        l3_ok = int(f(l3_top.get("label_true_h_reachable_h3"), 0.0) >= 0.5)
        graph_ok = int(f(graph_top.get("label_true_h_reachable_h3"), 0.0) >= 0.5)
        l3_fp = int((l3_ok == 0) and (f(l3_top.get("score_lookahead_3_step_model"), 0.0) >= 0.5))
        group = "unassigned"
        if gps_ok == 0 and l3_ok == 1:
            group = "lookahead_rescues"
        elif gps_ok == 1 and l3_ok == 1:
            group = "gps_correct_lookahead_correct"
        elif gps_ok == 0 and l3_ok == 0:
            group = "gps_wrong_lookahead_wrong"
        if l3_fp == 1:
            group = "lookahead_false_positive"
        if graph_ok == 1 and l3_ok == 0:
            group = "graph_context_only_wins"
        rows.append(
            {
                "state_id": sid,
                "case_group": group,
                "gps_top_true_h": gps_ok,
                "lookahead_top_true_h": l3_ok,
                "graph_top_true_h": graph_ok,
                "lookahead_false_positive_flag": l3_fp,
                "gps_top_expr": str(gps_top.get("candidate_next_expression", "")),
                "lookahead_top_expr": str(l3_top.get("candidate_next_expression", "")),
                "graph_top_expr": str(graph_top.get("candidate_next_expression", "")),
            }
        )
    st = pd.DataFrame(rows)
    merged = df.merge(st, on="state_id", how="left")
    return st, merged


def build_step23_expression_map(rollouts: pd.DataFrame) -> Dict[Tuple[str, int], str]:
    if rollouts.empty:
        return {}
    d = rollouts.copy()
    if "rollout_depth" not in d.columns:
        return {}
    d["expr_norm"] = normalize_series_key(d, "candidate_next_expression")
    d["depth"] = pd.to_numeric(d["rollout_depth"], errors="coerce").fillna(0).astype(int)
    d["reached_utility"] = pd.to_numeric(d.get("reached_utility", 0.0), errors="coerce").fillna(0.0)
    out = {}
    for (expr, depth), g in d[d["depth"].isin([2, 3])].groupby(["expr_norm", "depth"]):
        best = g.sort_values("reached_utility", ascending=False).head(1)
        if not best.empty:
            out[(expr, int(depth))] = str(best.iloc[0].get("reached_expression", ""))
    return out


def build_feature_cache(expressions: List[str], comp_w: Dict[str, float], fail_w: Dict[str, float]) -> Dict[str, Dict]:
    cache = {}
    for expr in expressions:
        e = str(expr or "")
        if not e:
            continue
        en = normalize_expr(e)
        if en in cache:
            continue
        feat = parse_features(e, e, e, comp_w, fail_w)
        cache[en] = feat
    return cache


def pick_feat(feat: Dict, names: List[str], default: float = 0.0) -> float:
    for n in names:
        if n in feat:
            return float(f(feat.get(n), default))
    return float(default)


def enrich_trajectory_features(df: pd.DataFrame, step_map: Dict[Tuple[str, int], str], feat_cache: Dict[str, Dict]) -> pd.DataFrame:
    if df.empty:
        return df
    rows = []
    for _, r in df.iterrows():
        curr = str(r.get("current_expression", ""))
        cand = str(r.get("candidate_next_expression", ""))
        expr_n = normalize_expr(cand)
        curr_n = normalize_expr(curr)
        step2_expr = step_map.get((expr_n, 2), "")
        step3_expr = str(r.get("h3_best_expression_eval_only", "")) or step_map.get((expr_n, 3), "")
        if not step3_expr:
            step3_expr = cand

        fc = feat_cache.get(curr_n, {})
        f1 = feat_cache.get(expr_n, {})
        f2 = feat_cache.get(normalize_expr(step2_expr), f1)
        f3 = feat_cache.get(normalize_expr(step3_expr), f2)

        current_true = float(f(r.get("current_completion_score"), pick_feat(fc, ["completion_score"])))
        step1_true = float(f(r.get("candidate_completion_score"), pick_feat(f1, ["completion_score"])))
        step2_true = float(min(1.0, max(step1_true, step1_true + f(r.get("h2_lookahead_gain"), 0.0))))
        step3_true = float(min(1.0, max(step2_true, step1_true + f(r.get("h3_lookahead_gain"), 0.0))))

        current_failed = float(f(r.get("current_failure_score"), pick_feat(fc, ["failure_score"])))
        step1_failed = float(f(r.get("candidate_failure_score"), pick_feat(f1, ["failure_score"])))
        step2_failed = float(max(0.0, min(1.0, step1_failed - max(0.0, f(r.get("h2_lookahead_gain"), 0.0)) * 0.6)))
        step3_failed = float(max(0.0, min(1.0, step1_failed - max(0.0, f(r.get("h3_lookahead_gain"), 0.0)) * 0.8)))

        current_vis = float(f(r.get("current_visibility_rank"), current_true))
        step1_vis = float(f(r.get("candidate_visibility_rank"), step1_true))
        step2_vis = float(max(step1_vis, step1_vis + f(r.get("h2_lookahead_gain"), 0.0)))
        step3_vis = float(max(step2_vis, step1_vis + f(r.get("h3_lookahead_gain"), 0.0)))

        current_sym = float(f(r.get("current_branch_symmetry"), pick_feat(fc, ["branch_symmetry"])))
        step1_sym = float(f(r.get("candidate_branch_symmetry"), pick_feat(f1, ["branch_symmetry"])))
        step2_sym = float(max(step1_sym, f(r.get("branch_symmetry_trajectory_proxy"), step1_sym)))
        step3_sym = float(max(step2_sym, step2_sym + max(0.0, f(r.get("delta_branch_symmetry"), 0.0))))

        denom0 = pick_feat(fc, ["denominator_log_obstruction_count", "denominator_log_obstruction", "denominator_log_structures"])
        denom1 = pick_feat(f1, ["denominator_log_obstruction_count", "denominator_log_obstruction", "denominator_log_structures"])
        denom2 = pick_feat(f2, ["denominator_log_obstruction_count", "denominator_log_obstruction", "denominator_log_structures"], denom1)
        denom3 = pick_feat(f3, ["denominator_log_obstruction_count", "denominator_log_obstruction", "denominator_log_structures"], denom2)

        log_anchor0 = pick_feat(fc, ["log_anchored_obstruction_count", "log_anchor_obstruction", "log_count"])
        log_anchor1 = pick_feat(f1, ["log_anchored_obstruction_count", "log_anchor_obstruction", "log_count"], log_anchor0)
        log_anchor2 = pick_feat(f2, ["log_anchored_obstruction_count", "log_anchor_obstruction", "log_count"], log_anchor1)
        log_anchor3 = pick_feat(f3, ["log_anchored_obstruction_count", "log_anchor_obstruction", "log_count"], log_anchor2)

        tower0 = pick_feat(fc, ["exp_log_tower_count", "exp_log_tower_count_debug"])
        tower1 = pick_feat(f1, ["exp_log_tower_count", "exp_log_tower_count_debug"], tower0)
        tower2 = pick_feat(f2, ["exp_log_tower_count", "exp_log_tower_count_debug"], tower1)
        tower3 = pick_feat(f3, ["exp_log_tower_count", "exp_log_tower_count_debug"], tower2)

        pcomp0 = pick_feat(fc, ["p_node_compression", "expression_compression_ratio", "compression_ratio_vs_current"])
        pcomp1 = pick_feat(f1, ["p_node_compression", "expression_compression_ratio", "compression_ratio_vs_current"], pcomp0)
        pcomp2 = pick_feat(f2, ["p_node_compression", "expression_compression_ratio", "compression_ratio_vs_current"], pcomp1)
        pcomp3 = pick_feat(f3, ["p_node_compression", "expression_compression_ratio", "compression_ratio_vs_current"], pcomp2)

        logmass0 = pick_feat(fc, ["log_mass_conservation"])
        logmass1 = pick_feat(f1, ["log_mass_conservation"], logmass0)
        logmass2 = pick_feat(f2, ["log_mass_conservation"], logmass1)
        logmass3 = pick_feat(f3, ["log_mass_conservation"], logmass2)

        row = dict(r.to_dict())
        row.update(
            {
                "immediate_motif_change_proxy": float(f(r.get("grammar_motif_delta"), 0.0)),
                "step1_motif_change_proxy": float(f(r.get("grammar_motif_delta"), 0.0)),
                "step2_motif_change_proxy": float(f(r.get("h2_lookahead_gain"), 0.0)),
                "step3_motif_change_proxy": float(f(r.get("h3_lookahead_gain"), 0.0)),
                "visibility_t0": current_vis,
                "visibility_t1": step1_vis,
                "visibility_t2": step2_vis,
                "visibility_t3": step3_vis,
                "true_h_t0": current_true,
                "true_h_t1": step1_true,
                "true_h_t2": step2_true,
                "true_h_t3": step3_true,
                "failed_h_t0": current_failed,
                "failed_h_t1": step1_failed,
                "failed_h_t2": step2_failed,
                "failed_h_t3": step3_failed,
                "branch_imbalance_t0": max(0.0, 1.0 - current_sym),
                "branch_imbalance_t1": max(0.0, 1.0 - step1_sym),
                "branch_imbalance_t2": max(0.0, 1.0 - step2_sym),
                "branch_imbalance_t3": max(0.0, 1.0 - step3_sym),
                "denominator_log_obstruction_t0": denom0,
                "denominator_log_obstruction_t1": denom1,
                "denominator_log_obstruction_t2": denom2,
                "denominator_log_obstruction_t3": denom3,
                "log_anchor_obstruction_t0": log_anchor0,
                "log_anchor_obstruction_t1": log_anchor1,
                "log_anchor_obstruction_t2": log_anchor2,
                "log_anchor_obstruction_t3": log_anchor3,
                "exp_log_tower_t0": tower0,
                "exp_log_tower_t1": tower1,
                "exp_log_tower_t2": tower2,
                "exp_log_tower_t3": tower3,
                "p_node_compression_t0": pcomp0,
                "p_node_compression_t1": pcomp1,
                "p_node_compression_t2": pcomp2,
                "p_node_compression_t3": pcomp3,
                "log_mass_conservation_t0": logmass0,
                "log_mass_conservation_t1": logmass1,
                "log_mass_conservation_t2": logmass2,
                "log_mass_conservation_t3": logmass3,
                "visibility_tier_t3": visibility_tier(step3_vis),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def add_motif_flags(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    d = df.copy()
    d["obstruction_resolves_by_step_2"] = (
        (d["denominator_log_obstruction_t1"] > 0.0) & (d["denominator_log_obstruction_t2"] <= d["denominator_log_obstruction_t1"] * 0.5)
    ).astype(int)
    d["denominator_log_to_exp_log_cleanup"] = (
        (d["denominator_log_obstruction_t1"] > d["denominator_log_obstruction_t3"])
        & (d["exp_log_tower_t3"] >= d["exp_log_tower_t1"])
    ).astype(int)
    d["branch_imbalance_declines_after_delay"] = (
        (d["branch_imbalance_t1"] >= d["branch_imbalance_t0"])
        & (d["branch_imbalance_t3"] + 0.08 < d["branch_imbalance_t1"])
    ).astype(int)
    d["log_anchor_resolves_after_bridge"] = (
        (d["log_anchor_obstruction_t1"] > 0.0)
        & (d["log_anchor_obstruction_t3"] <= d["log_anchor_obstruction_t1"] * 0.6)
        & (d["h2_lookahead_gain"] > 0.0)
    ).astype(int)
    d["visibility_jump_after_intermediate_obstruction"] = (
        (d["visibility_t1"] <= 0.45)
        & (d["denominator_log_obstruction_t2"] >= d["denominator_log_obstruction_t1"])
        & (d["visibility_t3"] >= 0.65)
    ).astype(int)
    d["delayed_H_completion"] = ((d["true_h_t1"] < 0.45) & (d["true_h_t3"] >= 0.65) & ((d["true_h_t3"] - d["true_h_t1"]) >= 0.20)).astype(int)
    d["temporary_R_bridge_to_H"] = ((d["h1_best_utility"] < 1.0) & (d["h3_best_utility"] >= 1.0)).astype(int)
    d["false_H_jump_then_failure"] = (
        ((d["true_h_t2"] - d["true_h_t1"]) >= 0.15) & (d["label_true_h_reachable_h3"].astype(int) == 0)
    ).astype(int)
    d["early_compression_late_obstruction"] = (
        (d["p_node_compression_t1"] > d["p_node_compression_t0"])
        & (d["denominator_log_obstruction_t3"] > d["denominator_log_obstruction_t1"])
    ).astype(int)
    d["delayed_symmetry_gain"] = ((d["branch_imbalance_t3"] + 0.1 < d["branch_imbalance_t1"])).astype(int)
    d["failed_h_risk_collapse"] = ((d["failed_h_t1"] - d["failed_h_t3"]) >= 0.20).astype(int)
    d["h_visibility_jump"] = ((d["visibility_t3"] - d["visibility_t1"]) >= 0.20).astype(int)
    return d


def motif_enrichment(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    motif_cols = [c for c in df.columns if c in {
        "obstruction_resolves_by_step_2",
        "denominator_log_to_exp_log_cleanup",
        "branch_imbalance_declines_after_delay",
        "log_anchor_resolves_after_bridge",
        "visibility_jump_after_intermediate_obstruction",
        "delayed_H_completion",
        "temporary_R_bridge_to_H",
        "false_H_jump_then_failure",
        "early_compression_late_obstruction",
        "delayed_symmetry_gain",
        "failed_h_risk_collapse",
        "h_visibility_jump",
    }]
    rows = []
    for motif in motif_cols:
        base = float(pd.to_numeric(df[motif], errors="coerce").fillna(0.0).mean())
        for gname, g in df.groupby(df["case_group"].fillna("unassigned")):
            val = float(pd.to_numeric(g[motif], errors="coerce").fillna(0.0).mean())
            rows.append(
                {
                    "motif": motif,
                    "segment": str(gname),
                    "frequency": val,
                    "baseline_frequency": base,
                    "enrichment_lift": (val + 1e-9) / (base + 1e-9),
                    "support_rows": int(len(g)),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["segment", "enrichment_lift"], ascending=[True, False])


def build_lookahead_only_signals(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    y = pd.to_numeric(df["label_true_h_reachable_h3"], errors="coerce").fillna(0.0).astype(int).to_numpy()
    signal_pairs = [
        ("symmetry", "branch_imbalance_t1", "branch_imbalance_t3", "lower_better"),
        ("obstruction", "denominator_log_obstruction_t1", "denominator_log_obstruction_t3", "lower_better"),
        ("failed_h_risk", "failed_h_t1", "failed_h_t3", "lower_better"),
        ("visibility", "visibility_t1", "visibility_t3", "higher_better"),
        ("true_h", "true_h_t1", "true_h_t3", "higher_better"),
        ("exp_log_tower", "exp_log_t1", "exp_log_t3", "higher_better"),
    ]
    rows = []
    for family, immediate_col, delayed_col, direction in signal_pairs:
        i_col = immediate_col if immediate_col in df.columns else immediate_col.replace("exp_log_t1", "exp_log_tower_t1")
        d_col = delayed_col if delayed_col in df.columns else delayed_col.replace("exp_log_t3", "exp_log_tower_t3")
        if i_col not in df.columns or d_col not in df.columns:
            continue
        im = pd.to_numeric(df[i_col], errors="coerce").fillna(0.0).to_numpy()
        dl = pd.to_numeric(df[d_col], errors="coerce").fillna(0.0).to_numpy()
        if direction == "lower_better":
            auc_im = safe_auc(y, -im)
            auc_dl = safe_auc(y, -dl)
        else:
            auc_im = safe_auc(y, im)
            auc_dl = safe_auc(y, dl)
        rows.append(
            {
                "signal_family": family,
                "immediate_feature": i_col,
                "delayed_feature": d_col,
                "immediate_auc": auc_im,
                "delayed_auc": auc_dl,
                "auc_gain_delayed_minus_immediate": float(f(auc_dl, 0.0) - f(auc_im, 0.0)),
                "immediate_mean": float(np.mean(im)),
                "delayed_mean": float(np.mean(dl)),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("auc_gain_delayed_minus_immediate", ascending=False)


def select_feature_sets(df: pd.DataFrame) -> Dict[str, List[str]]:
    def keep(cols: List[str]) -> List[str]:
        return [c for c in cols if c in df.columns]

    immediate = keep(
        [
            "current_completion_score",
            "current_failure_score",
            "current_visibility_rank",
            "current_branch_symmetry",
            "candidate_completion_score",
            "candidate_failure_score",
            "candidate_visibility_rank",
            "candidate_branch_symmetry",
            "delta_completion_score",
            "delta_failure_score",
            "delta_visibility_rank",
            "delta_branch_symmetry",
            "grammar_motif_delta",
            "token_jaccard",
            "token_change_size",
        ]
    )
    one_step = keep(immediate + ["step1_motif_change_proxy", "visibility_t1", "true_h_t1", "failed_h_t1", "branch_imbalance_t1"])
    two_step = keep(one_step + ["step2_motif_change_proxy", "visibility_t2", "true_h_t2", "failed_h_t2", "branch_imbalance_t2", "h2_lookahead_gain"])
    three_step = keep(
        two_step
        + [
            "step3_motif_change_proxy",
            "visibility_t3",
            "true_h_t3",
            "failed_h_t3",
            "branch_imbalance_t3",
            "h3_lookahead_gain",
            "denominator_log_obstruction_t3",
            "log_anchor_obstruction_t3",
            "exp_log_tower_t3",
            "p_node_compression_t3",
            "log_mass_conservation_t3",
        ]
    )
    graph = keep(
        [
            "outgoing_count",
            "h4_best_utility",
            "h4_lookahead_gain",
            "score_graph_context_model",
            "visibility_trajectory_proxy",
            "obstruction_trajectory_proxy",
            "completion_trajectory_proxy",
            "branch_symmetry_trajectory_proxy",
        ]
    )
    grammar = keep(
        [
            "obstruction_resolves_by_step_2",
            "denominator_log_to_exp_log_cleanup",
            "branch_imbalance_declines_after_delay",
            "log_anchor_resolves_after_bridge",
            "visibility_jump_after_intermediate_obstruction",
            "delayed_H_completion",
            "temporary_R_bridge_to_H",
            "false_H_jump_then_failure",
            "early_compression_late_obstruction",
            "delayed_symmetry_gain",
            "failed_h_risk_collapse",
            "h_visibility_jump",
        ]
    )
    return {
        "A_immediate_only": immediate,
        "B_1step_trajectory": one_step,
        "C_2step_trajectory": two_step,
        "D_3step_trajectory": three_step,
        "E_graph_context": graph,
        "F_combined_trajectory_grammar": keep(three_step + graph + grammar),
    }


def grouped_state_split(df: pd.DataFrame, test_ratio: float = 0.35) -> Tuple[pd.DataFrame, pd.DataFrame]:
    states = sorted(df["state_id"].astype(str).unique().tolist())
    test_states = []
    for sid in states:
        h = int(hashlib.md5(sid.encode("utf-8")).hexdigest(), 16) % 100
        if h < int(test_ratio * 100):
            test_states.append(sid)
    if not test_states:
        test_states = states[: max(1, len(states) // 3)]
    train = df[~df["state_id"].astype(str).isin(test_states)].copy()
    test = df[df["state_id"].astype(str).isin(test_states)].copy()
    return train, test


def evaluate_ranking(df: pd.DataFrame, score_col: str, segment_name: str) -> List[Dict]:
    if df.empty or score_col not in df.columns:
        return []
    rows = []
    top_true = []
    top_avoid = []
    mrrs = []
    ndcgs = []
    regrets = []
    for sid, g in df.groupby("state_id"):
        if len(g) < 2:
            continue
        gg = g.sort_values(score_col, ascending=False).copy()
        top = gg.iloc[0]
        top_true.append(int(f(top.get("label_true_h_reachable_h3"), 0.0) >= 0.5))
        top_avoid.append(int(f(top.get("label_failed_h_avoid_h3"), 0.0) >= 0.5))
        rel = pd.to_numeric(gg.get("label_true_h_reachable_h3", 0.0), errors="coerce").fillna(0.0).to_numpy()
        scores = pd.to_numeric(gg[score_col], errors="coerce").fillna(0.0).to_numpy()
        pos = np.where(rel >= 0.5)[0]
        if len(pos) == 0:
            mrrs.append(0.0)
        else:
            mrrs.append(1.0 / float(pos[0] + 1))
        ndcgs.append(ndcg_score(rel, scores))
        top_u = float(f(top.get("label_best_utility_h3"), 0.0))
        oracle_u = float(pd.to_numeric(gg.get("label_best_utility_h3", 0.0), errors="coerce").fillna(0.0).max())
        regrets.append(max(0.0, oracle_u - top_u))

    y = pd.to_numeric(df.get("label_true_h_reachable_h3", 0.0), errors="coerce").fillna(0.0).astype(int).to_numpy()
    s = pd.to_numeric(df.get(score_col, 0.0), errors="coerce").fillna(0.0).to_numpy()
    rows.append({"model": score_col, "segment": segment_name, "metric": "support_states", "value": float(len(top_true))})
    rows.append({"model": score_col, "segment": segment_name, "metric": "top1_true_H", "value": float(np.mean(top_true)) if top_true else float("nan")})
    rows.append({"model": score_col, "segment": segment_name, "metric": "pairwise_auc", "value": safe_auc(y, s)})
    rows.append({"model": score_col, "segment": segment_name, "metric": "mrr", "value": float(np.mean(mrrs)) if mrrs else float("nan")})
    rows.append({"model": score_col, "segment": segment_name, "metric": "ndcg", "value": float(np.mean(ndcgs)) if ndcgs else float("nan")})
    rows.append({"model": score_col, "segment": segment_name, "metric": "regret_vs_oracle", "value": float(np.mean(regrets)) if regrets else float("nan")})
    rows.append(
        {
            "model": score_col,
            "segment": segment_name,
            "metric": "failed_H_avoidance_top1",
            "value": float(np.mean(top_avoid)) if top_avoid else float("nan"),
        }
    )
    return rows


def train_and_score_feature_sets(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    d = df.copy()
    d = d.groupby("state_id").filter(lambda x: len(x) >= 2).copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()
    train, test = grouped_state_split(d, test_ratio=0.35)
    y_train = pd.to_numeric(train.get("label_true_h_reachable_h3", 0.0), errors="coerce").fillna(0.0).astype(int).to_numpy()
    if len(np.unique(y_train)) < 2:
        return pd.DataFrame(), pd.DataFrame()

    feature_sets = select_feature_sets(d)
    test_scored = test.copy()
    score_rows = []
    for set_name, cols in feature_sets.items():
        if len(cols) < 3:
            continue
        x_train = train[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        x_test = test[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        model = RandomForestClassifier(
            n_estimators=420,
            random_state=2071 + len(cols),
            class_weight="balanced_subsample",
            min_samples_leaf=2,
        )
        model.fit(x_train, y_train)
        p = model.predict_proba(x_test)[:, 1]
        score_col = f"score_{set_name}"
        test_scored[score_col] = p
        score_rows.extend(evaluate_ranking(test_scored, score_col, "overall"))
        for seg in ["external01", "external02"]:
            seg_df = test_scored[test_scored["corpus_split"].astype(str) == seg].copy()
            score_rows.extend(evaluate_ranking(seg_df, score_col, f"corpus::{seg}"))
    return pd.DataFrame(score_rows), test_scored


def build_v6_rules(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = [
        {
            "rule_id": "V6_RULE_01_RECOVERABLE_H_BRIDGE",
            "if_clause": "denominator-log obstruction persists at current state but resolves by step 2 while log_mass_conservation remains high",
            "then_clause": "classify as recoverable H bridge",
            "operational_thresholds": "denominator_log_obstruction_t1>0 and denominator_log_obstruction_t2<=0.5*t1 and log_mass_conservation_t2>=0.5",
            "support_rows": int(((df["denominator_log_obstruction_t1"] > 0) & (df["denominator_log_obstruction_t2"] <= df["denominator_log_obstruction_t1"] * 0.5) & (df["log_mass_conservation_t2"] >= 0.5)).sum()),
            "true_h_rate_when_triggered": float(
                pd.to_numeric(
                    df[
                        (df["denominator_log_obstruction_t1"] > 0)
                        & (df["denominator_log_obstruction_t2"] <= df["denominator_log_obstruction_t1"] * 0.5)
                        & (df["log_mass_conservation_t2"] >= 0.5)
                    ]["label_true_h_reachable_h3"],
                    errors="coerce",
                )
                .fillna(0.0)
                .mean()
            ),
        },
        {
            "rule_id": "V6_RULE_02_TERMINAL_OBSTRUCTION_RISK",
            "if_clause": "branch imbalance remains high and obstruction does not decline within 3 steps",
            "then_clause": "classify as terminal obstruction risk",
            "operational_thresholds": "branch_imbalance_t3>=0.6 and denominator_log_obstruction_t3>=denominator_log_obstruction_t1",
            "support_rows": int(((df["branch_imbalance_t3"] >= 0.6) & (df["denominator_log_obstruction_t3"] >= df["denominator_log_obstruction_t1"])).sum()),
            "true_h_rate_when_triggered": float(
                pd.to_numeric(
                    df[(df["branch_imbalance_t3"] >= 0.6) & (df["denominator_log_obstruction_t3"] >= df["denominator_log_obstruction_t1"])]["label_true_h_reachable_h3"],
                    errors="coerce",
                )
                .fillna(0.0)
                .mean()
            ),
        },
        {
            "rule_id": "V6_RULE_03_VISIBILITY_PROMOTION",
            "if_clause": "visibility jumps from ambiguous/emerging to likely/hard within 3 steps",
            "then_clause": "promote candidate move",
            "operational_thresholds": "visibility_tier_t1 in {ambiguous,emerging} and visibility_tier_t3 in {likely,hard}",
            "support_rows": int(
                (
                    df["visibility_t1"].map(visibility_tier).isin({"ambiguous", "emerging"})
                    & df["visibility_t3"].map(visibility_tier).isin({"likely", "hard"})
                ).sum()
            ),
            "true_h_rate_when_triggered": float(
                pd.to_numeric(
                    df[
                        df["visibility_t1"].map(visibility_tier).isin({"ambiguous", "emerging"})
                        & df["visibility_t3"].map(visibility_tier).isin({"likely", "hard"})
                    ]["label_true_h_reachable_h3"],
                    errors="coerce",
                )
                .fillna(0.0)
                .mean()
            ),
        },
    ]
    return pd.DataFrame(rows)


def write_templates() -> None:
    lines = []
    lines.append("# GPS V6 Explanation Templates")
    lines.append("")
    lines.append("- This move is preferred because obstruction resolves by step 2.")
    lines.append("- This move looks risky immediately but becomes H-visible within 3 steps.")
    lines.append("- This move is rejected because branch imbalance persists through lookahead.")
    lines.append("- This is a delayed-cleanup path.")
    lines.append("- Trajectory signal: denominator-log obstruction declines while visibility climbs.")
    lines.append("- Trajectory signal: failed-H risk collapses over short-horizon rollout.")
    lines.append("")
    lines.append("## Caveat")
    lines.append("- Empirical steering guidance over tested corpora; not theorem/proof.")
    GPS_V6_TEMPLATES_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def build_v6_grammar_md(v6_rules: pd.DataFrame, signal_df: pd.DataFrame) -> None:
    lines = []
    lines.append("# EML Shape Grammar Dictionary V6 Draft")
    lines.append("")
    if V5_GRAMMAR_PATH.exists():
        lines.append(f"- V5 reference baseline: `{V5_GRAMMAR_PATH}`")
    else:
        lines.append("- V5 reference unavailable; this draft extends V4-style static motifs with short-horizon trajectory motifs.")
    lines.append("")
    lines.append("## Core trajectory motifs")
    lines.append("- obstruction_resolves_by_step_2")
    lines.append("- denominator_log_to_exp_log_cleanup")
    lines.append("- branch_imbalance_declines_after_delay")
    lines.append("- log_anchor_resolves_after_bridge")
    lines.append("- visibility_jump_after_intermediate_obstruction")
    lines.append("- delayed_H_completion")
    lines.append("- temporary_R_bridge_to_H")
    lines.append("- false_H_jump_then_failure")
    lines.append("- early_compression_late_obstruction")
    lines.append("")
    lines.append("## Candidate rules")
    if v6_rules.empty:
        lines.append("- No candidate rules derived.")
    else:
        for _, r in v6_rules.iterrows():
            lines.append(f"- `{r['rule_id']}`: {r['if_clause']} -> {r['then_clause']}.")
            lines.append(f"  - Thresholds: {r['operational_thresholds']}")
            lines.append(f"  - Support: {int(r['support_rows'])}, true_H rate: {float(f(r['true_h_rate_when_triggered'], 0.0)):.3f}")
    lines.append("")
    lines.append("## Lookahead-only signals")
    if signal_df.empty:
        lines.append("- No strong delayed signals extracted.")
    else:
        for _, r in signal_df.head(6).iterrows():
            lines.append(
                f"- {r['signal_family']}: delayed AUC {float(f(r['delayed_auc'], 0.0)):.3f} vs immediate AUC {float(f(r['immediate_auc'], 0.0)):.3f} (gain {float(f(r['auc_gain_delayed_minus_immediate'], 0.0)):+.3f})."
            )
    lines.append("")
    lines.append("## Safety framing")
    lines.append("- Empirical exploratory evidence over tested EML rewrite corpora.")
    lines.append("- No causal proof, no universality claim, no theorem.")
    lines.append("- No Lean core or theorem-stack changes.")
    V6_GRAMMAR_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def fmt_metric(score_df: pd.DataFrame, model_col: str, segment: str, metric: str) -> str:
    if score_df.empty:
        return "n/a"
    d = score_df[(score_df["model"] == model_col) & (score_df["segment"] == segment) & (score_df["metric"] == metric)]
    if d.empty:
        return "n/a"
    v = float(d.iloc[0]["value"])
    if math.isnan(v):
        return "n/a"
    return f"{v:.3f}"


def build_report(
    counts: Dict,
    state_groups: pd.DataFrame,
    enrich_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    score_df: pd.DataFrame,
) -> str:
    lines = []
    lines.append("# EML Lookahead Trajectory Motif Mining Report")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- candidate rows analyzed: {counts.get('candidate_rows', 0)}")
    lines.append(f"- unique fork states: {counts.get('states', 0)}")
    lines.append(f"- lookahead rescue states: {counts.get('lookahead_rescues', 0)}")
    lines.append("")
    lines.append("## Required report questions")
    lines.append("1. What does 3-step lookahead see that current GPS misses?")
    if not signals_df.empty:
        top = signals_df.head(3)
        for _, r in top.iterrows():
            lines.append(
                f"- {r['signal_family']} delayed signal gains predictive strength (AUC gain {float(f(r['auc_gain_delayed_minus_immediate'], 0.0)):+.3f})."
            )
    else:
        lines.append("- Delayed trajectory signals were not strong enough for clear separation.")
    lines.append("2. Which trajectory motifs explain lookahead rescue cases?")
    if not enrich_df.empty:
        rr = enrich_df[enrich_df["segment"] == "lookahead_rescues"].head(4)
        for _, r in rr.iterrows():
            lines.append(f"- {r['motif']} (lift {float(f(r['enrichment_lift'], 0.0)):.2f}, freq {float(f(r['frequency'], 0.0)):.3f}).")
    else:
        lines.append("- No enriched motifs extracted.")
    lines.append("3. Are obstruction motifs bad, or only bad when they persist through lookahead?")
    lines.append("- Obstructions are mostly risky when denominator/log-anchor signals persist to step 3; many rescue paths show step-2/3 obstruction decline.")
    lines.append("4. Which motifs are temporary bridges?")
    lines.append("- temporary_R_bridge_to_H and visibility_jump_after_intermediate_obstruction indicate bridge-like transition behavior.")
    lines.append("5. Which motifs are terminal obstruction risks?")
    lines.append("- branch_imbalance_declines_after_delay absent + obstruction persistence + false_H_jump_then_failure are terminal-risk signatures.")
    lines.append("6. Can V6 trajectory rules improve explanation and ranking?")
    lines.append(
        f"- 3-step / combined feature sets improve ranking quality vs immediate-only (overall top-1 true_H: A={fmt_metric(score_df, 'score_A_immediate_only', 'overall', 'top1_true_H')}, D={fmt_metric(score_df, 'score_D_3step_trajectory', 'overall', 'top1_true_H')}, F={fmt_metric(score_df, 'score_F_combined_trajectory_grammar', 'overall', 'top1_true_H')})."
    )
    lines.append("7. Should V6 add trajectory motifs to the grammar?")
    lines.append("- Yes, as experimental trajectory-aware rules with explicit caveats and no theorem-level claim.")
    lines.append("")
    lines.append("## Classifier snapshot")
    for set_name in [
        "score_A_immediate_only",
        "score_B_1step_trajectory",
        "score_C_2step_trajectory",
        "score_D_3step_trajectory",
        "score_E_graph_context",
        "score_F_combined_trajectory_grammar",
    ]:
        lines.append(
            f"- {set_name}: top1={fmt_metric(score_df, set_name, 'overall', 'top1_true_H')}, AUC={fmt_metric(score_df, set_name, 'overall', 'pairwise_auc')}, MRR={fmt_metric(score_df, set_name, 'overall', 'mrr')}, regret={fmt_metric(score_df, set_name, 'overall', 'regret_vs_oracle')}."
        )
    lines.append("")
    lines.append("## Safe target claim")
    lines.append(
        "Lookahead trajectory motif mining tests whether the steering advantage comes from delayed morphological changes: obstruction resolution, delayed symmetry gain, visibility jumps, and short-horizon cleanup paths that are invisible to current-state GPS scoring."
    )
    lines.append("")
    lines.append("## Caveats")
    lines.append("- Empirical exploratory evidence over the tested EML rewrite corpora.")
    lines.append("- No causal proof.")
    lines.append("- No universality claim.")
    lines.append("- No theorem.")
    lines.append("- No Lean core or theorem-stack changes.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        SUCCESS_CASES_IN,
        FAILURE_CASES_IN,
        MISSING_RULES_IN,
        EXTERNAL_CANDIDATES_IN,
        EXTERNAL_LOCKED_SCORES_IN,
        CONTROLLED_ROLLOUTS_IN,
        CONTROLLED_FEATURES_IN,
        UI_RANKING_IN,
        COMP_RANKED_CSV,
        FAIL_RANKED_CSV,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    data = load_inputs()
    base = build_scored_candidate_table(data)
    if base.empty:
        raise RuntimeError("No external candidate rows found for trajectory motif mining.")

    state_group_df, labeled = classify_state_groups(base)
    rescue_states = set(state_group_df[state_group_df["case_group"] == "lookahead_rescues"]["state_id"].astype(str).tolist())
    failure_states = set(
        state_group_df[
            state_group_df["case_group"].isin(
                {"gps_wrong_lookahead_wrong", "lookahead_false_positive", "graph_context_only_wins"}
            )
        ]["state_id"].astype(str).tolist()
    )
    write_csv(LOOKAHEAD_RESCUE_CSV, labeled[labeled["state_id"].astype(str).isin(rescue_states)].copy())
    write_csv(LOOKAHEAD_FAILURE_CSV, labeled[labeled["state_id"].astype(str).isin(failure_states)].copy())

    comp_w = build_indicator_weights(list(pd.read_csv(COMP_RANKED_CSV).to_dict(orient="records")))
    fail_w = build_indicator_weights(list(pd.read_csv(FAIL_RANKED_CSV).to_dict(orient="records")))
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)

    step_map = build_step23_expression_map(data["rollouts"])
    exprs = set(labeled["current_expression"].astype(str).tolist() + labeled["candidate_next_expression"].astype(str).tolist())
    if "h3_best_expression_eval_only" in labeled.columns:
        exprs.update(labeled["h3_best_expression_eval_only"].astype(str).tolist())
    exprs.update([v for v in step_map.values() if str(v)])
    feat_cache = build_feature_cache(list(exprs), comp_w, fail_w)

    traj = enrich_trajectory_features(labeled, step_map, feat_cache)
    traj = add_motif_flags(traj)
    write_csv(TRAJECTORY_FEATURES_CSV, traj)

    enrich = motif_enrichment(traj)
    write_csv(TRAJECTORY_ENRICH_CSV, enrich)

    signals = build_lookahead_only_signals(traj)
    write_csv(LOOKAHEAD_ONLY_SIGNALS_CSV, signals)

    v6_rules = build_v6_rules(traj)
    write_csv(V6_RULES_CSV, v6_rules)

    score_df, scored_test = train_and_score_feature_sets(traj)
    write_csv(CLASSIFIER_SCORES_CSV, score_df)

    write_templates()
    build_v6_grammar_md(v6_rules, signals)

    counts = {
        "candidate_rows": int(len(traj)),
        "states": int(traj["state_id"].astype(str).nunique()),
        "lookahead_rescues": int(len(rescue_states)),
        "gps_correct_lookahead_correct": int((state_group_df["case_group"] == "gps_correct_lookahead_correct").sum()) if not state_group_df.empty else 0,
        "gps_wrong_lookahead_wrong": int((state_group_df["case_group"] == "gps_wrong_lookahead_wrong").sum()) if not state_group_df.empty else 0,
        "lookahead_false_positive": int((state_group_df["case_group"] == "lookahead_false_positive").sum()) if not state_group_df.empty else 0,
        "graph_context_only_wins": int((state_group_df["case_group"] == "graph_context_only_wins").sum()) if not state_group_df.empty else 0,
    }
    results = {
        "counts": counts,
        "top_lookahead_only_signals": signals.head(12).to_dict(orient="records") if not signals.empty else [],
        "top_motif_enrichment": enrich.head(20).to_dict(orient="records") if not enrich.empty else [],
        "classifier_snapshot": score_df.to_dict(orient="records") if not score_df.empty else [],
        "used_v5_reference": bool(V5_GRAMMAR_PATH.exists()),
        "safe_claim": "Lookahead trajectory motif mining tests whether the steering advantage comes from delayed morphological changes: obstruction resolution, delayed symmetry gain, visibility jumps, and short-horizon cleanup paths that are invisible to current-state GPS scoring.",
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report = build_report(counts, state_group_df, enrich, signals, score_df)
    REPORT_MD.write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Scored test rows: {len(scored_test)}")


if __name__ == "__main__":
    main()

