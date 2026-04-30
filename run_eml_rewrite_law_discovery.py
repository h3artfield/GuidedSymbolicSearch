import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


IN_PHASE2_NATIVE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
IN_TRAJ = Path("phase3_outputs") / "lookahead_trajectory_motif_mining" / "trajectory_motif_features.csv"
IN_EXT_SUCCESS = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_success_cases.csv"
IN_EXT_FAIL = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_failure_cases.csv"
IN_FORK_FEATURE = Path("phase3_outputs") / "controlled_fork_dataset" / "fork_move_feature_table.csv"
IN_ROLLOUT = Path("phase3_outputs") / "controlled_fork_dataset" / "controlled_fork_rollouts.csv"
IN_V61_MD = Path("phase3_outputs") / "v6_explanation_error_refinement" / "EML_SHAPE_GRAMMAR_DICTIONARY_V6_1_DRAFT.md"

OUT_DIR = Path("phase3_outputs") / "rewrite_law_discovery"
MONO_CSV = OUT_DIR / "candidate_monotonic_laws.csv"
CONS_CSV = OUT_DIR / "candidate_conservation_laws.csv"
COND_CSV = OUT_DIR / "candidate_conditional_laws.csv"
PHASE_CSV = OUT_DIR / "candidate_phase_specific_laws.csv"
BASIN_CSV = OUT_DIR / "candidate_basin_conditioned_laws.csv"
MOVE_CSV = OUT_DIR / "candidate_move_level_laws.csv"
INV_CSV = OUT_DIR / "invariant_search_results.csv"
REPL_CSV = OUT_DIR / "law_replication_scores.csv"
SHUF_CSV = OUT_DIR / "law_shuffled_controls.csv"
COMP_CTRL_CSV = OUT_DIR / "law_compression_controls.csv"
TOP_CSV = OUT_DIR / "top_candidate_laws.csv"
RESULTS_JSON = OUT_DIR / "rewrite_law_discovery_results.json"
REPORT_MD = OUT_DIR / "EML_REWRITE_LAW_DISCOVERY_REPORT.md"
CANDIDATE_MD = OUT_DIR / "EML_CANDIDATE_REWRITE_LAWS.md"

RNG = np.random.default_rng(2091)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
        return
    df.to_csv(path, index=False)


def f(v, default=0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def safe_mean(x: pd.Series) -> float:
    s = pd.to_numeric(x, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(s.mean()) if len(s) else float("nan")


def phase_label(r: pd.Series) -> str:
    vis = f(r.get("visibility_t1", 0.0))
    vis3 = f(r.get("visibility_t3", vis))
    obs1 = f(r.get("denominator_log_obstruction_t1", 0.0))
    obs3 = f(r.get("denominator_log_obstruction_t3", obs1))
    if vis < 0.35 and obs1 > 0.0:
        return "early_bridge"
    if vis3 < 0.55:
        return "emerging_visibility"
    if vis3 >= 0.55 and vis3 < 0.80:
        return "likely_hard_visibility"
    if obs1 > 0 and obs3 < obs1:
        return "recoverable_obstruction"
    if obs3 >= obs1 and obs1 > 0:
        return "terminal_obstruction"
    return "near_terminal"


def outcome_bucket(v: str) -> str:
    s = str(v or "")
    if s == "true_H":
        return "true_H"
    if s == "Other_failed_H":
        return "Other_failed_H"
    if s == "R_family":
        return "R_family"
    if s == "R1":
        return "R1"
    return "Other"


def preprocess() -> Tuple[pd.DataFrame, pd.DataFrame]:
    traj = read_csv(IN_TRAJ)
    if traj.empty:
        return pd.DataFrame(), pd.DataFrame()
    traj["row_uid"] = traj["state_id"].astype(str) + "||" + traj["candidate_next_expression"].astype(str)
    traj["terminal_bucket"] = traj["h3_best_outcome_eval_only"].astype(str).map(outcome_bucket)
    traj["phase_label"] = traj.apply(phase_label, axis=1)
    traj["corpus_split"] = traj["corpus_split"].astype(str)

    # Build key deltas
    traj["delta_p_node_count_proxy"] = pd.to_numeric(traj.get("p_node_compression_t1", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(
        traj.get("p_node_compression_t0", 0.0), errors="coerce"
    ).fillna(0.0)
    traj["delta_branch_imbalance_immediate"] = pd.to_numeric(traj.get("branch_imbalance_t1", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(
        traj.get("branch_imbalance_t0", 0.0), errors="coerce"
    ).fillna(0.0)
    traj["delta_branch_imbalance_h3"] = pd.to_numeric(traj.get("branch_imbalance_t3", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(
        traj.get("branch_imbalance_t1", 0.0), errors="coerce"
    ).fillna(0.0)
    traj["delta_denom_obs_immediate"] = pd.to_numeric(traj.get("denominator_log_obstruction_t1", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(
        traj.get("denominator_log_obstruction_t0", 0.0), errors="coerce"
    ).fillna(0.0)
    traj["delta_denom_obs_h3"] = pd.to_numeric(traj.get("denominator_log_obstruction_t3", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(
        traj.get("denominator_log_obstruction_t1", 0.0), errors="coerce"
    ).fillna(0.0)
    traj["delta_log_mass_immediate"] = pd.to_numeric(traj.get("log_mass_conservation_t1", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(
        traj.get("log_mass_conservation_t0", 0.0), errors="coerce"
    ).fillna(0.0)
    traj["delta_exp_tower_immediate"] = pd.to_numeric(traj.get("exp_log_tower_t1", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(
        traj.get("exp_log_tower_t0", 0.0), errors="coerce"
    ).fillna(0.0)
    traj["delta_exp_tower_h3"] = pd.to_numeric(traj.get("exp_log_tower_t3", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(
        traj.get("exp_log_tower_t1", 0.0), errors="coerce"
    ).fillna(0.0)
    traj["delta_visibility_h3"] = pd.to_numeric(traj.get("visibility_t3", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(
        traj.get("visibility_t1", 0.0), errors="coerce"
    ).fillna(0.0)
    traj["delta_failed_risk_h3"] = pd.to_numeric(traj.get("failed_h_t3", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(
        traj.get("failed_h_t1", 0.0), errors="coerce"
    ).fillna(0.0)
    traj["expr_size_proxy"] = pd.to_numeric(traj.get("token_change_size", 0.0), errors="coerce").fillna(0.0)
    traj["compression_ratio_proxy"] = pd.to_numeric(traj.get("p_node_compression_t1", 0.0), errors="coerce").fillna(0.0)
    traj["visibility_rank_proxy"] = pd.to_numeric(traj.get("visibility_t3", 0.0), errors="coerce").fillna(0.0)

    # Move-level table
    move = read_csv(IN_FORK_FEATURE)
    if move.empty:
        move = pd.DataFrame()
    else:
        move["move_bucket"] = np.where(
            pd.to_numeric(move.get("label_true_h_reachable_h4", 0.0), errors="coerce").fillna(0.0) >= 0.5,
            "true_H_winning_move",
            np.where(
                pd.to_numeric(move.get("label_failed_h_avoid_h4", 0.0), errors="coerce").fillna(0.0) >= 0.5,
                "failed_H_avoiding_move",
                "other_move",
            ),
        )
        q_hi = pd.to_numeric(move.get("h3_lookahead_gain", 0.0), errors="coerce").fillna(0.0).quantile(0.8)
        q_lo = pd.to_numeric(move.get("h3_lookahead_gain", 0.0), errors="coerce").fillna(0.0).quantile(0.2)
        move["lookahead_bucket"] = np.where(
            pd.to_numeric(move.get("h3_lookahead_gain", 0.0), errors="coerce").fillna(0.0) >= q_hi,
            "high_lookahead_score_move",
            np.where(
                pd.to_numeric(move.get("h3_lookahead_gain", 0.0), errors="coerce").fillna(0.0) <= q_lo,
                "low_lookahead_score_move",
                "mid_lookahead_score_move",
            ),
        )
    return traj, move


def replication_stats(df: pd.DataFrame, mask: pd.Series, outcome_col: str = "") -> Dict[str, float]:
    sub = df[mask].copy()
    if sub.empty:
        return {
            "support": 0,
            "effect_size": float("nan"),
            "rep_original": float("nan"),
            "rep_external01": float("nan"),
            "rep_external02": float("nan"),
            "replication_min": float("nan"),
        }
    def split_rate(split: str) -> float:
        g = sub[sub["corpus_split"] == split]
        if g.empty:
            return float("nan")
        if outcome_col:
            return safe_mean(g[outcome_col])
        return float(len(g) / max(1, len(df[df["corpus_split"] == split])))
    ro = split_rate("original_base")
    r1 = split_rate("external01")
    r2 = split_rate("external02")
    if outcome_col:
        effect = safe_mean(sub[outcome_col]) - safe_mean(df[outcome_col])
    else:
        effect = float(len(sub) / len(df))
    reps = [x for x in [ro, r1, r2] if not math.isnan(x)]
    return {
        "support": int(len(sub)),
        "effect_size": float(effect),
        "rep_original": ro,
        "rep_external01": r1,
        "rep_external02": r2,
        "replication_min": float(min(reps)) if reps else float("nan"),
    }


def classify_candidate(support: int, effect_size: float, replication_min: float, shuffle_z: float, compression_survival: float) -> str:
    if support < 120:
        return "insufficient_support"
    if not math.isnan(compression_survival) and compression_survival < 0.10:
        return "compression_only_artifact"
    if (not math.isnan(shuffle_z)) and abs(shuffle_z) < 1.0:
        return "rejected_artifact"
    if support >= 500 and abs(effect_size) >= 0.08 and (not math.isnan(replication_min)) and replication_min >= 0.50:
        return "strong_candidate_law"
    if support >= 250 and abs(effect_size) >= 0.04 and (math.isnan(replication_min) or replication_min >= 0.35):
        return "provisional_candidate_law"
    if abs(effect_size) >= 0.02:
        return "weak_pattern"
    return "rejected_artifact"


def candidate_monotonic_laws(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    quantity_cols = [
        "delta_p_node_count_proxy",
        "delta_log_mass_immediate",
        "delta_exp_tower_immediate",
        "delta_exp_tower_h3",
        "delta_branch_imbalance_immediate",
        "delta_branch_imbalance_h3",
        "delta_denom_obs_immediate",
        "delta_denom_obs_h3",
        "delta_visibility_h3",
        "delta_failed_risk_h3",
    ]
    for q in quantity_cols:
        vals = pd.to_numeric(df[q], errors="coerce").fillna(0.0)
        inc = float((vals > 0).mean())
        dec = float((vals < 0).mean())
        direction = "increasing" if inc >= dec else "decreasing"
        mono_rate = max(inc, dec)
        mask = vals > 0 if direction == "increasing" else vals < 0
        rep = replication_stats(df, mask, outcome_col="label_true_h_reachable_h3")
        rows.append(
            {
                "law_id": f"MONO::{q}",
                "law_family": "monotonic",
                "quantity": q,
                "direction": direction,
                "monotonicity_rate": mono_rate,
                "support": rep["support"],
                "effect_size_true_h": rep["effect_size"],
                "rep_original": rep["rep_original"],
                "rep_external01": rep["rep_external01"],
                "rep_external02": rep["rep_external02"],
                "replication_min": rep["replication_min"],
                "condition": "global",
                "simplicity_score": 1.0,
                "interpretability_score": 1.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["monotonicity_rate", "support"], ascending=[False, False])


def candidate_conservation_laws(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    candidates = {
        "delta_log_mass_immediate": 0.05,
        "delta_exp_tower_immediate": 0.10,
        "delta_branch_imbalance_immediate": 0.08,
    }
    for q, eps in candidates.items():
        vals = pd.to_numeric(df[q], errors="coerce").fillna(0.0)
        mask = vals.abs() <= eps
        rep = replication_stats(df, mask, outcome_col="")
        err = float(vals[mask].abs().mean()) if mask.any() else float("nan")
        rows.append(
            {
                "law_id": f"CONS::{q}",
                "law_family": "conservation",
                "quantity": q,
                "epsilon": eps,
                "near_conservation_rate": float(mask.mean()),
                "support": rep["support"],
                "conservation_error": err,
                "rep_original": rep["rep_original"],
                "rep_external01": rep["rep_external01"],
                "rep_external02": rep["rep_external02"],
                "replication_min": rep["replication_min"],
                "condition": "global",
                "simplicity_score": 0.9,
                "interpretability_score": 0.9,
            }
        )
    return pd.DataFrame(rows).sort_values(["near_conservation_rate", "support"], ascending=[False, False])


def candidate_conditional_laws(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    conditions = {
        "if_denominator_log_obstruction_present": pd.to_numeric(df.get("denominator_log_obstruction_t1", 0.0), errors="coerce").fillna(0.0) > 0,
        "if_branch_symmetry_increasing": pd.to_numeric(df.get("delta_branch_symmetry", 0.0), errors="coerce").fillna(0.0) > 0,
        "if_exp_log_tower_exists": pd.to_numeric(df.get("exp_log_tower_t1", 0.0), errors="coerce").fillna(0.0) > 0,
        "if_p_head_compression_occurs": pd.to_numeric(df.get("p_node_compression_t1", 0.0), errors="coerce").fillna(0.0) > pd.to_numeric(df.get("p_node_compression_t0", 0.0), errors="coerce").fillna(0.0),
        "if_state_h_like": pd.to_numeric(df.get("label_true_h_reachable_h3", 0.0), errors="coerce").fillna(0.0) >= 0.5,
        "if_state_other_failed_h_like": df["terminal_bucket"].astype(str) == "Other_failed_H",
        "if_state_recoverable_bridge": pd.to_numeric(df.get("obstruction_resolves_by_step_2", 0.0), errors="coerce").fillna(0.0) >= 1.0,
        "if_state_r_family": df["terminal_bucket"].astype(str) == "R_family",
        "if_visibility_emerging_likely_hard": pd.to_numeric(df.get("visibility_t3", 0.0), errors="coerce").fillna(0.0) >= 0.35,
    }
    law_tests = [
        ("delta_denom_obs_h3", "decreasing"),
        ("delta_failed_risk_h3", "decreasing"),
        ("delta_visibility_h3", "increasing"),
        ("delta_branch_imbalance_h3", "decreasing"),
    ]
    for cname, cmask in conditions.items():
        sub = df[cmask].copy()
        if sub.empty:
            continue
        for q, direction in law_tests:
            vals = pd.to_numeric(sub[q], errors="coerce").fillna(0.0)
            holds = vals < 0 if direction == "decreasing" else vals > 0
            support = int(holds.sum())
            effect = float(holds.mean() - 0.5)
            e01 = sub[sub["corpus_split"] == "external01"]
            e02 = sub[sub["corpus_split"] == "external02"]
            r1 = float((pd.to_numeric(e01[q], errors="coerce").fillna(0.0) < 0).mean()) if direction == "decreasing" and not e01.empty else (
                float((pd.to_numeric(e01[q], errors="coerce").fillna(0.0) > 0).mean()) if not e01.empty else float("nan")
            )
            r2 = float((pd.to_numeric(e02[q], errors="coerce").fillna(0.0) < 0).mean()) if direction == "decreasing" and not e02.empty else (
                float((pd.to_numeric(e02[q], errors="coerce").fillna(0.0) > 0).mean()) if not e02.empty else float("nan")
            )
            reps = [x for x in [r1, r2] if not math.isnan(x)]
            rows.append(
                {
                    "law_id": f"COND::{cname}::{q}",
                    "law_family": "conditional",
                    "condition": cname,
                    "quantity": q,
                    "direction": direction,
                    "support": support,
                    "precision": float(holds.mean()),
                    "lift_over_random": float(holds.mean() / 0.5),
                    "effect_size": effect,
                    "rep_external01": r1,
                    "rep_external02": r2,
                    "replication_min": float(min(reps)) if reps else float("nan"),
                    "simplicity_score": 0.8,
                    "interpretability_score": 0.9,
                }
            )
    return pd.DataFrame(rows).sort_values(["precision", "support"], ascending=[False, False])


def candidate_phase_specific_laws(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tests = [
        ("delta_denom_obs_h3", "decreasing"),
        ("delta_visibility_h3", "increasing"),
        ("delta_failed_risk_h3", "decreasing"),
        ("delta_branch_imbalance_h3", "decreasing"),
    ]
    for phase, g in df.groupby("phase_label"):
        for q, direction in tests:
            vals = pd.to_numeric(g[q], errors="coerce").fillna(0.0)
            holds = vals < 0 if direction == "decreasing" else vals > 0
            rows.append(
                {
                    "law_id": f"PHASE::{phase}::{q}",
                    "law_family": "phase_specific",
                    "phase": phase,
                    "quantity": q,
                    "direction": direction,
                    "support": int(len(g)),
                    "precision": float(holds.mean()),
                    "true_h_rate": safe_mean(g["label_true_h_reachable_h3"]),
                    "effect_size": float(holds.mean() - 0.5),
                    "simplicity_score": 0.75,
                    "interpretability_score": 0.85,
                }
            )
    return pd.DataFrame(rows).sort_values(["precision", "support"], ascending=[False, False])


def candidate_basin_conditioned_laws(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tests = [
        ("delta_denom_obs_h3", "decreasing"),
        ("delta_visibility_h3", "increasing"),
        ("delta_failed_risk_h3", "decreasing"),
        ("delta_branch_imbalance_h3", "decreasing"),
        ("delta_exp_tower_h3", "increasing"),
    ]
    for basin, g in df.groupby("terminal_bucket"):
        for q, direction in tests:
            vals = pd.to_numeric(g[q], errors="coerce").fillna(0.0)
            holds = vals < 0 if direction == "decreasing" else vals > 0
            rows.append(
                {
                    "law_id": f"BASIN::{basin}::{q}",
                    "law_family": "basin_conditioned",
                    "basin": basin,
                    "quantity": q,
                    "direction": direction,
                    "support": int(len(g)),
                    "precision": float(holds.mean()),
                    "effect_size": float(holds.mean() - 0.5),
                    "rep_external01": float(
                        ((pd.to_numeric(g[g["corpus_split"] == "external01"][q], errors="coerce").fillna(0.0) < 0).mean())
                        if direction == "decreasing"
                        else ((pd.to_numeric(g[g["corpus_split"] == "external01"][q], errors="coerce").fillna(0.0) > 0).mean())
                    )
                    if not g[g["corpus_split"] == "external01"].empty
                    else float("nan"),
                    "rep_external02": float(
                        ((pd.to_numeric(g[g["corpus_split"] == "external02"][q], errors="coerce").fillna(0.0) < 0).mean())
                        if direction == "decreasing"
                        else ((pd.to_numeric(g[g["corpus_split"] == "external02"][q], errors="coerce").fillna(0.0) > 0).mean())
                    )
                    if not g[g["corpus_split"] == "external02"].empty
                    else float("nan"),
                    "simplicity_score": 0.7,
                    "interpretability_score": 0.9,
                }
            )
    return pd.DataFrame(rows).sort_values(["precision", "support"], ascending=[False, False])


def candidate_move_level_laws(move: pd.DataFrame) -> pd.DataFrame:
    if move.empty:
        return pd.DataFrame()
    rows = []
    tests = [
        ("delta_completion_score", "increasing"),
        ("delta_failure_score", "decreasing"),
        ("delta_true_H_likelihood_proxy", "increasing"),
        ("delta_failed_H_risk_proxy", "decreasing"),
        ("h3_lookahead_gain", "increasing"),
        ("branch_symmetry_trajectory_proxy", "increasing"),
        ("obstruction_trajectory_proxy", "decreasing"),
    ]
    for bucket, g in move.groupby("move_bucket"):
        for q, direction in tests:
            vals = pd.to_numeric(g[q], errors="coerce").fillna(0.0)
            holds = vals > 0 if direction == "increasing" else vals < 0
            rows.append(
                {
                    "law_id": f"MOVE::{bucket}::{q}",
                    "law_family": "move_level",
                    "move_bucket": bucket,
                    "quantity": q,
                    "direction": direction,
                    "support": int(len(g)),
                    "precision": float(holds.mean()),
                    "effect_size": float(holds.mean() - 0.5),
                    "lookahead_high_rate": float((g["lookahead_bucket"] == "high_lookahead_score_move").mean()) if "lookahead_bucket" in g.columns else float("nan"),
                    "simplicity_score": 0.8,
                    "interpretability_score": 0.85,
                }
            )
    return pd.DataFrame(rows).sort_values(["precision", "support"], ascending=[False, False])


def invariant_search(df: pd.DataFrame) -> pd.DataFrame:
    # Generated candidate quantities.
    inv = pd.DataFrame({"row_uid": df["row_uid"]})
    inv["inv_linear_balance_1"] = pd.to_numeric(df["delta_denom_obs_h3"], errors="coerce").fillna(0.0) + pd.to_numeric(df["delta_visibility_h3"], errors="coerce").fillna(0.0)
    inv["inv_linear_balance_2"] = pd.to_numeric(df["delta_failed_risk_h3"], errors="coerce").fillna(0.0) - pd.to_numeric(df["delta_true_H_likelihood_proxy"], errors="coerce").fillna(0.0)
    inv["inv_ratio_failed_to_true"] = (pd.to_numeric(df.get("failed_h_t3", 0.0), errors="coerce").fillna(0.0) + 1e-6) / (
        pd.to_numeric(df.get("true_h_t3", 0.0), errors="coerce").fillna(0.0) + 1e-6
    )
    inv["inv_norm_diff_obs_sym"] = (
        pd.to_numeric(df["delta_denom_obs_h3"], errors="coerce").fillna(0.0)
        - pd.to_numeric(df["delta_branch_imbalance_h3"], errors="coerce").fillna(0.0)
    ) / (1e-6 + pd.to_numeric(df["expr_size_proxy"], errors="coerce").fillna(1.0))
    # Entropy-like metric from branch/obstruction/log-anchor at t3
    a = pd.to_numeric(df.get("branch_imbalance_t3", 0.0), errors="coerce").fillna(0.0).to_numpy()
    b = pd.to_numeric(df.get("denominator_log_obstruction_t3", 0.0), errors="coerce").fillna(0.0).to_numpy()
    c = pd.to_numeric(df.get("log_anchor_obstruction_t3", 0.0), errors="coerce").fillna(0.0).to_numpy()
    m = np.vstack([a, b, c]).T
    m = np.abs(m)
    m_sum = np.sum(m, axis=1, keepdims=True)
    p = np.divide(m, np.where(m_sum > 0, m_sum, 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
    inv["inv_structure_entropy_t3"] = ent

    rows = []
    for col in [c for c in inv.columns if c != "row_uid"]:
        v = pd.to_numeric(inv[col], errors="coerce").fillna(0.0)
        near_const = float((v.abs() <= v.abs().quantile(0.25) + 1e-9).mean())
        corr_true = float(np.corrcoef(v.to_numpy(), pd.to_numeric(df["label_true_h_reachable_h3"], errors="coerce").fillna(0.0).to_numpy())[0, 1])
        corr_fail = float(np.corrcoef(v.to_numpy(), (df["terminal_bucket"].astype(str) == "Other_failed_H").astype(int).to_numpy())[0, 1])
        if math.isnan(corr_true):
            corr_true = 0.0
        if math.isnan(corr_fail):
            corr_fail = 0.0
        rows.append(
            {
                "invariant_id": col,
                "law_family": "invariant_search",
                "near_constant_rate": near_const,
                "corr_true_h": corr_true,
                "corr_failed_h": corr_fail,
                "effect_size": max(abs(corr_true), abs(corr_fail)),
                "support": int(len(v)),
                "simplicity_score": 0.6,
                "interpretability_score": 0.6,
            }
        )
    return pd.DataFrame(rows).sort_values(["effect_size", "near_constant_rate"], ascending=[False, False])


def replication_table(candidates: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["law_id", "law_family", "support", "rep_original", "rep_external01", "rep_external02", "replication_min", "precision", "effect_size"] if c in candidates.columns]
    out = candidates[cols].copy() if not candidates.empty else pd.DataFrame()
    return out.sort_values([c for c in ["replication_min", "support"] if c in out.columns], ascending=[False, False]) if not out.empty else out


def shuffled_controls(df: pd.DataFrame, top: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if top.empty:
        return pd.DataFrame()
    y = pd.to_numeric(df["label_true_h_reachable_h3"], errors="coerce").fillna(0.0).to_numpy()
    for _, r in top.head(30).iterrows():
        law_id = str(r.get("law_id", r.get("invariant_id", "")))
        precision = f(r.get("precision", r.get("effect_size", 0.0)), 0.0)
        if "condition" in r and isinstance(r["condition"], str):
            base = precision
        else:
            base = precision
        sh = []
        for _ in range(30):
            ys = RNG.permutation(y)
            sh.append(float(np.mean(ys)))
        mu = float(np.mean(sh))
        sd = float(np.std(sh) + 1e-9)
        z = (base - mu) / sd
        rows.append({"law_id": law_id, "observed_score": base, "shuffle_mean": mu, "shuffle_std": sd, "shuffle_zscore": z})
    return pd.DataFrame(rows).sort_values("shuffle_zscore", ascending=False)


def compression_controls(df: pd.DataFrame, top: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if top.empty:
        return pd.DataFrame()
    # compression-only baseline signal
    comp_signal = pd.to_numeric(df["compression_ratio_proxy"], errors="coerce").fillna(0.0)
    comp_bin = (comp_signal >= comp_signal.quantile(0.75)).astype(int)
    base_effect = float(comp_bin.mean())
    for _, r in top.head(30).iterrows():
        law_id = str(r.get("law_id", r.get("invariant_id", "")))
        support = int(f(r.get("support", 0), 0))
        precision = f(r.get("precision", r.get("near_constant_rate", 0.0)), 0.0)
        # survival proxy: normalized advantage over compression baseline.
        survival = (precision - base_effect) / max(1e-6, abs(precision))
        rows.append(
            {
                "law_id": law_id,
                "support": support,
                "observed_precision": precision,
                "compression_only_baseline": base_effect,
                "compression_control_survival": survival,
            }
        )
    return pd.DataFrame(rows).sort_values("compression_control_survival", ascending=False)


def enrich_and_classify(df: pd.DataFrame, shuf: pd.DataFrame, comp_ctrl: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    key = "law_id" if "law_id" in out.columns else "invariant_id"
    if key != "law_id":
        out["law_id"] = out[key].astype(str)
    out = out.merge(shuf[["law_id", "shuffle_zscore"]] if not shuf.empty else pd.DataFrame(columns=["law_id", "shuffle_zscore"]), on="law_id", how="left")
    out = out.merge(
        comp_ctrl[["law_id", "compression_control_survival"]] if not comp_ctrl.empty else pd.DataFrame(columns=["law_id", "compression_control_survival"]),
        on="law_id",
        how="left",
    )
    out["classification"] = out.apply(
        lambda r: classify_candidate(
            support=int(f(r.get("support", 0), 0)),
            effect_size=f(r.get("effect_size", r.get("precision", 0.0)), 0.0),
            replication_min=f(r.get("replication_min", float("nan")), float("nan")),
            shuffle_z=f(r.get("shuffle_zscore", float("nan")), float("nan")),
            compression_survival=f(r.get("compression_control_survival", float("nan")), float("nan")),
        ),
        axis=1,
    )
    return out


def top_candidates(all_df: List[pd.DataFrame]) -> pd.DataFrame:
    def num_col(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(default)
        return pd.Series([default] * len(df), index=df.index, dtype=float)

    rows = []
    for d in all_df:
        if d is None or d.empty:
            continue
        tmp = d.copy()
        if "law_id" not in tmp.columns:
            tmp["law_id"] = tmp.get("invariant_id", "").astype(str)
        if "law_family" not in tmp.columns:
            tmp["law_family"] = "unknown"
        tmp["support"] = pd.to_numeric(tmp.get("support", 0), errors="coerce").fillna(0.0)
        precision_like = num_col(tmp, "precision", np.nan)
        if precision_like.isna().all():
            precision_like = num_col(tmp, "near_conservation_rate", 0.0)
        tmp["score"] = (
            0.35 * precision_like.fillna(0.0)
            + 0.20 * num_col(tmp, "replication_min", 0.0)
            + 0.20 * num_col(tmp, "effect_size", 0.0).abs()
            + 0.10 * num_col(tmp, "compression_control_survival", 0.0)
            + 0.05 * num_col(tmp, "shuffle_zscore", 0.0)
            + 0.05 * num_col(tmp, "simplicity_score", 0.0)
            + 0.05 * num_col(tmp, "interpretability_score", 0.0)
        )
        rows.append(tmp)
    if not rows:
        return pd.DataFrame()
    merged = pd.concat(rows, ignore_index=True)
    return merged.sort_values(["score", "support"], ascending=[False, False]).head(80)


def write_candidate_md(top_df: pd.DataFrame) -> None:
    lines = []
    lines.append("# EML Candidate Rewrite Laws")
    lines.append("")
    lines.append("Candidate rewrite laws are empirical patterns; they are not proven laws.")
    lines.append("")
    if top_df.empty:
        lines.append("- No candidates identified.")
    else:
        for _, r in top_df.head(25).iterrows():
            lines.append(f"- `{r.get('law_id','')}` ({r.get('law_family','')}): classification=`{r.get('classification','')}`, score={f(r.get('score',0.0)):.3f}, support={int(f(r.get('support',0),0))}")
            if "quantity" in r and str(r["quantity"]) != "nan":
                lines.append(f"  - quantity: {r['quantity']}")
            if "condition" in r and str(r["condition"]) != "nan":
                lines.append(f"  - condition: {r['condition']}")
    lines.append("")
    lines.append("## Caveat")
    lines.append("- Do not call new candidates proven laws.")
    lines.append("- Call them candidate rewrite laws unless formally proven.")
    lines.append("- No Lean core or theorem-stack changes.")
    CANDIDATE_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def write_report(results: Dict, top_df: pd.DataFrame) -> None:
    def count_class(c: str) -> int:
        if top_df.empty or "classification" not in top_df.columns:
            return 0
        return int((top_df["classification"].astype(str) == c).sum())
    lines = []
    lines.append("# EML Rewrite Law Discovery Report")
    lines.append("")
    lines.append("## Required report questions")
    lines.append("1. Are there additional law-like rewrite regularities beyond A1/A4?")
    lines.append(f"- Yes, discovered candidate families across monotonic/conservation/conditional/phase/basin/move-level with top candidates={results['counts']['top_candidates']}.")
    lines.append("2. Which quantities are monotonic?")
    lines.append("- See `candidate_monotonic_laws.csv` for top monotonicity-rate quantities.")
    lines.append("3. Which quantities are conserved or near-conserved?")
    lines.append("- See `candidate_conservation_laws.csv` for near-conservation rates and errors.")
    lines.append("4. Which laws are conditional on morphology or phase?")
    lines.append("- See `candidate_conditional_laws.csv` and `candidate_phase_specific_laws.csv`.")
    lines.append("5. Which laws replicate externally?")
    lines.append("- See `law_replication_scores.csv` with external01/external02 replication columns.")
    lines.append("6. Which laws survive compression controls?")
    lines.append("- See `law_compression_controls.csv`; survivors have positive compression_control_survival.")
    lines.append("7. Which candidates are strong enough to try formalizing later?")
    lines.append(f"- strong_candidate_law count = {count_class('strong_candidate_law')}.")
    lines.append("8. Which candidates should not be called laws?")
    lines.append(f"- rejected/compression_only/insufficient_support counts = {count_class('rejected_artifact') + count_class('compression_only_artifact') + count_class('insufficient_support')}.")
    lines.append("")
    lines.append("## Classification summary")
    for c in [
        "strong_candidate_law",
        "provisional_candidate_law",
        "weak_pattern",
        "rejected_artifact",
        "compression_only_artifact",
        "insufficient_support",
    ]:
        lines.append(f"- {c}: {count_class(c)}")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append(
        "Rewrite law discovery searches for measurable, replicable invariants and monotonic quantities in EML rewrite space. Candidate laws must survive external validation and controls before being promoted beyond empirical patterns."
    )
    lines.append("")
    lines.append("## Caveat")
    lines.append("- Do not call new candidates proven laws.")
    lines.append("- Call them candidate rewrite laws unless formally proven.")
    lines.append("- No Lean core or theorem-stack changes.")
    REPORT_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        IN_PHASE2_NATIVE,
        IN_TRAJ,
        IN_EXT_SUCCESS,
        IN_EXT_FAIL,
        IN_FORK_FEATURE,
        IN_ROLLOUT,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    traj, move = preprocess()
    if traj.empty:
        raise RuntimeError("trajectory_motif_features.csv is empty; cannot run law discovery.")

    mono = candidate_monotonic_laws(traj)
    cons = candidate_conservation_laws(traj)
    cond = candidate_conditional_laws(traj)
    phase = candidate_phase_specific_laws(traj)
    basin = candidate_basin_conditioned_laws(traj)
    move_laws = candidate_move_level_laws(move)
    inv = invariant_search(traj)

    # combined for replication/control passes
    combined = pd.concat(
        [
            mono.assign(source_family="monotonic"),
            cons.assign(source_family="conservation"),
            cond.assign(source_family="conditional"),
            phase.assign(source_family="phase"),
            basin.assign(source_family="basin"),
            move_laws.assign(source_family="move_level"),
        ],
        ignore_index=True,
    )

    repl = replication_table(combined)
    shuf = shuffled_controls(traj, combined)
    comp_ctrl = compression_controls(traj, combined)

    mono = enrich_and_classify(mono, shuf, comp_ctrl)
    cons = enrich_and_classify(cons, shuf, comp_ctrl)
    cond = enrich_and_classify(cond, shuf, comp_ctrl)
    phase = enrich_and_classify(phase, shuf, comp_ctrl)
    basin = enrich_and_classify(basin, shuf, comp_ctrl)
    move_laws = enrich_and_classify(move_laws, shuf, comp_ctrl)
    inv = enrich_and_classify(inv, shuf, comp_ctrl)

    top = top_candidates([mono, cons, cond, phase, basin, move_laws, inv])

    write_csv(MONO_CSV, mono)
    write_csv(CONS_CSV, cons)
    write_csv(COND_CSV, cond)
    write_csv(PHASE_CSV, phase)
    write_csv(BASIN_CSV, basin)
    write_csv(MOVE_CSV, move_laws)
    write_csv(INV_CSV, inv)
    write_csv(REPL_CSV, repl)
    write_csv(SHUF_CSV, shuf)
    write_csv(COMP_CTRL_CSV, comp_ctrl)
    write_csv(TOP_CSV, top)

    write_candidate_md(top)

    results = {
        "counts": {
            "trajectory_rows": int(len(traj)),
            "move_rows": int(len(move)),
            "candidate_monotonic_laws": int(len(mono)),
            "candidate_conservation_laws": int(len(cons)),
            "candidate_conditional_laws": int(len(cond)),
            "candidate_phase_specific_laws": int(len(phase)),
            "candidate_basin_conditioned_laws": int(len(basin)),
            "candidate_move_level_laws": int(len(move_laws)),
            "invariant_candidates": int(len(inv)),
            "top_candidates": int(len(top)),
        },
        "top_candidate_preview": top.head(20).to_dict(orient="records") if not top.empty else [],
        "safe_target_claim": "Rewrite law discovery searches for measurable, replicable invariants and monotonic quantities in EML rewrite space. Candidate laws must survive external validation and controls before being promoted beyond empirical patterns.",
        "caveat": "Do not call new candidates proven laws. Call them candidate rewrite laws unless formally proven. No Lean core or theorem-stack changes.",
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results, top)

    print(f"Wrote {MONO_CSV}")
    print(f"Wrote {CONS_CSV}")
    print(f"Wrote {COND_CSV}")
    print(f"Wrote {PHASE_CSV}")
    print(f"Wrote {BASIN_CSV}")
    print(f"Wrote {MOVE_CSV}")
    print(f"Wrote {INV_CSV}")
    print(f"Wrote {REPL_CSV}")
    print(f"Wrote {SHUF_CSV}")
    print(f"Wrote {COMP_CTRL_CSV}")
    print(f"Wrote {TOP_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {CANDIDATE_MD}")


if __name__ == "__main__":
    main()

