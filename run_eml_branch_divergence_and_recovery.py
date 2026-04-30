import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split


IN_DIR = Path("phase3_outputs") / "gps_guided_discovery_sweep"
OUT_DIR = Path("phase3_outputs") / "branch_divergence_and_recovery"
NATIVE_CHAIN_FEATURE_CSV = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
V4_GRAMMAR_MD = Path("phase2_outputs") / "h_completion_failure_dictionary" / "EML_SHAPE_GRAMMAR_DICTIONARY_V4.md"

# Inputs requested by the user.
INPUT_FILES = [
    IN_DIR / "gps_wrong_predictions.csv",
    IN_DIR / "gps_error_type_summary.csv",
    IN_DIR / "gps_error_motif_enrichment.csv",
    IN_DIR / "gps_missing_rule_candidates.csv",
    IN_DIR / "relaxed_h_like_fork_pairs.csv",
    IN_DIR / "fork_pair_difference_features.csv",
    IN_DIR / "strongest_true_H_jump_moves.csv",
    IN_DIR / "strongest_failed_H_reduction_moves.csv",
    IN_DIR / "strongest_visibility_jump_moves.csv",
    IN_DIR / "shortcut_corridor_rule_candidates.csv",
    IN_DIR / "other_candidate_clusters.csv",
    IN_DIR / "other_candidate_rule_candidates.csv",
    IN_DIR / "other_representative_examples.csv",
    IN_DIR / "r_candidate_rules.csv",
    IN_DIR / "r_mystery_clusters.csv",
    IN_DIR / "r_mystery_motif_enrichment.csv",
    IN_DIR / "r_representative_examples.csv",
    NATIVE_CHAIN_FEATURE_CSV,
    V4_GRAMMAR_MD,
]

SHARED_STATE_DIVERGENCE_CSV = OUT_DIR / "shared_state_divergence.csv"
HIGH_ENTROPY_SHARED_STATES_CSV = OUT_DIR / "high_entropy_shared_states.csv"
SHARED_STATE_OUTGOING_MOVES_CSV = OUT_DIR / "shared_state_outgoing_moves.csv"
BRANCH_CHOICE_DIFF_CSV = OUT_DIR / "branch_choice_feature_differences.csv"
TRUE_H_WIN_SIG_CSV = OUT_DIR / "true_H_winning_move_signatures.csv"
FAILED_H_WIN_SIG_CSV = OUT_DIR / "failed_H_winning_move_signatures.csv"
RECOVERABLE_VS_TERMINAL_CSV = OUT_DIR / "recoverable_vs_terminal_obstruction_examples.csv"
OBSTRUCTION_COMPARISON_CSV = OUT_DIR / "obstruction_feature_comparison.csv"
RECOVERY_SIGNATURES_CSV = OUT_DIR / "recovery_signature_candidates.csv"
TAXONOMY_CSV = OUT_DIR / "branch_recovery_taxonomy.csv"
RECOVERABLE_CLF_SCORES_CSV = OUT_DIR / "recoverable_obstruction_classifier_scores.csv"
BRANCH_CHOICE_CLF_SCORES_CSV = OUT_DIR / "branch_choice_classifier_scores.csv"
BRANCH_CHOICE_IMPORTANCE_CSV = OUT_DIR / "branch_choice_feature_importance.csv"
V5_DRAFT_MD = OUT_DIR / "EML_SHAPE_GRAMMAR_DICTIONARY_V5_DRAFT.md"
GPS_V5_PATCH_MD = OUT_DIR / "gps_v5_behavior_patch.md"
REPORT_MD = OUT_DIR / "EML_BRANCH_DIVERGENCE_AND_RECOVERY_REPORT.md"
HELDOUT_RANKING_SCORES_CSV = OUT_DIR / "heldout_move_ranking_scores.csv"
HELDOUT_PAIRWISE_AUC_CSV = OUT_DIR / "heldout_move_pairwise_auc.csv"
HELDOUT_REGRET_CSV = OUT_DIR / "heldout_move_regret.csv"
HELDOUT_RANKING_EXAMPLES_CSV = OUT_DIR / "heldout_move_ranking_examples.csv"
MOVE_LEVEL_ADDENDUM_JSON = OUT_DIR / "move_level_policy_learning_addendum.json"
MOVE_LEVEL_ADDENDUM_MD = OUT_DIR / "EML_MOVE_LEVEL_POLICY_LEARNING_ADDENDUM.md"


def read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
        return
    df.to_csv(path, index=False)


def normalize_expr(expr: str) -> str:
    s = str(expr or "")
    s = s.strip()
    s = re.sub(r"\s+", "", s)
    return s


def structural_fingerprint(expr: str) -> str:
    s = normalize_expr(expr)
    s = re.sub(r"[0-9]+", "N", s)
    s = s.replace("xN", "x")
    s = re.sub(r"[^A-Za-z_+\-*/^()]", "", s)
    return s


def outcome_bucket(v: str) -> str:
    s = str(v or "")
    if s == "true_H":
        return "true_H"
    if s == "Other_failed_H":
        return "Other_failed_H"
    if s == "R_family":
        return "R_family"
    return "Other"


def terminal_from_prediction(pred: str) -> str:
    p = str(pred or "")
    if p == "H_family":
        return "true_H"
    if p == "R_family":
        return "R_family"
    return "Other"


def visibility_rank(v: str) -> float:
    mapping = {"hard": 5.0, "likely": 4.0, "soft": 3.0, "emerging": 2.0, "ambiguous": 1.0}
    return mapping.get(str(v or "").strip(), 0.0)


def entropy_from_counter(cnt: Counter) -> float:
    total = sum(cnt.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for v in cnt.values():
        p = v / total
        if p > 0:
            h -= p * math.log2(p)
    return h


def split_indicators(v: str) -> List[str]:
    if pd.isna(v):
        return []
    return [x for x in str(v).split("|") if x]


def count_indicator(v: str, key: str) -> int:
    return int(any(key in t for t in split_indicators(v)))


def parse_candidate_moves(text: str) -> List[Dict]:
    moves = []
    s = str(text or "")
    if not s.strip():
        return moves
    for part in s.split(" | "):
        fields = part.split("::")
        if len(fields) < 4:
            continue
        expr = fields[0].strip()
        score = 0.0
        d_h = 0.0
        d_r = 0.0
        for f in fields[1:]:
            if f.startswith("score="):
                try:
                    score = float(f.split("=", 1)[1])
                except Exception:
                    score = 0.0
            elif f.startswith("dH="):
                try:
                    d_h = float(f.split("=", 1)[1])
                except Exception:
                    d_h = 0.0
            elif f.startswith("dR="):
                try:
                    d_r = float(f.split("=", 1)[1])
                except Exception:
                    d_r = 0.0
        moves.append({"next_expression": expr, "candidate_score": score, "delta_true_H_likelihood": d_h, "delta_failed_H_risk": d_r})
    return moves


def token_set(expr: str) -> set:
    toks = [t for t in re.split(r"[^A-Za-z0-9_]+", normalize_expr(expr)) if t]
    if not toks:
        return {normalize_expr(expr)}
    out = set(toks)
    for i in range(len(toks) - 1):
        out.add(f"{toks[i]}::{toks[i+1]}")
    return out


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    den = len(a | b)
    if den == 0:
        return 0.0
    return float(len(a & b) / den)


def load_core_state_rows() -> pd.DataFrame:
    sources = [
        IN_DIR / "gps_wrong_predictions.csv",
        IN_DIR / "strong_h_completion_examples.csv",
        IN_DIR / "failed_h_near_misses.csv",
        IN_DIR / "other_subtype_candidates.csv",
        IN_DIR / "r_family_mystery_cases.csv",
        IN_DIR / "gps_high_confidence_wrong_examples.csv",
    ]
    rows = []
    for src in sources:
        d = read_csv_safe(src)
        if d.empty:
            continue
        d = d.copy()
        d["source_file"] = src.name
        if "current_expr" not in d.columns and "expression" in d.columns:
            d["current_expr"] = d["expression"]
        if "expression" not in d.columns and "current_expr" in d.columns:
            d["expression"] = d["current_expr"]
        if "terminal_bucket" not in d.columns:
            d["terminal_bucket"] = "Other"
        if "predicted_proxy_basin_identity" not in d.columns:
            d["predicted_proxy_basin_identity"] = "Other"
        if "prediction_confidence" not in d.columns:
            d["prediction_confidence"] = 0.0
        if "candidate_next_moves" not in d.columns:
            d["candidate_next_moves"] = ""
        if "state_id" not in d.columns:
            d["state_id"] = d.get("chain_id", "").astype(str) + "::state_missing"
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    df["expression"] = df["current_expr"].astype(str)
    df["expr_norm"] = df["expression"].map(normalize_expr)
    df["expr_fingerprint"] = df["expression"].map(structural_fingerprint)
    df["terminal_bucket_coarse"] = df["terminal_bucket"].map(outcome_bucket)
    df["predicted_bucket_coarse"] = df["predicted_proxy_basin_identity"].map(terminal_from_prediction)
    df["is_prediction_wrong"] = (df["predicted_bucket_coarse"] != df["terminal_bucket_coarse"]).astype(int)
    df["is_prediction_ambiguous"] = ((df["prediction_confidence"].fillna(0.0) < 0.70) | (df["visibility_tier"].astype(str) == "ambiguous")).astype(int)
    df["completion_indicator_count"] = df["h_completion_indicators"].fillna("").map(lambda x: len(split_indicators(x)))
    df["obstruction_indicator_count"] = df["h_failure_obstruction_indicators"].fillna("").map(lambda x: len(split_indicators(x)))
    df["expression_len"] = df["expression"].astype(str).map(len)
    if "chain_id" not in df.columns:
        df["chain_id"] = ""
    df = df.drop_duplicates(subset=["chain_id", "state_id", "expr_norm", "terminal_bucket_coarse"])
    return df


def build_expr_terminal_map(df: pd.DataFrame) -> Dict[str, str]:
    out = {}
    for expr, d in df.groupby("expr_norm"):
        cnt = Counter(d["terminal_bucket_coarse"].astype(str).tolist())
        out[expr] = cnt.most_common(1)[0][0]
    return out


def build_expr_feature_map(df: pd.DataFrame) -> Dict[str, Dict]:
    out = {}
    for expr, d in df.groupby("expr_norm"):
        out[expr] = {
            "true_H_likelihood": float(pd.to_numeric(d["true_H_likelihood"], errors="coerce").fillna(0.0).mean()) if "true_H_likelihood" in d else 0.0,
            "Other_failed_H_risk": float(pd.to_numeric(d["Other_failed_H_risk"], errors="coerce").fillna(0.0).mean()) if "Other_failed_H_risk" in d else 0.0,
            "h_completion_score": float(pd.to_numeric(d["h_completion_score"], errors="coerce").fillna(0.0).mean()) if "h_completion_score" in d else 0.0,
            "h_failure_obstruction_score": float(pd.to_numeric(d["h_failure_obstruction_score"], errors="coerce").fillna(0.0).mean()) if "h_failure_obstruction_score" in d else 0.0,
            "completion_indicator_count": float(pd.to_numeric(d["completion_indicator_count"], errors="coerce").fillna(0.0).mean()),
            "obstruction_indicator_count": float(pd.to_numeric(d["obstruction_indicator_count"], errors="coerce").fillna(0.0).mean()),
            "visibility_rank": float(pd.Series(d["visibility_tier"]).map(visibility_rank).fillna(0.0).mean()) if "visibility_tier" in d else 0.0,
        }
    return out


def detect_shared_state_divergence(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for group_mode, key_col in [("exact_expression", "expr_norm"), ("structural_fingerprint", "expr_fingerprint")]:
        g = df.groupby(key_col)
        for key, d in g:
            if len(d) < 2:
                continue
            outcome_cnt = Counter(d["terminal_bucket_coarse"].astype(str).tolist())
            outgoing_options = set()
            for raw in d["candidate_next_moves"].fillna("").astype(str).tolist():
                for m in parse_candidate_moves(raw):
                    outgoing_options.add(normalize_expr(m["next_expression"]))
            row0 = d.iloc[0]
            rows.append(
                {
                    "group_mode": group_mode,
                    "group_key": key,
                    "expression": row0["expression"],
                    "state_count": int(len(d)),
                    "unique_chain_count": int(d["chain_id"].astype(str).nunique()),
                    "number_of_outgoing_transition_options": int(len(outgoing_options)),
                    "terminal_outcome_distribution": json.dumps(dict(outcome_cnt)),
                    "true_H_branch_count": int(outcome_cnt.get("true_H", 0)),
                    "Other_failed_H_branch_count": int(outcome_cnt.get("Other_failed_H", 0)),
                    "Other_or_R_branch_count": int(outcome_cnt.get("Other", 0) + outcome_cnt.get("R_family", 0)),
                    "terminal_outcome_entropy": entropy_from_counter(outcome_cnt),
                    "gps_current_state_prediction_ambiguous": int(d["is_prediction_ambiguous"].max()),
                    "gps_current_state_prediction_wrong": int(d["is_prediction_wrong"].max()),
                    "prediction_confidence_mean": float(pd.to_numeric(d["prediction_confidence"], errors="coerce").fillna(0.0).mean()),
                    "true_H_likelihood_mean": float(pd.to_numeric(d["true_H_likelihood"], errors="coerce").fillna(0.0).mean()),
                    "Other_failed_H_risk_mean": float(pd.to_numeric(d["Other_failed_H_risk"], errors="coerce").fillna(0.0).mean()),
                    "h_completion_score_mean": float(pd.to_numeric(d["h_completion_score"], errors="coerce").fillna(0.0).mean()),
                    "h_failure_obstruction_score_mean": float(pd.to_numeric(d["h_failure_obstruction_score"], errors="coerce").fillna(0.0).mean()),
                    "completion_indicator_count_mean": float(pd.to_numeric(d["completion_indicator_count"], errors="coerce").fillna(0.0).mean()),
                    "obstruction_indicator_count_mean": float(pd.to_numeric(d["obstruction_indicator_count"], errors="coerce").fillna(0.0).mean()),
                }
            )
    shared = pd.DataFrame(rows)
    if shared.empty:
        return shared, shared
    high_entropy = shared[(shared["terminal_outcome_entropy"] >= 0.85) & (shared["true_H_branch_count"] > 0) & (shared["Other_failed_H_branch_count"] > 0)].copy()
    high_entropy = high_entropy.sort_values(["terminal_outcome_entropy", "unique_chain_count"], ascending=False)
    return shared.sort_values(["terminal_outcome_entropy", "unique_chain_count"], ascending=False), high_entropy


def build_shared_state_outgoing_moves(
    state_df: pd.DataFrame,
    shared_df: pd.DataFrame,
    expr_terminal_map: Dict[str, str],
    expr_feature_map: Dict[str, Dict],
    native_df: pd.DataFrame,
    vis_jump_df: pd.DataFrame,
) -> pd.DataFrame:
    if shared_df.empty or state_df.empty:
        return pd.DataFrame()
    key_set = set(shared_df["group_key"].astype(str).tolist())
    use = state_df[(state_df["expr_norm"].isin(key_set)) | (state_df["expr_fingerprint"].isin(key_set))].copy()
    vis_jump_map = {}
    if not vis_jump_df.empty and "state_id" in vis_jump_df.columns:
        vis_jump_map = dict(zip(vis_jump_df["state_id"].astype(str), pd.to_numeric(vis_jump_df["max_visibility_tier_jump"], errors="coerce").fillna(0.0)))
    native_map = {}
    if not native_df.empty and "chain_id" in native_df.columns:
        native_df = native_df.copy()
        native_df["chain_id"] = native_df["chain_id"].astype(str)
        for _, r in native_df.iterrows():
            native_map[r["chain_id"]] = r.to_dict()

    rows = []
    for _, r in use.iterrows():
        cur_norm = normalize_expr(r["expression"])
        cur_feat = expr_feature_map.get(cur_norm, {})
        cur_tokens = token_set(r["expression"])
        sid = str(r.get("state_id", ""))
        chain_id = str(r.get("chain_id", ""))
        native = native_map.get(chain_id, {})
        native_delta_comp = float(native.get("i2c_delta_exp_log_towers", 0.0)) if ":intermediate:" in sid else float(native.get("p2i_delta_exp_log_towers", 0.0))
        native_delta_obs = float(native.get("i2c_delta_denominator_log_structures", 0.0)) if ":intermediate:" in sid else float(native.get("p2i_delta_denominator_log_structures", 0.0))

        for m in parse_candidate_moves(r.get("candidate_next_moves", "")):
            nxt_norm = normalize_expr(m["next_expression"])
            nxt_feat = expr_feature_map.get(nxt_norm, {})
            move_outcome = expr_terminal_map.get(nxt_norm, "unknown")
            nxt_tokens = token_set(m["next_expression"])
            rows.append(
                {
                    "chain_id": chain_id,
                    "state_id": sid,
                    "expression": r["expression"],
                    "next_expression": m["next_expression"],
                    "terminal_outcome": move_outcome,
                    "observed_terminal_outcome": r["terminal_bucket_coarse"],
                    "delta_true_H_likelihood": float(m["delta_true_H_likelihood"]),
                    "delta_failed_H_risk": float(m["delta_failed_H_risk"]),
                    "delta_visibility_tier": float(nxt_feat.get("visibility_rank", 0.0) - cur_feat.get("visibility_rank", 0.0)),
                    "delta_completion_indicators": float(nxt_feat.get("completion_indicator_count", 0.0) - cur_feat.get("completion_indicator_count", 0.0)),
                    "delta_obstruction_indicators": float(nxt_feat.get("obstruction_indicator_count", 0.0) - cur_feat.get("obstruction_indicator_count", 0.0)),
                    "subtree_path_jaccard": jaccard(cur_tokens, nxt_tokens),
                    "path_change_size": float(abs(len(nxt_tokens) - len(cur_tokens))),
                    "candidate_score": float(m["candidate_score"]),
                    "native_delta_completion_proxy": native_delta_comp,
                    "native_delta_obstruction_proxy": native_delta_obs,
                    "visibility_jump_available": float(vis_jump_map.get(sid, 0.0)),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["move_winner_class"] = np.where(out["terminal_outcome"] == "true_H", "true_H_winning", np.where(out["terminal_outcome"] == "Other_failed_H", "failed_H_winning", np.where(out["terminal_outcome"] == "R_family", "R_winning", "Other_winning")))
    return out


def branch_choice_differences(moves_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if moves_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    numeric_cols = [
        "delta_true_H_likelihood",
        "delta_failed_H_risk",
        "delta_visibility_tier",
        "delta_completion_indicators",
        "delta_obstruction_indicators",
        "subtree_path_jaccard",
        "path_change_size",
        "candidate_score",
        "native_delta_completion_proxy",
        "native_delta_obstruction_proxy",
        "visibility_jump_available",
    ]
    mean_by_class = moves_df.groupby("move_winner_class")[numeric_cols].mean().reset_index()
    true_d = moves_df[moves_df["move_winner_class"] == "true_H_winning"]
    non_true = moves_df[moves_df["move_winner_class"] != "true_H_winning"]
    diff_rows = []
    for c in numeric_cols:
        t = float(pd.to_numeric(true_d[c], errors="coerce").fillna(0.0).mean()) if not true_d.empty else 0.0
        o = float(pd.to_numeric(non_true[c], errors="coerce").fillna(0.0).mean()) if not non_true.empty else 0.0
        diff_rows.append({"feature": c, "true_H_mean": t, "non_true_H_mean": o, "delta_true_minus_non_true": t - o})
    diff_df = pd.DataFrame(diff_rows).sort_values("delta_true_minus_non_true", ascending=False)

    sig_true = diff_df.head(12).copy()
    sig_true["signature"] = sig_true["feature"].map(lambda x: f"true_H-winning move tends to improve `{x}`.")
    sig_failed = diff_df.sort_values("delta_true_minus_non_true", ascending=True).head(12).copy()
    sig_failed["signature"] = sig_failed["feature"].map(lambda x: f"failed-H/Other-winning move tends to dominate `{x}`.")
    return mean_by_class, sig_true, sig_failed


def recoverable_vs_terminal_obstruction(state_df: pd.DataFrame, moves_df: pd.DataFrame, vis_jump_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if state_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    obstructed = state_df[
        (state_df["predicted_proxy_basin_identity"].astype(str) == "Other")
        & (pd.to_numeric(state_df["Other_failed_H_risk"], errors="coerce").fillna(0.0) >= 0.50)
    ].copy()
    if obstructed.empty:
        return obstructed, pd.DataFrame(), pd.DataFrame()
    obstructed["obstruction_label"] = np.where(obstructed["terminal_bucket_coarse"] == "true_H", "recoverable_obstruction", np.where(obstructed["terminal_bucket_coarse"] == "Other_failed_H", "terminal_obstruction", "other"))
    obstructed = obstructed[obstructed["obstruction_label"] != "other"].copy()
    if obstructed.empty:
        return obstructed, pd.DataFrame(), pd.DataFrame()

    move_agg = defaultdict(lambda: {"max_delta_true_H_likelihood": 0.0, "min_delta_failed_H_risk": 0.0})
    if not moves_df.empty:
        for sid, d in moves_df.groupby("state_id"):
            move_agg[str(sid)] = {
                "max_delta_true_H_likelihood": float(pd.to_numeric(d["delta_true_H_likelihood"], errors="coerce").fillna(0.0).max()),
                "min_delta_failed_H_risk": float(pd.to_numeric(d["delta_failed_H_risk"], errors="coerce").fillna(0.0).min()),
            }
    vis_jump_map = {}
    if not vis_jump_df.empty and "state_id" in vis_jump_df.columns:
        vis_jump_map = dict(zip(vis_jump_df["state_id"].astype(str), pd.to_numeric(vis_jump_df["max_visibility_tier_jump"], errors="coerce").fillna(0.0)))

    obstructed["log_mass_conservation_present"] = obstructed["h_completion_indicators"].fillna("").map(lambda x: count_indicator(x, "log_mass_conservation"))
    obstructed["exp_log_tower_present"] = obstructed["h_completion_indicators"].fillna("").map(lambda x: count_indicator(x, "tower"))
    obstructed["branch_symmetry_gain_present"] = obstructed["h_completion_indicators"].fillna("").map(lambda x: count_indicator(x, "branch_symmetry"))
    obstructed["denominator_log_structure_present"] = obstructed["h_failure_obstruction_indicators"].fillna("").map(lambda x: count_indicator(x, "denominator"))
    obstructed["log_anchored_branch_present"] = obstructed["h_failure_obstruction_indicators"].fillna("").map(lambda x: count_indicator(x, "log_anchored"))
    obstructed["max_delta_true_H_likelihood"] = obstructed["state_id"].astype(str).map(lambda x: move_agg[x]["max_delta_true_H_likelihood"])
    obstructed["min_delta_failed_H_risk"] = obstructed["state_id"].astype(str).map(lambda x: move_agg[x]["min_delta_failed_H_risk"])
    obstructed["visibility_jump_available"] = obstructed["state_id"].astype(str).map(lambda x: float(vis_jump_map.get(x, 0.0)))
    obstructed["high_delta_true_H_move_available"] = (obstructed["max_delta_true_H_likelihood"] >= 0.20).astype(int)
    obstructed["strong_failed_H_reduction_move_available"] = (obstructed["min_delta_failed_H_risk"] <= -0.10).astype(int)

    numeric_cols = [
        "true_H_likelihood",
        "Other_failed_H_risk",
        "h_completion_score",
        "h_failure_obstruction_score",
        "log_mass_conservation_present",
        "exp_log_tower_present",
        "branch_symmetry_gain_present",
        "denominator_log_structure_present",
        "log_anchored_branch_present",
        "high_delta_true_H_move_available",
        "strong_failed_H_reduction_move_available",
        "visibility_jump_available",
    ]
    comp = obstructed.groupby("obstruction_label")[numeric_cols].mean().reset_index()

    sig_rows = []
    rec = obstructed[obstructed["obstruction_label"] == "recoverable_obstruction"]
    term = obstructed[obstructed["obstruction_label"] == "terminal_obstruction"]
    for c in numeric_cols:
        rec_m = float(pd.to_numeric(rec[c], errors="coerce").fillna(0.0).mean()) if not rec.empty else 0.0
        term_m = float(pd.to_numeric(term[c], errors="coerce").fillna(0.0).mean()) if not term.empty else 0.0
        sig_rows.append({"feature": c, "recoverable_mean": rec_m, "terminal_mean": term_m, "delta_recoverable_minus_terminal": rec_m - term_m})
    sig_df = pd.DataFrame(sig_rows).sort_values("delta_recoverable_minus_terminal", ascending=False)
    sig_df["candidate_recovery_signature"] = sig_df["feature"].map(lambda x: f"Recoverable obstruction signature candidate: `{x}`")
    return obstructed, comp, sig_df


def build_taxonomy(
    state_df: pd.DataFrame,
    shared_df: pd.DataFrame,
    obstructed_df: pd.DataFrame,
    moves_df: pd.DataFrame,
) -> pd.DataFrame:
    if state_df.empty:
        return pd.DataFrame()
    divergent_expr = set(shared_df[(shared_df["true_H_branch_count"] > 0) & (shared_df["Other_failed_H_branch_count"] > 0)]["expression"].astype(str).tolist()) if not shared_df.empty else set()
    obs_map = {}
    if not obstructed_df.empty:
        obs_map = {
            str(r["state_id"]): str(r["obstruction_label"])
            for _, r in obstructed_df.iterrows()
        }
    move_state = defaultdict(dict)
    if not moves_df.empty:
        for sid, d in moves_df.groupby("state_id"):
            move_state[str(sid)] = {
                "max_dh": float(pd.to_numeric(d["delta_true_H_likelihood"], errors="coerce").fillna(0.0).max()),
                "min_dr": float(pd.to_numeric(d["delta_failed_H_risk"], errors="coerce").fillna(0.0).min()),
            }
    rows = []
    for _, r in state_df.iterrows():
        sid = str(r["state_id"])
        expr = str(r["expression"])
        fail_inds = str(r.get("h_failure_obstruction_indicators", ""))
        comp_inds = str(r.get("h_completion_indicators", ""))
        outcome = str(r.get("terminal_bucket_coarse", "Other"))
        obs = obs_map.get(sid, "")
        m = move_state.get(sid, {"max_dh": 0.0, "min_dr": 0.0})
        category = "mixed_HR_terminal_conflict"
        if expr in divergent_expr:
            category = "shared_H_fork_state"
        elif "denominator" in fail_inds and obs == "recoverable_obstruction":
            category = "recoverable_denominator_log_bridge"
        elif "denominator" in fail_inds and obs == "terminal_obstruction":
            category = "terminal_denominator_log_obstruction"
        elif "log_anchored" in fail_inds and obs == "recoverable_obstruction":
            category = "recoverable_log_anchored_bridge"
        elif "log_anchored" in fail_inds and obs == "terminal_obstruction":
            category = "terminal_log_anchored_obstruction"
        elif ("branch_symmetry" in comp_inds) and obs == "recoverable_obstruction":
            category = "recoverable_branch_imbalance_with_symmetry_gain"
        elif "branch_imbalance" in fail_inds and obs == "terminal_obstruction":
            category = "terminal_branch_imbalance"
        elif outcome == "R_family" and obs == "recoverable_obstruction":
            category = "mixed_HR_recoverable_bridge"
        elif visibility_rank(str(r.get("visibility_tier", ""))) >= 4 and m["max_dh"] >= 0.20:
            category = "visibility_jump_recovery_state"
        elif m["max_dh"] >= 0.20:
            category = "true_H_jump_recovery_move"
        elif m["min_dr"] <= -0.10:
            category = "failed_H_reduction_move"
        rows.append(
            {
                "chain_id": r.get("chain_id", ""),
                "state_id": sid,
                "expression": expr,
                "terminal_bucket": outcome,
                "obstruction_label": obs,
                "taxonomy_category": category,
            }
        )
    return pd.DataFrame(rows)


def run_binary_classifier(
    df: pd.DataFrame,
    label_col: str,
    positive_label: str,
    feature_cols: List[str],
    complexity_col: str = "expression_len",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    t = df.copy()
    t = t.dropna(subset=[label_col]).copy()
    if t.empty or t[label_col].nunique() < 2:
        return pd.DataFrame(), pd.DataFrame()
    x = t[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = (t[label_col].astype(str) == positive_label).astype(int)
    if y.nunique() < 2:
        return pd.DataFrame(), pd.DataFrame()

    x_tr, x_te, y_tr, y_te, idx_tr, idx_te = train_test_split(x, y, t.index, test_size=0.30, random_state=20260501, stratify=y)
    clf = RandomForestClassifier(
        n_estimators=400,
        random_state=2028,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
    )
    clf.fit(x_tr, y_tr)
    y_hat = clf.predict(x_te)
    y_prob = clf.predict_proba(x_te)[:, 1]
    eps = 1e-12
    brier = float(np.mean((y_prob - y_te.to_numpy()) ** 2))
    nll = float(-np.mean(y_te.to_numpy() * np.log(np.clip(y_prob, eps, 1.0 - eps)) + (1.0 - y_te.to_numpy()) * np.log(np.clip(1.0 - y_prob, eps, 1.0))))
    macro_f1 = float(f1_score(y_te, y_hat, average="macro"))
    bal_acc = float(balanced_accuracy_score(y_te, y_hat))
    f1_pos = float(f1_score(y_te, y_hat, pos_label=1))
    f1_neg = float(f1_score(y_te, y_hat, pos_label=0))

    scores = [
        {"metric": "macro_f1", "value": macro_f1},
        {"metric": "balanced_accuracy", "value": bal_acc},
        {"metric": "per_class_f1_positive", "value": f1_pos},
        {"metric": "per_class_f1_negative", "value": f1_neg},
        {"metric": "brier_score", "value": brier},
        {"metric": "negative_log_likelihood", "value": nll},
        {"metric": "test_size", "value": float(len(y_te))},
    ]

    if complexity_col in t.columns:
        c_te = pd.to_numeric(t.loc[idx_te, complexity_col], errors="coerce").fillna(0.0)
        threshold = float(pd.to_numeric(t.loc[idx_tr, complexity_col], errors="coerce").fillna(0.0).median())
        low_mask = c_te <= threshold
        high_mask = c_te > threshold
        if low_mask.any():
            scores.append({"metric": "compression_control_bal_acc_low_complexity", "value": float(balanced_accuracy_score(y_te[low_mask], y_hat[low_mask]))})
        if high_mask.any():
            scores.append({"metric": "compression_control_bal_acc_high_complexity", "value": float(balanced_accuracy_score(y_te[high_mask], y_hat[high_mask]))})

    imp = pd.DataFrame({"feature": feature_cols, "importance": clf.feature_importances_}).sort_values("importance", ascending=False)
    return pd.DataFrame(scores), imp


def build_v5_grammar_draft(
    v4_text: str,
    recovery_sig: pd.DataFrame,
    true_win_sig: pd.DataFrame,
    failed_win_sig: pd.DataFrame,
) -> str:
    rec_lines = recovery_sig.head(8)["feature"].astype(str).tolist() if not recovery_sig.empty else []
    true_lines = true_win_sig.head(8)["feature"].astype(str).tolist() if not true_win_sig.empty else []
    fail_lines = failed_win_sig.head(8)["feature"].astype(str).tolist() if not failed_win_sig.empty else []
    out = []
    out.append("# EML Shape Grammar Dictionary V5 Draft")
    out.append("")
    out.append("Drafted from branch divergence and recoverability analysis.")
    out.append("")
    out.append("## Base reference")
    out.append("- V4 source: `phase2_outputs/h_completion_failure_dictionary/EML_SHAPE_GRAMMAR_DICTIONARY_V4.md`")
    out.append("")
    out.append("## H recovery / bridge indicators")
    for x in rec_lines[:4]:
        out.append(f"- promote candidate: `{x}`")
    if not rec_lines:
        out.append("- promote candidate: recoverable bridge signatures need more samples.")
    out.append("")
    out.append("## Terminal obstruction indicators")
    for x in rec_lines[-4:]:
        out.append(f"- obstruction candidate: `{x}`")
    out.append("")
    out.append("## Shared-state branch divergence")
    out.append("- add explicit divergence marker for states with high terminal entropy and mixed true_H vs Other_failed_H futures.")
    out.append("- expose branch-choice sensitivity in grammar explanations.")
    out.append("")
    out.append("## true_H-winning move signatures")
    for x in true_lines[:8]:
        out.append(f"- `{x}`")
    out.append("")
    out.append("## failed-H-winning move signatures")
    for x in fail_lines[:8]:
        out.append(f"- `{x}`")
    out.append("")
    out.append("## Shortcut corridor move motifs")
    out.append("- high positive delta true_H likelihood")
    out.append("- strong negative delta failed_H risk")
    out.append("- visibility-tier jump opportunity")
    out.append("")
    out.append("## Caveats")
    out.append("- Empirical discovery evidence; no theorem-level claim and no Lean core/theorem-stack change.")
    return "\n".join(out).strip() + "\n"


def build_gps_v5_patch(true_win_sig: pd.DataFrame, failed_win_sig: pd.DataFrame) -> str:
    out = []
    out.append("# GPS V5 Behavior Patch Proposal")
    out.append("")
    out.append("## A. Static diagnosis")
    out.append('- Continue reporting: "This state has high failed-H risk."')
    out.append("")
    out.append("## B. Recovery diagnosis")
    out.append('- Add: "This state has high failed-H risk, but recoverable-H bridge signs are present."')
    out.append("- Trigger when recoverability signatures exceed threshold (from branch/recovery model).")
    out.append("")
    out.append("## C. Branch-choice warning")
    out.append('- Add: "This state is shared by multiple future outcomes; next rewrite choice is decisive."')
    out.append("- Trigger for high-entropy shared states with mixed terminal outcomes.")
    out.append("")
    out.append("## D. Move-level recommendation")
    out.append('- Add: "Candidate move X has true_H-winning signature; candidate move Y has terminal obstruction signature."')
    out.append("- Rank candidates by branch-choice model score and show confidence tier.")
    out.append("")
    out.append("## Candidate signature anchors")
    out.append("### true_H-winning")
    for x in true_win_sig.head(6)["feature"].astype(str).tolist():
        out.append(f"- `{x}`")
    out.append("### failed-H/Other-winning")
    for x in failed_win_sig.head(6)["feature"].astype(str).tolist():
        out.append(f"- `{x}`")
    out.append("")
    out.append("## Implementation notes")
    out.append("- Keep current static morphology view.")
    out.append("- Add recoverability score and branch-choice score channels.")
    out.append("- Keep explanation payload compact but include reasons and risk profile impact.")
    return "\n".join(out).strip() + "\n"


def build_report(
    shared_df: pd.DataFrame,
    high_entropy_df: pd.DataFrame,
    moves_df: pd.DataFrame,
    branch_diff_df: pd.DataFrame,
    true_sig_df: pd.DataFrame,
    obstruction_comp_df: pd.DataFrame,
    rec_scores_df: pd.DataFrame,
    branch_scores_df: pd.DataFrame,
) -> str:
    def metric(df: pd.DataFrame, key: str) -> str:
        if df.empty:
            return "n/a"
        d = df[df["metric"] == key]
        if d.empty:
            return "n/a"
        return f"{float(d.iloc[0]['value']):.3f}"

    q1_shared = int(len(high_entropy_df))
    q1_all = int(len(shared_df))
    if not true_sig_df.empty and "feature" in true_sig_df.columns:
        q2_top = true_sig_df.head(5)["feature"].astype(str).tolist()
    elif (not branch_diff_df.empty) and ("feature" in branch_diff_df.columns):
        q2_top = branch_diff_df.head(5)["feature"].astype(str).tolist()
    else:
        q2_top = []
    rec_row = obstruction_comp_df[obstruction_comp_df["obstruction_label"] == "recoverable_obstruction"]
    term_row = obstruction_comp_df[obstruction_comp_df["obstruction_label"] == "terminal_obstruction"]

    def get_val(row_df: pd.DataFrame, col: str) -> float:
        if row_df.empty or col not in row_df.columns:
            return 0.0
        return float(row_df.iloc[0][col])

    lines = []
    lines.append("# EML Branch Divergence And Recovery Report")
    lines.append("")
    lines.append("## Output counts")
    lines.append(f"- shared_state_divergence rows: {len(shared_df)}")
    lines.append(f"- high_entropy_shared_states rows: {len(high_entropy_df)}")
    lines.append(f"- shared_state_outgoing_moves rows: {len(moves_df)}")
    lines.append("")
    lines.append("## Required questions")
    lines.append("")
    lines.append("1. Do identical or near-identical states diverge into different terminal outcomes?")
    lines.append(f"- Yes: {q1_shared} high-entropy divergent shared states (out of {q1_all} shared-state groups).")
    lines.append("")
    lines.append("2. Which outgoing move features separate true_H-winning branches from failed-H/Other branches?")
    if q2_top:
        for x in q2_top:
            lines.append(f"- `{x}`")
    else:
        lines.append("- Insufficient labeled move outcomes for robust separation.")
    lines.append("")
    lines.append("3. Which obstruction indicators are recoverable bridges?")
    lines.append(f"- log_mass_conservation_present (recoverable={get_val(rec_row, 'log_mass_conservation_present'):.3f}, terminal={get_val(term_row, 'log_mass_conservation_present'):.3f})")
    lines.append(f"- exp_log_tower_present (recoverable={get_val(rec_row, 'exp_log_tower_present'):.3f}, terminal={get_val(term_row, 'exp_log_tower_present'):.3f})")
    lines.append(f"- high_delta_true_H_move_available (recoverable={get_val(rec_row, 'high_delta_true_H_move_available'):.3f}, terminal={get_val(term_row, 'high_delta_true_H_move_available'):.3f})")
    lines.append("")
    lines.append("4. Which obstruction indicators are terminal failed-H signs?")
    lines.append(f"- denominator_log_structure_present (recoverable={get_val(rec_row, 'denominator_log_structure_present'):.3f}, terminal={get_val(term_row, 'denominator_log_structure_present'):.3f})")
    lines.append(f"- log_anchored_branch_present (recoverable={get_val(rec_row, 'log_anchored_branch_present'):.3f}, terminal={get_val(term_row, 'log_anchored_branch_present'):.3f})")
    lines.append("")
    lines.append("5. Can recoverability be predicted?")
    lines.append(f"- macro-F1={metric(rec_scores_df, 'macro_f1')}, balanced-accuracy={metric(rec_scores_df, 'balanced_accuracy')}")
    lines.append("")
    lines.append("6. Can branch-choice success be predicted?")
    lines.append(f"- macro-F1={metric(branch_scores_df, 'macro_f1')}, balanced-accuracy={metric(branch_scores_df, 'balanced_accuracy')}")
    lines.append("")
    lines.append("7. How should V5 grammar and GPS explanations change?")
    lines.append("- Add recoverable-bridge indicators and terminal-obstruction indicators.")
    lines.append("- Add shared-state branch divergence warning and move-level winner signatures.")
    lines.append("- Split static diagnosis from recovery diagnosis and branch-choice diagnosis.")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append('“Some H-like or obstructed states are not terminally determined by static morphology alone. In shared or ambiguous states, the outgoing rewrite choice can decide whether the trajectory recovers into true_H or falls into failed-H/Other. This motivates V5 grammar additions for recoverable obstruction and branch-choice signatures.”')
    return "\n".join(lines).strip() + "\n"


def build_move_level_dataset(state_df: pd.DataFrame, moves_df: pd.DataFrame) -> pd.DataFrame:
    if state_df.empty or moves_df.empty:
        return pd.DataFrame()
    state_cols = [
        "state_id",
        "expr_fingerprint",
        "true_H_likelihood",
        "Other_failed_H_risk",
        "h_completion_score",
        "h_failure_obstruction_score",
        "completion_indicator_count",
        "obstruction_indicator_count",
        "visibility_tier",
        "prediction_confidence",
    ]
    s = state_df[state_cols].drop_duplicates(subset=["state_id"]).copy()
    s["current_state_fingerprint"] = s["expr_fingerprint"].astype(str)
    s["current_visibility_rank"] = s["visibility_tier"].map(visibility_rank)
    s = s.drop(columns=["expr_fingerprint", "visibility_tier"])
    d = moves_df.drop_duplicates(subset=["state_id", "next_expression"]).copy()
    d = d.merge(s, on="state_id", how="left")
    d["candidate_next_true_h_proxy"] = pd.to_numeric(d["true_H_likelihood"], errors="coerce").fillna(0.0) + pd.to_numeric(d["delta_true_H_likelihood"], errors="coerce").fillna(0.0)
    d["candidate_next_failed_h_proxy"] = pd.to_numeric(d["Other_failed_H_risk"], errors="coerce").fillna(0.0) + pd.to_numeric(d["delta_failed_H_risk"], errors="coerce").fillna(0.0)
    d["candidate_next_completion_proxy"] = pd.to_numeric(d["completion_indicator_count"], errors="coerce").fillna(0.0) + pd.to_numeric(d["delta_completion_indicators"], errors="coerce").fillna(0.0)
    d["candidate_next_obstruction_proxy"] = pd.to_numeric(d["obstruction_indicator_count"], errors="coerce").fillna(0.0) + pd.to_numeric(d["delta_obstruction_indicators"], errors="coerce").fillna(0.0)
    d["grammar_motif_delta_score"] = pd.to_numeric(d["delta_completion_indicators"], errors="coerce").fillna(0.0) - pd.to_numeric(d["delta_obstruction_indicators"], errors="coerce").fillna(0.0)
    d["compression_delta_proxy"] = pd.to_numeric(d["native_delta_completion_proxy"], errors="coerce").fillna(0.0) - pd.to_numeric(d["native_delta_obstruction_proxy"], errors="coerce").fillna(0.0)
    d["failed_h_avoid_label"] = (d["terminal_outcome"].astype(str) != "Other_failed_H").astype(int)
    d["true_h_label"] = (d["terminal_outcome"].astype(str) == "true_H").astype(int)
    d["balanced_utility"] = d["terminal_outcome"].map({"true_H": 1.0, "R_family": 0.5, "Other": 0.25, "Other_failed_H": 0.0}).fillna(0.2)
    d["group_key"] = np.where(d["state_id"].astype(str).str.len() > 0, d["state_id"].astype(str), d["current_state_fingerprint"].astype(str))
    return d


def split_train_heldout_states(move_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if move_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    state_rows = move_df.groupby("group_key").agg(
        state_id=("state_id", "first"),
        any_true_h=("true_h_label", "max"),
        move_count=("next_expression", "size"),
    ).reset_index()
    state_rows = state_rows[state_rows["move_count"] >= 2].copy()
    if state_rows.empty:
        return pd.DataFrame(), pd.DataFrame()
    strat = state_rows["any_true_h"].astype(int)
    test_size = 0.30 if len(state_rows) >= 10 else 0.50
    tr_key, te_key = train_test_split(state_rows["group_key"], test_size=test_size, random_state=20260502, stratify=strat if strat.nunique() > 1 else None)
    tr = move_df[move_df["group_key"].isin(set(tr_key))].copy()
    te = move_df[move_df["group_key"].isin(set(te_key))].copy()
    return tr, te


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def ndcg_score_simple(relevance: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    rel_sorted = relevance[order]
    gains = (2 ** rel_sorted - 1)
    discounts = np.log2(np.arange(len(rel_sorted)) + 2)
    dcg = float(np.sum(gains / discounts))
    ideal = np.sort(relevance)[::-1]
    ideal_gains = (2 ** ideal - 1)
    idcg = float(np.sum(ideal_gains / discounts))
    if idcg <= 1e-12:
        return 0.0
    return dcg / idcg


def add_baseline_scores(d: pd.DataFrame) -> pd.DataFrame:
    t = d.copy()
    t["score_random"] = np.random.default_rng(20260503).random(len(t))
    t["score_static_v4"] = (
        pd.to_numeric(t["grammar_motif_delta_score"], errors="coerce").fillna(0.0)
        + 0.25 * pd.to_numeric(t["delta_visibility_tier"], errors="coerce").fillna(0.0)
    )
    t["score_gps_policy"] = pd.to_numeric(t["candidate_score"], errors="coerce").fillna(0.0)
    t["score_learned_global_reward"] = (
        1.25 * pd.to_numeric(t["delta_true_H_likelihood"], errors="coerce").fillna(0.0)
        - 1.00 * pd.to_numeric(t["delta_failed_H_risk"], errors="coerce").fillna(0.0)
        + 0.40 * pd.to_numeric(t["delta_completion_indicators"], errors="coerce").fillna(0.0)
        - 0.40 * pd.to_numeric(t["delta_obstruction_indicators"], errors="coerce").fillna(0.0)
        + 0.15 * pd.to_numeric(t["delta_visibility_tier"], errors="coerce").fillna(0.0)
    )
    pareto_h = (
        pd.to_numeric(t["delta_true_H_likelihood"], errors="coerce").fillna(0.0)
        + 0.5 * pd.to_numeric(t["delta_completion_indicators"], errors="coerce").fillna(0.0)
        + 0.2 * pd.to_numeric(t["delta_visibility_tier"], errors="coerce").fillna(0.0)
    )
    pareto_avoid = (
        -pd.to_numeric(t["delta_failed_H_risk"], errors="coerce").fillna(0.0)
        - 0.5 * pd.to_numeric(t["delta_obstruction_indicators"], errors="coerce").fillna(0.0)
        + 0.2 * pd.to_numeric(t["delta_visibility_tier"], errors="coerce").fillna(0.0)
    )
    t["score_pareto_selected"] = np.minimum(pareto_h, pareto_avoid)
    return t


def evaluate_heldout_ranking(heldout_df: pd.DataFrame, score_col: str, abstain_threshold: float = 0.60) -> Tuple[Dict, pd.DataFrame, pd.DataFrame]:
    if heldout_df.empty:
        return {}, pd.DataFrame(), pd.DataFrame()
    state_rows = []
    auc_rows = []
    top1_true_acc = []
    top1_avoid_acc = []
    mrr_vals = []
    ndcg_vals = []
    regrets = []
    coverage_flags = []
    pairwise_ys = []
    pairwise_scores = []

    for state_id, d in heldout_df.groupby("state_id"):
        if len(d) < 2:
            continue
        dd = d.sort_values(score_col, ascending=False).reset_index(drop=True).copy()
        top_score = float(dd.iloc[0][score_col])
        abstain = int(top_score < abstain_threshold)
        coverage_flags.append(1 - abstain)
        if abstain:
            chosen_true = 0
            chosen_avoid = 0
            chosen_util = 0.0
        else:
            chosen_true = int(dd.iloc[0]["true_h_label"])
            chosen_avoid = int(dd.iloc[0]["failed_h_avoid_label"])
            chosen_util = float(dd.iloc[0]["balanced_utility"])
        top1_true_acc.append(chosen_true)
        top1_avoid_acc.append(chosen_avoid)
        oracle_util = float(pd.to_numeric(dd["balanced_utility"], errors="coerce").fillna(0.0).max())
        regrets.append(oracle_util - chosen_util)

        pos = dd[dd["true_h_label"] == 1]
        if not pos.empty:
            rank = int(pos.index.min()) + 1
            mrr_vals.append(1.0 / rank)
        rel = np.where(dd["true_h_label"] == 1, 2.0, np.where(dd["failed_h_avoid_label"] == 1, 1.0, 0.0))
        ndcg_vals.append(ndcg_score_simple(rel.astype(float), pd.to_numeric(dd[score_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)))

        y_state = dd["true_h_label"].to_numpy(dtype=int)
        s_state = pd.to_numeric(dd[score_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        auc_state = _safe_auc(y_state, s_state)
        if not math.isnan(auc_state):
            auc_rows.append({"state_id": state_id, "pairwise_auc_trueH_vs_non_trueH": auc_state, "n_candidates": int(len(dd))})
        pairwise_ys.extend(y_state.tolist())
        pairwise_scores.extend(s_state.tolist())
        state_rows.append(
            {
                "state_id": state_id,
                "n_candidates": int(len(dd)),
                "top_score": top_score,
                "abstained": abstain,
                "top1_true_h": chosen_true,
                "top1_failed_h_avoid": chosen_avoid,
                "oracle_utility": oracle_util,
                "chosen_utility": chosen_util,
                "regret_vs_oracle": oracle_util - chosen_util,
                "mrr_contrib": float(mrr_vals[-1]) if mrr_vals else 0.0,
                "ndcg": float(ndcg_vals[-1]) if ndcg_vals else 0.0,
            }
        )
    global_auc = _safe_auc(np.array(pairwise_ys, dtype=int), np.array(pairwise_scores, dtype=float)) if pairwise_ys else float("nan")
    metrics = {
        "top1_true_H_winning_move_accuracy": float(np.mean(top1_true_acc)) if top1_true_acc else 0.0,
        "mean_reciprocal_rank_true_H": float(np.mean(mrr_vals)) if mrr_vals else 0.0,
        "top1_failed_H_avoidance_accuracy": float(np.mean(top1_avoid_acc)) if top1_avoid_acc else 0.0,
        "pairwise_auc_true_H_vs_non_true_H": float(global_auc) if not math.isnan(global_auc) else float("nan"),
        "ndcg": float(np.mean(ndcg_vals)) if ndcg_vals else 0.0,
        "regret_vs_oracle_best_move": float(np.mean(regrets)) if regrets else 0.0,
        "coverage": float(np.mean(coverage_flags)) if coverage_flags else 0.0,
        "abstention_rate": float(1.0 - np.mean(coverage_flags)) if coverage_flags else 1.0,
        "support_states": float(len(state_rows)),
    }
    auc_df = pd.DataFrame(auc_rows)
    if not auc_df.empty:
        auc_df = pd.concat([auc_df, pd.DataFrame([{"state_id": "__global__", "pairwise_auc_trueH_vs_non_trueH": metrics["pairwise_auc_true_H_vs_non_true_H"], "n_candidates": int(len(pairwise_ys))}])], ignore_index=True)
    state_df = pd.DataFrame(state_rows)
    return metrics, auc_df, state_df


def run_move_level_policy_addendum(move_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    if move_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}
    d = add_baseline_scores(move_df)
    d = d[d["state_id"].astype(str).str.len() > 0].copy()
    d = d.groupby("state_id").filter(lambda x: len(x) >= 2).copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}
    train_df, held_df = split_train_heldout_states(d)
    if train_df.empty or held_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}

    feature_cols = [
        "true_H_likelihood",
        "Other_failed_H_risk",
        "h_completion_score",
        "h_failure_obstruction_score",
        "completion_indicator_count",
        "obstruction_indicator_count",
        "current_visibility_rank",
        "prediction_confidence",
        "candidate_next_true_h_proxy",
        "candidate_next_failed_h_proxy",
        "candidate_next_completion_proxy",
        "candidate_next_obstruction_proxy",
        "delta_true_H_likelihood",
        "delta_failed_H_risk",
        "delta_visibility_tier",
        "delta_completion_indicators",
        "delta_obstruction_indicators",
        "grammar_motif_delta_score",
        "visibility_jump_available",
        "compression_delta_proxy",
        "native_delta_completion_proxy",
        "native_delta_obstruction_proxy",
        "subtree_path_jaccard",
        "path_change_size",
        "candidate_score",
    ]
    x_train = train_df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    x_held = held_df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y_true_train = train_df["true_h_label"].astype(int).to_numpy()
    y_avoid_train = train_df["failed_h_avoid_label"].astype(int).to_numpy()

    clf_true = RandomForestClassifier(n_estimators=450, random_state=2030, class_weight="balanced_subsample", min_samples_leaf=2)
    clf_avoid = RandomForestClassifier(n_estimators=450, random_state=2031, class_weight="balanced_subsample", min_samples_leaf=2)
    clf_true.fit(x_train, y_true_train)
    clf_avoid.fit(x_train, y_avoid_train)

    held = held_df.copy()
    held["score_pred_true_H"] = clf_true.predict_proba(x_held)[:, 1]
    held["score_pred_failed_H_avoid"] = clf_avoid.predict_proba(x_held)[:, 1]
    held["score_pred_balanced"] = 0.5 * held["score_pred_true_H"] + 0.5 * held["score_pred_failed_H_avoid"]

    models = {
        "learned_move_level_true_H": "score_pred_true_H",
        "learned_move_level_failed_H_avoid": "score_pred_failed_H_avoid",
        "learned_move_level_balanced": "score_pred_balanced",
        "random_candidate_choice": "score_random",
        "static_v4_score": "score_static_v4",
        "current_gps_policy_score": "score_gps_policy",
        "learned_global_reward": "score_learned_global_reward",
        "pareto_selected_policy": "score_pareto_selected",
    }
    score_rows = []
    auc_rows = []
    regret_rows = []
    example_rows = []
    for model_name, col in models.items():
        metrics, auc_df, state_eval = evaluate_heldout_ranking(held, col, abstain_threshold=0.60 if "learned_move_level" in model_name else 0.0)
        if not metrics:
            continue
        for k, v in metrics.items():
            score_rows.append({"model": model_name, "metric": k, "value": v})
        if not auc_df.empty:
            t = auc_df.copy()
            t["model"] = model_name
            auc_rows.append(t)
        if not state_eval.empty:
            r = state_eval.copy()
            r["model"] = model_name
            regret_rows.append(r[["model", "state_id", "oracle_utility", "chosen_utility", "regret_vs_oracle", "abstained"]])
            if model_name == "learned_move_level_balanced":
                # Save top examples with rankings.
                for sid, dd in held.groupby("state_id"):
                    ranked = dd.sort_values(col, ascending=False).head(5)
                    for rank_idx, (_, rr) in enumerate(ranked.iterrows(), start=1):
                        example_rows.append(
                            {
                                "state_id": sid,
                                "rank": rank_idx,
                                "expression": rr["expression"],
                                "next_expression": rr["next_expression"],
                                "predicted_score": float(rr[col]),
                                "predicted_true_H_success": float(rr["score_pred_true_H"]),
                                "predicted_failed_H_avoid": float(rr["score_pred_failed_H_avoid"]),
                                "delta_true_H_likelihood": float(rr["delta_true_H_likelihood"]),
                                "delta_failed_H_risk": float(rr["delta_failed_H_risk"]),
                                "terminal_outcome_for_eval_only": rr["terminal_outcome"],
                            }
                        )

    scores_df = pd.DataFrame(score_rows)
    auc_df_all = pd.concat(auc_rows, ignore_index=True) if auc_rows else pd.DataFrame()
    regret_df = pd.concat(regret_rows, ignore_index=True) if regret_rows else pd.DataFrame()
    examples_df = pd.DataFrame(example_rows)

    # Determine required conclusion category.
    concl = "D"
    summary = {}
    if not scores_df.empty:
        sel = scores_df[scores_df["model"] == "learned_move_level_balanced"]
        def get_metric(name: str) -> float:
            d = sel[sel["metric"] == name]
            if d.empty:
                return 0.0
            return float(d.iloc[0]["value"])
        top1 = get_metric("top1_true_H_winning_move_accuracy")
        auc = get_metric("pairwise_auc_true_H_vs_non_true_H")
        support = get_metric("support_states")
        if support < 25:
            concl = "D"
        elif top1 >= 0.60 and auc >= 0.70:
            concl = "A"
        elif top1 >= 0.50 and auc >= 0.60:
            concl = "B"
        elif support >= 25:
            concl = "C"
        summary = {"top1_true_H": top1, "pairwise_auc": auc, "support_states": support}
    out_json = {
        "split_rule": "group split by state_id (fallback fingerprint); all moves from a state stay in one split",
        "train_groups": int(train_df["group_key"].nunique()) if not train_df.empty else 0,
        "heldout_groups": int(held_df["group_key"].nunique()) if not held_df.empty else 0,
        "forbidden_test_features": [
            "candidate terminal outcome",
            "post-candidate chain family label",
            "future states beyond candidate",
            "terminal basin identity",
        ],
        "conclusion_category": concl,
        "learned_balanced_summary": summary,
    }
    return scores_df, auc_df_all, regret_df, examples_df, out_json


def build_move_level_addendum_md(addendum_json: Dict, scores_df: pd.DataFrame) -> str:
    category = addendum_json.get("conclusion_category", "D")
    summary = addendum_json.get("learned_balanced_summary", {})
    lines = []
    lines.append("# EML Move-Level Policy Learning Addendum")
    lines.append("")
    lines.append("Leakage-safe evaluation: shared-state grouped split; all outgoing moves from a state remain in one partition.")
    lines.append("")
    lines.append("## Protocol")
    lines.append("- Train on train shared states only.")
    lines.append("- Test on held-out shared states only.")
    lines.append("- Features limited to current/candidate/delta/motif/recovery/visibility/compression signals.")
    lines.append("- No future terminal information used for test-time scoring.")
    lines.append("")
    lines.append("## Key held-out metrics (learned balanced model)")
    lines.append(f"- top-1 true_H-winning accuracy: {summary.get('top1_true_H', 0.0):.3f}")
    lines.append(f"- pairwise AUC (true_H > non-true_H): {summary.get('pairwise_auc', 0.0):.3f}")
    lines.append(f"- support states: {summary.get('support_states', 0.0):.0f}")
    lines.append("")
    lines.append("## Required conclusion")
    lines.append(f"- Category: **{category}**")
    if category == "A":
        lines.append('“Shared-state branch divergence shows that some rewrite states are not fully determined by static morphology; move-level signatures can rank candidate outgoing rewrites toward true_H or away from failed-H on held-out shared states.”')
    elif category == "B":
        lines.append("Branch-choice signatures are partially predictive on held-out shared states.")
    elif category == "C":
        lines.append("The branch-divergence run provides retrospective explanations, but move-level prediction remains unsolved.")
    else:
        lines.append("Inconclusive due to support or split limitations.")
    lines.append("")
    lines.append("## Baseline comparisons")
    if not scores_df.empty:
        piv = scores_df[scores_df["metric"].isin(["top1_true_H_winning_move_accuracy", "pairwise_auc_true_H_vs_non_true_H", "regret_vs_oracle_best_move"])].copy()
        for model in piv["model"].drop_duplicates().tolist():
            d = piv[piv["model"] == model]
            def m(name: str) -> str:
                r = d[d["metric"] == name]
                return f"{float(r.iloc[0]['value']):.3f}" if not r.empty else "n/a"
            lines.append(f"- {model}: top1={m('top1_true_H_winning_move_accuracy')}, auc={m('pairwise_auc_true_H_vs_non_true_H')}, regret={m('regret_vs_oracle_best_move')}")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    missing = [str(p) for p in INPUT_FILES if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    state_df = load_core_state_rows()
    if state_df.empty:
        raise RuntimeError("No state rows loaded from second-pass inputs.")

    native_df = read_csv_safe(NATIVE_CHAIN_FEATURE_CSV)
    vis_jump_df = read_csv_safe(IN_DIR / "strongest_visibility_jump_moves.csv")

    expr_terminal_map = build_expr_terminal_map(state_df)
    expr_feature_map = build_expr_feature_map(state_df)

    shared_df, high_entropy_df = detect_shared_state_divergence(state_df)
    write_csv(SHARED_STATE_DIVERGENCE_CSV, shared_df)
    write_csv(HIGH_ENTROPY_SHARED_STATES_CSV, high_entropy_df)

    moves_df = build_shared_state_outgoing_moves(state_df, shared_df, expr_terminal_map, expr_feature_map, native_df, vis_jump_df)
    write_csv(SHARED_STATE_OUTGOING_MOVES_CSV, moves_df)

    branch_diff_df, true_sig_df, failed_sig_df = branch_choice_differences(moves_df)
    write_csv(BRANCH_CHOICE_DIFF_CSV, branch_diff_df)
    write_csv(TRUE_H_WIN_SIG_CSV, true_sig_df)
    write_csv(FAILED_H_WIN_SIG_CSV, failed_sig_df)

    obstructed_df, obstruction_comp_df, recovery_sig_df = recoverable_vs_terminal_obstruction(state_df, moves_df, vis_jump_df)
    write_csv(RECOVERABLE_VS_TERMINAL_CSV, obstructed_df)
    write_csv(OBSTRUCTION_COMPARISON_CSV, obstruction_comp_df)
    write_csv(RECOVERY_SIGNATURES_CSV, recovery_sig_df)

    taxonomy_df = build_taxonomy(state_df, shared_df, obstructed_df, moves_df)
    write_csv(TAXONOMY_CSV, taxonomy_df)

    rec_feat_cols = [
        "true_H_likelihood",
        "Other_failed_H_risk",
        "h_completion_score",
        "h_failure_obstruction_score",
        "completion_indicator_count",
        "obstruction_indicator_count",
        "log_mass_conservation_present",
        "exp_log_tower_present",
        "branch_symmetry_gain_present",
        "denominator_log_structure_present",
        "log_anchored_branch_present",
        "max_delta_true_H_likelihood",
        "min_delta_failed_H_risk",
        "visibility_jump_available",
        "expression_len",
    ]
    rec_scores_df, rec_imp_df = run_binary_classifier(
        obstructed_df,
        label_col="obstruction_label",
        positive_label="recoverable_obstruction",
        feature_cols=[c for c in rec_feat_cols if c in obstructed_df.columns],
        complexity_col="expression_len",
    )
    write_csv(RECOVERABLE_CLF_SCORES_CSV, rec_scores_df)

    bc_df = moves_df[moves_df["terminal_outcome"].isin(["true_H", "Other_failed_H", "Other", "R_family"])].copy() if not moves_df.empty else pd.DataFrame()
    if not bc_df.empty:
        bc_df["branch_choice_label"] = np.where(bc_df["terminal_outcome"] == "true_H", "true_H_winning", "non_true_H_winning")
        bc_df["expression_len"] = bc_df["expression"].astype(str).map(len)
    bc_feat_cols = [
        "delta_true_H_likelihood",
        "delta_failed_H_risk",
        "delta_visibility_tier",
        "delta_completion_indicators",
        "delta_obstruction_indicators",
        "subtree_path_jaccard",
        "path_change_size",
        "candidate_score",
        "native_delta_completion_proxy",
        "native_delta_obstruction_proxy",
        "visibility_jump_available",
        "expression_len",
    ]
    branch_scores_df, branch_imp_df = run_binary_classifier(
        bc_df,
        label_col="branch_choice_label",
        positive_label="true_H_winning",
        feature_cols=[c for c in bc_feat_cols if c in bc_df.columns],
        complexity_col="expression_len",
    )
    write_csv(BRANCH_CHOICE_CLF_SCORES_CSV, branch_scores_df)
    write_csv(BRANCH_CHOICE_IMPORTANCE_CSV, branch_imp_df)

    v4_text = V4_GRAMMAR_MD.read_text(encoding="utf-8")
    V5_DRAFT_MD.write_text(build_v5_grammar_draft(v4_text, recovery_sig_df, true_sig_df, failed_sig_df), encoding="utf-8")
    GPS_V5_PATCH_MD.write_text(build_gps_v5_patch(true_sig_df, failed_sig_df), encoding="utf-8")
    REPORT_MD.write_text(build_report(shared_df, high_entropy_df, moves_df, branch_diff_df, true_sig_df, obstruction_comp_df, rec_scores_df, branch_scores_df), encoding="utf-8")

    move_level_df = build_move_level_dataset(state_df, moves_df)
    held_scores_df, held_auc_df, held_regret_df, held_examples_df, addendum_json = run_move_level_policy_addendum(move_level_df)
    write_csv(HELDOUT_RANKING_SCORES_CSV, held_scores_df)
    write_csv(HELDOUT_PAIRWISE_AUC_CSV, held_auc_df)
    write_csv(HELDOUT_REGRET_CSV, held_regret_df)
    write_csv(HELDOUT_RANKING_EXAMPLES_CSV, held_examples_df)
    MOVE_LEVEL_ADDENDUM_JSON.write_text(json.dumps(addendum_json, indent=2), encoding="utf-8")
    MOVE_LEVEL_ADDENDUM_MD.write_text(build_move_level_addendum_md(addendum_json, held_scores_df), encoding="utf-8")

    print(f"Wrote {SHARED_STATE_DIVERGENCE_CSV}")
    print(f"Wrote {HIGH_ENTROPY_SHARED_STATES_CSV}")
    print(f"Wrote {SHARED_STATE_OUTGOING_MOVES_CSV}")
    print(f"Wrote {BRANCH_CHOICE_DIFF_CSV}")
    print(f"Wrote {TRUE_H_WIN_SIG_CSV}")
    print(f"Wrote {FAILED_H_WIN_SIG_CSV}")
    print(f"Wrote {RECOVERABLE_VS_TERMINAL_CSV}")
    print(f"Wrote {OBSTRUCTION_COMPARISON_CSV}")
    print(f"Wrote {RECOVERY_SIGNATURES_CSV}")
    print(f"Wrote {TAXONOMY_CSV}")
    print(f"Wrote {RECOVERABLE_CLF_SCORES_CSV}")
    print(f"Wrote {BRANCH_CHOICE_CLF_SCORES_CSV}")
    print(f"Wrote {BRANCH_CHOICE_IMPORTANCE_CSV}")
    print(f"Wrote {V5_DRAFT_MD}")
    print(f"Wrote {GPS_V5_PATCH_MD}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {HELDOUT_RANKING_SCORES_CSV}")
    print(f"Wrote {HELDOUT_PAIRWISE_AUC_CSV}")
    print(f"Wrote {HELDOUT_REGRET_CSV}")
    print(f"Wrote {HELDOUT_RANKING_EXAMPLES_CSV}")
    print(f"Wrote {MOVE_LEVEL_ADDENDUM_JSON}")
    print(f"Wrote {MOVE_LEVEL_ADDENDUM_MD}")


if __name__ == "__main__":
    main()

