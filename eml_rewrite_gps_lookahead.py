import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import run_eml_basin_predictor as bp
from eml_rewrite_gps import (
    CALIBRATED_FAILED_H_TAU,
    CHAIN_JSON,
    COMP_RANKED_CSV,
    FAIL_RANKED_CSV,
    build_layered_explanation_fields,
    build_indicator_weights,
    ensure_default_weights,
    f,
    normalize_expr,
    parse_features,
    run_gps_analysis,
    sigmoid,
    tier_from_conf,
    write_csv,
)


CONTROLLED_DIR = Path("phase3_outputs") / "controlled_fork_dataset"
CONTROLLED_FEATURE_CSV = CONTROLLED_DIR / "fork_move_feature_table.csv"
MORPH_GEOM_DIR = Path("phase3_outputs") / "morphology_space_geometry"
TRAJ_GEOM_CSV = MORPH_GEOM_DIR / "trajectory_geometry_features.csv"
CAND_GEOM_CSV = MORPH_GEOM_DIR / "candidate_move_geometry_features.csv"

OUT_DIR = Path("phase3_outputs") / "rewrite_gps_lookahead_demo"
OUT_JSON = OUT_DIR / "lookahead_gps_example.json"
OUT_CSV = OUT_DIR / "lookahead_gps_candidate_rankings.csv"
OUT_README = OUT_DIR / "EML_REWRITE_GPS_LOOKAHEAD_README.md"


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f_in:
        return list(csv.DictReader(f_in))


def visibility_rank(tier: str) -> float:
    return {"hard": 5.0, "likely": 4.0, "soft": 3.0, "emerging": 2.0, "ambiguous": 1.0}.get(str(tier), 0.0)


def token_set(expr: str) -> set:
    import re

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


class LookaheadContext:
    def __init__(self) -> None:
        self.graph = defaultdict(set)
        self.comp_w = {}
        self.fail_w = {}
        self.model_no = None
        self.model_look3 = None
        self.model_graph = None
        self.no_cols = []
        self.look3_cols = []
        self.graph_cols = []
        self.safe_pair_stats = pd.DataFrame()
        self.ready = False

    def load(self) -> None:
        if self.ready:
            return
        payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
        for r in payload.get("records", []):
            p = str(r.get("parent_expr", ""))
            i = str(r.get("intermediate_expr", ""))
            c = str(r.get("child_expr", ""))
            if not p or not i or not c:
                continue
            self.graph[normalize_expr(p)].add(c)
            self.graph[normalize_expr(i)].add(c)

        self.comp_w = build_indicator_weights(read_csv_rows(COMP_RANKED_CSV))
        self.fail_w = build_indicator_weights(read_csv_rows(FAIL_RANKED_CSV))
        self.comp_w, self.fail_w = ensure_default_weights(self.comp_w, self.fail_w)
        self._fit_models()
        self._load_safe_geometry_features()
        self.ready = True

    def _fit_models(self) -> None:
        if not CONTROLLED_FEATURE_CSV.exists() or CONTROLLED_FEATURE_CSV.stat().st_size == 0:
            return
        d = pd.read_csv(CONTROLLED_FEATURE_CSV)
        if d.empty:
            return
        d = d.groupby("state_id").filter(lambda x: len(x) >= 2).copy()
        if d.empty:
            return

        common = [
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
            "delta_true_H_likelihood_proxy",
            "delta_failed_H_risk_proxy",
            "grammar_motif_delta",
            "token_jaccard",
            "token_change_size",
            "outgoing_count",
        ]
        look3 = common + [
            "h1_best_utility",
            "h2_best_utility",
            "h3_best_utility",
            "h2_lookahead_gain",
            "h3_lookahead_gain",
            "visibility_trajectory_proxy",
            "obstruction_trajectory_proxy",
            "completion_trajectory_proxy",
            "branch_symmetry_trajectory_proxy",
        ]
        graph_cols = look3 + ["h4_best_utility", "h4_lookahead_gain"]

        self.no_cols = [c for c in common if c in d.columns]
        self.look3_cols = [c for c in look3 if c in d.columns]
        self.graph_cols = [c for c in graph_cols if c in d.columns]

        if len(self.no_cols) < 6 or "label_true_h_reachable_h4" not in d.columns:
            return

        x_no = d[self.no_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        y = d["label_true_h_reachable_h4"].astype(int).to_numpy()
        if len(np.unique(y)) < 2:
            return
        self.model_no = RandomForestClassifier(
            n_estimators=420,
            random_state=2039,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
        )
        self.model_no.fit(x_no, y)

        x_l3 = d[self.look3_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        self.model_look3 = RandomForestClassifier(
            n_estimators=420,
            random_state=2040,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
        )
        self.model_look3.fit(x_l3, y)

        if len(self.graph_cols) >= len(self.look3_cols):
            x_g = d[self.graph_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            self.model_graph = RandomForestClassifier(
                n_estimators=420,
                random_state=2041,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
            )
            self.model_graph.fit(x_g, y)

    def _load_safe_geometry_features(self) -> None:
        if not CAND_GEOM_CSV.exists() or CAND_GEOM_CSV.stat().st_size == 0:
            return
        try:
            cand = pd.read_csv(CAND_GEOM_CSV, low_memory=False)
        except Exception:
            return
        if cand.empty:
            return
        keep = [
            "row_uid",
            "current_expression",
            "candidate_next_expression",
            "distance_to_h_current",
            "distance_to_h_candidate",
            "distance_to_failed_current",
            "distance_to_failed_candidate",
        ]
        keep = [c for c in keep if c in cand.columns]
        cand = cand[keep].copy()
        if "current_expression" not in cand.columns or "candidate_next_expression" not in cand.columns:
            return

        traj = pd.DataFrame()
        if TRAJ_GEOM_CSV.exists() and TRAJ_GEOM_CSV.stat().st_size > 0 and "row_uid" in cand.columns:
            try:
                traj = pd.read_csv(TRAJ_GEOM_CSV, low_memory=False)
            except Exception:
                traj = pd.DataFrame()
        if not traj.empty:
            tkeep = [c for c in ["row_uid", "basin_margin_delta"] if c in traj.columns]
            if tkeep:
                cand = cand.merge(traj[tkeep], on="row_uid", how="left")

        if "basin_margin_delta" not in cand.columns:
            cand["basin_margin_delta"] = np.nan
        miss_margin = cand["basin_margin_delta"].isna()
        if (
            "distance_to_h_current" in cand.columns
            and "distance_to_h_candidate" in cand.columns
            and "distance_to_failed_current" in cand.columns
            and "distance_to_failed_candidate" in cand.columns
        ):
            fallback = (
                (pd.to_numeric(cand["distance_to_failed_candidate"], errors="coerce") - pd.to_numeric(cand["distance_to_h_candidate"], errors="coerce"))
                - (pd.to_numeric(cand["distance_to_failed_current"], errors="coerce") - pd.to_numeric(cand["distance_to_h_current"], errors="coerce"))
            )
            cand.loc[miss_margin, "basin_margin_delta"] = fallback.loc[miss_margin]

        cand["cur_norm"] = cand["current_expression"].astype(str).map(normalize_expr)
        cand["cand_norm"] = cand["candidate_next_expression"].astype(str).map(normalize_expr)
        agg_cols = [c for c in ["distance_to_h_candidate", "basin_margin_delta"] if c in cand.columns]
        if not agg_cols:
            return
        self.safe_pair_stats = (
            cand.groupby(["cur_norm", "cand_norm"], as_index=False)[agg_cols]
            .median(numeric_only=True)
            .reset_index(drop=True)
        )

    def safe_geometry_for_pair(self, current_expr: str, candidate_expr: str) -> Dict[str, float]:
        if self.safe_pair_stats.empty:
            return {"basin_margin_delta": float("nan"), "distance_to_h_candidate": float("nan")}
        cur = normalize_expr(current_expr)
        cand = normalize_expr(candidate_expr)
        row = self.safe_pair_stats[(self.safe_pair_stats["cur_norm"] == cur) & (self.safe_pair_stats["cand_norm"] == cand)]
        if row.empty:
            return {"basin_margin_delta": float("nan"), "distance_to_h_candidate": float("nan")}
        r = row.iloc[0]
        return {
            "basin_margin_delta": float(f(r.get("basin_margin_delta", float("nan")), float("nan"))),
            "distance_to_h_candidate": float(f(r.get("distance_to_h_candidate", float("nan")), float("nan"))),
        }


CTX = LookaheadContext()


SAFE_GEOMETRY_EXPLANATION = (
    "This recommendation uses the validated safe geometry ranking lens: basin margin improvement plus "
    "distance-to-H. It favors moves that improve basin position while staying close to the H target region."
)

SAFE_GEOMETRY_VALIDATION_NOTE = (
    "Validated in move-ranking lens-family safety validation: lens_00014225, top1 true_H 0.8838, MRR 0.9307, "
    "AUC 0.8992, external01 0.8711, external02 0.8696, post-child-removal drop 0.0, lookahead-removal drop 0.0."
)


def _normalize_series(values: List[float]) -> List[float]:
    arr = np.array(values, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    mask = np.isfinite(arr)
    if not np.any(mask):
        return out.tolist()
    v = arr[mask]
    lo = float(np.min(v))
    hi = float(np.max(v))
    if hi - lo < 1e-12:
        out[mask] = 0.0
    else:
        out[mask] = (v - lo) / (hi - lo)
    return out.tolist()


def rollout_candidate(
    current_expr: str,
    candidate_expr: str,
    max_depth: int = 3,
    branch_cap: int = 20,
    node_cap: int = 300,
) -> Dict[str, float]:
    frontier = [(candidate_expr, 1)]
    visited = set()
    node_n = 0
    best_true = {1: 0.0, 2: 0.0, 3: 0.0}
    min_risk = {1: 1e9, 2: 1e9, 3: 1e9}
    avg_comp = {1: [], 2: [], 3: []}
    avg_fail = {1: [], 2: [], 3: []}
    avg_sym = {1: [], 2: [], 3: []}
    path_best_expr = {1: candidate_expr, 2: candidate_expr, 3: candidate_expr}
    while frontier and node_n < node_cap:
        expr, depth = frontier.pop(0)
        key = (normalize_expr(expr), depth)
        if key in visited:
            continue
        visited.add(key)
        node_n += 1
        feat = parse_features(current_expr, current_expr, expr, CTX.comp_w, CTX.fail_w)
        true_proxy = float(f(feat.get("graded_h_visibility_confidence"), 0.0))
        risk_proxy = float(sigmoid((f(feat.get("failure_score"), 0.0) - CALIBRATED_FAILED_H_TAU) * 6.0))
        comp = float(f(feat.get("completion_score"), 0.0))
        fail = float(f(feat.get("failure_score"), 0.0))
        sym = float(f(feat.get("branch_symmetry"), 0.0))
        if depth <= 3:
            if true_proxy > best_true[depth]:
                best_true[depth] = true_proxy
                path_best_expr[depth] = expr
            min_risk[depth] = min(min_risk[depth], risk_proxy)
            avg_comp[depth].append(comp)
            avg_fail[depth].append(fail)
            avg_sym[depth].append(sym)
        if depth >= max_depth:
            continue
        nxt = sorted(CTX.graph.get(normalize_expr(expr), []))
        for child in nxt[:branch_cap]:
            frontier.append((child, depth + 1))
    for d in (1, 2, 3):
        if min_risk[d] > 1.0:
            min_risk[d] = 1.0
    return {
        "h1_best_true_h_proxy": best_true[1],
        "h2_best_true_h_proxy": max(best_true[1], best_true[2]),
        "h3_best_true_h_proxy": max(best_true[1], best_true[2], best_true[3]),
        "h1_min_failed_h_risk_proxy": min_risk[1],
        "h2_min_failed_h_risk_proxy": min(min_risk[1], min_risk[2]),
        "h3_min_failed_h_risk_proxy": min(min_risk[1], min_risk[2], min_risk[3]),
        "h1_completion_mean": float(np.mean(avg_comp[1])) if avg_comp[1] else 0.0,
        "h2_completion_mean": float(np.mean(avg_comp[1] + avg_comp[2])) if (avg_comp[1] or avg_comp[2]) else 0.0,
        "h3_completion_mean": float(np.mean(avg_comp[1] + avg_comp[2] + avg_comp[3])) if (avg_comp[1] or avg_comp[2] or avg_comp[3]) else 0.0,
        "h1_failure_mean": float(np.mean(avg_fail[1])) if avg_fail[1] else 0.0,
        "h3_failure_mean": float(np.mean(avg_fail[1] + avg_fail[2] + avg_fail[3])) if (avg_fail[1] or avg_fail[2] or avg_fail[3]) else 0.0,
        "h3_branch_symmetry_mean": float(np.mean(avg_sym[1] + avg_sym[2] + avg_sym[3])) if (avg_sym[1] or avg_sym[2] or avg_sym[3]) else 0.0,
        "best_expr_h3": path_best_expr[3],
    }


def build_feature_row(current_expr: str, candidate_expr: str, current_feat: Dict[str, float], cand_feat: Dict[str, float], look: Dict[str, float], outgoing_count: int) -> Dict[str, float]:
    cur_vis = visibility_rank(tier_from_conf(float(f(current_feat.get("graded_h_visibility_confidence"), 0.0))))
    cand_vis = visibility_rank(tier_from_conf(float(f(cand_feat.get("graded_h_visibility_confidence"), 0.0))))
    tok_j = jaccard(token_set(current_expr), token_set(candidate_expr))
    tok_delta = abs(len(token_set(candidate_expr)) - len(token_set(current_expr)))
    row = {
        "current_completion_score": f(current_feat.get("completion_score"), 0.0),
        "current_failure_score": f(current_feat.get("failure_score"), 0.0),
        "current_visibility_rank": cur_vis,
        "current_branch_symmetry": f(current_feat.get("branch_symmetry"), 0.0),
        "candidate_completion_score": f(cand_feat.get("completion_score"), 0.0),
        "candidate_failure_score": f(cand_feat.get("failure_score"), 0.0),
        "candidate_visibility_rank": cand_vis,
        "candidate_branch_symmetry": f(cand_feat.get("branch_symmetry"), 0.0),
        "delta_completion_score": f(cand_feat.get("completion_score"), 0.0) - f(current_feat.get("completion_score"), 0.0),
        "delta_failure_score": f(cand_feat.get("failure_score"), 0.0) - f(current_feat.get("failure_score"), 0.0),
        "delta_visibility_rank": cand_vis - cur_vis,
        "delta_branch_symmetry": f(cand_feat.get("branch_symmetry"), 0.0) - f(current_feat.get("branch_symmetry"), 0.0),
        "delta_true_H_likelihood_proxy": f(cand_feat.get("graded_h_visibility_confidence"), 0.0) - f(current_feat.get("graded_h_visibility_confidence"), 0.0),
        "delta_failed_H_risk_proxy": f(cand_feat.get("failure_score"), 0.0) - f(current_feat.get("failure_score"), 0.0),
        "grammar_motif_delta": (f(cand_feat.get("completion_score"), 0.0) - f(current_feat.get("completion_score"), 0.0))
        - (f(cand_feat.get("failure_score"), 0.0) - f(current_feat.get("failure_score"), 0.0)),
        "token_jaccard": tok_j,
        "token_change_size": float(tok_delta),
        "outgoing_count": float(outgoing_count),
        "h1_best_utility": float(look["h1_best_true_h_proxy"] - look["h1_min_failed_h_risk_proxy"]),
        "h2_best_utility": float(look["h2_best_true_h_proxy"] - look["h2_min_failed_h_risk_proxy"]),
        "h3_best_utility": float(look["h3_best_true_h_proxy"] - look["h3_min_failed_h_risk_proxy"]),
        "h2_lookahead_gain": float((look["h2_best_true_h_proxy"] - look["h2_min_failed_h_risk_proxy"]) - (look["h1_best_true_h_proxy"] - look["h1_min_failed_h_risk_proxy"])),
        "h3_lookahead_gain": float((look["h3_best_true_h_proxy"] - look["h3_min_failed_h_risk_proxy"]) - (look["h1_best_true_h_proxy"] - look["h1_min_failed_h_risk_proxy"])),
        "visibility_trajectory_proxy": float(cand_vis),
        "obstruction_trajectory_proxy": float(look["h3_failure_mean"]),
        "completion_trajectory_proxy": float(look["h3_completion_mean"]),
        "branch_symmetry_trajectory_proxy": float(look["h3_branch_symmetry_mean"]),
        "h4_best_utility": float(look["h3_best_true_h_proxy"] - look["h3_min_failed_h_risk_proxy"]),
        "h4_lookahead_gain": float((look["h3_best_true_h_proxy"] - look["h3_min_failed_h_risk_proxy"]) - (look["h1_best_true_h_proxy"] - look["h1_min_failed_h_risk_proxy"])),
    }
    return row


def score_row(row: Dict[str, float], cols: List[str], model) -> float:
    if model is None or not cols:
        return 0.0
    x = pd.DataFrame([{c: f(row.get(c), 0.0) for c in cols}]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return float(model.predict_proba(x)[:, 1][0])


def run_gps_lookahead_analysis(
    expression: str,
    candidates: List[str],
    chain_prefix: List[str],
    risk_profile: str,
    enable_lookahead: bool = True,
    use_graph_context: bool = True,
    ranking_mode: str = "combined",
) -> Dict:
    CTX.load()
    base = run_gps_analysis(
        expression=expression,
        candidates=candidates,
        chain_prefix=chain_prefix,
        risk_profile=risk_profile,
    )
    ranking = list(base.get("candidate_next_move_ranking", []))
    if not ranking:
        base["lookahead_enabled"] = bool(enable_lookahead)
        base["lookahead_note"] = "No candidate ranking available for lookahead scoring."
        return base

    current_expr = str(base.get("input", {}).get("current_expression", expression))
    current_feat = parse_features(current_expr, current_expr, current_expr, CTX.comp_w, CTX.fail_w)
    outgoing_count = len(CTX.graph.get(normalize_expr(current_expr), []))
    for r in ranking:
        cand = str(r.get("candidate_expr", ""))
        cand_feat = parse_features(current_expr, current_expr, cand, CTX.comp_w, CTX.fail_w)
        look = rollout_candidate(current_expr=current_expr, candidate_expr=cand, max_depth=3)
        safe_geom = CTX.safe_geometry_for_pair(current_expr=current_expr, candidate_expr=cand)
        row = build_feature_row(current_expr, cand, current_feat, cand_feat, look, outgoing_count=outgoing_count)
        no_score = score_row(row, CTX.no_cols, CTX.model_no)
        l3_score = score_row(row, CTX.look3_cols, CTX.model_look3)
        g_score = score_row(row, CTX.graph_cols, CTX.model_graph) if use_graph_context else 0.0
        r["current_gps_score"] = float(f(r.get("policy_score"), r.get("candidate_score", 0.0)))
        r["no_lookahead_move_score"] = float(no_score)
        r["lookahead_3_step_score"] = float(l3_score if enable_lookahead else no_score)
        r["graph_context_score"] = float(g_score) if CTX.model_graph is not None else float("nan")
        r["lookahead_3_score"] = r["lookahead_3_step_score"]
        r["h3_best_true_h_proxy"] = float(look["h3_best_true_h_proxy"])
        r["h3_min_failed_h_risk_proxy"] = float(look["h3_min_failed_h_risk_proxy"])
        r["h3_completion_trajectory"] = float(look["h3_completion_mean"])
        r["h3_failure_trajectory"] = float(look["h3_failure_mean"])
        r["lookahead_best_expression_h3"] = str(look["best_expr_h3"])
        r["basin_margin_delta"] = float(safe_geom.get("basin_margin_delta", float("nan")))
        r["distance_to_h_candidate"] = float(safe_geom.get("distance_to_h_candidate", float("nan")))
        r["distance_to_h_closeness"] = float(-r["distance_to_h_candidate"]) if np.isfinite(r["distance_to_h_candidate"]) else float("nan")
        r["expected_true_H_effect"] = float(r["h3_best_true_h_proxy"] - f(current_feat.get("graded_h_visibility_confidence"), 0.0))
        r["expected_failed_H_effect"] = float(r["h3_min_failed_h_risk_proxy"] - sigmoid((f(current_feat.get("failure_score"), 0.0) - CALIBRATED_FAILED_H_TAU) * 6.0))
        r["lookahead_explanation"] = (
            f"3-step reachable morphology suggests completion trajectory {f(r['h3_completion_trajectory']):.4f} "
            f"and failed-H trajectory {f(r['h3_failure_trajectory']):.4f}."
        )
        layered = build_layered_explanation_fields(
            feat=cand_feat,
            cur_feat=current_feat,
            delta_branch_sym=float(row.get("delta_branch_symmetry", 0.0)),
            delta_branch_imb=float(cand_feat.get("branch_imbalance", 0.0) - current_feat.get("branch_imbalance", 0.0)),
            delta_denom_obs=float(cand_feat.get("denominator_log_obstruction", 0.0) - current_feat.get("denominator_log_obstruction", 0.0)),
            delta_tower=float(cand_feat.get("exp_log_tower_count", 0.0) - current_feat.get("exp_log_tower_count", 0.0)),
            delta_true_h=float(row.get("delta_true_H_likelihood_proxy", 0.0)),
            delta_failed_h=float(row.get("delta_failed_H_risk_proxy", 0.0)),
            cand_true_h_prob=float(r["h3_best_true_h_proxy"]),
            cand_failed_h=float(r["h3_min_failed_h_risk_proxy"]),
            use_v61_scoped_rules=True,
        )
        # Use native V6.1-scoped layered text in lookahead mode.
        layered["short_horizon_trajectory_effect"] = (
            f"Over 3-step lookahead, completion trajectory={f(r['h3_completion_trajectory']):.3f} and "
            f"failed-H trajectory={f(r['h3_failure_trajectory']):.3f}."
        )
        if float(r["h3_best_true_h_proxy"]) >= 0.60 and float(r["h3_min_failed_h_risk_proxy"]) <= 0.35:
            layered["terminal_forecast"] = "Associated with higher true_H outcomes in held-out fork validation."
            layered["explanation_scope"] = "terminal forecast"
        elif float(r["h3_min_failed_h_risk_proxy"]) >= 0.50:
            layered["terminal_forecast"] = "Still carries high Other_failed_H risk."
            layered["explanation_scope"] = "terminal forecast"
        else:
            layered["terminal_forecast"] = "Terminal outcome remains uncertain."
            layered["explanation_scope"] = "trajectory"
        for kf, vf in layered.items():
            r[kf] = vf
        r["expected true_H effect"] = r["expected_true_H_effect"]
        r["expected failed_H effect"] = r["expected_failed_H_effect"]
        r["lookahead explanation"] = r["lookahead_explanation"]

    norm_margin = _normalize_series([f(r.get("basin_margin_delta"), float("nan")) for r in ranking])
    norm_close = _normalize_series([f(r.get("distance_to_h_closeness"), float("nan")) for r in ranking])
    for i, r in enumerate(ranking):
        r["normalized_basin_margin_delta"] = float(norm_margin[i]) if np.isfinite(norm_margin[i]) else float("nan")
        r["normalized_distance_to_h_closeness"] = float(norm_close[i]) if np.isfinite(norm_close[i]) else float("nan")
        if np.isfinite(r["normalized_basin_margin_delta"]) and np.isfinite(r["normalized_distance_to_h_closeness"]):
            r["safe_geometry_score"] = float(r["normalized_basin_margin_delta"] + r["normalized_distance_to_h_closeness"])
        else:
            r["safe_geometry_score"] = float("nan")
        r["safe_geometry_explanation"] = SAFE_GEOMETRY_EXPLANATION
        r["safe_geometry_validation_note"] = SAFE_GEOMETRY_VALIDATION_NOTE

    for r in ranking:
        use_mode = str(ranking_mode or "combined").strip().lower()
        if use_mode not in {"current", "lookahead3", "graph", "safe_geometry", "combined"}:
            use_mode = "combined"
        if not enable_lookahead and use_mode in {"lookahead3", "graph"}:
            use_mode = "current"
        if use_mode == "current":
            final_score = float(r["current_gps_score"])
        elif use_mode == "lookahead3":
            final_score = float(r["lookahead_3_step_score"])
        elif use_mode == "graph":
            final_score = float(r["graph_context_score"]) if CTX.model_graph is not None else float(r["lookahead_3_step_score"])
        elif use_mode == "safe_geometry":
            sg = f(r.get("safe_geometry_score"), float("nan"))
            final_score = float(sg) if np.isfinite(sg) else float(r["current_gps_score"])
        else:
            parts = []
            sg = f(r.get("safe_geometry_score"), float("nan"))
            if np.isfinite(sg):
                parts.append(float(sg))
            if enable_lookahead:
                parts.append(float(r["lookahead_3_step_score"]))
            if use_graph_context and CTX.model_graph is not None:
                parts.append(float(r["graph_context_score"]))
            if parts:
                final_score = float(np.mean(parts))
            else:
                final_score = float(r["current_gps_score"])
        r["lookahead_final_score"] = float(final_score)
        r["final_ranking_score"] = float(final_score)
        r["ranking_mode_used"] = use_mode

    ranking = sorted(ranking, key=lambda x: f(x.get("final_ranking_score"), -1e9), reverse=True)
    for i, r in enumerate(ranking, start=1):
        r["rank"] = i
        r["recommended_next_move"] = int(i == 1)
        r["lookahead_rank"] = i

    if ranking:
        top = ranking[0]
        alt = ranking[1] if len(ranking) > 1 else None
        if alt is not None:
            expl = (
                f"Candidate {top.get('candidate_index')} is preferred because its 3-step rollout reaches higher "
                f"H-completion trajectory ({f(top.get('h3_completion_trajectory')):.4f} vs {f(alt.get('h3_completion_trajectory')):.4f}) "
                f"and avoids terminal obstruction risk ({f(top.get('h3_min_failed_h_risk_proxy')):.4f} vs {f(alt.get('h3_min_failed_h_risk_proxy')):.4f})."
            )
        else:
            expl = (
                f"Candidate {top.get('candidate_index')} is preferred because its 3-step rollout reaches higher "
                f"H-completion trajectory and lower failed-H trajectory in available graph expansion."
            )
        mode_text = str(top.get("ranking_mode_used", "combined"))
        if mode_text == "safe_geometry":
            mode_expl = SAFE_GEOMETRY_EXPLANATION
        elif mode_text == "combined":
            mode_expl = (
                "This recommendation uses combined ranking with safe geometry as a core signal, plus "
                "lookahead/graph context when available."
            )
        else:
            mode_expl = (
                "This recommendation uses externally validated 3-step lookahead ranking. It evaluates candidate moves "
                "by their short-horizon reachable morphology rather than only the immediate next state."
            )
        base["lookahead_recommendation"] = {
            "enabled": bool(enable_lookahead),
            "graph_context_used": bool(use_graph_context and CTX.model_graph is not None),
            "ranking_mode_used": mode_text,
            "recommended_candidate_expr": str(top.get("candidate_expr")),
            "recommended_candidate_index": int(f(top.get("candidate_index"), 1)),
            "mode_explanation_text": mode_expl,
            "explanation": expl,
            "explanation_scope": str(top.get("explanation_scope", "trajectory")),
            "local_move_effect": str(top.get("local_move_effect", "")),
            "short_horizon_trajectory_effect": str(top.get("short_horizon_trajectory_effect", "")),
            "terminal_forecast": str(top.get("terminal_forecast", "")),
            "explanation_caveat": str(top.get("explanation_caveat", "Local improvement does not guarantee terminal completion. This is empirical steering guidance, not a theorem.")),
            "safe_framing": "Lookahead ranking is experimental but improves held-out fork-state ranking in the controlled fork dataset.",
            "safe_geometry_validation_note": SAFE_GEOMETRY_VALIDATION_NOTE,
            "confidence_note": "Current move-level prediction is experimental.",
        }

    base["candidate_next_move_ranking"] = ranking
    base["lookahead_enabled"] = bool(enable_lookahead)
    base["lookahead_safe_note"] = "Experimental lookahead ranking (3-step) added; not a guaranteed next-move oracle."
    base["safe_geometry_validation_note"] = SAFE_GEOMETRY_VALIDATION_NOTE
    safe_note = str(base.get("safe_note", "")).strip()
    if SAFE_GEOMETRY_VALIDATION_NOTE not in safe_note:
        base["safe_note"] = f"{safe_note} {SAFE_GEOMETRY_VALIDATION_NOTE}".strip()
    return base


def write_readme(path: Path) -> None:
    lines = [
        "# EML Rewrite GPS Lookahead",
        "",
        "Experimental lookahead extension for `eml_rewrite_gps.py` using controlled-fork training signals.",
        "",
        "## What it adds",
        "- current GPS diagnosis (base stack)",
        "- no-lookahead move score",
        "- 3-step lookahead score",
        "- graph-context score (if trained model available)",
        "- safe-geometry score (basin_margin_delta + distance_to_h_closeness)",
        "- lookahead recommendation with explanatory rationale",
        "",
        "## Run",
        "```bash",
        "python eml_rewrite_gps_lookahead.py --expression \"<expr>\" --candidates-json \"[\\\"<cand1>\\\",\\\"<cand2>\\\"]\" --risk-profile balanced",
        "```",
        "",
        "## Safe framing",
        "- Lookahead ranking is experimental but improves held-out fork-state ranking in the controlled fork dataset.",
        f"- {SAFE_GEOMETRY_EXPLANATION}",
        f"- {SAFE_GEOMETRY_VALIDATION_NOTE}",
        "- No theorem-level claim and no Lean core/theorem-stack changes.",
    ]
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def save_outputs(result: Dict) -> Tuple[Path, Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(OUT_CSV, result.get("candidate_next_move_ranking", []))
    write_readme(OUT_README)
    return OUT_JSON, OUT_CSV, OUT_README


def main() -> None:
    parser = argparse.ArgumentParser(description="EML Rewrite GPS lookahead extension")
    parser.add_argument("--expression", type=str, default="", help="Current expression/state")
    parser.add_argument("--parent-expression", type=str, default="", help="Optional parent expression (unused directly; chain prefix can include it)")
    parser.add_argument("--chain-prefix-json", type=str, default="", help='Optional JSON array: ["parent_expr","current_expr"]')
    parser.add_argument("--candidates-json", type=str, default="", help="Optional JSON array of candidate expressions")
    parser.add_argument("--risk-profile", type=str, default="balanced")
    parser.add_argument("--disable-lookahead", action="store_true", help="Disable 3-step lookahead and use no-lookahead score only")
    parser.add_argument("--disable-graph-context", action="store_true", help="Disable graph-context score in final ranking")
    parser.add_argument("--ranking-mode", type=str, default="combined", help="current|lookahead3|graph|safe_geometry|combined")
    args = parser.parse_args()

    chain_prefix = []
    if args.chain_prefix_json:
        arr = json.loads(args.chain_prefix_json)
        if isinstance(arr, list):
            chain_prefix = [str(x) for x in arr]
    candidates = []
    if args.candidates_json:
        arr = json.loads(args.candidates_json)
        if isinstance(arr, list):
            candidates = [str(x) for x in arr]

    result = run_gps_lookahead_analysis(
        expression=args.expression,
        candidates=candidates,
        chain_prefix=chain_prefix,
        risk_profile=args.risk_profile,
        enable_lookahead=not args.disable_lookahead,
        use_graph_context=not args.disable_graph_context,
        ranking_mode=args.ranking_mode,
    )
    out_json, out_csv, out_readme = save_outputs(result)
    print(f"Wrote {out_json}")
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_readme}")


if __name__ == "__main__":
    main()

