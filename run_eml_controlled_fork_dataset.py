import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import run_eml_basin_predictor as bp
from eml_rewrite_gps import (
    CHAIN_JSON,
    COMP_RANKED_CSV,
    FAIL_RANKED_CSV,
    build_indicator_weights,
    ensure_default_weights,
    f,
    normalize_expr,
    parse_features,
    slugify,
    tier_from_conf,
)


IN_DIR = Path("phase3_outputs") / "gps_guided_discovery_sweep"
OUT_DIR = Path("phase3_outputs") / "controlled_fork_dataset"

CONTROLLED_FORK_STATES_CSV = OUT_DIR / "controlled_fork_states.csv"
CONTROLLED_FORK_ROLLOUTS_CSV = OUT_DIR / "controlled_fork_rollouts.csv"
FORK_MOVE_FEATURES_CSV = OUT_DIR / "fork_move_feature_table.csv"
FORK_RANKING_SCORES_CSV = OUT_DIR / "fork_move_ranking_scores.csv"
FORK_LOOKAHEAD_COMPARISON_CSV = OUT_DIR / "fork_lookahead_comparison.csv"
FORK_MOVE_EXAMPLES_CSV = OUT_DIR / "fork_move_examples.csv"
RESULTS_JSON = OUT_DIR / "controlled_fork_dataset_results.json"
REPORT_MD = OUT_DIR / "EML_CONTROLLED_FORK_DATASET_REPORT.md"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
        return
    df.to_csv(path, index=False)


def outcome_bucket(v: str) -> str:
    s = str(v or "")
    if s == "true_H":
        return "true_H"
    if s == "Other_failed_H":
        return "Other_failed_H"
    if s == "R_family":
        return "R_family"
    return "Other"


def outcome_utility(outcome: str) -> float:
    return {"true_H": 1.0, "R_family": 0.6, "Other": 0.3, "Other_failed_H": 0.0}.get(str(outcome), 0.2)


def visibility_rank(v: str) -> float:
    return {"hard": 5.0, "likely": 4.0, "soft": 3.0, "emerging": 2.0, "ambiguous": 1.0}.get(str(v or ""), 0.0)


def split_indicators(v: str) -> List[str]:
    if pd.isna(v):
        return []
    return [x for x in str(v).split("|") if x]


def parse_candidate_moves(text: str) -> List[Dict]:
    out = []
    s = str(text or "")
    if not s.strip():
        return out
    for part in s.split(" | "):
        fields = part.split("::")
        if len(fields) < 4:
            continue
        expr = fields[0].strip()
        score = 0.0
        d_h = 0.0
        d_r = 0.0
        for token in fields[1:]:
            if token.startswith("score="):
                score = f(token.split("=", 1)[1], 0.0)
            elif token.startswith("dH="):
                d_h = f(token.split("=", 1)[1], 0.0)
            elif token.startswith("dR="):
                d_r = f(token.split("=", 1)[1], 0.0)
        out.append({"candidate_expr": expr, "gps_score": score, "delta_true_h": d_h, "delta_failed_h": d_r})
    return out


def token_set(expr: str) -> set:
    t = [x for x in re.split(r"[^A-Za-z0-9_]+", normalize_expr(expr)) if x]
    if not t:
        return {normalize_expr(expr)}
    out = set(t)
    for i in range(len(t) - 1):
        out.add(f"{t[i]}::{t[i+1]}")
    return out


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    den = len(a | b)
    if den == 0:
        return 0.0
    return float(len(a & b) / den)


def safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def ndcg_score(relevance: np.ndarray, scores: np.ndarray) -> float:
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


def build_graph(records: List[Dict]) -> Dict[str, set]:
    graph = defaultdict(set)
    for r in records:
        p = str(r.get("parent_expr", ""))
        i = str(r.get("intermediate_expr", ""))
        c = str(r.get("child_expr", ""))
        if not p or not i or not c:
            continue
        graph[normalize_expr(p)].add(c)
        graph[normalize_expr(i)].add(c)
    return graph


def choose_state_pool() -> pd.DataFrame:
    high_entropy = read_csv(Path("phase3_outputs") / "branch_divergence_and_recovery" / "high_entropy_shared_states.csv")
    wrong = read_csv(IN_DIR / "gps_wrong_predictions.csv")
    leverage = read_csv(IN_DIR / "high_steering_leverage_points.csv")
    corridors = read_csv(IN_DIR / "candidate_shortcut_corridors.csv")
    r_mystery = read_csv(IN_DIR / "r_family_mystery_cases.csv")

    rows = []
    if not high_entropy.empty:
        t = high_entropy.copy()
        t["expression"] = t["expression"].astype(str)
        t["state_id"] = "shared_entropy::" + t["group_key"].astype(str)
        t["source_group"] = "high_entropy_shared_state"
        rows.append(t[["state_id", "expression", "source_group"]])

    if not wrong.empty:
        t = wrong[(wrong["predicted_proxy_basin_identity"].astype(str) == "Other") & (wrong["terminal_bucket"].astype(str) == "true_H")].copy()
        if not t.empty:
            t["source_group"] = "pred_other_terminal_true_h"
            rows.append(t[["state_id", "expression", "source_group"]])

    for name, d in [("high_steering_leverage", leverage), ("shortcut_corridor", corridors), ("r_mystery", r_mystery)]:
        if d.empty:
            continue
        t = d.copy()
        if "expression" not in t.columns and "current_expr" in t.columns:
            t["expression"] = t["current_expr"]
        if "state_id" not in t.columns:
            t["state_id"] = t.get("chain_id", "").astype(str) + "::state"
        t["source_group"] = name
        rows.append(t[["state_id", "expression", "source_group"]])

    if not rows:
        return pd.DataFrame()
    pool = pd.concat(rows, ignore_index=True).dropna(subset=["expression"]).copy()
    pool["expr_norm"] = pool["expression"].astype(str).map(normalize_expr)
    pool = pool.drop_duplicates(subset=["state_id", "expr_norm", "source_group"])
    return pool


def build_observed_state_map() -> Dict[str, Dict]:
    files = [
        IN_DIR / "gps_wrong_predictions.csv",
        IN_DIR / "strong_h_completion_examples.csv",
        IN_DIR / "failed_h_near_misses.csv",
        IN_DIR / "other_subtype_candidates.csv",
        IN_DIR / "r_family_mystery_cases.csv",
        IN_DIR / "gps_high_confidence_wrong_examples.csv",
    ]
    rows = []
    for p in files:
        d = read_csv(p)
        if d.empty:
            continue
        if "expression" not in d.columns and "current_expr" in d.columns:
            d["expression"] = d["current_expr"]
        if "terminal_bucket" not in d.columns:
            d["terminal_bucket"] = "Other"
        if "visibility_tier" not in d.columns:
            d["visibility_tier"] = "ambiguous"
        rows.append(d)
    if not rows:
        return {}
    t = pd.concat(rows, ignore_index=True)
    t["expr_norm"] = t["expression"].astype(str).map(normalize_expr)
    out = {}
    for expr, d in t.groupby("expr_norm"):
        term = Counter(d["terminal_bucket"].astype(str).map(outcome_bucket).tolist()).most_common(1)[0][0]
        out[expr] = {
            "terminal_bucket": term,
            "true_H_likelihood": float(pd.to_numeric(d.get("true_H_likelihood", 0.0), errors="coerce").fillna(0.0).mean()),
            "Other_failed_H_risk": float(pd.to_numeric(d.get("Other_failed_H_risk", 0.0), errors="coerce").fillna(0.0).mean()),
            "h_completion_score": float(pd.to_numeric(d.get("h_completion_score", 0.0), errors="coerce").fillna(0.0).mean()),
            "h_failure_obstruction_score": float(pd.to_numeric(d.get("h_failure_obstruction_score", 0.0), errors="coerce").fillna(0.0).mean()),
            "visibility_tier": Counter(d["visibility_tier"].astype(str).tolist()).most_common(1)[0][0],
        }
    return out


def infer_terminal(expr: str, observed_map: Dict[str, Dict], h1_expr: str, r_exprs: List[str]) -> str:
    key = normalize_expr(expr)
    if key in observed_map:
        return str(observed_map[key]["terminal_bucket"])
    fine = bp.classify_fine(expr, h1_expr, r_exprs)
    if fine in {"H1", "H_family"}:
        return "true_H"
    if fine in {"R1", "R_family"}:
        return "R_family"
    return "Other"


def rollout_first_move(
    start_expr: str,
    first_move: str,
    graph: Dict[str, set],
    observed_map: Dict[str, Dict],
    h1_expr: str,
    r_exprs: List[str],
    max_h: int = 4,
    max_nodes: int = 500,
) -> Tuple[List[Dict], Dict]:
    rows = []
    frontier = [(first_move, 1)]
    seen = set()
    best_by_h = {}
    visited_count = 0
    while frontier and visited_count < max_nodes:
        cur, depth = frontier.pop(0)
        key = (normalize_expr(cur), depth)
        if key in seen:
            continue
        seen.add(key)
        visited_count += 1
        term = infer_terminal(cur, observed_map, h1_expr, r_exprs)
        util = outcome_utility(term)
        rows.append(
            {
                "start_expression": start_expr,
                "candidate_next_expression": first_move,
                "rollout_depth": depth,
                "reached_expression": cur,
                "reached_outcome": term,
                "reached_utility": util,
            }
        )
        prev = best_by_h.get(depth, {"best_utility": -1.0})
        if util > prev["best_utility"]:
            best_by_h[depth] = {"best_utility": util, "best_expression": cur, "best_outcome": term}
        if depth >= max_h:
            continue
        nxt = sorted(graph.get(normalize_expr(cur), []))
        for child in nxt[:30]:
            frontier.append((child, depth + 1))
    summary = {}
    best_so_far = {"best_utility": -1.0, "best_outcome": "Other", "best_expression": first_move}
    for h in range(1, max_h + 1):
        if h in best_by_h and best_by_h[h]["best_utility"] > best_so_far["best_utility"]:
            best_so_far = dict(best_by_h[h])
        summary[f"h{h}_best_utility"] = float(best_so_far["best_utility"] if best_so_far["best_utility"] >= 0 else 0.0)
        summary[f"h{h}_best_outcome"] = str(best_so_far["best_outcome"])
        summary[f"h{h}_best_expression"] = str(best_so_far["best_expression"])
    return rows, summary


def evaluate_ranked_states(df: pd.DataFrame, score_col: str, abstain_threshold: float = 0.0) -> Dict[str, float]:
    top1_true = []
    top1_avoid = []
    mrr = []
    ndcg = []
    regrets = []
    cover = []
    pair_y = []
    pair_s = []
    for sid, d in df.groupby("state_id"):
        if len(d) < 2:
            continue
        dd = d.sort_values(score_col, ascending=False).reset_index(drop=True).copy()
        s0 = float(dd.iloc[0][score_col])
        abstain = int(s0 < abstain_threshold)
        cover.append(1 - abstain)
        if abstain:
            top1_true.append(0)
            top1_avoid.append(0)
            chosen = 0.0
        else:
            top1_true.append(int(dd.iloc[0]["label_true_h_reachable_h4"]))
            top1_avoid.append(int(dd.iloc[0]["label_failed_h_avoid_h4"]))
            chosen = float(dd.iloc[0]["label_best_utility_h4"])
        oracle = float(pd.to_numeric(dd["label_best_utility_h4"], errors="coerce").fillna(0.0).max())
        regrets.append(oracle - chosen)
        pos = dd[dd["label_true_h_reachable_h4"] == 1]
        if not pos.empty:
            mrr.append(1.0 / (int(pos.index.min()) + 1))
        rel = np.where(dd["label_true_h_reachable_h4"] == 1, 2.0, np.where(dd["label_failed_h_avoid_h4"] == 1, 1.0, 0.0))
        ndcg.append(ndcg_score(rel.astype(float), pd.to_numeric(dd[score_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)))
        pair_y.extend(dd["label_true_h_reachable_h4"].astype(int).tolist())
        pair_s.extend(pd.to_numeric(dd[score_col], errors="coerce").fillna(0.0).tolist())
    auc = safe_auc(np.array(pair_y, dtype=int), np.array(pair_s, dtype=float)) if pair_y else float("nan")
    return {
        "top1_true_H_winning_accuracy": float(np.mean(top1_true)) if top1_true else 0.0,
        "mrr_true_H": float(np.mean(mrr)) if mrr else 0.0,
        "pairwise_auc_true_H_vs_non_true_H": float(auc) if not math.isnan(auc) else float("nan"),
        "regret_vs_oracle_best_move": float(np.mean(regrets)) if regrets else 0.0,
        "top1_failed_H_avoidance_accuracy": float(np.mean(top1_avoid)) if top1_avoid else 0.0,
        "coverage": float(np.mean(cover)) if cover else 0.0,
        "support_states": float(len(set(df["state_id"].astype(str).tolist()))),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    req = [
        CHAIN_JSON,
        COMP_RANKED_CSV,
        FAIL_RANKED_CSV,
        IN_DIR / "high_steering_leverage_points.csv",
        IN_DIR / "candidate_shortcut_corridors.csv",
        IN_DIR / "r_family_mystery_cases.csv",
        Path("phase3_outputs") / "branch_divergence_and_recovery" / "high_entropy_shared_states.csv",
    ]
    miss = [str(p) for p in req if not p.exists()]
    if miss:
        raise FileNotFoundError(f"Missing required inputs: {miss}")

    comp_w = build_indicator_weights(list(pd.read_csv(COMP_RANKED_CSV).to_dict("records")))
    fail_w = build_indicator_weights(list(pd.read_csv(FAIL_RANKED_CSV).to_dict("records")))
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)

    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    graph = build_graph(records)
    h1_expr, r_exprs = bp.load_prototypes()
    observed_map = build_observed_state_map()

    state_pool = choose_state_pool()
    if state_pool.empty:
        raise RuntimeError("No fork state pool could be constructed from inputs.")
    # Keep a practical but rich controlled set.
    state_pool = state_pool.drop_duplicates(subset=["expr_norm", "source_group"]).copy()
    if len(state_pool) > 5000:
        state_pool = state_pool.sample(n=5000, random_state=20260504).reset_index(drop=True)

    # Enrich controlled state table.
    rows_states = []
    for _, r in state_pool.iterrows():
        expr = str(r["expression"])
        expr_n = normalize_expr(expr)
        outs = sorted(graph.get(expr_n, []))
        obs = observed_map.get(expr_n, {})
        rows_states.append(
            {
                "state_id": str(r["state_id"]),
                "expression": expr,
                "expr_norm": expr_n,
                "source_group": str(r["source_group"]),
                "outgoing_rewrite_count": int(len(outs)),
                "observed_terminal_bucket": str(obs.get("terminal_bucket", "")),
                "observed_true_H_likelihood": float(obs.get("true_H_likelihood", 0.0)),
                "observed_failed_H_risk": float(obs.get("Other_failed_H_risk", 0.0)),
                "observed_visibility_tier": str(obs.get("visibility_tier", "")),
            }
        )
    controlled_states = pd.DataFrame(rows_states)
    controlled_states = controlled_states[controlled_states["outgoing_rewrite_count"] >= 2].copy()
    write_csv(CONTROLLED_FORK_STATES_CSV, controlled_states)

    # Candidate-level rows.
    gps_lookup = {}
    for _, r in read_csv(IN_DIR / "gps_wrong_predictions.csv").iterrows():
        sid = str(r.get("state_id", ""))
        gps_lookup[sid] = parse_candidate_moves(r.get("candidate_next_moves", ""))

    rollout_rows = []
    feature_rows = []
    for _, s in controlled_states.iterrows():
        sid = str(s["state_id"])
        expr = str(s["expression"])
        expr_n = normalize_expr(expr)
        outs = sorted(graph.get(expr_n, []))
        cur_feat = parse_features(expr, expr, expr, comp_w, fail_w)
        cur_vis_rank = visibility_rank(tier_from_conf(float(cur_feat.get("graded_h_visibility_confidence", 0.0))))

        gps_moves = {}
        if sid in gps_lookup:
            for m in gps_lookup[sid]:
                gps_moves[normalize_expr(m["candidate_expr"])] = m

        for cand in outs[:40]:
            feat1 = parse_features(expr, expr, cand, comp_w, fail_w)
            r_rows, summary = rollout_first_move(expr, cand, graph, observed_map, h1_expr, r_exprs, max_h=4, max_nodes=500)
            rollout_rows.extend(
                [
                    {
                        "state_id": sid,
                        "source_group": s["source_group"],
                        **rr,
                        "h1_best_outcome": summary.get("h1_best_outcome", ""),
                        "h2_best_outcome": summary.get("h2_best_outcome", ""),
                        "h3_best_outcome": summary.get("h3_best_outcome", ""),
                        "h4_best_outcome": summary.get("h4_best_outcome", ""),
                    }
                    for rr in r_rows
                ]
            )

            cand_n = normalize_expr(cand)
            gps_m = gps_moves.get(cand_n, {})
            vis1 = visibility_rank(tier_from_conf(float(feat1.get("graded_h_visibility_confidence", 0.0))))
            delta_completion = float(feat1.get("completion_score", 0.0) - cur_feat.get("completion_score", 0.0))
            delta_failure = float(feat1.get("failure_score", 0.0) - cur_feat.get("failure_score", 0.0))
            delta_sym = float(feat1.get("branch_symmetry", 0.0) - cur_feat.get("branch_symmetry", 0.0))
            tok_j = jaccard(token_set(expr), token_set(cand))
            # trajectory summaries from rollout rows
            traj = [r for r in r_rows if r["candidate_next_expression"] == cand]
            by_depth = defaultdict(list)
            for tr in traj:
                by_depth[int(tr["rollout_depth"])].append(tr)
            best_util_by_d = {d: max(x["reached_utility"] for x in vals) for d, vals in by_depth.items()}
            feature_rows.append(
                {
                    "state_id": sid,
                    "source_group": s["source_group"],
                    "current_expression": expr,
                    "candidate_next_expression": cand,
                    "outgoing_count": int(len(outs)),
                    "current_completion_score": float(cur_feat.get("completion_score", 0.0)),
                    "current_failure_score": float(cur_feat.get("failure_score", 0.0)),
                    "current_visibility_rank": cur_vis_rank,
                    "current_branch_symmetry": float(cur_feat.get("branch_symmetry", 0.0)),
                    "candidate_completion_score": float(feat1.get("completion_score", 0.0)),
                    "candidate_failure_score": float(feat1.get("failure_score", 0.0)),
                    "candidate_visibility_rank": vis1,
                    "candidate_branch_symmetry": float(feat1.get("branch_symmetry", 0.0)),
                    "delta_completion_score": delta_completion,
                    "delta_failure_score": delta_failure,
                    "delta_visibility_rank": float(vis1 - cur_vis_rank),
                    "delta_branch_symmetry": delta_sym,
                    "delta_true_H_likelihood_proxy": float(feat1.get("graded_h_visibility_confidence", 0.0) - cur_feat.get("graded_h_visibility_confidence", 0.0)),
                    "delta_failed_H_risk_proxy": float(feat1.get("failure_score", 0.0) - cur_feat.get("failure_score", 0.0)),
                    "grammar_motif_delta": float(delta_completion - delta_failure),
                    "token_jaccard": tok_j,
                    "token_change_size": float(abs(len(token_set(cand)) - len(token_set(expr)))),
                    "h1_best_utility": float(summary.get("h1_best_utility", 0.0)),
                    "h2_best_utility": float(summary.get("h2_best_utility", 0.0)),
                    "h3_best_utility": float(summary.get("h3_best_utility", 0.0)),
                    "h4_best_utility": float(summary.get("h4_best_utility", 0.0)),
                    "h1_best_outcome": str(summary.get("h1_best_outcome", "")),
                    "h2_best_outcome": str(summary.get("h2_best_outcome", "")),
                    "h3_best_outcome": str(summary.get("h3_best_outcome", "")),
                    "h4_best_outcome": str(summary.get("h4_best_outcome", "")),
                    "h2_lookahead_gain": float(summary.get("h2_best_utility", 0.0) - summary.get("h1_best_utility", 0.0)),
                    "h3_lookahead_gain": float(summary.get("h3_best_utility", 0.0) - summary.get("h1_best_utility", 0.0)),
                    "h4_lookahead_gain": float(summary.get("h4_best_utility", 0.0) - summary.get("h1_best_utility", 0.0)),
                    "visibility_trajectory_proxy": float(feat1.get("graded_h_visibility_confidence", 0.0)),
                    "obstruction_trajectory_proxy": float(feat1.get("failure_score", 0.0)),
                    "completion_trajectory_proxy": float(feat1.get("completion_score", 0.0)),
                    "branch_symmetry_trajectory_proxy": float(feat1.get("branch_symmetry", 0.0)),
                    "gps_score": float(gps_m.get("gps_score", 0.0)),
                    "gps_delta_true_h": float(gps_m.get("delta_true_h", 0.0)),
                    "gps_delta_failed_h": float(gps_m.get("delta_failed_h", 0.0)),
                    "label_true_h_reachable_h4": int(str(summary.get("h4_best_outcome", "")) == "true_H"),
                    "label_failed_h_avoid_h4": int(str(summary.get("h4_best_outcome", "")) != "Other_failed_H"),
                    "label_best_utility_h4": float(summary.get("h4_best_utility", 0.0)),
                }
            )

    rollouts_df = pd.DataFrame(rollout_rows)
    feature_df = pd.DataFrame(feature_rows)
    write_csv(CONTROLLED_FORK_ROLLOUTS_CSV, rollouts_df)
    write_csv(FORK_MOVE_FEATURES_CSV, feature_df)

    # Train/test split by held-out fork state.
    feature_df = feature_df.groupby("state_id").filter(lambda x: len(x) >= 2).copy()
    state_groups = feature_df["state_id"].drop_duplicates().astype(str).tolist()
    state_df = feature_df.groupby("state_id").agg(any_true=("label_true_h_reachable_h4", "max")).reset_index()
    tr_states, te_states = train_test_split(
        state_df["state_id"].astype(str).tolist(),
        test_size=0.30 if len(state_df) >= 10 else 0.50,
        random_state=20260505,
        stratify=state_df["any_true"].astype(int).tolist() if state_df["any_true"].nunique() > 1 else None,
    )
    train_df = feature_df[feature_df["state_id"].isin(set(tr_states))].copy()
    test_df = feature_df[feature_df["state_id"].isin(set(te_states))].copy()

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
    look1 = common + ["h1_best_utility", "visibility_trajectory_proxy", "obstruction_trajectory_proxy", "completion_trajectory_proxy", "branch_symmetry_trajectory_proxy"]
    look2 = look1 + ["h2_best_utility", "h2_lookahead_gain"]
    look3 = look2 + ["h3_best_utility", "h3_lookahead_gain"]
    graph_ctx = look3 + ["h4_best_utility", "h4_lookahead_gain"]
    model_defs = {
        "no_lookahead": common,
        "lookahead_1_step": look1,
        "lookahead_2_step": look2,
        "lookahead_3_step": look3,
        "graph_path_embedding_proxy": graph_ctx,
    }

    x_cols = sorted(set(sum(model_defs.values(), [])))
    train_x = train_df[x_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    test_x = test_df[x_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    test_scored = test_df.copy()
    for model_name, cols in model_defs.items():
        clf = RandomForestClassifier(n_estimators=400, random_state=2029 + len(cols), class_weight="balanced_subsample", min_samples_leaf=2)
        clf.fit(train_x[cols], train_df["label_true_h_reachable_h4"].astype(int).to_numpy())
        test_scored[f"score_{model_name}"] = clf.predict_proba(test_x[cols])[:, 1]

    # Baselines.
    rng = np.random.default_rng(20260506)
    test_scored["score_random"] = rng.random(len(test_scored))
    test_scored["score_current_gps"] = pd.to_numeric(test_scored["gps_score"], errors="coerce").fillna(0.0)
    test_scored["score_pareto_selector"] = np.minimum(
        pd.to_numeric(test_scored["delta_true_H_likelihood_proxy"], errors="coerce").fillna(0.0)
        + 0.5 * pd.to_numeric(test_scored["delta_completion_score"], errors="coerce").fillna(0.0),
        -pd.to_numeric(test_scored["delta_failed_H_risk_proxy"], errors="coerce").fillna(0.0)
        - 0.5 * pd.to_numeric(test_scored["delta_failure_score"], errors="coerce").fillna(0.0),
    )
    test_scored["score_learned_global_reward"] = (
        1.25 * pd.to_numeric(test_scored["delta_true_H_likelihood_proxy"], errors="coerce").fillna(0.0)
        - 1.00 * pd.to_numeric(test_scored["delta_failed_H_risk_proxy"], errors="coerce").fillna(0.0)
        + 0.35 * pd.to_numeric(test_scored["delta_completion_score"], errors="coerce").fillna(0.0)
        - 0.35 * pd.to_numeric(test_scored["delta_failure_score"], errors="coerce").fillna(0.0)
    )

    score_cols = {
        "random": "score_random",
        "current_gps_score": "score_current_gps",
        "pareto_selector_score": "score_pareto_selector",
        "learned_global_reward": "score_learned_global_reward",
        "new_no_lookahead_model": "score_no_lookahead",
        "new_lookahead_1_step_model": "score_lookahead_1_step",
        "new_lookahead_2_step_model": "score_lookahead_2_step",
        "new_lookahead_3_step_model": "score_lookahead_3_step",
        "new_graph_context_model": "score_graph_path_embedding_proxy",
    }

    score_rows = []
    for name, col in score_cols.items():
        metrics = evaluate_ranked_states(test_scored, col, abstain_threshold=0.55 if name.startswith("new_") else 0.0)
        for k, v in metrics.items():
            score_rows.append({"model": name, "metric": k, "value": v})
    ranking_scores_df = pd.DataFrame(score_rows)
    write_csv(FORK_RANKING_SCORES_CSV, ranking_scores_df)

    lookahead_comp = ranking_scores_df[
        ranking_scores_df["model"].isin(
            [
                "new_no_lookahead_model",
                "new_lookahead_1_step_model",
                "new_lookahead_2_step_model",
                "new_lookahead_3_step_model",
                "new_graph_context_model",
            ]
        )
    ].copy()
    write_csv(FORK_LOOKAHEAD_COMPARISON_CSV, lookahead_comp)

    # Examples for best model by top1 true_H.
    best_model = "new_no_lookahead_model"
    if not ranking_scores_df.empty:
        piv = ranking_scores_df[ranking_scores_df["metric"] == "top1_true_H_winning_accuracy"].sort_values("value", ascending=False)
        if not piv.empty:
            best_model = str(piv.iloc[0]["model"])
    best_col = score_cols.get(best_model, "score_no_lookahead")
    ex_rows = []
    for sid, d in test_scored.groupby("state_id"):
        dd = d.sort_values(best_col, ascending=False).head(5)
        for rank, (_, r) in enumerate(dd.iterrows(), start=1):
            ex_rows.append(
                {
                    "state_id": sid,
                    "rank": rank,
                    "model": best_model,
                    "current_expression": r["current_expression"],
                    "candidate_next_expression": r["candidate_next_expression"],
                    "predicted_score": float(r[best_col]),
                    "label_true_h_reachable_h4": int(r["label_true_h_reachable_h4"]),
                    "label_failed_h_avoid_h4": int(r["label_failed_h_avoid_h4"]),
                    "label_best_utility_h4": float(r["label_best_utility_h4"]),
                    "h4_best_outcome": r["h4_best_outcome"],
                }
            )
    examples_df = pd.DataFrame(ex_rows)
    write_csv(FORK_MOVE_EXAMPLES_CSV, examples_df)

    # Pairwise AUC by model.
    auc_rows = []
    for name, col in score_cols.items():
        auc = safe_auc(
            test_scored["label_true_h_reachable_h4"].astype(int).to_numpy(),
            pd.to_numeric(test_scored[col], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        )
        auc_rows.append({"model": name, "pairwise_auc_true_H_vs_non_true_H": auc})
    auc_df = pd.DataFrame(auc_rows)
    write_csv(OUT_DIR / "fork_move_pairwise_auc_summary.csv", auc_df)

    # Required conclusion logic.
    def get_metric(model: str, metric: str) -> float:
        d = ranking_scores_df[(ranking_scores_df["model"] == model) & (ranking_scores_df["metric"] == metric)]
        return float(d.iloc[0]["value"]) if not d.empty else 0.0

    no_top1 = get_metric("new_no_lookahead_model", "top1_true_H_winning_accuracy")
    l3_top1 = get_metric("new_lookahead_3_step_model", "top1_true_H_winning_accuracy")
    graph_top1 = get_metric("new_graph_context_model", "top1_true_H_winning_accuracy")
    support = get_metric("new_no_lookahead_model", "support_states")
    if support < 30:
        conclusion = "D"
    elif l3_top1 - no_top1 >= 0.05:
        conclusion = "B"
    elif graph_top1 - max(no_top1, l3_top1) >= 0.03:
        conclusion = "C"
    elif max(no_top1, l3_top1, graph_top1) >= 0.55:
        conclusion = "A"
    else:
        conclusion = "D"

    results = {
        "dataset": {
            "controlled_fork_states": int(len(controlled_states)),
            "controlled_fork_rollouts": int(len(rollouts_df)),
            "fork_move_feature_rows": int(len(feature_df)),
            "train_states": int(len(set(tr_states))),
            "test_states": int(len(set(te_states))),
        },
        "best_model_by_top1_true_H": best_model,
        "required_conclusion": conclusion,
        "interpretation_key": {
            "A": "richer controlled fork data",
            "B": "short-horizon lookahead",
            "C": "graph-context features",
            "D": "remains unsolved",
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report_lines = [
        "# EML Controlled Fork Dataset Report",
        "",
        "## Dataset summary",
        f"- controlled fork states: {len(controlled_states)}",
        f"- rollout rows: {len(rollouts_df)}",
        f"- move feature rows: {len(feature_df)}",
        f"- train states: {len(set(tr_states))}",
        f"- held-out states: {len(set(te_states))}",
        "",
        "## Model comparison (held-out fork state ranking)",
    ]
    for model in score_cols.keys():
        top1 = get_metric(model, "top1_true_H_winning_accuracy")
        mrr = get_metric(model, "mrr_true_H")
        auc = get_metric(model, "pairwise_auc_true_H_vs_non_true_H")
        reg = get_metric(model, "regret_vs_oracle_best_move")
        report_lines.append(f"- {model}: top1={top1:.3f}, mrr={mrr:.3f}, auc={auc:.3f}, regret={reg:.3f}")
    report_lines.extend(
        [
            "",
            "## Required conclusion",
            f"- {results['required_conclusion']} ({results['interpretation_key'][results['required_conclusion']]})",
            "",
            "Caveat: empirical exploratory evidence over the tested EML rewrite corpus; not causal proof, not universality, not theorem-level, and no Lean core/theorem-stack changes.",
        ]
    )
    REPORT_MD.write_text("\n".join(report_lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {CONTROLLED_FORK_STATES_CSV}")
    print(f"Wrote {CONTROLLED_FORK_ROLLOUTS_CSV}")
    print(f"Wrote {FORK_MOVE_FEATURES_CSV}")
    print(f"Wrote {FORK_RANKING_SCORES_CSV}")
    print(f"Wrote {FORK_LOOKAHEAD_COMPARISON_CSV}")
    print(f"Wrote {FORK_MOVE_EXAMPLES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

