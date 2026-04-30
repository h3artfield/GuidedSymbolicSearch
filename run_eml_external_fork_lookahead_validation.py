import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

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
    tier_from_conf,
)


CONTROLLED_DIR = Path("phase3_outputs") / "controlled_fork_dataset"
OUT_DIR = Path("phase3_outputs") / "external_fork_lookahead_validation"

EXTERNAL_FORK_STATES_CSV = OUT_DIR / "external_fork_states.csv"
EXTERNAL_FORK_CANDIDATES_CSV = OUT_DIR / "external_fork_candidates.csv"
EXTERNAL_FORK_LOCKED_SCORES_CSV = OUT_DIR / "external_fork_locked_scores.csv"
EXTERNAL_FORK_CALIBRATED_SCORES_CSV = OUT_DIR / "external_fork_calibrated_scores.csv"
EXTERNAL_FORK_DRIFT_CSV = OUT_DIR / "external_fork_drift_analysis.csv"
LOCKED_VS_CALIBRATED_CSV = OUT_DIR / "external_fork_locked_vs_calibrated.csv"
SUCCESS_CASES_CSV = OUT_DIR / "external_fork_success_cases.csv"
FAILURE_CASES_CSV = OUT_DIR / "external_fork_failure_cases.csv"
MISSING_RULES_CSV = OUT_DIR / "external_fork_missing_rule_candidates.csv"
RESULTS_JSON = OUT_DIR / "external_fork_lookahead_validation_results.json"
REPORT_MD = OUT_DIR / "EML_EXTERNAL_FORK_LOOKAHEAD_VALIDATION_REPORT.md"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
        return
    df.to_csv(path, index=False)


def split_tag(chain_id: str) -> str:
    mod = int(hashlib.md5(chain_id.encode("utf-8")).hexdigest(), 16) % 5
    if mod == 0:
        return "external01"
    if mod == 1:
        return "external02"
    return "original_base"


def outcome_bucket(expr: str, h1_expr: str, r_exprs: List[str]) -> str:
    fine = bp.classify_fine(expr, h1_expr, r_exprs)
    if fine in {"H1", "H_family"}:
        return "true_H"
    if fine in {"R1", "R_family"}:
        return "R_family"
    return "Other"


def utility(outcome: str) -> float:
    return {"true_H": 1.0, "R_family": 0.6, "Other": 0.3, "Other_failed_H": 0.0}.get(str(outcome), 0.2)


def visibility_rank(v: str) -> float:
    return {"hard": 5.0, "likely": 4.0, "soft": 3.0, "emerging": 2.0, "ambiguous": 1.0}.get(str(v or ""), 0.0)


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


def build_external_fork_states(records: List[Dict], graph: Dict[str, set], comp_w: Dict[str, float], fail_w: Dict[str, float], h1_expr: str, r_exprs: List[str]) -> pd.DataFrame:
    rows = []
    for idx, r in enumerate(records):
        cid = str(r.get("chain_id", ""))
        split = split_tag(cid)
        if split not in {"external01", "external02"}:
            continue
        p = str(r.get("parent_expr", ""))
        i = str(r.get("intermediate_expr", ""))
        c = str(r.get("child_expr", ""))
        if not p or not i or not c:
            continue
        term = outcome_bucket(c, h1_expr, r_exprs)
        # parent state
        for kind, expr, layer in [
            ("parent", p, int(f(r.get("parent_layer"), 0))),
            ("intermediate", i, int(f(r.get("intermediate_layer"), 0))),
        ]:
            expr_n = normalize_expr(expr)
            outs = sorted(graph.get(expr_n, []))
            if len(outs) < 2:
                continue
            feat = parse_features(p, expr, expr, comp_w, fail_w)
            conf = float(f(feat.get("graded_h_visibility_confidence"), 0.0))
            tier = tier_from_conf(conf)
            failed_risk = float(f(feat.get("failure_score"), 0.0))
            h_like = int(f(feat.get("completion_score"), 0.0) >= 0.05)
            failed_like = int(failed_risk >= 0.15)
            r_like = int(term == "R_family")
            other_like = int(term in {"Other", "Other_failed_H"})
            rows.append(
                {
                    "state_id": f"{cid}:{kind}:{idx}",
                    "chain_id": cid,
                    "corpus_split": split,
                    "state_kind": kind,
                    "layer": layer,
                    "expression": expr,
                    "expr_norm": expr_n,
                    "outgoing_count": len(outs),
                    "terminal_bucket_eval_only": term,
                    "visibility_tier": tier,
                    "true_h_proxy": conf,
                    "failed_h_proxy": failed_risk,
                    "h_like": h_like,
                    "failed_h_risk_like": failed_like,
                    "r_like": r_like,
                    "other_like": other_like,
                    "h_completion_score": float(f(feat.get("completion_score"), 0.0)),
                    "h_failure_score": float(f(feat.get("failure_score"), 0.0)),
                }
            )
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    # high-entropy fork flag from duplicated expression across different terminal buckets.
    entropy_map = {}
    for expr, g in d.groupby("expr_norm"):
        cnt = Counter(g["terminal_bucket_eval_only"].astype(str).tolist())
        total = float(sum(cnt.values()))
        h = 0.0
        for v in cnt.values():
            p = v / total
            if p > 0:
                h -= p * math.log2(p)
        entropy_map[expr] = h
    d["terminal_entropy"] = d["expr_norm"].map(entropy_map).fillna(0.0)
    d["high_entropy_fork"] = (d["terminal_entropy"] >= 0.8).astype(int)
    d["start_type"] = np.where(
        d["visibility_tier"] == "ambiguous",
        "ambiguous",
        np.where(
            d["visibility_tier"] == "emerging",
            "emerging",
            np.where(
                d["visibility_tier"] == "hard",
                "hard-visible",
                np.where(
                    d["h_like"] == 1,
                    "H-like",
                    np.where(
                        d["failed_h_risk_like"] == 1,
                        "failed-H-risk",
                        np.where(d["r_like"] == 1, "R-like", "Other-like"),
                    ),
                ),
            ),
        ),
    )
    return d.drop_duplicates(subset=["state_id"])


def rollout_candidate(start_expr: str, first_move: str, graph: Dict[str, set], h1_expr: str, r_exprs: List[str], max_h: int = 3, node_cap: int = 300) -> Dict[str, float]:
    frontier = [(first_move, 1)]
    visited = set()
    node_n = 0
    best = {1: {"u": -1.0, "expr": first_move, "outcome": "Other"}, 2: {"u": -1.0, "expr": first_move, "outcome": "Other"}, 3: {"u": -1.0, "expr": first_move, "outcome": "Other"}}
    while frontier and node_n < node_cap:
        expr, depth = frontier.pop(0)
        key = (normalize_expr(expr), depth)
        if key in visited:
            continue
        visited.add(key)
        node_n += 1
        out = outcome_bucket(expr, h1_expr, r_exprs)
        u = utility(out)
        if u > best[depth]["u"]:
            best[depth] = {"u": u, "expr": expr, "outcome": out}
        if depth >= max_h:
            continue
        nxt = sorted(graph.get(normalize_expr(expr), []))
        for c in nxt[:25]:
            frontier.append((c, depth + 1))
    h1_u = max(0.0, best[1]["u"])
    h2_u = max(h1_u, best[2]["u"])
    h3_u = max(h2_u, best[3]["u"])
    h3_out = best[1]["outcome"]
    if best[2]["u"] >= best[1]["u"]:
        h3_out = best[2]["outcome"]
    if best[3]["u"] >= max(best[1]["u"], best[2]["u"]):
        h3_out = best[3]["outcome"]
    return {
        "h1_best_utility": h1_u,
        "h2_best_utility": h2_u,
        "h3_best_utility": h3_u,
        "h2_lookahead_gain": h2_u - h1_u,
        "h3_lookahead_gain": h3_u - h1_u,
        "h3_best_outcome_eval_only": h3_out,
        "h3_best_expression": best[3]["expr"] if best[3]["u"] >= 0 else first_move,
    }


def build_external_candidate_table(states_df: pd.DataFrame, graph: Dict[str, set], comp_w: Dict[str, float], fail_w: Dict[str, float], h1_expr: str, r_exprs: List[str]) -> pd.DataFrame:
    rows = []
    for _, s in states_df.iterrows():
        expr = str(s["expression"])
        expr_n = normalize_expr(expr)
        outs = sorted(graph.get(expr_n, []))
        cur_feat = parse_features(expr, expr, expr, comp_w, fail_w)
        cur_vis = visibility_rank(tier_from_conf(float(f(cur_feat.get("graded_h_visibility_confidence"), 0.0))))
        for cand in outs[:40]:
            cand_feat = parse_features(expr, expr, cand, comp_w, fail_w)
            roll = rollout_candidate(expr, cand, graph, h1_expr, r_exprs, max_h=3, node_cap=300)
            rows.append(
                {
                    "state_id": s["state_id"],
                    "chain_id": s["chain_id"],
                    "corpus_split": s["corpus_split"],
                    "start_type": s["start_type"],
                    "current_expression": expr,
                    "candidate_next_expression": cand,
                    "outgoing_count": s["outgoing_count"],
                    "current_completion_score": f(cur_feat.get("completion_score"), 0.0),
                    "current_failure_score": f(cur_feat.get("failure_score"), 0.0),
                    "current_visibility_rank": cur_vis,
                    "current_branch_symmetry": f(cur_feat.get("branch_symmetry"), 0.0),
                    "candidate_completion_score": f(cand_feat.get("completion_score"), 0.0),
                    "candidate_failure_score": f(cand_feat.get("failure_score"), 0.0),
                    "candidate_visibility_rank": visibility_rank(tier_from_conf(float(f(cand_feat.get("graded_h_visibility_confidence"), 0.0)))),
                    "candidate_branch_symmetry": f(cand_feat.get("branch_symmetry"), 0.0),
                    "delta_completion_score": f(cand_feat.get("completion_score"), 0.0) - f(cur_feat.get("completion_score"), 0.0),
                    "delta_failure_score": f(cand_feat.get("failure_score"), 0.0) - f(cur_feat.get("failure_score"), 0.0),
                    "delta_visibility_rank": visibility_rank(tier_from_conf(float(f(cand_feat.get("graded_h_visibility_confidence"), 0.0)))) - cur_vis,
                    "delta_branch_symmetry": f(cand_feat.get("branch_symmetry"), 0.0) - f(cur_feat.get("branch_symmetry"), 0.0),
                    "delta_true_H_likelihood_proxy": f(cand_feat.get("graded_h_visibility_confidence"), 0.0) - f(cur_feat.get("graded_h_visibility_confidence"), 0.0),
                    "delta_failed_H_risk_proxy": f(cand_feat.get("failure_score"), 0.0) - f(cur_feat.get("failure_score"), 0.0),
                    "grammar_motif_delta": (f(cand_feat.get("completion_score"), 0.0) - f(cur_feat.get("completion_score"), 0.0))
                    - (f(cand_feat.get("failure_score"), 0.0) - f(cur_feat.get("failure_score"), 0.0)),
                    "token_jaccard": jaccard(token_set(expr), token_set(cand)),
                    "token_change_size": abs(len(token_set(cand)) - len(token_set(expr))),
                    "h1_best_utility": roll["h1_best_utility"],
                    "h2_best_utility": roll["h2_best_utility"],
                    "h3_best_utility": roll["h3_best_utility"],
                    "h2_lookahead_gain": roll["h2_lookahead_gain"],
                    "h3_lookahead_gain": roll["h3_lookahead_gain"],
                    "visibility_trajectory_proxy": visibility_rank(tier_from_conf(float(f(cand_feat.get("graded_h_visibility_confidence"), 0.0)))),
                    "obstruction_trajectory_proxy": f(cand_feat.get("failure_score"), 0.0),
                    "completion_trajectory_proxy": f(cand_feat.get("completion_score"), 0.0),
                    "branch_symmetry_trajectory_proxy": f(cand_feat.get("branch_symmetry"), 0.0),
                    "h4_best_utility": roll["h3_best_utility"],
                    "h4_lookahead_gain": roll["h3_lookahead_gain"],
                    "h3_best_outcome_eval_only": roll["h3_best_outcome_eval_only"],
                    "h3_best_expression_eval_only": roll["h3_best_expression"],
                    "label_true_h_reachable_h3": int(roll["h3_best_outcome_eval_only"] == "true_H"),
                    "label_failed_h_avoid_h3": int(roll["h3_best_outcome_eval_only"] != "Other_failed_H"),
                    "label_best_utility_h3": roll["h3_best_utility"],
                }
            )
    return pd.DataFrame(rows)


def train_internal_models() -> Tuple[Dict[str, RandomForestClassifier], Dict[str, List[str]]]:
    d = read_csv(CONTROLLED_DIR / "fork_move_feature_table.csv")
    if d.empty:
        return {}, {}
    d = d.groupby("state_id").filter(lambda x: len(x) >= 2).copy()
    if d.empty or "label_true_h_reachable_h4" not in d.columns:
        return {}, {}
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
    look1 = common + [
        "h1_best_utility",
        "visibility_trajectory_proxy",
        "obstruction_trajectory_proxy",
        "completion_trajectory_proxy",
        "branch_symmetry_trajectory_proxy",
    ]
    look2 = look1 + ["h2_best_utility", "h2_lookahead_gain"]
    look3 = look2 + ["h3_best_utility", "h3_lookahead_gain"]
    graph_cols = look3 + ["h4_best_utility", "h4_lookahead_gain"]
    defs = {
        "no_lookahead_fork_model": common,
        "lookahead_1_step_model": look1,
        "lookahead_2_step_model": look2,
        "lookahead_3_step_model": look3,
        "graph_context_model": graph_cols,
    }
    models = {}
    cols = {}
    y = d["label_true_h_reachable_h4"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return {}, {}
    for i, (name, cands) in enumerate(defs.items()):
        use = [c for c in cands if c in d.columns]
        if len(use) < 6:
            continue
        x = d[use].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        clf = RandomForestClassifier(
            n_estimators=420,
            random_state=2050 + i,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
        )
        clf.fit(x, y)
        models[name] = clf
        cols[name] = use
    return models, cols


def add_locked_scores(cand_df: pd.DataFrame, models: Dict[str, RandomForestClassifier], model_cols: Dict[str, List[str]]) -> pd.DataFrame:
    d = cand_df.copy()
    rng = np.random.default_rng(20260507)
    d["score_random"] = rng.random(len(d))
    d["score_current_gps"] = pd.to_numeric(d["grammar_motif_delta"], errors="coerce").fillna(0.0) + 0.35 * pd.to_numeric(d["delta_visibility_rank"], errors="coerce").fillna(0.0)
    d["score_static_v4"] = pd.to_numeric(d["grammar_motif_delta"], errors="coerce").fillna(0.0)
    d["score_pareto_selected_policy"] = np.minimum(
        pd.to_numeric(d["delta_true_H_likelihood_proxy"], errors="coerce").fillna(0.0) + 0.5 * pd.to_numeric(d["delta_completion_score"], errors="coerce").fillna(0.0),
        -pd.to_numeric(d["delta_failed_H_risk_proxy"], errors="coerce").fillna(0.0) - 0.5 * pd.to_numeric(d["delta_failure_score"], errors="coerce").fillna(0.0),
    )
    d["score_learned_global_reward"] = (
        1.25 * pd.to_numeric(d["delta_true_H_likelihood_proxy"], errors="coerce").fillna(0.0)
        - 1.0 * pd.to_numeric(d["delta_failed_H_risk_proxy"], errors="coerce").fillna(0.0)
        + 0.35 * pd.to_numeric(d["delta_completion_score"], errors="coerce").fillna(0.0)
        - 0.35 * pd.to_numeric(d["delta_failure_score"], errors="coerce").fillna(0.0)
    )

    name_map = {
        "no_lookahead_fork_model": "score_no_lookahead_fork_model",
        "lookahead_1_step_model": "score_lookahead_1_step_model",
        "lookahead_2_step_model": "score_lookahead_2_step_model",
        "lookahead_3_step_model": "score_lookahead_3_step_model",
        "graph_context_model": "score_graph_context_model",
    }
    for model_name, clf in models.items():
        if model_name not in model_cols:
            continue
        use = model_cols[model_name]
        x = d[use].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        d[name_map[model_name]] = clf.predict_proba(x)[:, 1]
    for col in [
        "score_no_lookahead_fork_model",
        "score_lookahead_1_step_model",
        "score_lookahead_2_step_model",
        "score_lookahead_3_step_model",
        "score_graph_context_model",
    ]:
        if col not in d.columns:
            d[col] = np.nan
    return d


def evaluate_table(d: pd.DataFrame, score_col: str, abstain_threshold: float = 0.0) -> Dict[str, float]:
    top1_true, top1_avoid, mrr_vals, ndcg_vals, regrets, cover = [], [], [], [], [], []
    ys, ss = [], []
    for sid, g in d.groupby("state_id"):
        if len(g) < 2:
            continue
        gg = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        s0 = float(gg.iloc[0][score_col])
        abstain = int(math.isnan(s0) or s0 < abstain_threshold)
        cover.append(1 - abstain)
        if abstain:
            top1_true.append(0)
            top1_avoid.append(0)
            chosen_u = 0.0
        else:
            top1_true.append(int(gg.iloc[0]["label_true_h_reachable_h3"]))
            top1_avoid.append(int(gg.iloc[0]["label_failed_h_avoid_h3"]))
            chosen_u = float(gg.iloc[0]["label_best_utility_h3"])
        oracle_u = float(pd.to_numeric(gg["label_best_utility_h3"], errors="coerce").fillna(0.0).max())
        regrets.append(oracle_u - chosen_u)
        pos = gg[gg["label_true_h_reachable_h3"] == 1]
        if not pos.empty:
            mrr_vals.append(1.0 / (int(pos.index.min()) + 1))
        rel = np.where(gg["label_true_h_reachable_h3"] == 1, 2.0, np.where(gg["label_failed_h_avoid_h3"] == 1, 1.0, 0.0))
        ndcg_vals.append(ndcg_score(rel.astype(float), pd.to_numeric(gg[score_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)))
        ys.extend(gg["label_true_h_reachable_h3"].astype(int).tolist())
        ss.extend(pd.to_numeric(gg[score_col], errors="coerce").fillna(0.0).tolist())
    auc = safe_auc(np.array(ys, dtype=int), np.array(ss, dtype=float)) if ys else float("nan")
    return {
        "top1_true_H_winning_accuracy": float(np.mean(top1_true)) if top1_true else 0.0,
        "mrr_true_H_winning": float(np.mean(mrr_vals)) if mrr_vals else 0.0,
        "pairwise_auc_true_H_over_non_true_H": float(auc) if not math.isnan(auc) else float("nan"),
        "ndcg": float(np.mean(ndcg_vals)) if ndcg_vals else 0.0,
        "regret_vs_oracle_best_move": float(np.mean(regrets)) if regrets else 0.0,
        "failed_H_avoidance_accuracy": float(np.mean(top1_avoid)) if top1_avoid else 0.0,
        "coverage": float(np.mean(cover)) if cover else 0.0,
        "abstention": float(1.0 - np.mean(cover)) if cover else 1.0,
        "support_states": float(len(set(d["state_id"].astype(str).tolist()))),
    }


def evaluate_all_segments(d: pd.DataFrame, score_cols: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for model_name, col in score_cols.items():
        if col not in d.columns:
            continue
        for seg_name, seg_df in [
            ("overall", d),
            ("external01", d[d["corpus_split"] == "external01"]),
            ("external02", d[d["corpus_split"] == "external02"]),
        ]:
            if seg_df.empty:
                continue
            m = evaluate_table(seg_df, col, abstain_threshold=0.55 if model_name.startswith("lookahead_") or model_name in {"no_lookahead_fork_model", "graph_context_model"} else 0.0)
            for k, v in m.items():
                rows.append({"model": model_name, "segment": seg_name, "metric": k, "value": v})
        for stype, seg_df in d.groupby("start_type"):
            m = evaluate_table(seg_df, col, abstain_threshold=0.55 if model_name.startswith("lookahead_") or model_name in {"no_lookahead_fork_model", "graph_context_model"} else 0.0)
            for k, v in m.items():
                rows.append({"model": model_name, "segment": f"start_type::{stype}", "metric": k, "value": v})
    return pd.DataFrame(rows)


def drift_analysis(internal_df: pd.DataFrame, external_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "current_completion_score",
        "current_failure_score",
        "delta_completion_score",
        "delta_failure_score",
        "delta_visibility_rank",
        "grammar_motif_delta",
        "h1_best_utility",
        "h2_best_utility",
        "h3_best_utility",
        "h3_lookahead_gain",
    ]
    rows = []
    for c in cols:
        if c not in internal_df.columns or c not in external_df.columns:
            continue
        a = pd.to_numeric(internal_df[c], errors="coerce").fillna(0.0)
        b = pd.to_numeric(external_df[c], errors="coerce").fillna(0.0)
        rows.append(
            {
                "feature": c,
                "internal_mean": float(a.mean()),
                "external_mean": float(b.mean()),
                "mean_shift": float(b.mean() - a.mean()),
                "internal_std": float(a.std()),
                "external_std": float(b.std()),
                "std_shift": float(b.std() - a.std()),
            }
        )
    # distribution drifts
    for label, col in [
        ("true_H_winner_frequency", "label_true_h_reachable_h3"),
        ("failed_H_winner_frequency", "label_failed_h_avoid_h3"),
        ("rollout_availability", "h3_best_utility"),
    ]:
        if col not in external_df.columns or col not in internal_df.columns:
            continue
        a = pd.to_numeric(internal_df[col], errors="coerce").fillna(0.0)
        b = pd.to_numeric(external_df[col], errors="coerce").fillna(0.0)
        rows.append(
            {
                "feature": label,
                "internal_mean": float(a.mean()),
                "external_mean": float(b.mean()),
                "mean_shift": float(b.mean() - a.mean()),
                "internal_std": float(a.std()),
                "external_std": float(b.std()),
                "std_shift": float(b.std() - a.std()),
            }
        )
    return pd.DataFrame(rows)


def calibrate_scores(locked_df: pd.DataFrame, score_cols: Dict[str, str]) -> pd.DataFrame:
    d = locked_df.copy()
    for model_name, col in score_cols.items():
        if col not in d.columns:
            continue
        cal_col = f"{col}_cal"
        d[cal_col] = pd.to_numeric(d[col], errors="coerce").fillna(0.0)
        cal_set = d[d["corpus_split"] == "external01"]
        if cal_set.empty:
            continue
        y_cal = cal_set["label_true_h_reachable_h3"].astype(int).to_numpy()
        x_cal = pd.to_numeric(cal_set[col], errors="coerce").fillna(0.0).to_numpy().reshape(-1, 1)
        if len(np.unique(y_cal)) < 2:
            continue
        lr = LogisticRegression(max_iter=400, random_state=2060)
        lr.fit(x_cal, y_cal)
        x_all = pd.to_numeric(d[col], errors="coerce").fillna(0.0).to_numpy().reshape(-1, 1)
        d[cal_col] = lr.predict_proba(x_all)[:, 1]
    return d


def make_locked_vs_calibrated(locked_scores: pd.DataFrame, calibrated_scores: pd.DataFrame) -> pd.DataFrame:
    if locked_scores.empty or calibrated_scores.empty:
        return pd.DataFrame()
    rows = []
    keys = ["model", "segment", "metric"]
    lock_map = {(r["model"], r["segment"], r["metric"]): float(r["value"]) for _, r in locked_scores.iterrows()}
    for _, r in calibrated_scores.iterrows():
        key = (r["model"], r["segment"], r["metric"])
        lv = lock_map.get(key, float("nan"))
        cv = float(r["value"])
        rows.append(
            {
                "model": r["model"],
                "segment": r["segment"],
                "metric": r["metric"],
                "locked_value": lv,
                "calibrated_value": cv,
                "gain": cv - lv if not math.isnan(lv) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def failure_mining(locked_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = locked_df.copy()
    # per-state top picks
    def top_by(col: str) -> pd.DataFrame:
        rows = []
        for sid, g in d.groupby("state_id"):
            gg = g.sort_values(col, ascending=False).head(1)
            rows.append(gg.iloc[0].to_dict())
        return pd.DataFrame(rows)

    top_gps = top_by("score_current_gps")
    top_l3 = top_by("score_lookahead_3_step_model") if "score_lookahead_3_step_model" in d.columns else pd.DataFrame()
    if top_l3.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    m = top_gps[["state_id", "label_true_h_reachable_h3"]].rename(columns={"label_true_h_reachable_h3": "gps_true"})
    m = m.merge(top_l3[["state_id", "label_true_h_reachable_h3", "h3_lookahead_gain", "h2_lookahead_gain"]].rename(columns={"label_true_h_reachable_h3": "l3_true"}), on="state_id", how="inner")
    success_states = set(m[(m["gps_true"] == 0) & (m["l3_true"] == 1)]["state_id"].astype(str).tolist())
    failure_states = set(m[(m["gps_true"] == 1) & (m["l3_true"] == 0)]["state_id"].astype(str).tolist())
    all_fail_states = set(m[(m["gps_true"] == 0) & (m["l3_true"] == 0)]["state_id"].astype(str).tolist())

    success_cases = d[d["state_id"].isin(success_states)].copy()
    failure_cases = d[d["state_id"].isin(failure_states | all_fail_states)].copy()

    # Missing-rule candidates from recurring failing start types and deltas.
    miss_rows = []
    if not failure_cases.empty:
        grp = failure_cases.groupby("start_type").agg(
            count=("state_id", "nunique"),
            mean_delta_completion=("delta_completion_score", "mean"),
            mean_delta_failure=("delta_failure_score", "mean"),
            mean_h3_gain=("h3_lookahead_gain", "mean"),
        ).reset_index().sort_values("count", ascending=False)
        for _, r in grp.head(8).iterrows():
            miss_rows.append(
                {
                    "start_type": r["start_type"],
                    "count": int(r["count"]),
                    "candidate_rule_direction": (
                        "boost lookahead-sensitive completion motifs"
                        if float(r["mean_h3_gain"]) > 0.03
                        else "downweight shallow morphology proxies; add obstruction persistence guards"
                    ),
                    "mean_delta_completion": float(r["mean_delta_completion"]),
                    "mean_delta_failure": float(r["mean_delta_failure"]),
                    "mean_h3_gain": float(r["mean_h3_gain"]),
                }
            )
    return success_cases, failure_cases, pd.DataFrame(miss_rows)


def decide_label(locked_scores: pd.DataFrame, locked_vs_cal: pd.DataFrame) -> str:
    def metric(df: pd.DataFrame, model: str, seg: str, m: str) -> float:
        d = df[(df["model"] == model) & (df["segment"] == seg) & (df["metric"] == m)]
        return float(d.iloc[0]["value"]) if not d.empty else 0.0

    top1_gps = metric(locked_scores, "current_gps_score", "overall", "top1_true_H_winning_accuracy")
    top1_l3 = metric(locked_scores, "lookahead_3_step_model", "overall", "top1_true_H_winning_accuracy")
    top1_graph = metric(locked_scores, "graph_context_model", "overall", "top1_true_H_winning_accuracy")
    support = metric(locked_scores, "lookahead_3_step_model", "overall", "support_states")
    if support < 80:
        return "E"
    gain_l3 = top1_l3 - top1_gps
    if top1_l3 >= 0.58 and gain_l3 >= 0.10 and top1_graph >= 0.56:
        return "A"
    if not locked_vs_cal.empty:
        cal_gain = locked_vs_cal[
            (locked_vs_cal["model"] == "lookahead_3_step_model")
            & (locked_vs_cal["segment"] == "external02")
            & (locked_vs_cal["metric"] == "top1_true_H_winning_accuracy")
        ]
        if not cal_gain.empty and float(cal_gain.iloc[0]["gain"]) >= 0.03 and top1_l3 >= 0.50:
            return "B"
    if gain_l3 >= 0.05:
        return "C"
    return "D"


def build_report(results: Dict, locked_scores: pd.DataFrame, locked_vs_cal: pd.DataFrame) -> str:
    def m(model: str, segment: str, metric: str) -> str:
        d = locked_scores[(locked_scores["model"] == model) & (locked_scores["segment"] == segment) & (locked_scores["metric"] == metric)]
        if d.empty:
            return "n/a"
        return f"{float(d.iloc[0]['value']):.3f}"

    lines = []
    lines.append("# EML External Fork Lookahead Validation Report")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- external fork states: {results['counts']['external_fork_states']}")
    lines.append(f"- external fork candidates: {results['counts']['external_fork_candidates']}")
    lines.append(f"- decision label: {results['decision_label']}")
    lines.append("")
    lines.append("## Required questions")
    lines.append("1. Does 3-step lookahead beat current GPS scoring on external fork states?")
    lines.append(f"- current GPS top1={m('current_gps_score','overall','top1_true_H_winning_accuracy')}, lookahead-3 top1={m('lookahead_3_step_model','overall','top1_true_H_winning_accuracy')}.")
    lines.append("2. Does graph-context ranking generalize externally?")
    lines.append(f"- graph-context top1={m('graph_context_model','overall','top1_true_H_winning_accuracy')}, AUC={m('graph_context_model','overall','pairwise_auc_true_H_over_non_true_H')}.")
    lines.append("3. Does calibration recover performance under drift?")
    if not locked_vs_cal.empty:
        c = locked_vs_cal[
            (locked_vs_cal["model"] == "lookahead_3_step_model")
            & (locked_vs_cal["segment"] == "external02")
            & (locked_vs_cal["metric"] == "top1_true_H_winning_accuracy")
        ]
        if not c.empty:
            lines.append(f"- external02 top1 gain after calibration for lookahead-3: {float(c.iloc[0]['gain']):+.3f}.")
        else:
            lines.append("- Calibration comparison available in CSV outputs.")
    else:
        lines.append("- Calibration comparison unavailable.")
    lines.append("4. Which fork types generalize best?")
    best_types = locked_scores[
        (locked_scores["model"] == "lookahead_3_step_model")
        & (locked_scores["segment"].str.startswith("start_type::"))
        & (locked_scores["metric"] == "top1_true_H_winning_accuracy")
    ].sort_values("value", ascending=False).head(3)
    for _, r in best_types.iterrows():
        lines.append(f"- {r['segment']}: top1={float(r['value']):.3f}")
    lines.append("5. Which fork types fail?")
    fail_types = locked_scores[
        (locked_scores["model"] == "lookahead_3_step_model")
        & (locked_scores["segment"].str.startswith("start_type::"))
        & (locked_scores["metric"] == "top1_true_H_winning_accuracy")
    ].sort_values("value", ascending=True).head(3)
    for _, r in fail_types.iterrows():
        lines.append(f"- {r['segment']}: top1={float(r['value']):.3f}")
    lines.append("6. Is move-level steering now externally validated or still experimental?")
    lines.append(f"- Label `{results['decision_label']}`; remain experimental unless label is A/B with stable external gains.")
    lines.append("7. Should lookahead mode be promoted into the GPS UI?")
    lines.append("- Promote as experimental option with safe framing and confidence caveats.")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append("External fork lookahead validation tests whether the GPS can move from state diagnosis to generalizable move ranking. The key question is whether 3-step lookahead steering improves candidate selection on fresh fork states without terminal leakage.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("- Empirical evidence over held-out EML rewrite corpora.")
    lines.append("- No causal proof.")
    lines.append("- No universality claim.")
    lines.append("- No theorem.")
    lines.append("- No Lean core or theorem-stack changes.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        CHAIN_JSON,
        CONTROLLED_DIR / "fork_move_feature_table.csv",
        COMP_RANKED_CSV,
        FAIL_RANKED_CSV,
        Path("phase3_outputs") / "external_heldout_validation",
        Path("phase3_outputs") / "second_external_validation",
        Path("phase3_outputs") / "external_drift_calibration",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    graph = build_graph(records)
    h1_expr, r_exprs = bp.load_prototypes()

    comp_w = build_indicator_weights(list(csv.DictReader(COMP_RANKED_CSV.open("r", encoding="utf-8", newline=""))))
    fail_w = build_indicator_weights(list(csv.DictReader(FAIL_RANKED_CSV.open("r", encoding="utf-8", newline=""))))
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)

    states_df = build_external_fork_states(records, graph, comp_w, fail_w, h1_expr, r_exprs)
    write_csv(EXTERNAL_FORK_STATES_CSV, states_df)

    cand_df = build_external_candidate_table(states_df, graph, comp_w, fail_w, h1_expr, r_exprs)
    write_csv(EXTERNAL_FORK_CANDIDATES_CSV, cand_df)

    models, model_cols = train_internal_models()
    locked_df = add_locked_scores(cand_df, models, model_cols)

    score_cols = {
        "random": "score_random",
        "current_gps_score": "score_current_gps",
        "static_v4_candidate_score": "score_static_v4",
        "pareto_selected_policy_score": "score_pareto_selected_policy",
        "learned_global_reward_score": "score_learned_global_reward",
        "no_lookahead_fork_model": "score_no_lookahead_fork_model",
        "lookahead_1_step_model": "score_lookahead_1_step_model",
        "lookahead_2_step_model": "score_lookahead_2_step_model",
        "lookahead_3_step_model": "score_lookahead_3_step_model",
        "graph_context_model": "score_graph_context_model",
    }
    locked_scores = evaluate_all_segments(locked_df, score_cols)
    write_csv(EXTERNAL_FORK_LOCKED_SCORES_CSV, locked_scores)

    # Drift analysis (internal controlled vs external fork candidates).
    internal_df = read_csv(CONTROLLED_DIR / "fork_move_feature_table.csv")
    drift_df = drift_analysis(internal_df, cand_df)
    write_csv(EXTERNAL_FORK_DRIFT_CSV, drift_df)

    # Calibration-only adaptation.
    calibrated_df = calibrate_scores(locked_df, score_cols)
    score_cols_cal = {}
    for name, col in score_cols.items():
        score_cols_cal[name] = f"{col}_cal" if f"{col}_cal" in calibrated_df.columns else col
    calibrated_scores = evaluate_all_segments(calibrated_df, score_cols_cal)
    write_csv(EXTERNAL_FORK_CALIBRATED_SCORES_CSV, calibrated_scores)

    locked_vs_cal = make_locked_vs_calibrated(locked_scores, calibrated_scores)
    write_csv(LOCKED_VS_CALIBRATED_CSV, locked_vs_cal)

    success_cases, failure_cases, missing_rules = failure_mining(locked_df)
    write_csv(SUCCESS_CASES_CSV, success_cases)
    write_csv(FAILURE_CASES_CSV, failure_cases)
    write_csv(MISSING_RULES_CSV, missing_rules)

    decision = decide_label(locked_scores, locked_vs_cal)
    results = {
        "counts": {
            "external_fork_states": int(len(states_df)),
            "external_fork_candidates": int(len(cand_df)),
            "success_cases": int(len(success_cases)),
            "failure_cases": int(len(failure_cases)),
        },
        "decision_label": decision,
        "label_meaning": {
            "A": "strong_external_lookahead_generalization",
            "B": "calibration_stable_lookahead_generalization",
            "C": "partial_lookahead_generalization",
            "D": "weak_lookahead_generalization",
            "E": "inconclusive_due_to_support",
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    REPORT_MD.write_text(build_report(results, locked_scores, locked_vs_cal), encoding="utf-8")

    print(f"Wrote {EXTERNAL_FORK_STATES_CSV}")
    print(f"Wrote {EXTERNAL_FORK_CANDIDATES_CSV}")
    print(f"Wrote {EXTERNAL_FORK_LOCKED_SCORES_CSV}")
    print(f"Wrote {EXTERNAL_FORK_CALIBRATED_SCORES_CSV}")
    print(f"Wrote {EXTERNAL_FORK_DRIFT_CSV}")
    print(f"Wrote {LOCKED_VS_CALIBRATED_CSV}")
    print(f"Wrote {SUCCESS_CASES_CSV}")
    print(f"Wrote {FAILURE_CASES_CSV}")
    print(f"Wrote {MISSING_RULES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

