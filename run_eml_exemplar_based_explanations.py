import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


IN_V61_DIR = Path("phase3_outputs") / "v6_explanation_error_refinement"
IN_V6_DIR = Path("phase3_outputs") / "v6_explanation_validation"
IN_TRAJ_DIR = Path("phase3_outputs") / "lookahead_trajectory_motif_mining"
IN_EXT_DIR = Path("phase3_outputs") / "external_fork_lookahead_validation"
IN_CONTROLLED_DIR = Path("phase3_outputs") / "controlled_fork_dataset"

V61_ASSIGNMENTS_CSV = IN_V61_DIR / "v61_explanation_assignments.csv"
MISLEADING_SUMMARY_CSV = IN_V61_DIR / "misleading_explanation_type_summary.csv"
CORRECT_MISLEADING_DIFFS_CSV = IN_V61_DIR / "correct_vs_misleading_feature_differences.csv"
V61_V6_V5_CSV = IN_V61_DIR / "v61_vs_v6_vs_v5_comparison.csv"
EXT_SUCCESS_CSV = IN_EXT_DIR / "external_fork_success_cases.csv"
EXT_FAILURE_CSV = IN_EXT_DIR / "external_fork_failure_cases.csv"
LOOKAHEAD_RESCUE_CSV = IN_TRAJ_DIR / "lookahead_rescue_cases.csv"
LOOKAHEAD_FAILURE_CSV = IN_TRAJ_DIR / "lookahead_failure_cases.csv"
TRAJ_FEATURES_CSV = IN_TRAJ_DIR / "trajectory_motif_features.csv"
FORK_MOVE_FEATURE_CSV = IN_CONTROLLED_DIR / "fork_move_feature_table.csv"
CONTROLLED_ROLLOUTS_CSV = IN_CONTROLLED_DIR / "controlled_fork_rollouts.csv"

OUT_DIR = Path("phase3_outputs") / "exemplar_based_explanations"
EXEMPLAR_LIBRARY_CSV = OUT_DIR / "exemplar_library.csv"
SIMILARITY_SCORES_CSV = OUT_DIR / "exemplar_similarity_scores.csv"
ASSIGNMENTS_CSV = OUT_DIR / "exemplar_explanation_assignments.csv"
COMPARE_CSV = OUT_DIR / "exemplar_vs_v5_v6_v61_comparison.csv"
ABLATION_CSV = OUT_DIR / "exemplar_ablation_by_k.csv"
EXAMPLES_MD = OUT_DIR / "exemplar_explanation_examples.md"
RESULTS_JSON = OUT_DIR / "exemplar_based_explanations_results.json"
REPORT_MD = OUT_DIR / "EML_EXEMPLAR_BASED_EXPLANATIONS_REPORT.md"

RNG = np.random.default_rng(2077)
K_VALUES = [1, 3, 5, 10]
DEFAULT_K = 3
ABSTAIN_MARGIN = 0.04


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


def has_label(labels: str, label: str) -> bool:
    if not isinstance(labels, str):
        return False
    return label in [x for x in labels.split("|") if x]


def normalize_expr(s: str) -> str:
    return str(s or "").replace(" ", "")


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def sigmoid_array(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def load_inputs() -> Dict[str, pd.DataFrame]:
    return {
        "v61": read_csv(V61_ASSIGNMENTS_CSV),
        "mis_summary": read_csv(MISLEADING_SUMMARY_CSV),
        "diffs": read_csv(CORRECT_MISLEADING_DIFFS_CSV),
        "baseline_cmp": read_csv(V61_V6_V5_CSV),
        "ext_success": read_csv(EXT_SUCCESS_CSV),
        "ext_failure": read_csv(EXT_FAILURE_CSV),
        "rescue": read_csv(LOOKAHEAD_RESCUE_CSV),
        "lfail": read_csv(LOOKAHEAD_FAILURE_CSV),
        "traj": read_csv(TRAJ_FEATURES_CSV),
        "fork_feat": read_csv(FORK_MOVE_FEATURE_CSV),
        "rollouts": read_csv(CONTROLLED_ROLLOUTS_CSV),
    }


def feature_columns() -> Tuple[List[str], List[str], List[str], List[str], List[str]]:
    traj_vec = [
        "visibility_t1",
        "visibility_t2",
        "visibility_t3",
        "true_h_t1",
        "true_h_t2",
        "true_h_t3",
        "failed_h_t1",
        "failed_h_t2",
        "failed_h_t3",
        "branch_imbalance_t1",
        "branch_imbalance_t2",
        "branch_imbalance_t3",
        "denominator_log_obstruction_t1",
        "denominator_log_obstruction_t2",
        "denominator_log_obstruction_t3",
        "log_anchor_obstruction_t1",
        "log_anchor_obstruction_t2",
        "log_anchor_obstruction_t3",
        "exp_log_tower_t1",
        "exp_log_tower_t2",
        "exp_log_tower_t3",
        "h2_lookahead_gain",
        "h3_lookahead_gain",
    ]
    motif_flags = [
        "obstruction_resolves_by_step_2",
        "denominator_log_to_exp_log_cleanup",
        "branch_imbalance_declines_after_delay",
        "log_anchor_resolves_after_bridge",
        "visibility_jump_after_intermediate_obstruction",
        "delayed_H_completion",
        "temporary_R_bridge_to_H",
        "false_H_jump_then_failure",
    ]
    vis_cols = ["visibility_t1", "visibility_t2", "visibility_t3"]
    risk_cols = ["failed_h_t1", "failed_h_t2", "failed_h_t3"]
    branch_obs_cols = ["branch_imbalance_t1", "branch_imbalance_t2", "branch_imbalance_t3", "denominator_log_obstruction_t1", "denominator_log_obstruction_t2", "denominator_log_obstruction_t3"]
    return traj_vec, motif_flags, vis_cols, risk_cols, branch_obs_cols


def ensure_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    traj_vec, motif_flags, _, _, _ = feature_columns()
    needed = set(traj_vec + motif_flags + [
        "state_id",
        "chain_id",
        "corpus_split",
        "current_expression",
        "candidate_next_expression",
        "label_true_h",
        "label_failed_h",
        "label_true_h_reachable_h3",
        "h3_best_outcome_eval_only",
        "case_group",
    ])
    for c in needed:
        if c not in d.columns:
            d[c] = 0.0
    for c in traj_vec + motif_flags + ["label_true_h", "label_failed_h", "label_true_h_reachable_h3"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    if "label_true_h" not in d.columns or d["label_true_h"].isna().all():
        d["label_true_h"] = pd.to_numeric(d.get("label_true_h_reachable_h3", 0.0), errors="coerce").fillna(0.0).astype(int)
    if "label_failed_h" not in d.columns or d["label_failed_h"].isna().all():
        d["label_failed_h"] = np.where(d["h3_best_outcome_eval_only"].astype(str) == "Other_failed_H", 1, 0)
    d["row_uid"] = d["state_id"].astype(str) + "||" + d["candidate_next_expression"].astype(str)
    return d


def rollout_outcome_map(rollouts: pd.DataFrame) -> Dict[str, str]:
    if rollouts.empty:
        return {}
    d = rollouts.copy()
    d["key"] = d["state_id"].astype(str) + "||" + d["candidate_next_expression"].astype(str)
    d["rollout_depth"] = pd.to_numeric(d["rollout_depth"], errors="coerce").fillna(0).astype(int)
    d = d[d["rollout_depth"] <= 3].copy()
    out = {}
    for key, g in d.groupby("key"):
        vc = g["reached_outcome"].astype(str).value_counts()
        out[key] = vc.index[0] if len(vc) else "unknown"
    return out


def sample_df(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    idx = RNG.choice(df.index.to_numpy(), size=n, replace=False)
    return df.loc[idx].copy()


def build_exemplar_library(data: Dict[str, pd.DataFrame], base_eval: pd.DataFrame) -> pd.DataFrame:
    traj = ensure_features(data["traj"])
    rescue = ensure_features(data["rescue"])
    lfail = ensure_features(data["lfail"])
    ext_s = ensure_features(data["ext_success"])
    ext_f = ensure_features(data["ext_failure"])
    rollout_map = rollout_outcome_map(data["rollouts"])

    rows = []

    def add_category(cat: str, df_cat: pd.DataFrame, max_n: int):
        if df_cat.empty:
            return
        for _, r in sample_df(df_cat, max_n).iterrows():
            key = r["state_id"] + "||" + r["candidate_next_expression"]
            outcome = str(r.get("h3_best_outcome_eval_only", "Other"))
            if outcome in {"0", "0.0", "", "nan"}:
                outcome = "true_H" if int(r.get("label_true_h", 0)) == 1 else ("Other_failed_H" if int(r.get("label_failed_h", 0)) == 1 else "Other")
            nat = (
                f"Historical {cat} exemplar: visibility [{f(r.get('visibility_t1')):.2f},{f(r.get('visibility_t2')):.2f},{f(r.get('visibility_t3')):.2f}], "
                f"failed-H risk [{f(r.get('failed_h_t1')):.2f},{f(r.get('failed_h_t2')):.2f},{f(r.get('failed_h_t3')):.2f}], "
                f"rollout outcome={rollout_map.get(key, outcome)}."
            )
            rows.append(
                {
                    "exemplar_id": f"{cat}::{len(rows)}",
                    "exemplar_category": cat,
                    "state_id": r.get("state_id", ""),
                    "chain_id": r.get("chain_id", ""),
                    "corpus_split": r.get("corpus_split", ""),
                    "current_expression": r.get("current_expression", ""),
                    "candidate_next_expression": r.get("candidate_next_expression", ""),
                    "row_uid": key,
                    "outcome": outcome,
                    "label_true_h": int(r.get("label_true_h", 0)),
                    "label_failed_h": int(r.get("label_failed_h", 0)),
                    "visibility_trajectory": f"{f(r.get('visibility_t1')):.4f}|{f(r.get('visibility_t2')):.4f}|{f(r.get('visibility_t3')):.4f}",
                    "failed_h_risk_trajectory": f"{f(r.get('failed_h_t1')):.4f}|{f(r.get('failed_h_t2')):.4f}|{f(r.get('failed_h_t3')):.4f}",
                    "short_explanation": nat,
                    **{c: f(r.get(c), 0.0) for c in feature_columns()[0] + feature_columns()[1]},
                }
            )

    add_category("true_H_success_exemplars", ext_s[ext_s["label_true_h"] == 1], 1200)
    add_category("failed_H_exemplars", ext_f[(ext_f["label_failed_h"] == 1) | (ext_f["label_true_h"] == 0)], 1200)
    add_category("lookahead_rescue_exemplars", rescue[rescue.get("case_group", "").astype(str) == "lookahead_rescues"], 900)
    add_category(
        "false_positive_exemplars",
        lfail[(pd.to_numeric(lfail.get("score_lookahead_3_step_model", 0.0), errors="coerce").fillna(0.0) >= 0.5) & (lfail["label_true_h"] == 0)],
        900,
    )
    add_category(
        "terminal_obstruction_exemplars",
        traj[(traj["label_failed_h"] == 1) & (traj["branch_imbalance_t3"] >= 0.55) & (traj["denominator_log_obstruction_t3"] >= traj["denominator_log_obstruction_t1"])],
        900,
    )
    add_category(
        "recoverable_bridge_exemplars",
        traj[(traj["label_true_h"] == 1) & (traj["obstruction_resolves_by_step_2"] >= 1) & (traj["visibility_t3"] >= traj["visibility_t1"])],
        900,
    )

    lib = pd.DataFrame(rows).drop_duplicates(subset=["row_uid", "exemplar_category"])
    return lib


def normalize_matrix(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-12, 1.0, norms)
    return mat / norms


def distance_l1(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # returns pairwise row-wise |a-b| mean for vector b vs each row in a
    return np.mean(np.abs(a - b), axis=1)


def build_similarity_tables(eval_df: pd.DataFrame, lib: pd.DataFrame, k_values: List[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if eval_df.empty or lib.empty:
        return pd.DataFrame(), pd.DataFrame()
    traj_vec, motif_flags, vis_cols, risk_cols, branch_obs_cols = feature_columns()

    q = eval_df.copy()
    l = lib.copy()

    q_traj = q[traj_vec].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    l_traj = l[traj_vec].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    q_traj_n = normalize_matrix(q_traj)
    l_traj_n = normalize_matrix(l_traj)

    q_motif = (q[motif_flags].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float) > 0.5).astype(int)
    l_motif = (l[motif_flags].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float) > 0.5).astype(int)

    q_vis = q[vis_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    l_vis = l[vis_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    q_risk = q[risk_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    l_risk = l[risk_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    q_bo = q[branch_obs_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    l_bo = l[branch_obs_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)

    # split libraries into success-ish vs failure-ish groups
    success_mask = l["exemplar_category"].isin(
        ["true_H_success_exemplars", "lookahead_rescue_exemplars", "recoverable_bridge_exemplars"]
    ).to_numpy()
    fail_mask = l["exemplar_category"].isin(
        ["failed_H_exemplars", "false_positive_exemplars", "terminal_obstruction_exemplars"]
    ).to_numpy()
    idx_success = np.where(success_mask)[0]
    idx_fail = np.where(fail_mask)[0]

    sim_rows = []
    assign_rows = []
    for i in range(len(q)):
        q_uid = str(q.iloc[i]["row_uid"])
        qt = q_traj_n[i]
        cos_all = l_traj_n @ qt

        qm = q_motif[i]
        inter = np.sum((l_motif & qm), axis=1).astype(float)
        union = np.sum((l_motif | qm), axis=1).astype(float)
        motif_j = np.divide(inter, np.where(union > 0, union, 1.0))
        motif_j = np.where(union > 0, motif_j, 0.0)

        vis_dist = np.mean(np.abs(l_vis - q_vis[i]), axis=1)
        risk_dist = np.mean(np.abs(l_risk - q_risk[i]), axis=1)
        bo_dist = np.mean(np.abs(l_bo - q_bo[i]), axis=1)

        vis_sim = 1.0 - np.clip(vis_dist / 2.0, 0.0, 1.0)
        risk_sim = 1.0 - np.clip(risk_dist / 1.5, 0.0, 1.0)
        bo_sim = 1.0 - np.clip(bo_dist / 2.0, 0.0, 1.0)

        total_sim = 0.45 * cos_all + 0.20 * motif_j + 0.15 * vis_sim + 0.10 * risk_sim + 0.10 * bo_sim
        # avoid self-match if present
        same_uid = (l["row_uid"].astype(str).to_numpy() == q_uid)
        total_sim = np.where(same_uid, -1e9, total_sim)

        s_scores = total_sim[idx_success] if len(idx_success) else np.array([])
        f_scores = total_sim[idx_fail] if len(idx_fail) else np.array([])
        s_order = idx_success[np.argsort(-s_scores)] if len(s_scores) else np.array([], dtype=int)
        f_order = idx_fail[np.argsort(-f_scores)] if len(f_scores) else np.array([], dtype=int)

        for k in k_values:
            ks = s_order[:k]
            kf = f_order[:k]
            s_top_mean = float(np.mean(total_sim[ks])) if len(ks) else -1.0
            f_top_mean = float(np.mean(total_sim[kf])) if len(kf) else -1.0
            margin = s_top_mean - f_top_mean
            abs_margin = abs(margin)
            if margin >= 0:
                label = "resembles_success"
                pred = "true_H"
                txt = "This move resembles prior successful H-recovery cases."
            else:
                label = "resembles_failure"
                pred = "Other_failed_H"
                txt = "This move resembles prior failed-H obstruction cases."

            top_s_ids = [str(l.iloc[j]["exemplar_id"]) for j in ks]
            top_f_ids = [str(l.iloc[j]["exemplar_id"]) for j in kf]

            sim_rows.append(
                {
                    "row_uid": q_uid,
                    "state_id": q.iloc[i]["state_id"],
                    "chain_id": q.iloc[i].get("chain_id", ""),
                    "corpus_split": q.iloc[i].get("corpus_split", ""),
                    "k": int(k),
                    "success_similarity_mean_topk": s_top_mean,
                    "failure_similarity_mean_topk": f_top_mean,
                    "success_margin": margin,
                    "absolute_margin": abs_margin,
                    "abstain": 0,
                    "predicted_outcome": pred,
                    "exemplar_explanation_label": label,
                    "top_success_exemplar_ids": "|".join(top_s_ids),
                    "top_failure_exemplar_ids": "|".join(top_f_ids),
                    "exemplar_explanation_text": txt,
                }
            )

        # default-k assignment row
        drow = [r for r in sim_rows[-len(k_values):] if r["k"] == DEFAULT_K][0]
        assign_rows.append(drow)

    return pd.DataFrame(sim_rows), pd.DataFrame(assign_rows)


def apply_margin_abstention(sim_df: pd.DataFrame) -> pd.DataFrame:
    if sim_df.empty:
        return sim_df
    d = sim_df.copy()
    d["abstention_threshold_used"] = 0.0
    for k, g in d.groupby("k"):
        thr = float(np.quantile(pd.to_numeric(g["absolute_margin"], errors="coerce").fillna(0.0), 0.35))
        thr = max(0.005, thr)
        idx = g.index
        d.loc[idx, "abstention_threshold_used"] = thr
        abst = pd.to_numeric(g["absolute_margin"], errors="coerce").fillna(0.0) < thr
        d.loc[idx, "abstain"] = abst.astype(int).to_numpy()
    # overwrite labels/outcomes for abstentions
    abst_idx = d["abstain"] == 1
    d.loc[abst_idx, "predicted_outcome"] = "none"
    d.loc[abst_idx, "exemplar_explanation_label"] = "insufficiently_similar"
    d.loc[abst_idx, "exemplar_explanation_text"] = "No reliable exemplar match: insufficiently similar to validated exemplars."
    return d


def eval_framework(df: pd.DataFrame, framework: str, pred_col: str, has_col: str, ambig_col: str, margin_col: str = "") -> List[Dict]:
    out = []
    d = df.copy()
    def correct(pred: str, t: int, f_: int) -> int:
        if pred == "true_H":
            return int(t == 1)
        if pred == "Other_failed_H":
            return int(f_ == 1)
        return 0
    d["is_correct_tmp"] = [correct(str(p), int(t), int(f_)) for p, t, f_ in zip(d[pred_col], d["label_true_h"], d["label_failed_h"])]
    for seg_name, g in [("overall", d)] + [(f"corpus::{s}", gg) for s, gg in d.groupby(d["corpus_split"].astype(str))]:
        precision = float(g["is_correct_tmp"].mean()) if len(g) else float("nan")
        coverage = float(pd.to_numeric(g[has_col], errors="coerce").fillna(0.0).mean()) if len(g) else float("nan")
        wrong = 1.0 - precision if not math.isnan(precision) else float("nan")
        amb = float(pd.to_numeric(g[ambig_col], errors="coerce").fillna(0.0).mean()) if len(g) else float("nan")
        abst = float(1.0 - coverage) if not math.isnan(coverage) else float("nan")
        out.extend(
            [
                {"framework": framework, "segment": seg_name, "metric": "precision", "value": precision},
                {"framework": framework, "segment": seg_name, "metric": "coverage", "value": coverage},
                {"framework": framework, "segment": seg_name, "metric": "wrong_explanation_rate", "value": wrong},
                {"framework": framework, "segment": seg_name, "metric": "ambiguous_explanation_rate", "value": amb},
                {"framework": framework, "segment": seg_name, "metric": "abstention_rate", "value": abst},
            ]
        )
        if margin_col and margin_col in g.columns:
            conf = sigmoid_array(6.0 * pd.to_numeric(g[margin_col], errors="coerce").fillna(0.0).abs().to_numpy())
            cal = float(np.mean(np.abs(conf - g["is_correct_tmp"].to_numpy()))) if len(g) else float("nan")
            out.append({"framework": framework, "segment": seg_name, "metric": "calibration_abs_error_by_margin", "value": cal})
    return out


def evaluate_ablation(eval_df: pd.DataFrame, sim_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in K_VALUES:
        s = sim_df[sim_df["k"] == k].copy()
        m = eval_df.merge(s[["row_uid", "predicted_outcome", "abstain", "success_margin", "exemplar_explanation_label"]], on="row_uid", how="left")
        m["predicted_outcome"] = m["predicted_outcome"].fillna("none")
        m["abstain"] = pd.to_numeric(m["abstain"], errors="coerce").fillna(1).astype(int)
        m["exemplar_has_any"] = (m["abstain"] == 0).astype(int)
        m["exemplar_is_ambiguous"] = 0
        rows.extend(eval_framework(m, f"EXEMPLAR_k{k}", "predicted_outcome", "exemplar_has_any", "exemplar_is_ambiguous", margin_col="success_margin"))
    return pd.DataFrame(rows)


def build_examples_md(assign_df: pd.DataFrame, lib: pd.DataFrame) -> None:
    if assign_df.empty:
        EXAMPLES_MD.write_text("# Exemplar Explanation Examples\n\nNo assignments.\n", encoding="utf-8")
        return
    lib_map = {str(r["exemplar_id"]): r for _, r in lib.iterrows()}
    lines = []
    lines.append("# Exemplar Explanation Examples")
    lines.append("")
    picked = pd.concat(
        [
            assign_df[assign_df["exemplar_explanation_label"] == "resembles_success"].head(3),
            assign_df[assign_df["exemplar_explanation_label"] == "resembles_failure"].head(3),
            assign_df[assign_df["exemplar_explanation_label"] == "insufficiently_similar"].head(3),
        ],
        ignore_index=True,
    )
    for _, r in picked.iterrows():
        lines.append(f"## Candidate `{r['state_id']}`")
        lines.append(f"- Explanation: {r['exemplar_explanation_text']}")
        lines.append(f"- Predicted outcome: {r['predicted_outcome']}")
        lines.append(f"- Similarity margin: {float(f(r['success_margin'], 0.0)):+.4f}")
        s_ids = [x for x in str(r.get("top_success_exemplar_ids", "")).split("|") if x][:3]
        f_ids = [x for x in str(r.get("top_failure_exemplar_ids", "")).split("|") if x][:3]
        if s_ids:
            lines.append("- Nearest successful exemplars:")
            for x in s_ids:
                ex = lib_map.get(x, {})
                lines.append(f"  - {x}: {ex.get('short_explanation','')}")
        if f_ids:
            lines.append("- Nearest failure exemplars:")
            for x in f_ids:
                ex = lib_map.get(x, {})
                lines.append(f"  - {x}: {ex.get('short_explanation','')}")
        lines.append("")
    EXAMPLES_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def build_report(compare_df: pd.DataFrame, ablation_df: pd.DataFrame, decision: str) -> str:
    def m(framework: str, metric: str, seg: str = "overall") -> str:
        d = compare_df[(compare_df["framework"] == framework) & (compare_df["segment"] == seg) & (compare_df["metric"] == metric)]
        if d.empty:
            return "n/a"
        return f"{float(d.iloc[0]['value']):.3f}"
    lines = []
    lines.append("# EML Exemplar-Based Explanations Report")
    lines.append("")
    lines.append("## Core result")
    lines.append(f"- V5 precision={m('V5','precision')}, V6 precision={m('V6','precision')}, V6.1 precision={m('V61','precision')}, exemplar precision={m('EXEMPLAR','precision')}.")
    lines.append(f"- Exemplar coverage={m('EXEMPLAR','coverage')}, abstention={m('EXEMPLAR','abstention_rate')}, calibration error={m('EXEMPLAR','calibration_abs_error_by_margin')}.")
    lines.append(f"- Required conclusion: {decision}")
    lines.append("")
    lines.append("## k ablation")
    for k in K_VALUES:
        fw = f"EXEMPLAR_k{k}"
        d = ablation_df[(ablation_df["framework"] == fw) & (ablation_df["segment"] == "overall")]
        if d.empty:
            continue
        def val(metric: str) -> str:
            dd = d[d["metric"] == metric]
            return f"{float(dd.iloc[0]['value']):.3f}" if not dd.empty else "n/a"
        lines.append(f"- k={k}: precision={val('precision')}, coverage={val('coverage')}, abstention={val('abstention_rate')}, cal_err={val('calibration_abs_error_by_margin')}.")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append("Exemplar-based explanation tests whether lookahead decisions can be explained more reliably by similarity to validated historical success/failure trajectories rather than broad hand-written trajectory rules.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("- Empirical exploratory evidence over held-out EML fork cases.")
    lines.append("- No causal proof, no universality claim, no theorem.")
    lines.append("- No Lean core or theorem-stack changes.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        V61_ASSIGNMENTS_CSV,
        MISLEADING_SUMMARY_CSV,
        CORRECT_MISLEADING_DIFFS_CSV,
        V61_V6_V5_CSV,
        EXT_SUCCESS_CSV,
        EXT_FAILURE_CSV,
        LOOKAHEAD_RESCUE_CSV,
        LOOKAHEAD_FAILURE_CSV,
        TRAJ_FEATURES_CSV,
        FORK_MOVE_FEATURE_CSV,
        CONTROLLED_ROLLOUTS_CSV,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    data = load_inputs()
    eval_df = ensure_features(data["v61"])
    # keep held-out external rows for evaluation focus
    eval_df = eval_df[eval_df["corpus_split"].astype(str).isin(["external01", "external02"])].copy()
    if eval_df.empty:
        raise RuntimeError("No external held-out rows for exemplar evaluation.")

    lib = build_exemplar_library(data, eval_df)
    if lib.empty:
        raise RuntimeError("Exemplar library is empty.")
    write_csv(EXEMPLAR_LIBRARY_CSV, lib)

    sim_df, _ = build_similarity_tables(eval_df, lib, K_VALUES)
    sim_df = apply_margin_abstention(sim_df)
    assign_df = sim_df[sim_df["k"] == DEFAULT_K].copy()
    write_csv(SIMILARITY_SCORES_CSV, sim_df)
    write_csv(ASSIGNMENTS_CSV, assign_df)

    # compare frameworks (V5, V6, V6.1, Exemplar default-k)
    merged = eval_df.merge(
        assign_df[["row_uid", "predicted_outcome", "abstain", "success_margin", "exemplar_explanation_label"]],
        on="row_uid",
        how="left",
    )
    merged["predicted_outcome"] = merged["predicted_outcome"].fillna("none")
    merged["abstain"] = pd.to_numeric(merged["abstain"], errors="coerce").fillna(1).astype(int)
    merged["exemplar_has_any"] = (merged["abstain"] == 0).astype(int)
    merged["exemplar_is_ambiguous"] = 0

    compare_rows = []
    compare_rows.extend(eval_framework(merged, "V5", "v5_top_predicted_outcome", "v5_has_any_label", "v5_is_ambiguous"))
    compare_rows.extend(eval_framework(merged, "V6", "v6_top_predicted_outcome", "v6_has_any_label", "v6_is_ambiguous"))
    compare_rows.extend(eval_framework(merged, "V61", "v61_top_predicted_outcome", "v61_has_any_label", "v61_is_ambiguous"))
    compare_rows.extend(eval_framework(merged, "EXEMPLAR", "predicted_outcome", "exemplar_has_any", "exemplar_is_ambiguous", margin_col="success_margin"))
    compare_df = pd.DataFrame(compare_rows)
    write_csv(COMPARE_CSV, compare_df)

    ablation_df = evaluate_ablation(eval_df, sim_df)
    write_csv(ABLATION_CSV, ablation_df)

    build_examples_md(assign_df, lib)

    # required conclusion
    def get_prec(framework: str) -> float:
        d = compare_df[(compare_df["framework"] == framework) & (compare_df["segment"] == "overall") & (compare_df["metric"] == "precision")]
        return float(d.iloc[0]["value"]) if not d.empty else float("nan")
    p_ex = get_prec("EXEMPLAR")
    p_v6 = get_prec("V6")
    p_v61 = get_prec("V61")
    best_prev = max([x for x in [p_v6, p_v61] if not math.isnan(x)] or [float("nan")])
    if not math.isnan(p_ex) and not math.isnan(best_prev) and p_ex >= best_prev + 0.02:
        conclusion = "A: exemplar-based explanations improve precision over V6/V6.1"
    elif not math.isnan(p_ex) and not math.isnan(best_prev) and p_ex > best_prev:
        conclusion = "B: exemplar-based explanations show modest precision gain"
    else:
        conclusion = "C: explanation remains unsolved; no precision gain over V6/V6.1"

    report = build_report(compare_df, ablation_df, conclusion)
    REPORT_MD.write_text(report, encoding="utf-8")

    results = {
        "counts": {
            "evaluation_rows": int(len(eval_df)),
            "states": int(eval_df["state_id"].astype(str).nunique()),
            "exemplar_library_rows": int(len(lib)),
            "similarity_rows": int(len(sim_df)),
        },
        "precision_overall": {"V5": get_prec("V5"), "V6": p_v6, "V61": p_v61, "EXEMPLAR": p_ex},
        "required_conclusion": conclusion,
        "best_k_by_precision": None,
        "safe_target_claim": "Exemplar-based explanation tests whether lookahead decisions can be explained more reliably by similarity to validated historical success/failure trajectories rather than broad hand-written trajectory rules.",
    }
    # choose best-k
    best_k = None
    best_p = -1.0
    for k in K_VALUES:
        d = ablation_df[(ablation_df["framework"] == f"EXEMPLAR_k{k}") & (ablation_df["segment"] == "overall") & (ablation_df["metric"] == "precision")]
        if not d.empty:
            v = float(d.iloc[0]["value"])
            if v > best_p:
                best_p = v
                best_k = k
    results["best_k_by_precision"] = best_k
    results["best_k_precision"] = best_p if best_k is not None else float("nan")
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(report)
    print(f"Wrote {EXEMPLAR_LIBRARY_CSV}")
    print(f"Wrote {SIMILARITY_SCORES_CSV}")
    print(f"Wrote {ASSIGNMENTS_CSV}")
    print(f"Wrote {COMPARE_CSV}")
    print(f"Wrote {ABLATION_CSV}")
    print(f"Wrote {EXAMPLES_MD}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

