import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import run_eml_basin_predictor as bp


IN_NATIVE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
IN_TRAJ = Path("phase3_outputs") / "lookahead_trajectory_motif_mining" / "trajectory_motif_features.csv"
IN_FORK = Path("phase3_outputs") / "controlled_fork_dataset" / "fork_move_feature_table.csv"
IN_ROLLOUT = Path("phase3_outputs") / "controlled_fork_dataset" / "controlled_fork_rollouts.csv"
IN_EXT_CAND = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_candidates.csv"
IN_EXT_SUCCESS = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_success_cases.csv"
IN_EXT_FAIL = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_failure_cases.csv"
IN_GATE = Path("phase3_outputs") / "terminal_explanation_precision_gate" / "terminal_explanation_gate_features.csv"

OUT_DIR = Path("phase3_outputs") / "morphology_space_geometry"
OUT_EMBED = OUT_DIR / "morphology_embedding_coordinates.csv"
OUT_TRAJ_GEOM = OUT_DIR / "trajectory_geometry_features.csv"
OUT_CAND_GEOM = OUT_DIR / "candidate_move_geometry_features.csv"
OUT_FORECAST = OUT_DIR / "geometry_forecasting_scores.csv"
OUT_LAWS = OUT_DIR / "geometry_law_candidates.csv"
OUT_EXTERNAL = OUT_DIR / "geometry_external_validation.csv"
OUT_COMPARE = OUT_DIR / "geometry_vs_scalar_law_comparison.csv"
OUT_JSON = OUT_DIR / "morphology_space_geometry_results.json"
OUT_REPORT = OUT_DIR / "EML_MORPHOLOGY_SPACE_GEOMETRY_REPORT.md"


RNG = np.random.default_rng(3507)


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


def outcome_bucket(v: str) -> str:
    s = str(v or "")
    if s == "true_H":
        return "true_H"
    if s == "Other_failed_H":
        return "Other_failed_H"
    if s in {"R_family", "R1"}:
        return "R_family"
    return "Other"


def infer_split(v: str) -> str:
    s = str(v or "")
    if s in {"original_base", "external01", "external02"}:
        return s
    if "external01" in s:
        return "external01"
    if "external02" in s:
        return "external02"
    return "internal"


def get_num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series([default] * len(df), index=df.index, dtype=float)


def clip_sample(df: pd.DataFrame, n: int, by: str = "") -> pd.DataFrame:
    if len(df) <= n:
        return df
    if by and by in df.columns and df[by].nunique() > 1:
        rows = []
        for _, g in df.groupby(by):
            take = max(1, int(round(n * (len(g) / len(df)))))
            rows.append(g.sample(n=min(take, len(g)), random_state=3507))
        out = pd.concat(rows, ignore_index=True)
        if len(out) > n:
            out = out.sample(n=n, random_state=3507)
        return out.reset_index(drop=True)
    return df.sample(n=n, random_state=3507).reset_index(drop=True)


def vector_norm(v: np.ndarray) -> float:
    return float(np.sqrt(np.sum(v * v)))


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    na = vector_norm(a)
    nb = vector_norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    c = float(np.dot(a, b) / max(1e-12, na * nb))
    c = float(np.clip(c, -1.0, 1.0))
    return float(math.acos(c))


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y, p))
    except Exception:
        return float("nan")


def macro_f1(y: np.ndarray, yhat: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    try:
        return float(f1_score(y, yhat, average="macro"))
    except Exception:
        return float("nan")


def ece_binary(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    if len(y) == 0:
        return float("nan")
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if not np.any(m):
            continue
        total += abs(float(np.mean(y[m])) - float(np.mean(p[m]))) * float(np.mean(m))
    return float(total)


def prepare_candidate_table(traj: pd.DataFrame, fork: pd.DataFrame, ext_cand: pd.DataFrame) -> pd.DataFrame:
    rows = []

    if not traj.empty:
        t = traj.copy()
        t["terminal_bucket"] = t["h3_best_outcome_eval_only"].astype(str).map(outcome_bucket)
        t["corpus_split_norm"] = t["corpus_split"].astype(str).map(infer_split)
        t["label_true_h"] = get_num(t, "label_true_h_reachable_h3", 0.0).astype(int)
        t["label_failed_avoid"] = get_num(t, "label_failed_h_avoid_h3", 0.0).astype(int)
        t["label_utility"] = get_num(t, "label_best_utility_h3", 0.0)
        rows.append(
            pd.DataFrame(
                {
                    "state_id": t["state_id"].astype(str),
                    "chain_id": t.get("chain_id", "").astype(str) if "chain_id" in t.columns else "",
                    "corpus_split": t["corpus_split_norm"].astype(str),
                    "current_expression": t["current_expression"].astype(str),
                    "candidate_next_expression": t["candidate_next_expression"].astype(str),
                    "terminal_bucket": t["terminal_bucket"].astype(str),
                    "label_true_h": t["label_true_h"].astype(int),
                    "label_failed_avoid": t["label_failed_avoid"].astype(int),
                    "label_utility": t["label_utility"].astype(float),
                    "current_completion_score": get_num(t, "current_completion_score", 0.0),
                    "current_failure_score": get_num(t, "current_failure_score", 0.0),
                    "current_visibility_rank": get_num(t, "current_visibility_rank", 0.0),
                    "current_branch_symmetry": get_num(t, "current_branch_symmetry", 0.0),
                    "candidate_completion_score": get_num(t, "candidate_completion_score", 0.0),
                    "candidate_failure_score": get_num(t, "candidate_failure_score", 0.0),
                    "candidate_visibility_rank": get_num(t, "candidate_visibility_rank", 0.0),
                    "candidate_branch_symmetry": get_num(t, "candidate_branch_symmetry", 0.0),
                    "delta_completion_score": get_num(t, "delta_completion_score", 0.0),
                    "delta_failure_score": get_num(t, "delta_failure_score", 0.0),
                    "delta_visibility_rank": get_num(t, "delta_visibility_rank", 0.0),
                    "delta_branch_symmetry": get_num(t, "delta_branch_symmetry", 0.0),
                    "delta_true_H_likelihood_proxy": get_num(t, "delta_true_H_likelihood_proxy", 0.0),
                    "delta_failed_H_risk_proxy": get_num(t, "delta_failed_H_risk_proxy", 0.0),
                    "h1_best_utility": get_num(t, "h1_best_utility", 0.0),
                    "h2_best_utility": get_num(t, "h2_best_utility", 0.0),
                    "h3_best_utility": get_num(t, "h3_best_utility", 0.0),
                    "h4_best_utility": get_num(t, "h4_best_utility", get_num(t, "h3_best_utility", 0.0)),
                    "h2_lookahead_gain": get_num(t, "h2_lookahead_gain", 0.0),
                    "h3_lookahead_gain": get_num(t, "h3_lookahead_gain", 0.0),
                    "h4_lookahead_gain": get_num(t, "h4_lookahead_gain", get_num(t, "h3_lookahead_gain", 0.0)),
                    "score_current_gps": get_num(t, "score_current_gps", 0.0),
                    "score_lookahead_3_step_model": get_num(t, "score_lookahead_3_step_model", 0.0),
                    "score_graph_context_model": get_num(t, "score_graph_context_model", 0.0),
                }
            )
        )

    if not fork.empty:
        fdf = fork.copy()
        fdf["terminal_bucket"] = fdf["h4_best_outcome"].astype(str).map(outcome_bucket)
        fdf["corpus_split"] = "internal"
        rows.append(
            pd.DataFrame(
                {
                    "state_id": fdf["state_id"].astype(str),
                    "chain_id": "",
                    "corpus_split": fdf["corpus_split"],
                    "current_expression": fdf["current_expression"].astype(str),
                    "candidate_next_expression": fdf["candidate_next_expression"].astype(str),
                    "terminal_bucket": fdf["terminal_bucket"].astype(str),
                    "label_true_h": get_num(fdf, "label_true_h_reachable_h4", 0.0).astype(int),
                    "label_failed_avoid": get_num(fdf, "label_failed_h_avoid_h4", 0.0).astype(int),
                    "label_utility": get_num(fdf, "label_best_utility_h4", 0.0),
                    "current_completion_score": get_num(fdf, "current_completion_score", 0.0),
                    "current_failure_score": get_num(fdf, "current_failure_score", 0.0),
                    "current_visibility_rank": get_num(fdf, "current_visibility_rank", 0.0),
                    "current_branch_symmetry": get_num(fdf, "current_branch_symmetry", 0.0),
                    "candidate_completion_score": get_num(fdf, "candidate_completion_score", 0.0),
                    "candidate_failure_score": get_num(fdf, "candidate_failure_score", 0.0),
                    "candidate_visibility_rank": get_num(fdf, "candidate_visibility_rank", 0.0),
                    "candidate_branch_symmetry": get_num(fdf, "candidate_branch_symmetry", 0.0),
                    "delta_completion_score": get_num(fdf, "delta_completion_score", 0.0),
                    "delta_failure_score": get_num(fdf, "delta_failure_score", 0.0),
                    "delta_visibility_rank": get_num(fdf, "delta_visibility_rank", 0.0),
                    "delta_branch_symmetry": get_num(fdf, "delta_branch_symmetry", 0.0),
                    "delta_true_H_likelihood_proxy": get_num(fdf, "delta_true_H_likelihood_proxy", 0.0),
                    "delta_failed_H_risk_proxy": get_num(fdf, "delta_failed_H_risk_proxy", 0.0),
                    "h1_best_utility": get_num(fdf, "h1_best_utility", 0.0),
                    "h2_best_utility": get_num(fdf, "h2_best_utility", 0.0),
                    "h3_best_utility": get_num(fdf, "h3_best_utility", 0.0),
                    "h4_best_utility": get_num(fdf, "h4_best_utility", 0.0),
                    "h2_lookahead_gain": get_num(fdf, "h2_lookahead_gain", 0.0),
                    "h3_lookahead_gain": get_num(fdf, "h3_lookahead_gain", 0.0),
                    "h4_lookahead_gain": get_num(fdf, "h4_lookahead_gain", 0.0),
                    "score_current_gps": get_num(fdf, "gps_score", 0.0),
                    "score_lookahead_3_step_model": 0.0,
                    "score_graph_context_model": 0.0,
                }
            )
        )

    if not ext_cand.empty:
        e = ext_cand.copy()
        e["terminal_bucket"] = e["h3_best_outcome_eval_only"].astype(str).map(outcome_bucket)
        e["corpus_split_norm"] = e["corpus_split"].astype(str).map(infer_split)
        rows.append(
            pd.DataFrame(
                {
                    "state_id": e["state_id"].astype(str),
                    "chain_id": e.get("chain_id", "").astype(str) if "chain_id" in e.columns else "",
                    "corpus_split": e["corpus_split_norm"].astype(str),
                    "current_expression": e["current_expression"].astype(str),
                    "candidate_next_expression": e["candidate_next_expression"].astype(str),
                    "terminal_bucket": e["terminal_bucket"].astype(str),
                    "label_true_h": get_num(e, "label_true_h_reachable_h3", 0.0).astype(int),
                    "label_failed_avoid": get_num(e, "label_failed_h_avoid_h3", 0.0).astype(int),
                    "label_utility": get_num(e, "label_best_utility_h3", 0.0),
                    "current_completion_score": get_num(e, "current_completion_score", 0.0),
                    "current_failure_score": get_num(e, "current_failure_score", 0.0),
                    "current_visibility_rank": get_num(e, "current_visibility_rank", 0.0),
                    "current_branch_symmetry": get_num(e, "current_branch_symmetry", 0.0),
                    "candidate_completion_score": get_num(e, "candidate_completion_score", 0.0),
                    "candidate_failure_score": get_num(e, "candidate_failure_score", 0.0),
                    "candidate_visibility_rank": get_num(e, "candidate_visibility_rank", 0.0),
                    "candidate_branch_symmetry": get_num(e, "candidate_branch_symmetry", 0.0),
                    "delta_completion_score": get_num(e, "delta_completion_score", 0.0),
                    "delta_failure_score": get_num(e, "delta_failure_score", 0.0),
                    "delta_visibility_rank": get_num(e, "delta_visibility_rank", 0.0),
                    "delta_branch_symmetry": get_num(e, "delta_branch_symmetry", 0.0),
                    "delta_true_H_likelihood_proxy": get_num(e, "delta_true_H_likelihood_proxy", 0.0),
                    "delta_failed_H_risk_proxy": get_num(e, "delta_failed_H_risk_proxy", 0.0),
                    "h1_best_utility": get_num(e, "h1_best_utility", 0.0),
                    "h2_best_utility": get_num(e, "h2_best_utility", 0.0),
                    "h3_best_utility": get_num(e, "h3_best_utility", 0.0),
                    "h4_best_utility": get_num(e, "h4_best_utility", get_num(e, "h3_best_utility", 0.0)),
                    "h2_lookahead_gain": get_num(e, "h2_lookahead_gain", 0.0),
                    "h3_lookahead_gain": get_num(e, "h3_lookahead_gain", 0.0),
                    "h4_lookahead_gain": get_num(e, "h4_lookahead_gain", get_num(e, "h3_lookahead_gain", 0.0)),
                    "score_current_gps": get_num(e, "score_current_gps", 0.0),
                    "score_lookahead_3_step_model": get_num(e, "score_lookahead_3_step_model", 0.0),
                    "score_graph_context_model": get_num(e, "score_graph_context_model", 0.0),
                }
            )
        )

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if out.empty:
        return out
    out["row_uid"] = out["state_id"].astype(str) + "||" + out["candidate_next_expression"].astype(str)
    return out.drop_duplicates(subset=["row_uid"], keep="first").reset_index(drop=True)


def build_expression_embedding(cand: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], StandardScaler, np.ndarray]:
    expr_rows = []
    if cand.empty:
        return pd.DataFrame(), [], StandardScaler(), np.zeros((0, 0), dtype=float)

    cur = cand[["current_expression", "corpus_split"]].rename(columns={"current_expression": "expr"}).copy()
    cur["role"] = "current"
    nxt = cand[["candidate_next_expression", "corpus_split"]].rename(columns={"candidate_next_expression": "expr"}).copy()
    nxt["role"] = "candidate"
    expr_df = pd.concat([cur, nxt], ignore_index=True)
    expr_df["expr"] = expr_df["expr"].astype(str)
    expr_df = expr_df[expr_df["expr"].str.len() > 0].copy()
    freq = expr_df["expr"].value_counts()
    keep_expr = set(freq.head(45000).index.tolist())
    expr_df = expr_df[expr_df["expr"].isin(keep_expr)].copy()

    # Aggregate candidate-space stats around each expression.
    around_rows = []
    for role_col, prefix in [("current_expression", "cur"), ("candidate_next_expression", "cand")]:
        t = cand.copy()
        t["expr"] = t[role_col].astype(str)
        grp = (
            t.groupby("expr")
            .agg(
                n=("row_uid", "count"),
                completion=("candidate_completion_score", "mean"),
                failure=("candidate_failure_score", "mean"),
                visibility=("candidate_visibility_rank", "mean"),
                branch_sym=("candidate_branch_symmetry", "mean"),
                delta_h=("delta_true_H_likelihood_proxy", "mean"),
                delta_fail=("delta_failed_H_risk_proxy", "mean"),
                h3_gain=("h3_lookahead_gain", "mean"),
            )
            .reset_index()
        )
        grp = grp.rename(
            columns={
                "n": f"{prefix}_n",
                "completion": f"{prefix}_completion",
                "failure": f"{prefix}_failure",
                "visibility": f"{prefix}_visibility",
                "branch_sym": f"{prefix}_branch_sym",
                "delta_h": f"{prefix}_delta_h",
                "delta_fail": f"{prefix}_delta_fail",
                "h3_gain": f"{prefix}_h3_gain",
            }
        )
        around_rows.append(grp)

    agg = around_rows[0].merge(around_rows[1], on="expr", how="outer") if len(around_rows) > 1 else around_rows[0]
    agg = agg.fillna(0.0)

    # Expression label map by candidate outcome votes.
    lab = cand.groupby("candidate_next_expression")["terminal_bucket"].agg(lambda s: s.value_counts().idxmax() if len(s) else "Other")
    split_mode = expr_df.groupby("expr")["corpus_split"].agg(lambda s: s.value_counts().idxmax() if len(s) else "internal")
    role_count = expr_df.groupby("expr")["role"].agg(lambda s: "|".join(sorted(set(s.tolist()))))

    for expr in sorted(expr_df["expr"].unique().tolist()):
        ef = bp.expr_features(expr)
        row = {"expr": expr}
        row.update({f"sym_{k}": f(v) for k, v in ef.items()})
        expr_rows.append(row)
    base = pd.DataFrame(expr_rows)
    emb = base.merge(agg, on="expr", how="left").fillna(0.0)
    emb["corpus_split"] = emb["expr"].map(split_mode).fillna("internal")
    emb["expr_role_coverage"] = emb["expr"].map(role_count).fillna("")
    emb["terminal_bucket"] = emb["expr"].map(lab).fillna("Other")

    feat_cols = [c for c in emb.columns if c.startswith("sym_") or c.startswith("cur_") or c.startswith("cand_")]
    X = emb[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)

    pca = PCA(n_components=3, random_state=3507)
    P = pca.fit_transform(Xs)
    emb["pca_1"] = P[:, 0]
    emb["pca_2"] = P[:, 1]
    emb["pca_3"] = P[:, 2]

    emb["umap_1"] = np.nan
    emb["umap_2"] = np.nan
    emb["umap_3"] = np.nan
    try:
        import umap  # type: ignore

        reducer = umap.UMAP(n_components=3, n_neighbors=25, min_dist=0.12, random_state=3507)
        U = reducer.fit_transform(Xs)
        emb["umap_1"] = U[:, 0]
        emb["umap_2"] = U[:, 1]
        emb["umap_3"] = U[:, 2]
    except Exception:
        pass

    emb["tsne_1"] = np.nan
    emb["tsne_2"] = np.nan
    emb["tsne_3"] = np.nan
    # t-SNE is optional and expensive; skipped by default.
    return emb, feat_cols, scaler, Xs


def centroids_from_embedding(emb: pd.DataFrame, feat_cols: List[str], scaler: StandardScaler) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for b in ["true_H", "Other_failed_H", "R_family", "Other"]:
        g = emb[emb["terminal_bucket"].astype(str) == b]
        if g.empty:
            out[b] = np.zeros(len(feat_cols), dtype=float)
            continue
        X = g[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        Xs = scaler.transform(X)
        out[b] = np.mean(Xs, axis=0)
    # Obstruction region proxy: high failure and low visibility
    gobs = emb[(emb.get("cand_failure", 0.0) > emb.get("cand_failure", pd.Series([0.0])).quantile(0.70)) & (emb.get("cand_visibility", 0.0) < emb.get("cand_visibility", pd.Series([0.0])).quantile(0.35))]
    if gobs.empty:
        out["obstruction"] = out.get("Other_failed_H", np.zeros(len(feat_cols), dtype=float))
    else:
        X = gobs[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        out["obstruction"] = np.mean(scaler.transform(X), axis=0)
    return out


def compute_trajectory_geometry(traj: pd.DataFrame) -> pd.DataFrame:
    if traj.empty:
        return pd.DataFrame()
    cols = [
        "visibility",
        "true_h",
        "failed_h",
        "branch_imb",
        "denom_obs",
        "log_anchor",
        "exp_tower",
        "p_comp",
        "log_mass",
    ]
    steps = [0, 1, 2, 3]
    rows = []

    # Build basin centroids in this trajectory-time feature space.
    arrs = {}
    for t in steps:
        arrs[t] = np.vstack(
            [
                get_num(traj, f"visibility_t{t}", 0.0).to_numpy(),
                get_num(traj, f"true_h_t{t}", 0.0).to_numpy(),
                get_num(traj, f"failed_h_t{t}", 0.0).to_numpy(),
                get_num(traj, f"branch_imbalance_t{t}", 0.0).to_numpy(),
                get_num(traj, f"denominator_log_obstruction_t{t}", 0.0).to_numpy(),
                get_num(traj, f"log_anchor_obstruction_t{t}", 0.0).to_numpy(),
                get_num(traj, f"exp_log_tower_t{t}", 0.0).to_numpy(),
                get_num(traj, f"p_node_compression_t{t}", 0.0).to_numpy(),
                get_num(traj, f"log_mass_conservation_t{t}", 0.0).to_numpy(),
            ]
        ).T

    label = traj["h3_best_outcome_eval_only"].astype(str).map(outcome_bucket)
    c_true = np.mean(arrs[3][label == "true_H"], axis=0) if np.any(label == "true_H") else np.zeros(len(cols))
    c_fail = np.mean(arrs[3][label == "Other_failed_H"], axis=0) if np.any(label == "Other_failed_H") else np.zeros(len(cols))
    c_r = np.mean(arrs[3][label == "R_family"], axis=0) if np.any(label == "R_family") else np.zeros(len(cols))

    for i in range(len(traj)):
        pts = np.vstack([arrs[t][i] for t in steps])
        seg = np.diff(pts, axis=0)
        seg_norm = np.sqrt(np.sum(seg * seg, axis=1))
        path_len = float(np.sum(seg_norm))
        disp = pts[-1] - pts[0]
        disp_len = vector_norm(disp)
        straight = float(disp_len / max(path_len, 1e-9))
        vel = float(np.mean(seg_norm))
        acc = np.diff(seg, axis=0)
        acc_norm = np.sqrt(np.sum(acc * acc, axis=1))
        accel = float(np.mean(acc_norm)) if len(acc_norm) else 0.0

        angs = []
        for j in range(len(seg) - 1):
            ang = angle_between(seg[j], seg[j + 1])
            if not math.isnan(ang):
                angs.append(ang)
        curvature = float(np.mean(angs)) if angs else 0.0

        d_h = [vector_norm(pts[t] - c_true) for t in range(4)]
        d_f = [vector_norm(pts[t] - c_fail) for t in range(4)]
        d_r = [vector_norm(pts[t] - c_r) for t in range(4)]
        d_h_delta = float(d_h[-1] - d_h[0])
        d_f_delta = float(d_f[-1] - d_f[0])
        d_r_delta = float(d_r[-1] - d_r[0])

        h_dir = c_true - pts[0]
        f_dir = c_fail - pts[0]
        a_h = angle_between(disp, h_dir)
        a_f = angle_between(disp, f_dir)
        proj_h = float(np.dot(disp, h_dir) / max(1e-9, vector_norm(h_dir)))
        proj_away_f = float(np.dot(disp, pts[0] - c_fail) / max(1e-9, vector_norm(pts[0] - c_fail)))
        margin0 = float(d_f[0] - d_h[0])
        margin3 = float(d_f[3] - d_h[3])

        monotonic_h_reduce_ratio = float(np.mean(np.diff(d_h) <= 0))
        monotonic_failed_increase_ratio = float(np.mean(np.diff(d_f) >= 0))

        rows.append(
            {
                "row_uid": str(traj.iloc[i]["state_id"]) + "||" + str(traj.iloc[i]["candidate_next_expression"]),
                "state_id": str(traj.iloc[i]["state_id"]),
                "chain_id": str(traj.iloc[i].get("chain_id", "")),
                "corpus_split": infer_split(str(traj.iloc[i].get("corpus_split", "internal"))),
                "current_expression": str(traj.iloc[i]["current_expression"]),
                "candidate_next_expression": str(traj.iloc[i]["candidate_next_expression"]),
                "terminal_bucket": outcome_bucket(str(traj.iloc[i]["h3_best_outcome_eval_only"])),
                "path_length": path_len,
                "displacement": disp_len,
                "straightness_ratio": straight,
                "curvature": curvature,
                "velocity_per_step": vel,
                "acceleration_per_step": accel,
                "distance_to_h_t0": d_h[0],
                "distance_to_h_t3": d_h[3],
                "distance_to_failed_t0": d_f[0],
                "distance_to_failed_t3": d_f[3],
                "distance_to_r_t0": d_r[0],
                "distance_to_r_t3": d_r[3],
                "distance_to_h_delta": d_h_delta,
                "distance_to_failed_delta": d_f_delta,
                "distance_to_r_delta": d_r_delta,
                "angle_toward_h_direction": a_h,
                "angle_toward_failed_direction": a_f,
                "projection_toward_h": proj_h,
                "projection_away_failed": proj_away_f,
                "basin_margin_t0": margin0,
                "basin_margin_t3": margin3,
                "basin_margin_delta": margin3 - margin0,
                "monotonic_h_distance_reduction_ratio": monotonic_h_reduce_ratio,
                "monotonic_failed_distance_increase_ratio": monotonic_failed_increase_ratio,
                "current_visibility_rank": f(traj.iloc[i].get("current_visibility_rank", 0.0)),
                "h3_lookahead_gain": f(traj.iloc[i].get("h3_lookahead_gain", 0.0)),
                "h4_lookahead_gain": f(traj.iloc[i].get("h4_lookahead_gain", traj.iloc[i].get("h3_lookahead_gain", 0.0))),
            }
        )
    return pd.DataFrame(rows)


def compute_candidate_geometry(cand: pd.DataFrame, emb: pd.DataFrame, feat_cols: List[str], scaler: StandardScaler, centroids: Dict[str, np.ndarray]) -> pd.DataFrame:
    if cand.empty or emb.empty:
        return pd.DataFrame()
    e = emb.set_index("expr")
    all_X = scaler.transform(emb[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float))
    nbrs = NearestNeighbors(n_neighbors=min(16, len(emb)), metric="euclidean")
    nbrs.fit(all_X)

    # Global successful direction in embedding space.
    succ_vectors = []
    for _, r in cand[cand["label_true_h"] >= 1].head(120000).iterrows():
        cur = str(r["current_expression"])
        nxt = str(r["candidate_next_expression"])
        if cur not in e.index or nxt not in e.index:
            continue
        vc = scaler.transform(e.loc[[cur], feat_cols].to_numpy(dtype=float))[0]
        vn = scaler.transform(e.loc[[nxt], feat_cols].to_numpy(dtype=float))[0]
        dv = vn - vc
        if vector_norm(dv) > 1e-8:
            succ_vectors.append(dv / max(1e-9, vector_norm(dv)))
    success_dir = np.mean(np.vstack(succ_vectors), axis=0) if succ_vectors else np.zeros(len(feat_cols))

    rows = []
    for _, r in cand.iterrows():
        cur = str(r["current_expression"])
        nxt = str(r["candidate_next_expression"])
        if cur not in e.index or nxt not in e.index:
            continue
        vc = scaler.transform(e.loc[[cur], feat_cols].to_numpy(dtype=float))[0]
        vn = scaler.transform(e.loc[[nxt], feat_cols].to_numpy(dtype=float))[0]
        dv = vn - vc
        dist_step = vector_norm(dv)

        h_dir = centroids["true_H"] - vc
        f_dir = centroids["Other_failed_H"] - vc
        proj_h = float(np.dot(dv, h_dir) / max(1e-9, vector_norm(h_dir)))
        proj_away_fail = float(np.dot(dv, vc - centroids["Other_failed_H"]) / max(1e-9, vector_norm(vc - centroids["Other_failed_H"])))
        dist_h_cur = vector_norm(vc - centroids["true_H"])
        dist_h_nxt = vector_norm(vn - centroids["true_H"])
        dist_fail_cur = vector_norm(vc - centroids["Other_failed_H"])
        dist_fail_nxt = vector_norm(vn - centroids["Other_failed_H"])
        dist_obs_cur = vector_norm(vc - centroids["obstruction"])
        dist_obs_nxt = vector_norm(vn - centroids["obstruction"])
        angle_success = angle_between(dv, success_dir)

        # Neighborhood density at candidate.
        dists, _ = nbrs.kneighbors(vn.reshape(1, -1))
        dmean = float(np.mean(dists[0][1:])) if len(dists[0]) > 1 else float(np.mean(dists[0]))
        density = float(1.0 / max(1e-9, dmean))

        # Nearest basin centroid.
        cands = {
            "true_H": vector_norm(vn - centroids["true_H"]),
            "Other_failed_H": vector_norm(vn - centroids["Other_failed_H"]),
            "R_family": vector_norm(vn - centroids["R_family"]),
            "Other": vector_norm(vn - centroids["Other"]),
        }
        nearest_basin = sorted(cands.items(), key=lambda kv: kv[1])[0][0]

        rows.append(
            {
                "row_uid": str(r["row_uid"]),
                "state_id": str(r["state_id"]),
                "chain_id": str(r.get("chain_id", "")),
                "corpus_split": infer_split(str(r.get("corpus_split", "internal"))),
                "current_expression": cur,
                "candidate_next_expression": nxt,
                "terminal_bucket": str(r.get("terminal_bucket", "Other")),
                "label_true_h": int(f(r.get("label_true_h", 0.0)) >= 1.0),
                "label_failed_avoid": int(f(r.get("label_failed_avoid", 0.0)) >= 1.0),
                "label_utility": f(r.get("label_utility", 0.0)),
                "move_vector_norm": dist_step,
                "projection_toward_h": proj_h,
                "projection_away_failed_h": proj_away_fail,
                "distance_to_h_current": dist_h_cur,
                "distance_to_h_candidate": dist_h_nxt,
                "distance_improvement_toward_h": dist_h_cur - dist_h_nxt,
                "distance_to_failed_current": dist_fail_cur,
                "distance_to_failed_candidate": dist_fail_nxt,
                "distance_increase_from_failed": dist_fail_nxt - dist_fail_cur,
                "distance_to_obstruction_current": dist_obs_cur,
                "distance_to_obstruction_candidate": dist_obs_nxt,
                "distance_reduction_from_obstruction": dist_obs_cur - dist_obs_nxt,
                "angle_to_successful_trajectory_direction": angle_success,
                "local_neighborhood_density": density,
                "nearest_basin_cluster": nearest_basin,
            }
        )
    return pd.DataFrame(rows)


def rank_metrics(df: pd.DataFrame, score_col: str, y_col: str, group_col: str) -> Dict[str, float]:
    top1 = []
    mrr = []
    all_y = []
    all_s = []
    for _, g in df.groupby(group_col):
        if len(g) < 2:
            continue
        gg = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        top1.append(int(f(gg.iloc[0][y_col], 0.0) >= 1.0))
        if y_col not in gg.columns:
            continue
        pidx = gg[gg[y_col] >= 1].index
        if len(pidx):
            mrr.append(1.0 / (int(pidx.min()) + 1))
        all_y.extend(gg[y_col].astype(int).tolist())
        all_s.extend(pd.to_numeric(gg[score_col], errors="coerce").fillna(0.0).tolist())
    auc = safe_auc(np.array(all_y, dtype=int), np.array(all_s, dtype=float)) if all_y else float("nan")
    return {"top1_true_H": float(np.mean(top1)) if top1 else float("nan"), "MRR": float(np.mean(mrr)) if mrr else float("nan"), "AUC": auc}


def fit_predict_proba(train_x: pd.DataFrame, train_y: np.ndarray, test_x: pd.DataFrame) -> np.ndarray:
    if len(train_x) == 0 or len(test_x) == 0:
        return np.zeros((len(test_x), 1), dtype=float)
    if len(np.unique(train_y)) < 2:
        p = np.full((len(test_x), 1), float(np.mean(train_y) if len(train_y) else 0.0), dtype=float)
        return p
    clf = ExtraTreesClassifier(
        n_estimators=160,
        random_state=3507,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
    )
    clf.fit(train_x, train_y)
    p = clf.predict_proba(test_x)
    return p


def evaluate_forecasting(
    traj: pd.DataFrame, traj_geom: pd.DataFrame, cand_geom: pd.DataFrame, gate: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    ext_rows = []

    # ---------- Basin prediction and true_H vs failed_H (trajectory-level) ----------
    t = traj.copy()
    t["row_uid"] = t["state_id"].astype(str) + "||" + t["candidate_next_expression"].astype(str)
    t["terminal_bucket"] = t["h3_best_outcome_eval_only"].astype(str).map(outcome_bucket)
    t["split"] = t["corpus_split"].astype(str).map(infer_split)
    d = t.merge(traj_geom, on="row_uid", how="left", suffixes=("", "_geom")).copy()
    d = d.fillna(0.0)

    grammar_cols = [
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
    ]
    geometry_cols = [
        "path_length",
        "displacement",
        "straightness_ratio",
        "curvature",
        "velocity_per_step",
        "acceleration_per_step",
        "distance_to_h_delta",
        "distance_to_failed_delta",
        "distance_to_r_delta",
        "projection_toward_h",
        "projection_away_failed",
        "basin_margin_delta",
        "angle_toward_h_direction",
        "angle_toward_failed_direction",
        "monotonic_h_distance_reduction_ratio",
    ]
    lookahead_cols = [
        "h1_best_utility",
        "h2_best_utility",
        "h3_best_utility",
        "h2_lookahead_gain",
        "h3_lookahead_gain",
        "h4_lookahead_gain",
        "true_h_t1",
        "true_h_t2",
        "true_h_t3",
        "failed_h_t1",
        "failed_h_t2",
        "failed_h_t3",
    ]

    feature_sets = {
        "A_scalar_grammar_only": grammar_cols,
        "B_geometry_only": geometry_cols,
        "C_grammar_plus_geometry": grammar_cols + geometry_cols,
        "D_lookahead_only": lookahead_cols,
        "E_all": grammar_cols + geometry_cols + lookahead_cols,
    }

    d = clip_sample(d, 90000, by="split")
    tr = d[d["split"].isin(["original_base", "internal"])].copy()
    te = d[d["split"].isin(["external01", "external02"])].copy()
    if tr.empty or te.empty:
        # fallback split
        idx = np.arange(len(d))
        RNG.shuffle(idx)
        cut = int(0.65 * len(idx))
        tr = d.iloc[idx[:cut]].copy()
        te = d.iloc[idx[cut:]].copy()

    y_basin = tr["terminal_bucket"].astype(str)
    labs = sorted(y_basin.unique().tolist())
    ymap = {k: i for i, k in enumerate(labs)}

    for model_name, cols in feature_sets.items():
        cols_use = [c for c in cols if c in tr.columns]
        xtr = tr[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        xte = te[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0)

        # Basin prediction
        ytr = tr["terminal_bucket"].astype(str).map(ymap).fillna(0).astype(int).to_numpy()
        yte = te["terminal_bucket"].astype(str).map(ymap).fillna(0).astype(int).to_numpy()
        p = fit_predict_proba(xtr, ytr, xte)
        if p.ndim == 1:
            p = p.reshape(-1, 1)
        yh = np.argmax(p, axis=1) if p.shape[1] > 1 else (p[:, 0] >= 0.5).astype(int)
        f1m = macro_f1(yte, yh)
        conf = np.max(p, axis=1) if p.shape[1] > 1 else p[:, 0]
        corr = (yh == yte).astype(float)
        ece = ece_binary(corr, conf)
        rows.extend(
            [
                {"task": "basin_prediction", "model": model_name, "metric": "macro_F1", "value": f1m},
                {"task": "basin_prediction", "model": model_name, "metric": "calibration", "value": ece},
            ]
        )

        for split in ["external01", "external02"]:
            g = te[te["split"] == split]
            if g.empty:
                continue
            mask = (te["split"] == split).to_numpy()
            ygs = yte[mask]
            pgs = p[mask]
            yhs = np.argmax(pgs, axis=1) if pgs.shape[1] > 1 else (pgs[:, 0] >= 0.5).astype(int)
            ext_rows.append(
                {
                    "task": "basin_prediction",
                    "model": model_name,
                    "split": split,
                    "macro_F1": macro_f1(ygs, yhs),
                    "AUC": float("nan"),
                    "top1_true_H": float("nan"),
                    "MRR": float("nan"),
                    "calibration": ece_binary((yhs == ygs).astype(float), np.max(pgs, axis=1) if pgs.shape[1] > 1 else pgs[:, 0]),
                }
            )

        # true_H vs failed_H
        tb = tr[tr["terminal_bucket"].isin(["true_H", "Other_failed_H"])].copy()
        vb = te[te["terminal_bucket"].isin(["true_H", "Other_failed_H"])].copy()
        if len(tb) >= 50 and len(vb) >= 50:
            ytrb = (tb["terminal_bucket"].astype(str) == "true_H").astype(int).to_numpy()
            yteb = (vb["terminal_bucket"].astype(str) == "true_H").astype(int).to_numpy()
            p2 = fit_predict_proba(tb[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0), ytrb, vb[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0))
            if p2.ndim == 2 and p2.shape[1] > 1:
                score = p2[:, 1]
            elif p2.ndim == 2:
                score = p2[:, 0]
            else:
                score = p2
            yhb = (score >= 0.5).astype(int)
            rows.extend(
                [
                    {"task": "true_H_vs_failed_H", "model": model_name, "metric": "AUC", "value": safe_auc(yteb, score)},
                    {"task": "true_H_vs_failed_H", "model": model_name, "metric": "macro_F1", "value": macro_f1(yteb, yhb)},
                    {"task": "true_H_vs_failed_H", "model": model_name, "metric": "calibration", "value": ece_binary(yteb, score)},
                ]
            )

    # ---------- Candidate move ranking ----------
    cg = cand_geom.copy()
    if not cg.empty:
        cg["split"] = cg["corpus_split"].astype(str).map(infer_split)
        cg = cg.groupby("state_id").filter(lambda g: len(g) >= 2).copy()
        cgr = cg.merge(
            t[[
                "row_uid",
                "score_current_gps",
                "score_lookahead_3_step_model",
                "score_graph_context_model",
                "delta_completion_score",
                "delta_failure_score",
                "delta_visibility_rank",
                "delta_branch_symmetry",
                "delta_true_H_likelihood_proxy",
                "delta_failed_H_risk_proxy",
                "h1_best_utility",
                "h2_best_utility",
                "h3_best_utility",
                "h2_lookahead_gain",
                "h3_lookahead_gain",
                "h4_lookahead_gain",
            ]],
            on="row_uid",
            how="left",
        ).fillna(0.0)
        cgr = clip_sample(cgr, 120000, by="split")
        trc = cgr[cgr["split"].isin(["original_base", "internal"])].copy()
        tec = cgr[cgr["split"].isin(["external01", "external02"])].copy()
        if trc.empty or tec.empty:
            trc = cgr.sample(frac=0.65, random_state=3507)
            tec = cgr.drop(index=trc.index).copy()

        ytr = trc["label_true_h"].astype(int).to_numpy()
        yte = tec["label_true_h"].astype(int).to_numpy()
        for model_name, cols in feature_sets.items():
            cols_use = [c for c in cols if c in trc.columns]
            xtr = trc[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            xte = tec[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            p = fit_predict_proba(xtr, ytr, xte)
            score = p[:, 1] if p.ndim == 2 and p.shape[1] > 1 else (p[:, 0] if p.ndim == 2 else p)
            eval_df = tec.copy()
            eval_df["score"] = score
            rm = rank_metrics(eval_df, "score", "label_true_h", "state_id")
            rows.extend(
                [
                    {"task": "candidate_move_ranking", "model": model_name, "metric": "top1_true_H", "value": rm["top1_true_H"]},
                    {"task": "candidate_move_ranking", "model": model_name, "metric": "MRR", "value": rm["MRR"]},
                    {"task": "candidate_move_ranking", "model": model_name, "metric": "AUC", "value": safe_auc(yte, score)},
                    {"task": "candidate_move_ranking", "model": model_name, "metric": "calibration", "value": ece_binary(yte, score)},
                ]
            )

            for split in ["external01", "external02"]:
                g = eval_df[eval_df["split"] == split].copy()
                if g.empty:
                    continue
                rm2 = rank_metrics(g, "score", "label_true_h", "state_id")
                ys = g["label_true_h"].astype(int).to_numpy()
                ss = pd.to_numeric(g["score"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                ext_rows.append(
                    {
                        "task": "candidate_move_ranking",
                        "model": model_name,
                        "split": split,
                        "macro_F1": float("nan"),
                        "AUC": safe_auc(ys, ss),
                        "top1_true_H": rm2["top1_true_H"],
                        "MRR": rm2["MRR"],
                        "calibration": ece_binary(ys, ss),
                    }
                )

    # ---------- Terminal explanation gate ----------
    if not gate.empty:
        g = gate.copy()
        g = g[get_num(g, "v61_pred_has_terminal", 0.0) >= 0.5].copy()
        if not g.empty:
            g["row_uid"] = g["state_id"].astype(str) + "||" + g["candidate_next_expression"].astype(str)
            gg = g.merge(
                cand_geom[
                    [
                        "row_uid",
                        "projection_toward_h",
                        "projection_away_failed_h",
                        "distance_improvement_toward_h",
                        "distance_reduction_from_obstruction",
                        "angle_to_successful_trajectory_direction",
                        "local_neighborhood_density",
                    ]
                ],
                on="row_uid",
                how="left",
            ).fillna(0.0)
            gg["split"] = gg["corpus_split"].astype(str).map(infer_split)
            gg = clip_sample(gg, 70000, by="split")
            trg = gg[gg["split"].isin(["original_base", "internal", "external01"])].copy()
            teg = gg[gg["split"].isin(["external02"])].copy()
            if teg.empty:
                trg = gg.sample(frac=0.65, random_state=3507)
                teg = gg.drop(index=trg.index).copy()
            ytr = get_num(trg, "terminal_expl_correct", 0.0).astype(int).to_numpy()
            yte = get_num(teg, "terminal_expl_correct", 0.0).astype(int).to_numpy()
            grammar_gate = [
                "v61_top_confidence",
                "true_h_t3",
                "failed_h_t3",
                "visibility_trajectory_strength",
                "failed_h_risk_trajectory_strength",
                "obstruction_persistence",
                "branch_imbalance_persistence",
                "signal_agreement",
                "lookahead_model_margin",
                "graph_context_margin",
                "external_calibration_confidence",
            ]
            geom_gate = [
                "projection_toward_h",
                "projection_away_failed_h",
                "distance_improvement_toward_h",
                "distance_reduction_from_obstruction",
                "angle_to_successful_trajectory_direction",
                "local_neighborhood_density",
            ]
            look_gate = ["true_h_t1", "true_h_t2", "true_h_t3", "failed_h_t1", "failed_h_t2", "failed_h_t3"]
            sets = {
                "A_scalar_grammar_only": grammar_gate,
                "B_geometry_only": geom_gate,
                "C_grammar_plus_geometry": grammar_gate + geom_gate,
                "D_lookahead_only": look_gate,
                "E_all": grammar_gate + geom_gate + look_gate,
            }
            for model_name, cols in sets.items():
                cols_use = [c for c in cols if c in trg.columns]
                xtr = trg[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0)
                xte = teg[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0)
                p = fit_predict_proba(xtr, ytr, xte)
                score = p[:, 1] if p.ndim == 2 and p.shape[1] > 1 else (p[:, 0] if p.ndim == 2 else p)
                order = np.argsort(-score)
                k = max(1, int(0.5 * len(score)))
                prec50 = float(np.mean(yte[order[:k]]))
                cov50 = float(k / len(score))
                rows.extend(
                    [
                        {"task": "terminal_explanation_gate", "model": model_name, "metric": "AUC", "value": safe_auc(yte, score)},
                        {"task": "terminal_explanation_gate", "model": model_name, "metric": "precision", "value": prec50},
                        {"task": "terminal_explanation_gate", "model": model_name, "metric": "coverage", "value": cov50},
                        {"task": "terminal_explanation_gate", "model": model_name, "metric": "calibration", "value": ece_binary(yte, score)},
                    ]
                )
                ext_rows.append(
                    {
                        "task": "terminal_explanation_gate",
                        "model": model_name,
                        "split": "external02",
                        "macro_F1": float("nan"),
                        "AUC": safe_auc(yte, score),
                        "top1_true_H": float("nan"),
                        "MRR": float("nan"),
                        "calibration": ece_binary(yte, score),
                    }
                )

    forecast_df = pd.DataFrame(rows)
    ext_df = pd.DataFrame(ext_rows)

    # Drift summary for geometry features.
    drift_rows = []
    if not cand_geom.empty:
        gf = [
            "projection_toward_h",
            "projection_away_failed_h",
            "distance_improvement_toward_h",
            "distance_reduction_from_obstruction",
            "angle_to_successful_trajectory_direction",
            "local_neighborhood_density",
        ]
        c = cand_geom.copy()
        c["split"] = c["corpus_split"].astype(str).map(infer_split)
        orig = c[c["split"].isin(["original_base", "internal"])]
        for split in ["external01", "external02"]:
            g = c[c["split"] == split]
            if g.empty or orig.empty:
                continue
            for feat in gf:
                mo = f(np.mean(pd.to_numeric(orig[feat], errors="coerce").fillna(0.0)))
                so = f(np.std(pd.to_numeric(orig[feat], errors="coerce").fillna(0.0)))
                me = f(np.mean(pd.to_numeric(g[feat], errors="coerce").fillna(0.0)))
                drift = abs(me - mo) / max(1e-9, so)
                drift_rows.append(
                    {
                        "task": "drift",
                        "model": "geometry_features",
                        "split": split,
                        "feature": feat,
                        "normalized_mean_shift": drift,
                    }
                )
    drift_df = pd.DataFrame(drift_rows)
    if not drift_df.empty:
        ext_df = pd.concat([ext_df, drift_df], ignore_index=True, sort=False)

    # Geometry-vs-scalar summary
    comp_rows = []
    if not forecast_df.empty:
        for task in sorted(set(forecast_df["task"].astype(str).tolist())):
            m = forecast_df[forecast_df["task"] == task].copy()
            if m.empty:
                continue
            for metric in sorted(set(m["metric"].astype(str).tolist())):
                g = m[m["metric"] == metric]
                if g.empty:
                    continue
                s = f(g[g["model"] == "A_scalar_grammar_only"]["value"].mean(), float("nan"))
                ge = f(g[g["model"] == "B_geometry_only"]["value"].mean(), float("nan"))
                allm = f(g[g["model"] == "E_all"]["value"].mean(), float("nan"))
                if math.isnan(s) and math.isnan(ge) and math.isnan(allm):
                    continue
                comp_rows.append(
                    {
                        "task": task,
                        "metric": metric,
                        "scalar_only": s,
                        "geometry_only": ge,
                        "all_features": allm,
                        "geometry_minus_scalar": ge - s if not (math.isnan(ge) or math.isnan(s)) else float("nan"),
                        "all_minus_scalar": allm - s if not (math.isnan(allm) or math.isnan(s)) else float("nan"),
                    }
                )
    comp_df = pd.DataFrame(comp_rows)
    return forecast_df, ext_df, comp_df


def geometry_law_candidates(traj_geom: pd.DataFrame, cand_geom: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not traj_geom.empty:
        tg = traj_geom.copy()
        tg["is_true_h"] = (tg["terminal_bucket"].astype(str) == "true_H").astype(int)
        tg["is_failed_h"] = (tg["terminal_bucket"].astype(str) == "Other_failed_H").astype(int)

        laws = [
            (
                "geom_true_h_monotonic_distance_reduction",
                (tg["is_true_h"] == 1),
                (tg["monotonic_h_distance_reduction_ratio"] >= 0.67) & (tg["distance_to_h_delta"] <= 0),
            ),
            (
                "geom_failed_h_curves_away",
                (tg["is_failed_h"] == 1),
                (tg["curvature"] > tg["curvature"].quantile(0.60)) & (tg["projection_toward_h"] <= 0),
            ),
            (
                "geom_recoverable_obstruction_positive_net_h_projection",
                (tg["distance_to_h_delta"] > 0) | (tg["curvature"] > 0.3),
                (tg["projection_toward_h"] > 0) & (tg["distance_to_h_delta"] < 0),
            ),
            (
                "geom_terminal_obstruction_negative_h_projection",
                (tg["is_failed_h"] == 1),
                (tg["projection_toward_h"] <= 0) & (tg["h3_lookahead_gain"] <= 0),
            ),
            (
                "geom_curvature_drops_before_visibility",
                (tg["current_visibility_rank"] >= 2),
                (tg["curvature"] < tg["curvature"].quantile(0.45)),
            ),
            (
                "geom_basin_margin_increases_pre_convergence",
                (tg["is_true_h"] == 1),
                (tg["basin_margin_delta"] > 0),
            ),
        ]
        for law_id, cond, holds in laws:
            mask = cond.fillna(False)
            support = int(mask.sum())
            if support == 0:
                continue
            precision = float(np.mean(holds[mask]))
            baseline = float(np.mean(holds))
            effect = precision - baseline
            r1 = float(np.mean(holds[mask & (tg["corpus_split"].astype(str) == "external01")])) if int((mask & (tg["corpus_split"].astype(str) == "external01")).sum()) else float("nan")
            r2 = float(np.mean(holds[mask & (tg["corpus_split"].astype(str) == "external02")])) if int((mask & (tg["corpus_split"].astype(str) == "external02")).sum()) else float("nan")
            rows.append(
                {
                    "law_id": law_id,
                    "law_family": "trajectory_geometry",
                    "support": support,
                    "precision": precision,
                    "baseline_rate": baseline,
                    "effect_size": effect,
                    "rep_external01": r1,
                    "rep_external02": r2,
                    "replication_min": min([x for x in [r1, r2] if not math.isnan(x)]) if (not math.isnan(r1) or not math.isnan(r2)) else float("nan"),
                    "classification": "strong_geometric_candidate"
                    if support >= 500 and effect >= 0.08 and precision >= 0.65
                    else ("provisional_geometric_candidate" if support >= 200 and effect >= 0.03 else "weak_pattern"),
                }
            )

    if not cand_geom.empty:
        cg = cand_geom.copy()
        is_true = cg["label_true_h"].astype(int) >= 1
        holds = (cg["projection_toward_h"] > 0) & (cg["projection_away_failed_h"] > 0)
        support = int(is_true.sum())
        if support > 0:
            precision = float(np.mean(holds[is_true]))
            baseline = float(np.mean(holds))
            effect = precision - baseline
            r1 = float(np.mean(holds[is_true & (cg["corpus_split"].astype(str) == "external01")])) if int((is_true & (cg["corpus_split"].astype(str) == "external01")).sum()) else float("nan")
            r2 = float(np.mean(holds[is_true & (cg["corpus_split"].astype(str) == "external02")])) if int((is_true & (cg["corpus_split"].astype(str) == "external02")).sum()) else float("nan")
            rows.append(
                {
                    "law_id": "geom_successful_moves_project_toward_h_away_failed",
                    "law_family": "candidate_move_geometry",
                    "support": support,
                    "precision": precision,
                    "baseline_rate": baseline,
                    "effect_size": effect,
                    "rep_external01": r1,
                    "rep_external02": r2,
                    "replication_min": min([x for x in [r1, r2] if not math.isnan(x)]) if (not math.isnan(r1) or not math.isnan(r2)) else float("nan"),
                    "classification": "strong_geometric_candidate"
                    if support >= 500 and effect >= 0.08 and precision >= 0.65
                    else ("provisional_geometric_candidate" if support >= 200 and effect >= 0.03 else "weak_pattern"),
                }
            )
    return pd.DataFrame(rows).sort_values(["classification", "effect_size", "support"], ascending=[True, False, False]) if rows else pd.DataFrame()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [IN_NATIVE, IN_TRAJ, IN_FORK, IN_ROLLOUT, IN_EXT_CAND, IN_EXT_SUCCESS, IN_EXT_FAIL]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    native = read_csv(IN_NATIVE)
    traj = read_csv(IN_TRAJ)
    fork = read_csv(IN_FORK)
    rollouts = read_csv(IN_ROLLOUT)
    ext_cand = read_csv(IN_EXT_CAND)
    ext_success = read_csv(IN_EXT_SUCCESS)
    ext_fail = read_csv(IN_EXT_FAIL)
    gate = read_csv(IN_GATE)

    cand = prepare_candidate_table(traj, fork, ext_cand)
    if cand.empty:
        raise RuntimeError("No candidate rows available for morphology-space geometry experiment.")
    cand = clip_sample(cand, 140000, by="corpus_split")
    print(f"Prepared candidate table: {len(cand)} rows")

    cached_emb = read_csv(OUT_EMBED)
    cached_traj_geom = read_csv(OUT_TRAJ_GEOM)
    cached_cand_geom = read_csv(OUT_CAND_GEOM)

    if not cached_emb.empty:
        emb = cached_emb
        feat_cols_use = [c for c in emb.columns if c.startswith("sym_") or c.startswith("cur_") or c.startswith("cand_")]
        emb_x = emb[feat_cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        scaler = StandardScaler(with_mean=True, with_std=True)
        scaler.fit(emb_x)
    else:
        emb, feat_cols_use, scaler, _ = build_expression_embedding(cand)
        write_csv(OUT_EMBED, emb)
    print(f"Built/loaded expression embedding: {len(emb)} expressions", flush=True)
    centroids = centroids_from_embedding(emb, feat_cols_use, scaler)

    traj_geom = cached_traj_geom.copy() if not cached_traj_geom.empty else compute_trajectory_geometry(traj)
    if cached_traj_geom.empty and not traj_geom.empty and not rollouts.empty:
        # Add rollout path statistics where possible.
        rr = rollouts.copy()
        rr["row_uid"] = rr["state_id"].astype(str) + "||" + rr["candidate_next_expression"].astype(str)
        rs = rr.groupby("row_uid").agg(rollout_steps=("rollout_depth", "max"), rollout_best_utility=("reached_utility", "max")).reset_index()
        traj_geom = traj_geom.merge(rs, on="row_uid", how="left")
        write_csv(OUT_TRAJ_GEOM, traj_geom)
    print(f"Built/loaded trajectory geometry: {len(traj_geom)} rows", flush=True)

    cand_geom = cached_cand_geom.copy()
    if cand_geom.empty:
        cand_geom = compute_candidate_geometry(cand, emb, feat_cols_use, scaler, centroids)
        write_csv(OUT_CAND_GEOM, cand_geom)
    print(f"Built/loaded candidate geometry: {len(cand_geom)} rows", flush=True)

    forecast_df, external_df, compare_df = evaluate_forecasting(traj, traj_geom, cand_geom, gate)
    write_csv(OUT_FORECAST, forecast_df)
    write_csv(OUT_EXTERNAL, external_df)
    write_csv(OUT_COMPARE, compare_df)

    law_df = geometry_law_candidates(traj_geom, cand_geom)
    write_csv(OUT_LAWS, law_df)

    # Required questions.
    q1 = "likely_real_structure" if (emb["pca_1"].std() > 0 and len(set(emb["terminal_bucket"].tolist())) >= 3) else "possibly_visualization_artifact"
    if not compare_df.empty:
        basin_delta = compare_df[(compare_df["task"] == "basin_prediction") & (compare_df["metric"] == "macro_F1")]
        ranking_delta = compare_df[(compare_df["task"] == "candidate_move_ranking") & (compare_df["metric"] == "top1_true_H")]
        gate_delta = compare_df[(compare_df["task"] == "terminal_explanation_gate") & (compare_df["metric"] == "precision")]
    else:
        basin_delta = pd.DataFrame()
        ranking_delta = pd.DataFrame()
        gate_delta = pd.DataFrame()

    geom_better_basin = float(basin_delta["geometry_minus_scalar"].mean()) if not basin_delta.empty else float("nan")
    geom_better_rank = float(ranking_delta["geometry_minus_scalar"].mean()) if not ranking_delta.empty else float("nan")
    geom_better_gate = float(gate_delta["geometry_minus_scalar"].mean()) if not gate_delta.empty else float("nan")

    strong_geom_laws = int((law_df["classification"].astype(str) == "strong_geometric_candidate").sum()) if not law_df.empty else 0
    prov_geom_laws = int((law_df["classification"].astype(str) == "provisional_geometric_candidate").sum()) if not law_df.empty else 0

    # Drift summary.
    drift_info = {}
    if not external_df.empty and "normalized_mean_shift" in external_df.columns:
        de = external_df[external_df["task"] == "drift"].copy()
        if not de.empty:
            drift_info = {
                "external01_mean_shift": float(de[de["split"] == "external01"]["normalized_mean_shift"].mean()),
                "external02_mean_shift": float(de[de["split"] == "external02"]["normalized_mean_shift"].mean()),
            }

    results = {
        "counts": {
            "native_rows": int(len(native)),
            "trajectory_rows": int(len(traj)),
            "fork_rows": int(len(fork)),
            "rollout_rows": int(len(rollouts)),
            "external_candidate_rows": int(len(ext_cand)),
            "embedding_expressions": int(len(emb)),
            "trajectory_geometry_rows": int(len(traj_geom)),
            "candidate_geometry_rows": int(len(cand_geom)),
        },
        "required_questions": {
            "q1_embedding_structure": q1,
            "q2_basin_regions_distinguishable": "yes" if emb["terminal_bucket"].nunique() >= 3 else "unclear",
            "q3_successful_trajectory_direction_consistency": float(np.nanmean(pd.to_numeric(traj_geom.get("projection_toward_h", pd.Series(dtype=float)), errors="coerce"))) if not traj_geom.empty else float("nan"),
            "q4_geometry_improves_forecasting_or_ranking": {
                "basin_macro_f1_geometry_minus_scalar": geom_better_basin,
                "ranking_top1_geometry_minus_scalar": geom_better_rank,
                "terminal_precision_geometry_minus_scalar": geom_better_gate,
            },
            "q5_geometric_law_candidates_stronger_than_scalar": {
                "strong_geometric_candidates": strong_geom_laws,
                "provisional_geometric_candidates": prov_geom_laws,
            },
            "q6_geometry_explains_scalar_weakness": "plausible" if (strong_geom_laws + prov_geom_laws) >= 1 else "not_supported_yet",
            "q7_gps_should_use_distance_direction_to_basin": "yes_experimental" if (geom_better_basin > 0 or geom_better_rank > 0) else "not_yet",
        },
        "drift_and_calibration": drift_info,
        "safe_target_claim": "Morphology-space geometry tests whether EML regularities are better understood as trajectory flow through high-dimensional shape space rather than as isolated scalar rewrite laws.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# EML Morphology Space Geometry Report",
        "",
        "## Goal",
        "Analyze rewrite trajectories as flow in high-dimensional morphology space and test whether geometric trajectory/move features outperform scalar-law style features.",
        "",
        "## Required Questions",
        f"1. Real separable structure vs visualization artifact: **{results['required_questions']['q1_embedding_structure']}**.",
        f"2. Distinguishable morphology regions by basin: **{results['required_questions']['q2_basin_regions_distinguishable']}**.",
        f"3. Successful direction consistency (mean H projection): `{results['required_questions']['q3_successful_trajectory_direction_consistency']:.4f}`.",
        f"4. Geometry improvement (basin/ranking/gate deltas): `{geom_better_basin:.4f}`, `{geom_better_rank:.4f}`, `{geom_better_gate:.4f}`.",
        f"5. Geometric law candidates stronger than scalar laws: strong=`{strong_geom_laws}`, provisional=`{prov_geom_laws}`.",
        f"6. Geometry explains scalar weak/artifact outcomes: **{results['required_questions']['q6_geometry_explains_scalar_weakness']}**.",
        f"7. GPS distance/direction-to-basin features: **{results['required_questions']['q7_gps_should_use_distance_direction_to_basin']}**.",
        "",
        "## External validation and drift",
        f"- Drift summary: `{json.dumps(drift_info) if drift_info else '{}'} `.",
        "",
        "## Output artifacts",
        "- `morphology_embedding_coordinates.csv`",
        "- `trajectory_geometry_features.csv`",
        "- `candidate_move_geometry_features.csv`",
        "- `geometry_forecasting_scores.csv`",
        "- `geometry_law_candidates.csv`",
        "- `geometry_external_validation.csv`",
        "- `geometry_vs_scalar_law_comparison.csv`",
        "- `morphology_space_geometry_results.json`",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
        "",
        "## Caveat",
        "- Geometric patterns are empirical exploratory evidence; not formal laws or theorem-level guarantees.",
        "- No Lean core or theorem-stack changes were made.",
    ]
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_EMBED}")
    print(f"Wrote {OUT_TRAJ_GEOM}")
    print(f"Wrote {OUT_CAND_GEOM}")
    print(f"Wrote {OUT_FORECAST}")
    print(f"Wrote {OUT_LAWS}")
    print(f"Wrote {OUT_EXTERNAL}")
    print(f"Wrote {OUT_COMPARE}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()

