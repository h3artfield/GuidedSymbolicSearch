import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


IN_DIR = Path("phase3_outputs") / "morphology_space_geometry"
IN_LAWS = IN_DIR / "geometry_law_candidates.csv"
IN_TRAJ_GEOM = IN_DIR / "trajectory_geometry_features.csv"
IN_CAND_GEOM = IN_DIR / "candidate_move_geometry_features.csv"
IN_EXTERNAL = IN_DIR / "geometry_external_validation.csv"
IN_COMPARE = IN_DIR / "geometry_vs_scalar_law_comparison.csv"
IN_CENTROIDS = IN_DIR / "basin_centroids.csv"
IN_FLOW = IN_DIR / "trajectory_flow_vectors.csv"

IN_TRAJ_MOTIF = Path("phase3_outputs") / "lookahead_trajectory_motif_mining" / "trajectory_motif_features.csv"
IN_FORK = Path("phase3_outputs") / "controlled_fork_dataset" / "fork_move_feature_table.csv"
IN_GATE = Path("phase3_outputs") / "terminal_explanation_precision_gate" / "terminal_explanation_gate_features.csv"

OUT_DIR = Path("phase3_outputs") / "geometric_law_candidate_deep_dive"
OUT_SUMMARY = OUT_DIR / "geometric_candidate_summary.csv"
OUT_STRESS = OUT_DIR / "geometric_candidate_stress_tests.csv"
OUT_ROBUST = OUT_DIR / "embedding_robustness_tests.csv"
OUT_FORECAST = OUT_DIR / "geometric_candidate_forecasting_contribution.csv"
OUT_FAIL = OUT_DIR / "geometric_candidate_failure_modes.csv"
OUT_JSON = OUT_DIR / "geometric_law_candidate_deep_dive_results.json"
OUT_REPORT = OUT_DIR / "EML_GEOMETRIC_LAW_CANDIDATE_DEEP_DIVE_REPORT.md"
OUT_LAW_MD = OUT_DIR / "EML_GEOMETRIC_CANDIDATE_REWRITE_LAWS.md"


RNG = np.random.default_rng(4511)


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


def infer_split(v: str) -> str:
    s = str(v or "")
    if s in {"original_base", "external01", "external02", "internal"}:
        return s
    if "external01" in s:
        return "external01"
    if "external02" in s:
        return "external02"
    return "internal"


def outcome_bucket(v: str) -> str:
    s = str(v or "")
    if s == "true_H":
        return "true_H"
    if s == "Other_failed_H":
        return "Other_failed_H"
    if s in {"R_family", "R1"}:
        return "R_family"
    return "Other"


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y, score))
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


def col_series(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series([default] * len(df), index=df.index, dtype=float)
    obj = df.loc[:, col]
    if isinstance(obj, pd.DataFrame):
        s = obj.iloc[:, 0]
    else:
        s = obj
    return pd.to_numeric(s, errors="coerce").fillna(default)


def fit_prob(train_x: pd.DataFrame, train_y: np.ndarray, test_x: pd.DataFrame) -> np.ndarray:
    if len(train_x) == 0 or len(test_x) == 0:
        return np.zeros(len(test_x), dtype=float)
    if len(np.unique(train_y)) < 2:
        return np.full(len(test_x), float(np.mean(train_y) if len(train_y) else 0.0), dtype=float)
    clf = ExtraTreesClassifier(
        n_estimators=180,
        random_state=4511,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
    )
    clf.fit(train_x, train_y)
    p = clf.predict_proba(test_x)
    if p.ndim == 2 and p.shape[1] > 1:
        return p[:, 1]
    if p.ndim == 2:
        return p[:, 0]
    return p


def top1_metric(df: pd.DataFrame, score_col: str, label_col: str, group_col: str) -> float:
    vals = []
    for _, g in df.groupby(group_col):
        if len(g) < 2:
            continue
        top = g.sort_values(score_col, ascending=False).iloc[0]
        vals.append(int(f(top.get(label_col, 0.0), 0.0) >= 1.0))
    return float(np.mean(vals)) if vals else float("nan")


def mrr_metric(df: pd.DataFrame, score_col: str, label_col: str, group_col: str) -> float:
    vals = []
    for _, g in df.groupby(group_col):
        if len(g) < 2:
            continue
        gg = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        pos = gg[gg[label_col] >= 1].index
        if len(pos):
            vals.append(1.0 / (int(pos.min()) + 1))
    return float(np.mean(vals)) if vals else float("nan")


def permutation_zscore(y: np.ndarray, holds: np.ndarray, n_perm: int = 60) -> float:
    if len(y) == 0 or len(holds) == 0:
        return float("nan")
    if int(np.sum(holds)) == 0:
        return float("nan")
    observed = float(np.mean(y[holds]))
    vals = []
    for _ in range(n_perm):
        yp = RNG.permutation(y)
        vals.append(float(np.mean(yp[holds])))
    mu = float(np.mean(vals))
    sd = float(np.std(vals) + 1e-9)
    return float((observed - mu) / sd)


def candidate_definitions() -> Dict[str, Dict[str, str]]:
    return {
        "geom_basin_margin_increases_pre_convergence": {
            "law_tag": "G1",
            "plain_english": "Successful H trajectories tend to increase failed-vs-H basin margin as they approach terminal convergence.",
            "condition_text": "No explicit precondition beyond trajectory observation window.",
            "quantity_text": "basin_margin_delta = (distance_to_failed - distance_to_H)_t3 - (distance_to_failed - distance_to_H)_t0",
            "holds_logic": "basin_margin_delta > 0",
            "target_text": "terminal_bucket == true_H",
            "difficulty": "medium",
        },
        "geom_true_h_monotonic_distance_reduction": {
            "law_tag": "G2",
            "plain_english": "Trajectories that end in true_H usually show mostly monotonic decrease in distance to H centroid over short horizon.",
            "condition_text": "No explicit precondition beyond trajectory observation window.",
            "quantity_text": "monotonic_h_distance_reduction_ratio with net distance_to_h_delta <= 0",
            "holds_logic": "monotonic_h_distance_reduction_ratio >= 0.67 and distance_to_h_delta <= 0",
            "target_text": "terminal_bucket == true_H",
            "difficulty": "medium-high",
        },
    }


def apply_candidate_rule(df: pd.DataFrame, law_id: str) -> np.ndarray:
    if law_id == "geom_basin_margin_increases_pre_convergence":
        return (pd.to_numeric(df["basin_margin_delta"], errors="coerce").fillna(0.0).to_numpy() > 0)
    if law_id == "geom_true_h_monotonic_distance_reduction":
        a = pd.to_numeric(df["monotonic_h_distance_reduction_ratio"], errors="coerce").fillna(0.0).to_numpy()
        b = pd.to_numeric(df["distance_to_h_delta"], errors="coerce").fillna(0.0).to_numpy()
        return (a >= 0.67) & (b <= 0.0)
    return np.zeros(len(df), dtype=bool)


def stress_subsets(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    out = {}
    split = df["corpus_split"].astype(str).map(infer_split)
    out["original_internal"] = split.isin(["original_base", "internal"]).to_numpy()
    out["external01"] = (split == "external01").to_numpy()
    out["external02"] = (split == "external02").to_numpy()
    out["controlled_fork"] = (pd.to_numeric(df.get("is_controlled_fork", 0.0), errors="coerce").fillna(0.0) >= 1.0).to_numpy()
    out["high_failed_h_risk"] = (pd.to_numeric(df.get("failed_h_t1", 0.0), errors="coerce").fillna(0.0) >= 0.70).to_numpy() | (
        pd.to_numeric(df.get("failed_h_t3", 0.0), errors="coerce").fillna(0.0) >= 0.70
    ).to_numpy()
    out["recoverable_obstruction"] = (pd.to_numeric(df.get("obstruction_resolves_by_step_2", 0.0), errors="coerce").fillna(0.0) >= 1.0).to_numpy()
    out["r_family_states"] = (df["terminal_bucket"].astype(str) == "R_family").to_numpy()
    out["ambiguous_fork_states"] = (
        (pd.to_numeric(df.get("current_visibility_rank", 0.0), errors="coerce").fillna(0.0) <= 1.5)
        & (pd.to_numeric(df.get("outgoing_count", 2.0), errors="coerce").fillna(2.0) >= 2.0)
    ).to_numpy()
    return out


def evaluate_rule(df: pd.DataFrame, law_id: str, subset_name: str, subset_mask: np.ndarray) -> Dict[str, float]:
    y = (df["terminal_bucket"].astype(str) == "true_H").astype(int).to_numpy()
    holds = apply_candidate_rule(df, law_id)
    mask = subset_mask & np.ones(len(df), dtype=bool)
    support_subset = int(np.sum(mask))
    hold_support = int(np.sum(mask & holds))
    if support_subset == 0 or hold_support == 0:
        return {
            "subset": subset_name,
            "subset_support": support_subset,
            "hold_support": hold_support,
            "precision": float("nan"),
            "baseline_true_h_rate": float("nan"),
            "effect_size": float("nan"),
            "shuffle_zscore": float("nan"),
            "compression_control_survival": float("nan"),
            "replication_signal": float("nan"),
        }
    y_sub = y[mask]
    h_sub = holds[mask]
    precision = float(np.mean(y_sub[h_sub]))
    baseline = float(np.mean(y_sub))
    effect = precision - baseline
    z = permutation_zscore(y_sub, h_sub, n_perm=60)
    # Compression control baseline proxy from p-node compression delta.
    comp = pd.to_numeric(df.loc[mask, "compression_proxy"], errors="coerce").fillna(0.0).to_numpy()
    q = float(np.quantile(comp, 0.75)) if len(comp) else 0.0
    high_comp = comp >= q
    base_comp = float(np.mean(y_sub[high_comp])) if np.any(high_comp) else baseline
    survival = float((precision - base_comp) / max(1e-9, abs(precision)))
    return {
        "subset": subset_name,
        "subset_support": support_subset,
        "hold_support": hold_support,
        "precision": precision,
        "baseline_true_h_rate": baseline,
        "effect_size": effect,
        "shuffle_zscore": z,
        "compression_control_survival": survival,
        "replication_signal": precision,
    }


def build_embedding_robustness(df: pd.DataFrame, law_ids: List[str]) -> pd.DataFrame:
    # Use full 9-dim trajectory vectors at t0 and t3 as base morphology space.
    base_cols_t0 = [
        "visibility_t0",
        "true_h_t0",
        "failed_h_t0",
        "branch_imbalance_t0",
        "denominator_log_obstruction_t0",
        "log_anchor_obstruction_t0",
        "exp_log_tower_t0",
        "p_node_compression_t0",
        "log_mass_conservation_t0",
    ]
    base_cols_t3 = [c.replace("_t0", "_t3") for c in base_cols_t0]
    for c in base_cols_t0 + base_cols_t3:
        if c not in df.columns:
            df[c] = 0.0
    X0 = df[base_cols_t0].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    X3 = df[base_cols_t3].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y_true = (df["terminal_bucket"].astype(str) == "true_H").astype(int).to_numpy()
    split = df["corpus_split"].astype(str).map(infer_split)

    scaler = StandardScaler(with_mean=True, with_std=True)
    Z0 = scaler.fit_transform(X0)
    Z3 = scaler.transform(X3)

    spaces = {"raw_standardized": (Z0, Z3)}
    p3 = PCA(n_components=3, random_state=4511).fit(Z0)
    spaces["pca_3d"] = (p3.transform(Z0), p3.transform(Z3))
    p12 = PCA(n_components=min(12, Z0.shape[1]), random_state=4511).fit(Z0)
    spaces["pca_highdim"] = (p12.transform(Z0), p12.transform(Z3))
    try:
        import umap  # type: ignore

        um = umap.UMAP(n_components=3, n_neighbors=25, min_dist=0.12, random_state=4511)
        U0 = um.fit_transform(Z0)
        U3 = um.transform(Z3)
        spaces["umap_3d"] = (U0, U3)
    except Exception:
        pass

    rows = []
    for space_name, (A0, A3) in spaces.items():
        c_h = np.mean(A3[y_true == 1], axis=0) if np.any(y_true == 1) else np.zeros(A3.shape[1], dtype=float)
        c_f = np.mean(A3[df["terminal_bucket"].astype(str) == "Other_failed_H"], axis=0) if np.any(df["terminal_bucket"].astype(str) == "Other_failed_H") else np.zeros(A3.shape[1], dtype=float)

        d_h0 = np.sqrt(np.sum((A0 - c_h) ** 2, axis=1))
        d_h3 = np.sqrt(np.sum((A3 - c_h) ** 2, axis=1))
        d_f0 = np.sqrt(np.sum((A0 - c_f) ** 2, axis=1))
        d_f3 = np.sqrt(np.sum((A3 - c_f) ** 2, axis=1))
        basin_margin_delta = (d_f3 - d_h3) - (d_f0 - d_h0)

        # Approximate monotonicity in transformed space using interpolation between t0/t3 proxy.
        monotonic_proxy = (d_h0 > d_h3).astype(float)
        tmp = pd.DataFrame(
            {
                "terminal_bucket": df["terminal_bucket"].astype(str),
                "corpus_split": split.astype(str),
                "basin_margin_delta_emb": basin_margin_delta,
                "mono_proxy_emb": monotonic_proxy,
                "dist_h_delta_emb": d_h3 - d_h0,
            }
        )
        for law_id in law_ids:
            if law_id == "geom_basin_margin_increases_pre_convergence":
                holds = tmp["basin_margin_delta_emb"].to_numpy() > 0
            else:
                holds = (tmp["mono_proxy_emb"].to_numpy() >= 0.5) & (tmp["dist_h_delta_emb"].to_numpy() <= 0.0)
            y = (tmp["terminal_bucket"].astype(str) == "true_H").astype(int).to_numpy()
            prec = float(np.mean(y[holds])) if int(np.sum(holds)) else float("nan")
            base = float(np.mean(y))
            eff = prec - base if not math.isnan(prec) else float("nan")
            r1_mask = tmp["corpus_split"].astype(str) == "external01"
            r2_mask = tmp["corpus_split"].astype(str) == "external02"
            rep1 = float(np.mean(y[r1_mask.to_numpy() & holds])) if int(np.sum(r1_mask.to_numpy() & holds)) else float("nan")
            rep2 = float(np.mean(y[r2_mask.to_numpy() & holds])) if int(np.sum(r2_mask.to_numpy() & holds)) else float("nan")
            rows.append(
                {
                    "law_id": law_id,
                    "embedding_space": space_name,
                    "support": int(np.sum(holds)),
                    "precision": prec,
                    "baseline_true_h_rate": base,
                    "effect_size": eff,
                    "rep_external01": rep1,
                    "rep_external02": rep2,
                }
            )
    return pd.DataFrame(rows)


def forecasting_contribution(
    traj_df: pd.DataFrame, cand_df: pd.DataFrame, gate_df: pd.DataFrame, law_ids: List[str]
) -> pd.DataFrame:
    rows = []

    # Prepare candidate law feature values.
    law_feats = {}
    for lid in law_ids:
        if lid == "geom_basin_margin_increases_pre_convergence":
            law_feats[lid] = pd.to_numeric(traj_df["basin_margin_delta"], errors="coerce").fillna(0.0)
        else:
            law_feats[lid] = (
                pd.to_numeric(traj_df["monotonic_h_distance_reduction_ratio"], errors="coerce").fillna(0.0)
                - 0.25 * pd.to_numeric(traj_df["distance_to_h_delta"], errors="coerce").fillna(0.0)
            )
    tf = traj_df.copy()
    for lid, vals in law_feats.items():
        tf[f"law_feature::{lid}"] = vals.values

    # ----- true_H vs failed-H -----
    hv = tf[tf["terminal_bucket"].isin(["true_H", "Other_failed_H"])].copy()
    if not hv.empty:
        split = hv["corpus_split"].astype(str).map(infer_split)
        tr = hv[split.isin(["original_base", "internal"])]
        te = hv[split.isin(["external01", "external02"])]
        if tr.empty or te.empty:
            tr = hv.sample(frac=0.65, random_state=4511)
            te = hv.drop(index=tr.index)
        ytr = (tr["terminal_bucket"].astype(str) == "true_H").astype(int).to_numpy()
        yte = (te["terminal_bucket"].astype(str) == "true_H").astype(int).to_numpy()
        base_cols = ["projection_toward_h", "projection_away_failed", "basin_margin_delta", "distance_to_h_delta", "curvature"]
        xb_tr = tr[base_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        xb_te = te[base_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        pb = fit_prob(xb_tr, ytr, xb_te)
        rows.append({"task": "true_H_vs_failed_H", "candidate_law_id": "baseline", "metric": "AUC", "delta": 0.0, "value_with_law": safe_auc(yte, pb), "value_baseline": safe_auc(yte, pb)})
        rows.append({"task": "true_H_vs_failed_H", "candidate_law_id": "baseline", "metric": "macro_F1", "delta": 0.0, "value_with_law": macro_f1(yte, (pb >= 0.5).astype(int)), "value_baseline": macro_f1(yte, (pb >= 0.5).astype(int))})
        rows.append({"task": "true_H_vs_failed_H", "candidate_law_id": "baseline", "metric": "calibration", "delta": 0.0, "value_with_law": ece_binary(yte, pb), "value_baseline": ece_binary(yte, pb)})
        for lid in law_ids:
            x_tr = xb_tr.copy()
            x_te = xb_te.copy()
            x_tr["law_feat"] = pd.to_numeric(tr[f"law_feature::{lid}"], errors="coerce").fillna(0.0).to_numpy()
            x_te["law_feat"] = pd.to_numeric(te[f"law_feature::{lid}"], errors="coerce").fillna(0.0).to_numpy()
            pp = fit_prob(x_tr, ytr, x_te)
            auc_b = safe_auc(yte, pb)
            auc_p = safe_auc(yte, pp)
            f1_b = macro_f1(yte, (pb >= 0.5).astype(int))
            f1_p = macro_f1(yte, (pp >= 0.5).astype(int))
            cal_b = ece_binary(yte, pb)
            cal_p = ece_binary(yte, pp)
            rows.extend(
                [
                    {"task": "true_H_vs_failed_H", "candidate_law_id": lid, "metric": "AUC", "delta": auc_p - auc_b, "value_with_law": auc_p, "value_baseline": auc_b},
                    {"task": "true_H_vs_failed_H", "candidate_law_id": lid, "metric": "macro_F1", "delta": f1_p - f1_b, "value_with_law": f1_p, "value_baseline": f1_b},
                    {"task": "true_H_vs_failed_H", "candidate_law_id": lid, "metric": "calibration", "delta": cal_b - cal_p, "value_with_law": cal_p, "value_baseline": cal_b},
                ]
            )

    # ----- candidate move ranking -----
    if not cand_df.empty:
        cm = cand_df.merge(
            tf[["row_uid"] + [f"law_feature::{lid}" for lid in law_ids]],
            on="row_uid",
            how="left",
        ).fillna(0.0)
        cm = cm.groupby("state_id").filter(lambda g: len(g) >= 2).copy()
        if not cm.empty:
            split = cm["corpus_split"].astype(str).map(infer_split)
            tr = cm[split.isin(["original_base", "internal"])]
            te = cm[split.isin(["external01", "external02"])]
            if tr.empty or te.empty:
                tr = cm.sample(frac=0.65, random_state=4511)
                te = cm.drop(index=tr.index)
            ytr = (pd.to_numeric(tr["label_true_h"], errors="coerce").fillna(0.0) >= 1.0).astype(int).to_numpy()
            yte = (pd.to_numeric(te["label_true_h"], errors="coerce").fillna(0.0) >= 1.0).astype(int).to_numpy()
            base_cols = ["projection_toward_h", "projection_away_failed_h", "distance_improvement_toward_h", "distance_reduction_from_obstruction", "local_neighborhood_density"]
            xb_tr = tr[base_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            xb_te = te[base_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            pb = fit_prob(xb_tr, ytr, xb_te)
            teb = te.copy()
            teb["score"] = pb
            top1_b = top1_metric(teb, "score", "label_true_h", "state_id")
            mrr_b = mrr_metric(teb, "score", "label_true_h", "state_id")
            rows.extend(
                [
                    {"task": "candidate_move_ranking", "candidate_law_id": "baseline", "metric": "top1_true_H", "delta": 0.0, "value_with_law": top1_b, "value_baseline": top1_b},
                    {"task": "candidate_move_ranking", "candidate_law_id": "baseline", "metric": "MRR", "delta": 0.0, "value_with_law": mrr_b, "value_baseline": mrr_b},
                    {"task": "candidate_move_ranking", "candidate_law_id": "baseline", "metric": "AUC", "delta": 0.0, "value_with_law": safe_auc(yte, pb), "value_baseline": safe_auc(yte, pb)},
                ]
            )
            for lid in law_ids:
                x_tr = xb_tr.copy()
                x_te = xb_te.copy()
                x_tr["law_feat"] = pd.to_numeric(tr[f"law_feature::{lid}"], errors="coerce").fillna(0.0).to_numpy()
                x_te["law_feat"] = pd.to_numeric(te[f"law_feature::{lid}"], errors="coerce").fillna(0.0).to_numpy()
                pp = fit_prob(x_tr, ytr, x_te)
                tep = te.copy()
                tep["score"] = pp
                top1_p = top1_metric(tep, "score", "label_true_h", "state_id")
                mrr_p = mrr_metric(tep, "score", "label_true_h", "state_id")
                rows.extend(
                    [
                        {"task": "candidate_move_ranking", "candidate_law_id": lid, "metric": "top1_true_H", "delta": top1_p - top1_b, "value_with_law": top1_p, "value_baseline": top1_b},
                        {"task": "candidate_move_ranking", "candidate_law_id": lid, "metric": "MRR", "delta": mrr_p - mrr_b, "value_with_law": mrr_p, "value_baseline": mrr_b},
                        {"task": "candidate_move_ranking", "candidate_law_id": lid, "metric": "AUC", "delta": safe_auc(yte, pp) - safe_auc(yte, pb), "value_with_law": safe_auc(yte, pp), "value_baseline": safe_auc(yte, pb)},
                    ]
                )

    # ----- Pareto selector augmentation -----
    if "score_pareto_selected_policy" in IN_TRAJ_MOTIF.name:
        pass
    if "score_pareto_selected_policy" in tf.columns:
        pp_df = tf.copy()
        y = (pp_df["terminal_bucket"].astype(str) == "true_H").astype(int).to_numpy()
        base = pd.to_numeric(pp_df["score_pareto_selected_policy"], errors="coerce").fillna(0.0).to_numpy()
        auc_b = safe_auc(y, base)
        for lid in law_ids:
            lf = pd.to_numeric(pp_df[f"law_feature::{lid}"], errors="coerce").fillna(0.0).to_numpy()
            score = base + 0.15 * lf
            auc_p = safe_auc(y, score)
            rows.append({"task": "pareto_selector", "candidate_law_id": lid, "metric": "AUC", "delta": auc_p - auc_b, "value_with_law": auc_p, "value_baseline": auc_b})

    # ----- terminal explanation gate -----
    if not gate_df.empty:
        g = gate_df.copy()
        g = g[(pd.to_numeric(g.get("v61_pred_has_terminal", 0.0), errors="coerce").fillna(0.0) >= 1.0)].copy()
        if not g.empty:
            g["row_uid"] = g["state_id"].astype(str) + "||" + g["candidate_next_expression"].astype(str)
            g = g.merge(tf[["row_uid"] + [f"law_feature::{lid}" for lid in law_ids]], on="row_uid", how="left").fillna(0.0)
            split = g["corpus_split"].astype(str).map(infer_split)
            tr = g[split.isin(["external01", "original_base", "internal"])]
            te = g[split.isin(["external02"])]
            if tr.empty or te.empty:
                tr = g.sample(frac=0.65, random_state=4511)
                te = g.drop(index=tr.index)
            ytr = pd.to_numeric(tr["terminal_expl_correct"], errors="coerce").fillna(0.0).astype(int).to_numpy()
            yte = pd.to_numeric(te["terminal_expl_correct"], errors="coerce").fillna(0.0).astype(int).to_numpy()
            base_cols = [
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
            base_cols = [c for c in base_cols if c in tr.columns]
            xb_tr = tr[base_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            xb_te = te[base_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            pb = fit_prob(xb_tr, ytr, xb_te)
            ord_b = np.argsort(-pb)
            k = max(1, int(0.5 * len(pb)))
            prec_b = float(np.mean(yte[ord_b[:k]]))
            for lid in law_ids:
                x_tr = xb_tr.copy()
                x_te = xb_te.copy()
                x_tr["law_feat"] = pd.to_numeric(tr[f"law_feature::{lid}"], errors="coerce").fillna(0.0).to_numpy()
                x_te["law_feat"] = pd.to_numeric(te[f"law_feature::{lid}"], errors="coerce").fillna(0.0).to_numpy()
                pp = fit_prob(x_tr, ytr, x_te)
                ord_p = np.argsort(-pp)
                prec_p = float(np.mean(yte[ord_p[:k]]))
                rows.extend(
                    [
                        {"task": "terminal_explanation_gate", "candidate_law_id": lid, "metric": "precision", "delta": prec_p - prec_b, "value_with_law": prec_p, "value_baseline": prec_b},
                        {"task": "terminal_explanation_gate", "candidate_law_id": lid, "metric": "AUC", "delta": safe_auc(yte, pp) - safe_auc(yte, pb), "value_with_law": safe_auc(yte, pp), "value_baseline": safe_auc(yte, pb)},
                    ]
                )
    return pd.DataFrame(rows)


def summarize_failure_modes(df: pd.DataFrame, law_ids: List[str]) -> pd.DataFrame:
    rows = []
    if df.empty:
        return pd.DataFrame()
    for lid in law_ids:
        holds = apply_candidate_rule(df, lid)
        fp = df[(holds) & (df["terminal_bucket"].astype(str) != "true_H")].copy()
        if fp.empty:
            rows.append({"law_id": lid, "failure_mode": "none_observed", "count": 0, "share_within_holds": 0.0, "notes": "No non-true_H hold cases in evaluated sample."})
            continue
        modes = [
            ("failed_h_outcome", (fp["terminal_bucket"].astype(str) == "Other_failed_H")),
            ("r_family_outcome", (fp["terminal_bucket"].astype(str) == "R_family")),
            ("other_outcome", (fp["terminal_bucket"].astype(str) == "Other")),
            ("high_failed_risk", pd.to_numeric(fp.get("failed_h_t3", 0.0), errors="coerce").fillna(0.0) >= 0.7),
            ("low_visibility_ambiguous", pd.to_numeric(fp.get("current_visibility_rank", 0.0), errors="coerce").fillna(0.0) <= 1.5),
        ]
        tot = len(fp)
        for name, m in modes:
            c = int(np.sum(m))
            if c == 0:
                continue
            rows.append(
                {
                    "law_id": lid,
                    "failure_mode": name,
                    "count": c,
                    "share_within_holds": float(c / max(1, tot)),
                    "notes": "",
                }
            )
    return pd.DataFrame(rows).sort_values(["law_id", "count"], ascending=[True, False])


def formal_statement_row(row: pd.Series, defs: Dict[str, Dict[str, str]], decision: str) -> Dict[str, object]:
    lid = str(row["law_id"])
    d = defs.get(lid, {})
    support = int(f(row.get("support", 0), 0))
    return {
        "law_id": lid,
        "law_tag": d.get("law_tag", ""),
        "condition": d.get("condition_text", ""),
        "quantity": d.get("quantity_text", ""),
        "empirical_claim": d.get("plain_english", ""),
        "support": support,
        "effect_size": f(row.get("effect_size", 0.0)),
        "rep_external01": f(row.get("rep_external01", float("nan")), float("nan")),
        "rep_external02": f(row.get("rep_external02", float("nan")), float("nan")),
        "exceptions": "Observed non-true_H hold cases are listed in geometric_candidate_failure_modes.csv.",
        "formalization_difficulty": d.get("difficulty", "medium"),
        "promotion_decision": decision,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [IN_LAWS, IN_TRAJ_GEOM, IN_CAND_GEOM, IN_EXTERNAL, IN_COMPARE, IN_TRAJ_MOTIF, IN_FORK, IN_GATE]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    laws = read_csv(IN_LAWS)
    traj_geom = read_csv(IN_TRAJ_GEOM)
    cand_geom = read_csv(IN_CAND_GEOM)
    ext = read_csv(IN_EXTERNAL)
    compare = read_csv(IN_COMPARE)
    motif = read_csv(IN_TRAJ_MOTIF)
    fork = read_csv(IN_FORK)
    gate = read_csv(IN_GATE)
    _ = read_csv(IN_CENTROIDS) if IN_CENTROIDS.exists() else pd.DataFrame()
    _ = read_csv(IN_FLOW) if IN_FLOW.exists() else pd.DataFrame()

    # Select the 1 strong + 1 provisional candidate.
    strong = laws[laws["classification"].astype(str) == "strong_geometric_candidate"].head(1)
    prov = laws[laws["classification"].astype(str) == "provisional_geometric_candidate"].head(1)
    cand_rows = pd.concat([strong, prov], ignore_index=True)
    if cand_rows.empty:
        raise RuntimeError("No strong/provisional geometric candidates found.")
    law_ids = cand_rows["law_id"].astype(str).tolist()
    defs = candidate_definitions()

    # Build merged trajectory table with supplemental fields.
    traj = traj_geom.copy()
    traj["row_uid"] = traj["row_uid"].astype(str)
    motif2 = motif.copy()
    motif2["row_uid"] = motif2["state_id"].astype(str) + "||" + motif2["candidate_next_expression"].astype(str)
    keep_cols = [
        "row_uid",
        "failed_h_t1",
        "failed_h_t3",
        "obstruction_resolves_by_step_2",
        "outgoing_count",
        "p_node_compression_t0",
        "p_node_compression_t3",
        "visibility_t0",
        "visibility_t1",
        "visibility_t2",
        "visibility_t3",
        "true_h_t0",
        "true_h_t1",
        "true_h_t2",
        "true_h_t3",
        "failed_h_t0",
        "failed_h_t1",
        "failed_h_t2",
        "failed_h_t3",
        "branch_imbalance_t0",
        "branch_imbalance_t1",
        "branch_imbalance_t2",
        "branch_imbalance_t3",
        "denominator_log_obstruction_t0",
        "denominator_log_obstruction_t1",
        "denominator_log_obstruction_t2",
        "denominator_log_obstruction_t3",
        "log_anchor_obstruction_t0",
        "log_anchor_obstruction_t1",
        "log_anchor_obstruction_t2",
        "log_anchor_obstruction_t3",
        "exp_log_tower_t0",
        "exp_log_tower_t1",
        "exp_log_tower_t2",
        "exp_log_tower_t3",
        "p_node_compression_t0",
        "p_node_compression_t1",
        "p_node_compression_t2",
        "p_node_compression_t3",
        "log_mass_conservation_t0",
        "log_mass_conservation_t1",
        "log_mass_conservation_t2",
        "log_mass_conservation_t3",
        "score_pareto_selected_policy",
    ]
    keep_cols = [c for c in keep_cols if c in motif2.columns]
    keep_cols = list(dict.fromkeys(keep_cols))
    traj = traj.merge(motif2[keep_cols].drop_duplicates(subset=["row_uid"]), on="row_uid", how="left")
    p3 = col_series(traj, "p_node_compression_t3", 0.0)
    p0 = col_series(traj, "p_node_compression_t0", 0.0)
    traj["compression_proxy"] = p3 - p0

    fork_ids = set(fork["state_id"].astype(str).tolist()) if not fork.empty else set()
    traj["is_controlled_fork"] = traj["state_id"].astype(str).isin(fork_ids).astype(int)
    traj["corpus_split"] = traj["corpus_split"].astype(str).map(infer_split)
    traj["terminal_bucket"] = traj["terminal_bucket"].astype(str).map(outcome_bucket)

    # Stress tests.
    subset_map = stress_subsets(traj)
    stress_rows = []
    for lid in law_ids:
        for sname, smask in subset_map.items():
            m = evaluate_rule(traj, lid, sname, smask)
            m["law_id"] = lid
            stress_rows.append(m)
    stress_df = pd.DataFrame(stress_rows)
    write_csv(OUT_STRESS, stress_df)

    # Candidate summaries.
    summary_rows = []
    for _, r in cand_rows.iterrows():
        lid = str(r["law_id"])
        holds = apply_candidate_rule(traj, lid)
        y = (traj["terminal_bucket"].astype(str) == "true_H").astype(int).to_numpy()
        z = permutation_zscore(y, holds, n_perm=80)
        comp = pd.to_numeric(traj["compression_proxy"], errors="coerce").fillna(0.0).to_numpy()
        q = float(np.quantile(comp, 0.75)) if len(comp) else 0.0
        base_comp = float(np.mean(y[comp >= q])) if int(np.sum(comp >= q)) else float(np.mean(y))
        precision = float(np.mean(y[holds])) if int(np.sum(holds)) else float("nan")
        comp_survival = float((precision - base_comp) / max(1e-9, abs(precision))) if not math.isnan(precision) else float("nan")
        # forecasting contribution aggregate.
        summary_rows.append(
            {
                "law_id": lid,
                "law_family": str(r.get("law_family", "")),
                "classification_from_geometry_run": str(r.get("classification", "")),
                "rule_name": defs.get(lid, {}).get("law_tag", ""),
                "condition": defs.get(lid, {}).get("condition_text", ""),
                "measured_quantity": defs.get(lid, {}).get("quantity_text", ""),
                "plain_english_translation": defs.get(lid, {}).get("plain_english", ""),
                "support": int(f(r.get("support", 0), 0)),
                "effect_size": f(r.get("effect_size", float("nan")), float("nan")),
                "external01_result": f(r.get("rep_external01", float("nan")), float("nan")),
                "external02_result": f(r.get("rep_external02", float("nan")), float("nan")),
                "shuffled_control_zscore": z,
                "compression_control_result": comp_survival,
                "forecasting_contribution": float("nan"),  # filled after contribution table
                "failure_modes_reference": "See geometric_candidate_failure_modes.csv",
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # Embedding robustness.
    robust_df = build_embedding_robustness(traj, law_ids)
    write_csv(OUT_ROBUST, robust_df)

    # Forecast contribution tests.
    contrib_df = forecasting_contribution(traj, cand_geom, gate, law_ids)
    write_csv(OUT_FORECAST, contrib_df)

    # Failure modes.
    fail_df = summarize_failure_modes(traj, law_ids)
    write_csv(OUT_FAIL, fail_df)

    # Fill summary forecasting aggregate.
    if not contrib_df.empty:
        agg = (
            contrib_df[contrib_df["candidate_law_id"].isin(law_ids)]
            .groupby("candidate_law_id")["delta"]
            .mean()
            .to_dict()
        )
        summary_df["forecasting_contribution"] = summary_df["law_id"].astype(str).map(agg).fillna(0.0)
    write_csv(OUT_SUMMARY, summary_df)

    # Promotion decision A-E per candidate.
    decisions = []
    for _, r in summary_df.iterrows():
        lid = str(r["law_id"])
        effect = abs(f(r.get("effect_size", 0.0), 0.0))
        rep1 = f(r.get("external01_result", 0.0), 0.0)
        rep2 = f(r.get("external02_result", 0.0), 0.0)
        z = f(r.get("shuffled_control_zscore", 0.0), 0.0)
        comp = f(r.get("compression_control_result", 0.0), 0.0)
        fcon = f(r.get("forecasting_contribution", 0.0), 0.0)
        support = int(f(r.get("support", 0), 0))

        robust_spaces = robust_df[(robust_df["law_id"] == lid) & (robust_df["effect_size"] > 0.03)]
        robust_space_count = int(robust_spaces["embedding_space"].nunique())

        if support >= 1000 and effect >= 0.10 and rep1 >= 0.80 and rep2 >= 0.80 and z >= 2.0 and comp >= 0.10 and fcon >= 0.005 and robust_space_count >= 3:
            decision = "A. serious_candidate_geometric_law"
        elif support >= 300 and effect >= 0.04 and rep1 >= 0.55 and rep2 >= 0.55 and z >= 1.0 and robust_space_count >= 2:
            decision = "B. provisional_geometric_law"
        elif fcon >= 0.002:
            decision = "C. useful_forecasting_feature_only"
        elif support < 200 or effect < 0.02 or rep1 < 0.45 or rep2 < 0.45:
            decision = "D. weak/artifact"
        else:
            decision = "E. inconclusive"
        decisions.append({"law_id": lid, "promotion_decision": decision, "robust_embedding_space_count": robust_space_count})
    dec_df = pd.DataFrame(decisions)
    summary_df = summary_df.merge(dec_df, on="law_id", how="left")
    write_csv(OUT_SUMMARY, summary_df)

    # Formal statements markdown + machine table.
    formal_rows = []
    for _, r in summary_df.iterrows():
        formal_rows.append(formal_statement_row(r, defs, str(r.get("promotion_decision", "E. inconclusive"))))
    formal_df = pd.DataFrame(formal_rows)

    md_lines = [
        "# EML Geometric Candidate Rewrite Laws",
        "",
        "These are empirical geometric candidates from trajectory-flow analysis. They are not proven laws.",
        "",
    ]
    for _, r in formal_df.iterrows():
        md_lines.append(f"## {r.get('law_tag','')} - {r.get('law_id','')}")
        md_lines.append(f"- condition: {r.get('condition','')}")
        md_lines.append(f"- quantity: {r.get('quantity','')}")
        md_lines.append(f"- empirical claim: {r.get('empirical_claim','')}")
        md_lines.append(f"- support: {int(f(r.get('support',0),0))}")
        md_lines.append(f"- effect_size: {f(r.get('effect_size',0.0)):.4f}")
        md_lines.append(f"- replication external01/external02: {f(r.get('rep_external01',float('nan')),float('nan')):.4f} / {f(r.get('rep_external02',float('nan')),float('nan')):.4f}")
        md_lines.append(f"- exceptions: {r.get('exceptions','')}")
        md_lines.append(f"- formalization difficulty: {r.get('formalization_difficulty','')}")
        md_lines.append(f"- promotion decision: {r.get('promotion_decision','')}")
        md_lines.append("")
    md_lines.extend(
        [
            "## Caveat",
            "- Do not call these geometric candidates proven rewrite laws.",
            "- These remain empirical candidates pending deeper validation/formalization.",
        ]
    )
    OUT_LAW_MD.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    # Overall required conclusion.
    dvals = summary_df["promotion_decision"].astype(str).tolist()
    if any(x.startswith("A.") for x in dvals):
        overall = "A"
    elif any(x.startswith("B.") for x in dvals):
        overall = "B"
    elif all(x.startswith("C.") or x.startswith("D.") for x in dvals):
        overall = "C" if any(x.startswith("C.") for x in dvals) else "D"
    elif any(x.startswith("D.") for x in dvals):
        overall = "D"
    else:
        overall = "E"

    # Report markdown.
    report_lines = [
        "# EML Geometric Law Candidate Deep Dive Report",
        "",
        "## Goal",
        "Inspect and stress-test the strongest geometric law candidates from morphology-space geometry.",
        "",
        "## Candidate snapshot",
    ]
    for _, r in summary_df.iterrows():
        report_lines.append(
            f"- {r['law_id']}: support={int(f(r['support'],0))}, effect={f(r['effect_size']):.4f}, ext01={f(r['external01_result'],float('nan')):.4f}, ext02={f(r['external02_result'],float('nan')):.4f}, decision={r['promotion_decision']}"
        )
    report_lines.extend(
        [
            "",
            "## Embedding robustness",
            f"- Tested spaces: {', '.join(sorted(set(robust_df['embedding_space'].astype(str).tolist()))) if not robust_df.empty else 'none'}",
            "- Candidate robustness table: `embedding_robustness_tests.csv`.",
            "",
            "## Forecasting contribution",
            "- See `geometric_candidate_forecasting_contribution.csv` for deltas on candidate ranking, Pareto selector, terminal gate, and true_H-vs-failed_H.",
            "",
            "## Required conclusion",
            f"- {overall}",
            "",
            "## Safe target claim",
            "Geometric law candidate deep dive tests whether the apparent trajectory-flow regularities survive embedding, external, and forecasting contribution checks strongly enough to become serious candidate rewrite laws.",
            "",
            "## Caveat",
            "- Findings are empirical exploratory evidence over tested corpora, not formal proof.",
            "- No Lean core or theorem-stack changes were made.",
        ]
    )
    OUT_REPORT.write_text("\n".join(report_lines).strip() + "\n", encoding="utf-8")

    results = {
        "candidates_tested": summary_df.to_dict(orient="records"),
        "embedding_spaces_tested": sorted(set(robust_df["embedding_space"].astype(str).tolist())) if not robust_df.empty else [],
        "overall_required_conclusion": overall,
        "safe_target_claim": "Geometric law candidate deep dive tests whether the apparent trajectory-flow regularities survive embedding, external, and forecasting contribution checks strongly enough to become serious candidate rewrite laws.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Wrote {OUT_SUMMARY}")
    print(f"Wrote {OUT_STRESS}")
    print(f"Wrote {OUT_ROBUST}")
    print(f"Wrote {OUT_FORECAST}")
    print(f"Wrote {OUT_FAIL}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Wrote {OUT_LAW_MD}")
    print(f"Required conclusion: {overall}")


if __name__ == "__main__":
    main()

