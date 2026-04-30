import argparse
import datetime
import json
import math
import pickle
import random
import shutil
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


OUT_DIR = Path("phase3_outputs") / "exhaustive_focused_geometry_search"

IN_NATIVE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
IN_LOGSIGN = Path("phase3_outputs") / "original_logsign_geometry_validation" / "original_logsign_feature_table.csv"
IN_A1A4 = Path("phase3_outputs") / "a1a4_delta_geometry_by_family" / "a1a4_delta_feature_table.csv"
IN_TRAJ_GEOM = Path("phase3_outputs") / "morphology_space_geometry" / "trajectory_geometry_features.csv"
IN_CAND_GEOM = Path("phase3_outputs") / "morphology_space_geometry" / "candidate_move_geometry_features.csv"
IN_EXT_CANDS = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_candidates.csv"
IN_EXT_LOCKED = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_locked_scores.csv"
IN_FORK = Path("phase3_outputs") / "controlled_fork_dataset" / "fork_move_feature_table.csv"
IN_HEAD2HEAD = Path("phase3_outputs") / "geometry_lens_head_to_head" / "geometry_lens_scores.csv"
IN_GATE = Path("phase3_outputs") / "terminal_explanation_precision_gate" / "terminal_explanation_gate_features.csv"

OUT_MANIFEST = OUT_DIR / "feature_pool_manifest.csv"
OUT_SUMMARY = OUT_DIR / "searched_lens_summary.csv"
OUT_TOP_TASK = OUT_DIR / "top_lenses_by_task.csv"
OUT_TOP_OVERALL = OUT_DIR / "top_lenses_overall.csv"
OUT_STAB = OUT_DIR / "lens_external_stability.csv"
OUT_SHUFFLED = OUT_DIR / "lens_shuffled_controls.csv"
OUT_COMPRESS = OUT_DIR / "lens_compression_controls.csv"
OUT_PCA = OUT_DIR / "lens_pca_geometry_metrics.csv"
OUT_FREQ = OUT_DIR / "lens_feature_frequency.csv"
OUT_CLUST = OUT_DIR / "lens_family_clusters.csv"
OUT_LAWS = OUT_DIR / "candidate_new_geometry_laws.csv"
OUT_GPS = OUT_DIR / "gps_lens_recommendations.csv"
OUT_JSON = OUT_DIR / "exhaustive_focused_geometry_search_results.json"
OUT_REPORT = OUT_DIR / "EML_EXHAUSTIVE_FOCUSED_GEOMETRY_SEARCH_REPORT.md"
OUT_DISC = OUT_DIR / "EML_DISCOVERED_FOCUSED_GEOMETRY_LENSES.md"
OUT_CKPT = OUT_DIR / "search_checkpoint.json"
OUT_QUEUE = OUT_DIR / "all_lenses_queue.pkl"
OUT_CURRENT_BEST = OUT_DIR / "current_best_lenses.json"
PLOTS_LATEST_BEST = OUT_DIR / "plots_latest_best"
PLOTS_BY_TASK = OUT_DIR / "plots_by_task"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
    else:
        df.to_csv(path, index=False)


def infer_family(feature_name: str) -> str:
    n = feature_name.lower()
    if "signedlog" in n or "negativelog" in n or "positivelog" in n or "totallog" in n:
        return "log-sign"
    if "step1_" in n or "step2_" in n or "two_step_" in n or "a1_" in n or "a4_" in n:
        return "a1a4-delta"
    if "p_node" in n or "branch_" in n or "hist_p" in n:
        return "p-structure"
    if "visibility" in n or "basin" in n:
        return "visibility-basin"
    if "distance_to_h" in n or "distance_to_failed" in n or "projection_toward_h" in n:
        return "h-distance"
    if "exp" in n and "depth" in n:
        return "exp-depth"
    if "log" in n and "depth" in n:
        return "log-depth"
    if "compress" in n or "compression" in n:
        return "compression"
    if "lookahead" in n or "trajectory" in n or "rollout" in n:
        return "lookahead-trajectory"
    if "delta_" in n:
        return "candidate-delta"
    return "other"


def split_name(v: str) -> str:
    s = str(v or "")
    if "external01" in s:
        return "external01"
    if "external02" in s:
        return "external02"
    return "internal"


def label_encode(y: pd.Series) -> np.ndarray:
    return LabelEncoder().fit_transform(y.astype(str).fillna("NA"))


def dataset_feature_manifest(name: str, df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = []
    for c in df.columns:
        x = pd.to_numeric(df[c], errors="coerce")
        if float(x.notna().mean()) < 0.75:
            continue
        if float(x.std(skipna=True) or 0.0) <= 1e-12:
            continue
        rows.append(
            {
                "source_dataset": name,
                "feature": c,
                "feature_family": infer_family(c),
                "non_null_ratio": float(x.notna().mean()),
                "std": float(x.std(skipna=True)),
            }
        )
    return pd.DataFrame(rows)


def eval_classification(
    df: pd.DataFrame,
    features: Sequence[str],
    label_col: str,
    multi_class: bool,
    test_size: float = 0.30,
    random_state: int = 3507,
) -> Dict[str, float]:
    if df.empty or label_col not in df.columns:
        return {}
    d = df.dropna(subset=[label_col]).copy()
    feats = [f for f in features if f in d.columns]
    if len(feats) < 2 or d.empty:
        return {}
    x = d[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = d[label_col]
    if multi_class:
        yv = label_encode(y)
    else:
        yv = pd.to_numeric(y, errors="coerce").fillna(0.0).astype(int).to_numpy()
    if len(np.unique(yv)) < 2:
        return {}

    x = StandardScaler().fit_transform(x)
    xtr, xte, ytr, yte = train_test_split(x, yv, test_size=test_size, random_state=random_state, stratify=yv)
    clf = LogisticRegression(max_iter=2500, class_weight="balanced", random_state=random_state)
    clf.fit(xtr, ytr)
    yhat = clf.predict(xte)
    out = {
        "accuracy": float(accuracy_score(yte, yhat)),
        "macro_f1": float(f1_score(yte, yhat, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(yte, yhat)),
    }
    try:
        if multi_class:
            p = clf.predict_proba(xte)
            out["auc"] = float(roc_auc_score(yte, p, multi_class="ovr", average="macro"))
        else:
            p = clf.predict_proba(xte)[:, 1]
            out["auc"] = float(roc_auc_score(yte, p))
    except Exception:
        out["auc"] = np.nan
    return out


def rank_metrics(df: pd.DataFrame, features: Sequence[str], label_col: str, group_col: str, split_col: str = "corpus_split") -> Dict[str, float]:
    d = df.copy()
    feats = [f for f in features if f in d.columns]
    if len(feats) < 2 or label_col not in d.columns or group_col not in d.columns:
        return {}
    d[label_col] = pd.to_numeric(d[label_col], errors="coerce").fillna(0.0).astype(int)
    d = d[d.groupby(group_col)[group_col].transform("size") >= 2].copy()
    if d.empty:
        return {}

    if split_col in d.columns:
        d["_split"] = d[split_col].astype(str).map(split_name)
        train = d[d["_split"] == "internal"].copy()
        test = d[d["_split"].isin(["external01", "external02"])].copy()
    else:
        train, test = train_test_split(d, test_size=0.35, random_state=3507, stratify=d[label_col])

    if train.empty or test.empty:
        train, test = train_test_split(d, test_size=0.35, random_state=3507, stratify=d[label_col])

    xtr = train[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ytr = train[label_col].to_numpy(dtype=int)
    xte = test[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)

    clf = RandomForestClassifier(n_estimators=300, random_state=3507, class_weight="balanced_subsample", n_jobs=-1)
    clf.fit(xtr, ytr)
    p = clf.predict_proba(xte)[:, 1]
    test = test.copy()
    test["_score"] = p

    top1_hits = []
    rr = []
    for _, g in test.groupby(group_col):
        gg = g.sort_values("_score", ascending=False)
        y = gg[label_col].to_numpy(dtype=int)
        if y.sum() == 0:
            continue
        top1_hits.append(int(y[0] == 1))
        pos = np.where(y == 1)[0]
        rr.append(float(1.0 / (1 + pos[0])))
    out = {
        "top1_true_H": float(np.mean(top1_hits)) if top1_hits else np.nan,
        "mrr": float(np.mean(rr)) if rr else np.nan,
    }
    try:
        out["auc"] = float(roc_auc_score(test[label_col].to_numpy(dtype=int), test["_score"].to_numpy(dtype=float)))
    except Exception:
        out["auc"] = np.nan
    return out


def terminal_gate_metrics(df: pd.DataFrame, features: Sequence[str], label_col: str = "terminal_expl_correct") -> Dict[str, float]:
    d = df.copy()
    feats = [f for f in features if f in d.columns]
    if len(feats) < 2 or label_col not in d.columns:
        return {}
    d[label_col] = pd.to_numeric(d[label_col], errors="coerce").fillna(0.0).astype(int)
    if len(d[label_col].unique()) < 2:
        return {}
    x = d[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = d[label_col].to_numpy(dtype=int)
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.35, random_state=3507, stratify=y)
    clf = RandomForestClassifier(n_estimators=260, random_state=3507, class_weight="balanced_subsample", n_jobs=-1)
    clf.fit(xtr, ytr)
    p = clf.predict_proba(xte)[:, 1]
    k = max(1, int(round(len(yte) * 0.5)))
    idx = np.argsort(-p)[:k]
    pred = (p >= 0.5).astype(int)
    out = {
        "precision": float(precision_score(yte, pred, zero_division=0)),
        "coverage": float(k / len(yte)),
        "auc": float(roc_auc_score(yte, p)),
        "top50_precision": float(np.mean(yte[idx])),
    }
    return out


def cluster_metrics(df: pd.DataFrame, features: Sequence[str], label_col: str) -> Dict[str, float]:
    d = df.dropna(subset=[label_col]).copy()
    feats = [f for f in features if f in d.columns]
    if len(feats) < 2 or d.empty:
        return {}
    x = d[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = label_encode(d[label_col])
    if len(np.unique(y)) < 2:
        return {}
    x = StandardScaler().fit_transform(x)
    out = {}
    try:
        out["silhouette"] = float(silhouette_score(x, y))
    except Exception:
        out["silhouette"] = np.nan
    # centroid distance / spread ratio
    cents = []
    spreads = []
    for cls in np.unique(y):
        xg = x[y == cls]
        if len(xg) < 2:
            continue
        c = xg.mean(axis=0)
        cents.append(c)
        spreads.append(float(np.mean(np.linalg.norm(xg - c, axis=1))))
    if len(cents) >= 2 and spreads:
        cd = []
        for i in range(len(cents)):
            for j in range(i + 1, len(cents)):
                cd.append(float(np.linalg.norm(cents[i] - cents[j])))
        out["centroid_distance_spread_ratio"] = float(np.mean(cd) / (np.mean(spreads) + 1e-9))
    else:
        out["centroid_distance_spread_ratio"] = np.nan
    # PCA explained variance
    p2 = PCA(n_components=min(2, x.shape[1]))
    p2.fit(x)
    out["pca_var_2d"] = float(np.sum(p2.explained_variance_ratio_))
    if x.shape[1] >= 3:
        p3 = PCA(n_components=3)
        p3.fit(x)
        out["pca_var_3d"] = float(np.sum(p3.explained_variance_ratio_))
    else:
        out["pca_var_3d"] = out["pca_var_2d"]
    return out


def external_stability_for_task(df: pd.DataFrame, features: Sequence[str], label_col: str, task_name: str) -> Dict[str, float]:
    if "corpus_split" not in df.columns:
        return {}
    d = df.copy()
    d["_split"] = d["corpus_split"].astype(str).map(split_name)
    metrics_by_split = {}
    for sp in ["external01", "external02"]:
        g = d[d["_split"] == sp].copy()
        if g.empty:
            continue
        if task_name == "candidate_move_ranking":
            m = rank_metrics(g, features, label_col=label_col, group_col="state_id", split_col="corpus_split")
            v = m.get("top1_true_H", np.nan)
        elif task_name == "terminal_gate":
            m = terminal_gate_metrics(g, features, label_col=label_col)
            v = m.get("top50_precision", np.nan)
        else:
            mc = eval_classification(g, features, label_col=label_col, multi_class=(task_name in {"operator_sector", "shortcut_family"}))
            v = mc.get("macro_f1", np.nan)
        metrics_by_split[sp] = v
    if "external01" in metrics_by_split and "external02" in metrics_by_split:
        drift = abs(float(metrics_by_split["external01"]) - float(metrics_by_split["external02"]))
        return {"external01": float(metrics_by_split["external01"]), "external02": float(metrics_by_split["external02"]), "external_drift": drift}
    return {}


def shuffled_control(df: pd.DataFrame, features: Sequence[str], label_col: str, multi_class: bool) -> Dict[str, float]:
    if df.empty or label_col not in df.columns:
        return {}
    d = df.dropna(subset=[label_col]).copy()
    if d.empty:
        return {}
    d["_y_shuf"] = np.random.default_rng(3507).permutation(d[label_col].to_numpy())
    m = eval_classification(d, features, "_y_shuf", multi_class=multi_class)
    return {"shuffled_macro_f1": float(m.get("macro_f1", np.nan))}


def interpretability_score(features: Sequence[str]) -> float:
    fams = [infer_family(f) for f in features]
    good = sum(1 for f in fams if f in {"log-sign", "a1a4-delta", "h-distance", "p-structure", "compression", "visibility-basin"})
    mixed_penalty = len(set(fams)) - 1
    return float(max(0.0, min(1.0, (good / max(1, len(features))) - 0.03 * mixed_penalty + 0.3)))


def simplicity_score(features: Sequence[str]) -> float:
    k = len(features)
    return float(max(0.0, min(1.0, 1.15 - 0.12 * k)))


def stability_score_from_rows(stability_rows: List[Dict]) -> float:
    vals = [r.get("external_drift", np.nan) for r in stability_rows if pd.notna(r.get("external_drift", np.nan))]
    if not vals:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - np.mean(vals) / 0.25)))


def evaluate_lens(
    lens_id: str,
    features: Sequence[str],
    datasets: Dict[str, pd.DataFrame],
    baseline_cache: Dict[str, float],
) -> Tuple[Dict, List[Dict], List[Dict], List[Dict], List[Dict]]:
    features = list(features)
    res = {
        "lens_id": lens_id,
        "dimension": len(features),
        "features": "|".join(features),
    }
    st_rows = []
    shuf_rows = []
    pca_rows = []
    cl_rows = []

    # 1) operator-sector classification
    op = datasets.get("operator", pd.DataFrame()).copy()
    m1 = eval_classification(op, features, label_col="operator_label", multi_class=True)
    for k, v in m1.items():
        res[f"operator_{k}"] = v
    st = external_stability_for_task(op, features, label_col="operator_label", task_name="operator_sector")
    if st:
        st_rows.append({"lens_id": lens_id, "task": "operator_sector", **st})
    sh = shuffled_control(op, features, label_col="operator_label", multi_class=True)
    if sh:
        shuf_rows.append({"lens_id": lens_id, "task": "operator_sector", **sh})

    # 2) shortcut family
    fam = datasets.get("family", pd.DataFrame()).copy()
    m2 = eval_classification(fam, features, label_col="family", multi_class=True)
    for k, v in m2.items():
        res[f"family_{k}"] = v
    sh = shuffled_control(fam, features, label_col="family", multi_class=True)
    if sh:
        shuf_rows.append({"lens_id": lens_id, "task": "shortcut_family", **sh})
    cm = cluster_metrics(fam, features, label_col="family")
    for k, v in cm.items():
        res[f"family_{k}"] = v
    if cm:
        pca_rows.append({"lens_id": lens_id, "task": "shortcut_family", **cm})
        cl_rows.append(
            {
                "lens_id": lens_id,
                "task": "shortcut_family",
                "silhouette": cm.get("silhouette", np.nan),
                "centroid_distance_spread_ratio": cm.get("centroid_distance_spread_ratio", np.nan),
            }
        )

    # 3) H vs Other_failed_H
    hvf = datasets.get("h_failed", pd.DataFrame()).copy()
    m3 = eval_classification(hvf, features, label_col="y_h_failed", multi_class=False)
    for k, v in m3.items():
        res[f"hfailed_{k}"] = v
    sh = shuffled_control(hvf, features, label_col="y_h_failed", multi_class=False)
    if sh:
        shuf_rows.append({"lens_id": lens_id, "task": "h_vs_failed", **sh})

    # 4) R-family vs non-R
    rr = datasets.get("r_family", pd.DataFrame()).copy()
    m4 = eval_classification(rr, features, label_col="is_r_family", multi_class=False)
    for k, v in m4.items():
        res[f"rfamily_{k}"] = v
    sh = shuffled_control(rr, features, label_col="is_r_family", multi_class=False)
    if sh:
        shuf_rows.append({"lens_id": lens_id, "task": "r_vs_nonr", **sh})

    # 5) candidate ranking top-1 true_H + MRR
    cand = datasets.get("candidate_ranking", pd.DataFrame()).copy()
    m5 = rank_metrics(cand, features, label_col="label_true_h_reachable_h3", group_col="state_id", split_col="corpus_split")
    for k, v in m5.items():
        res[f"rank_{k}"] = v
    st = external_stability_for_task(cand, features, label_col="label_true_h_reachable_h3", task_name="candidate_move_ranking")
    if st:
        st_rows.append({"lens_id": lens_id, "task": "candidate_move_ranking", **st})

    # 6) terminal explanation gate correctness
    gate = datasets.get("terminal_gate", pd.DataFrame()).copy()
    m6 = terminal_gate_metrics(gate, features, label_col="terminal_expl_correct")
    for k, v in m6.items():
        res[f"gate_{k}"] = v
    st = external_stability_for_task(gate, features, label_col="terminal_expl_correct", task_name="terminal_gate")
    if st:
        st_rows.append({"lens_id": lens_id, "task": "terminal_gate", **st})

    # 7) geometry cluster separation (operator)
    cm2 = cluster_metrics(op, features, label_col="operator_label")
    for k, v in cm2.items():
        res[f"operator_{k}"] = v
    if cm2:
        pca_rows.append({"lens_id": lens_id, "task": "operator_sector", **cm2})

    # 8) controls + summary scores
    i_score = interpretability_score(features)
    s_score = simplicity_score(features)
    stab_score = stability_score_from_rows(st_rows)
    res["interpretability_score"] = i_score
    res["simplicity_score"] = s_score
    res["stability_score"] = stab_score
    # aggregate score emphasizes classification + ranking + stability
    key_metrics = [
        res.get("operator_macro_f1", np.nan),
        res.get("family_macro_f1", np.nan),
        res.get("hfailed_macro_f1", np.nan),
        res.get("rfamily_macro_f1", np.nan),
        res.get("rank_top1_true_H", np.nan),
        res.get("gate_top50_precision", np.nan),
    ]
    vals = [float(v) for v in key_metrics if pd.notna(v)]
    res["overall_score"] = float(np.mean(vals)) if vals else np.nan
    res["overall_with_priors"] = float(
        0.70 * (res["overall_score"] if pd.notna(res["overall_score"]) else 0.0)
        + 0.20 * i_score
        + 0.10 * stab_score
    )

    # baseline beat flags
    res["beats_broad_morphology"] = int((res.get("overall_score", np.nan) or 0.0) > baseline_cache.get("broad", -1e9))
    res["beats_current_gps"] = int((res.get("rank_top1_true_H", np.nan) or 0.0) > baseline_cache.get("gps_rank_top1", -1e9))
    lookahead_rank = baseline_cache.get("lookahead_rank_top1", np.nan)
    if pd.notna(lookahead_rank):
        rv = res.get("rank_top1_true_H", np.nan)
        res["approaches_lookahead3"] = int(pd.notna(rv) and rv >= lookahead_rank - 0.03)
        res["beats_lookahead3"] = int(pd.notna(rv) and rv > lookahead_rank)
    else:
        res["approaches_lookahead3"] = 0
        res["beats_lookahead3"] = 0

    # compression control survival
    comp_features = [f for f in features if infer_family(f) == "compression"]
    res["compression_control_survival"] = int(len(comp_features) < len(features))

    return res, st_rows, shuf_rows, pca_rows, cl_rows


def plot_top_lens_views(
    task_name: str,
    top_lenses: pd.DataFrame,
    data: pd.DataFrame,
    label_col: str,
    out_dir: Path,
) -> None:
    if top_lenses.empty or data.empty or label_col not in data.columns:
        return
    plot_dir = out_dir / "plots" / task_name
    plot_dir.mkdir(parents=True, exist_ok=True)
    for _, row in top_lenses.head(3).iterrows():
        lens_id = str(row["lens_id"])
        feats = str(row["features"]).split("|")
        feats = [f for f in feats if f in data.columns]
        if len(feats) < 2:
            continue
        d = data.dropna(subset=[label_col]).copy()
        x = d[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if x.shape[0] < 8:
            continue
        x = StandardScaler().fit_transform(x)
        y = d[label_col].astype(str).to_numpy()
        # PCA2
        p2 = PCA(n_components=2)
        z2 = p2.fit_transform(x)
        plt.figure(figsize=(6, 5))
        for cls in np.unique(y):
            m = y == cls
            plt.scatter(z2[m, 0], z2[m, 1], s=8, alpha=0.55, label=cls)
        plt.title(f"{task_name} {lens_id} PCA2")
        plt.legend(fontsize=6, loc="best")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{lens_id}_pca2.png", dpi=150)
        plt.close()
        # PCA3
        if x.shape[1] >= 3:
            p3 = PCA(n_components=3)
            z3 = p3.fit_transform(x)
            fig = plt.figure(figsize=(6, 5))
            ax = fig.add_subplot(111, projection="3d")
            for cls in np.unique(y):
                m = y == cls
                ax.scatter(z3[m, 0], z3[m, 1], z3[m, 2], s=8, alpha=0.5, label=cls)
            ax.set_title(f"{task_name} {lens_id} PCA3")
            ax.legend(fontsize=6, loc="best")
            plt.tight_layout()
            plt.savefig(plot_dir / f"{lens_id}_pca3.png", dpi=150)
            plt.close()
        # centroid plot (first two PCA dims)
        cents = {}
        for cls in np.unique(y):
            m = y == cls
            cents[cls] = z2[m].mean(axis=0)
        plt.figure(figsize=(6, 5))
        for cls, cc in cents.items():
            plt.scatter(cc[0], cc[1], s=100, alpha=0.8)
            plt.text(cc[0], cc[1], cls, fontsize=7)
        plt.title(f"{task_name} {lens_id} Centroids")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{lens_id}_centroids.png", dpi=150)
        plt.close()
        # trajectory flow proxy (first feature over sorted sample index)
        f0 = feats[0]
        plt.figure(figsize=(7, 4))
        for cls in np.unique(y):
            s = d.loc[y == cls, f0].apply(pd.to_numeric, errors="coerce").fillna(0.0).sort_values().to_numpy()
            if len(s) > 0:
                plt.plot(np.linspace(0, 1, len(s)), s, alpha=0.7, label=cls)
        plt.title(f"{task_name} {lens_id} Trajectory Flow Proxy")
        plt.legend(fontsize=6, loc="best")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{lens_id}_trajectory_flow.png", dpi=150)
        plt.close()


def _collect_top(summary_df: pd.DataFrame, metric: str, top_n: int = 5) -> pd.DataFrame:
    if summary_df.empty or metric not in summary_df.columns:
        return pd.DataFrame()
    s = summary_df.dropna(subset=[metric]).copy()
    if s.empty:
        return pd.DataFrame()
    return s.sort_values(metric, ascending=False).head(top_n).copy()


def _geometry_sep_score_df(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame()
    s = summary_df.copy()
    if "family_silhouette" not in s.columns:
        s["family_silhouette"] = np.nan
    if "family_centroid_distance_spread_ratio" not in s.columns:
        s["family_centroid_distance_spread_ratio"] = np.nan
    fs = pd.to_numeric(s["family_silhouette"], errors="coerce")
    fr = pd.to_numeric(s["family_centroid_distance_spread_ratio"], errors="coerce")
    fsn = (fs - fs.min()) / (fs.max() - fs.min() + 1e-9)
    frn = (fr - fr.min()) / (fr.max() - fr.min() + 1e-9)
    s["geometry_sep_score"] = 0.5 * fsn + 0.5 * frn
    s = s.dropna(subset=["geometry_sep_score"])
    return s.sort_values("geometry_sep_score", ascending=False)


def _plot_lenses_for_task(
    task_key: str,
    lens_rows: pd.DataFrame,
    data: pd.DataFrame,
    label_col: str,
    task_plot_dir: Path,
    latest_best_dir: Path,
    top_n: int = 5,
) -> Dict[str, List[str]]:
    out = {}
    if lens_rows.empty or data.empty or label_col not in data.columns:
        return out
    task_plot_dir.mkdir(parents=True, exist_ok=True)
    latest_best_dir.mkdir(parents=True, exist_ok=True)

    for _, row in lens_rows.head(top_n).iterrows():
        lens_id = str(row["lens_id"])
        feats = [f for f in str(row["features"]).split("|") if f in data.columns]
        if len(feats) < 2:
            continue

        d = data.dropna(subset=[label_col]).copy()
        x = d[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if x.shape[0] < 8:
            continue
        x = StandardScaler().fit_transform(x)
        y = d[label_col].astype(str).to_numpy()
        files = []

        # PCA2
        p2 = PCA(n_components=2)
        z2 = p2.fit_transform(x)
        plt.figure(figsize=(6, 5))
        for cls in np.unique(y):
            m = y == cls
            plt.scatter(z2[m, 0], z2[m, 1], s=8, alpha=0.55, label=cls)
        plt.title(f"{task_key} {lens_id} PCA2")
        plt.legend(fontsize=6, loc="best")
        plt.tight_layout()
        p = task_plot_dir / f"{lens_id}_pca2.png"
        plt.savefig(p, dpi=150)
        plt.close()
        files.append(str(p.as_posix()))

        # PCA3
        if x.shape[1] >= 3:
            p3 = PCA(n_components=3)
            z3 = p3.fit_transform(x)
            fig = plt.figure(figsize=(6, 5))
            ax = fig.add_subplot(111, projection="3d")
            for cls in np.unique(y):
                m = y == cls
                ax.scatter(z3[m, 0], z3[m, 1], z3[m, 2], s=8, alpha=0.5, label=cls)
            ax.set_title(f"{task_key} {lens_id} PCA3")
            ax.legend(fontsize=6, loc="best")
            plt.tight_layout()
            p = task_plot_dir / f"{lens_id}_pca3.png"
            plt.savefig(p, dpi=150)
            plt.close()
            files.append(str(p.as_posix()))

        # Centroids
        cents = {}
        for cls in np.unique(y):
            m = y == cls
            cents[cls] = z2[m].mean(axis=0)
        plt.figure(figsize=(6, 5))
        for cls, cc in cents.items():
            plt.scatter(cc[0], cc[1], s=100, alpha=0.8)
            plt.text(cc[0], cc[1], cls, fontsize=7)
        plt.title(f"{task_key} {lens_id} Centroids")
        plt.tight_layout()
        p = task_plot_dir / f"{lens_id}_centroids.png"
        plt.savefig(p, dpi=150)
        plt.close()
        files.append(str(p.as_posix()))

        # Flow proxy
        f0 = feats[0]
        plt.figure(figsize=(7, 4))
        for cls in np.unique(y):
            s = d.loc[y == cls, f0].apply(pd.to_numeric, errors="coerce").fillna(0.0).sort_values().to_numpy()
            if len(s) > 0:
                plt.plot(np.linspace(0, 1, len(s)), s, alpha=0.7, label=cls)
        plt.title(f"{task_key} {lens_id} Trajectory Flow Proxy")
        plt.legend(fontsize=6, loc="best")
        plt.tight_layout()
        p = task_plot_dir / f"{lens_id}_trajectory_flow.png"
        plt.savefig(p, dpi=150)
        plt.close()
        files.append(str(p.as_posix()))

        # mirror into latest_best with task prefix
        latest_files = []
        for fp in files:
            src = Path(fp)
            dst = latest_best_dir / f"{task_key}_{src.name}"
            shutil.copy2(src, dst)
            latest_files.append(str(dst.as_posix()))
        out[lens_id] = latest_files
    return out


def refresh_best_plots_and_manifest(
    summary_df: pd.DataFrame,
    datasets: Dict[str, pd.DataFrame],
    checkpoint_index: int,
    total_lenses: int,
) -> None:
    if summary_df.empty:
        return
    PLOTS_LATEST_BEST.mkdir(parents=True, exist_ok=True)
    PLOTS_BY_TASK.mkdir(parents=True, exist_ok=True)

    task_cfg = {
        "operator_sector": ("operator_macro_f1", datasets.get("operator", pd.DataFrame()), "operator_label", PLOTS_BY_TASK / "operator_sector"),
        "shortcut_family": ("family_macro_f1", datasets.get("family", pd.DataFrame()), "family", PLOTS_BY_TASK / "shortcut_family"),
        "h_vs_failed": ("hfailed_macro_f1", datasets.get("h_failed", pd.DataFrame()), "y_h_failed", PLOTS_BY_TASK / "h_vs_failed"),
        "move_ranking": ("rank_top1_true_H", datasets.get("candidate_ranking", pd.DataFrame()), "label_true_h_reachable_h3", PLOTS_BY_TASK / "move_ranking"),
        "overall": ("overall_with_priors", datasets.get("family", pd.DataFrame()), "family", PLOTS_LATEST_BEST),
    }
    geom_sep = _geometry_sep_score_df(summary_df)
    task_cfg["geometry_separation"] = ("geometry_sep_score", datasets.get("family", pd.DataFrame()), "family", PLOTS_BY_TASK / "geometry_separation")

    manifest = {
        "checkpoint_index": int(checkpoint_index),
        "total_searched": int(len(summary_df)),
        "total_lenses_planned": int(total_lenses),
        "generated_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "best_lenses_by_task": {},
    }

    for task_key, (metric, data, label_col, task_dir) in task_cfg.items():
        if task_key == "geometry_separation":
            top = geom_sep.head(5).copy()
        else:
            top = _collect_top(summary_df, metric, top_n=5)
        if top.empty:
            manifest["best_lenses_by_task"][task_key] = []
            continue
        plot_paths = _plot_lenses_for_task(
            task_key=task_key,
            lens_rows=top,
            data=data,
            label_col=label_col,
            task_plot_dir=task_dir,
            latest_best_dir=PLOTS_LATEST_BEST,
            top_n=5,
        )
        rows = []
        for _, r in top.iterrows():
            lid = str(r["lens_id"])
            rows.append(
                {
                    "lens_id": lid,
                    "features": str(r.get("features", "")),
                    "dimension": int(r.get("dimension", 0)) if pd.notna(r.get("dimension", np.nan)) else None,
                    "metric_name": metric,
                    "metric_value": float(r.get(metric, np.nan)) if pd.notna(r.get(metric, np.nan)) else None,
                    "plot_files": plot_paths.get(lid, []),
                }
            )
        manifest["best_lenses_by_task"][task_key] = rows

    OUT_CURRENT_BEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def choose_feature_pool(manifest: pd.DataFrame, limit: int) -> List[str]:
    if manifest.empty:
        return []
    fam_quota = {
        "log-sign": 6,
        "a1a4-delta": 10,
        "p-structure": 8,
        "visibility-basin": 8,
        "h-distance": 8,
        "compression": 6,
        "lookahead-trajectory": 8,
        "candidate-delta": 8,
        "exp-depth": 4,
        "log-depth": 4,
        "other": 8,
    }
    selected = []
    for fam, q in fam_quota.items():
        m = manifest[manifest["feature_family"] == fam].sort_values(["std", "non_null_ratio"], ascending=[False, False])
        selected += m["feature"].head(q).tolist()
    # fallback top variance fill
    all_top = manifest.sort_values(["std", "non_null_ratio"], ascending=[False, False])["feature"].tolist()
    for f in all_top:
        if f not in selected:
            selected.append(f)
        if len(selected) >= limit:
            break
    uniq = []
    seen = set()
    for f in selected:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
        if len(uniq) >= limit:
            break
    return uniq


def parse_combo_sizes(s: str) -> List[int]:
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return sorted(set(out))


def write_checkpoint_state(
    next_index: int,
    total_lenses: int,
    feature_pool_size: int,
    combo_sizes: Sequence[int],
    stage: str = "searching",
    extra: Optional[Dict] = None,
) -> None:
    payload = {
        "next_index": int(next_index),
        "total_lenses": int(total_lenses),
        "feature_pool_size": int(feature_pool_size),
        "combo_sizes": list(combo_sizes),
        "stage": str(stage),
        "updated_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
    }
    if extra:
        payload.update(extra)
    OUT_CKPT.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Exhaustive focused geometry lens search")
    ap.add_argument("--max-combos", type=int, default=0, help="Hard cap on number of evaluated combos (0 = no cap).")
    ap.add_argument("--combo-sizes", type=str, default="3,4,5", help="Comma-separated exhaustive combo sizes.")
    ap.add_argument("--random-larger-combos", type=int, default=5000, help="Random search count for larger (6-10) combos.")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sample-size", type=int, default=0)
    ap.add_argument("--full-run", action="store_true")
    ap.add_argument("--feature-pool-limit", type=int, default=42)
    ap.add_argument("--refresh-best-plots", action="store_true", help="Periodically refresh plots/manifests for current best lenses.")
    ap.add_argument("--refresh-best-plots-only", action="store_true", help="Only regenerate best plots/manifest from existing summary and exit.")
    ap.add_argument("--best-plots-every-checkpoints", type=int, default=4, help="Refresh plots every N checkpoints when --refresh-best-plots is enabled.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(3507)
    np.random.seed(3507)
    resume_start_index = 0
    if args.resume and OUT_CKPT.exists():
        try:
            old_ck = json.loads(OUT_CKPT.read_text(encoding="utf-8"))
            resume_start_index = int(old_ck.get("next_index", 0))
        except Exception:
            resume_start_index = 0
    if args.resume and resume_start_index <= 0 and OUT_SUMMARY.exists() and OUT_SUMMARY.stat().st_size > 0:
        try:
            # Recover resume point from persisted search rows when checkpoint index is stale.
            sm = pd.read_csv(OUT_SUMMARY, usecols=["lens_id"], low_memory=False)
            if not sm.empty:
                resume_start_index = int(len(sm))
        except Exception:
            pass

    # ---- Load inputs ----
    native = read_csv(IN_NATIVE)
    logsign = read_csv(IN_LOGSIGN)
    a1a4 = read_csv(IN_A1A4)
    traj = read_csv(IN_TRAJ_GEOM)
    cand_geom = read_csv(IN_CAND_GEOM)
    ext_cands = read_csv(IN_EXT_CANDS)
    ext_locked = read_csv(IN_EXT_LOCKED)
    fork = read_csv(IN_FORK)
    h2h = read_csv(IN_HEAD2HEAD)
    gate = read_csv(IN_GATE)

    # Build task datasets
    operator_df = logsign.copy()
    if "operator_label" in operator_df.columns:
        operator_df = operator_df[operator_df["operator_label"].astype(str).isin(["ExpMinusLog", "ExpPlusLog", "XMinusLog"])].copy()

    family_df = a1a4.copy()
    if "family" in family_df.columns:
        family_df = family_df[family_df["family"].astype(str).isin(["A", "B", "C", "H"])].copy()

    h_failed_df = a1a4.copy()
    if not h_failed_df.empty and {"is_true_h", "is_failed_h_proxy"}.issubset(set(h_failed_df.columns)):
        h_failed_df = h_failed_df[(h_failed_df["is_true_h"] == 1) | (h_failed_df["is_failed_h_proxy"] == 1)].copy()
        h_failed_df["y_h_failed"] = h_failed_df["is_true_h"].astype(int)
    else:
        h_failed_df = pd.DataFrame()

    r_family_df = native.copy()
    if "family" in r_family_df.columns:
        r_family_df["is_r_family"] = r_family_df["family"].astype(str).str.contains(r"^R", regex=True).astype(int)
        if len(r_family_df["is_r_family"].unique()) < 2:
            r_family_df = pd.DataFrame()

    # candidate ranking dataset: external + controlled + geometry joins
    ranking_df = ext_cands.copy()
    if not ranking_df.empty:
        ranking_df["row_uid"] = ranking_df["state_id"].astype(str) + "||" + ranking_df["candidate_next_expression"].astype(str)
        if not cand_geom.empty:
            cg = cand_geom.copy()
            if "row_uid" not in cg.columns:
                cg["row_uid"] = cg["state_id"].astype(str) + "||" + cg["candidate_next_expression"].astype(str)
            keep = [c for c in cg.columns if c in {"row_uid", "projection_toward_h", "projection_away_failed_h", "distance_to_h_candidate", "distance_to_failed_candidate", "move_vector_norm", "distance_improvement_toward_h"}]
            ranking_df = ranking_df.merge(cg[keep].drop_duplicates("row_uid"), on="row_uid", how="left")
        if not traj.empty:
            tg = traj.copy()
            if "row_uid" not in tg.columns:
                tg["row_uid"] = tg["state_id"].astype(str) + "||" + tg["candidate_next_expression"].astype(str)
            keep = [c for c in tg.columns if c in {"row_uid", "basin_margin_t3", "basin_margin_delta", "distance_to_h_delta", "distance_to_failed_delta", "h3_lookahead_gain", "h4_lookahead_gain"}]
            ranking_df = ranking_df.merge(tg[keep].drop_duplicates("row_uid"), on="row_uid", how="left")
        if not fork.empty:
            fk = fork.copy()
            fk["row_uid"] = fk["state_id"].astype(str) + "||" + fk["candidate_next_expression"].astype(str)
            keep = [c for c in fk.columns if c in {"row_uid", "gps_score", "h3_lookahead_gain", "h4_lookahead_gain", "current_visibility_rank", "delta_visibility_rank"}]
            ranking_df = ranking_df.merge(fk[keep].drop_duplicates("row_uid"), on="row_uid", how="left")

    gate_df = gate.copy()
    if not gate_df.empty:
        gate_df["row_uid"] = gate_df["state_id"].astype(str) + "||" + gate_df["candidate_next_expression"].astype(str)
        if not cand_geom.empty:
            cg = cand_geom.copy()
            if "row_uid" not in cg.columns:
                cg["row_uid"] = cg["state_id"].astype(str) + "||" + cg["candidate_next_expression"].astype(str)
            keep = [c for c in cg.columns if c in {"row_uid", "projection_toward_h", "projection_away_failed_h", "distance_to_h_candidate", "distance_to_failed_candidate"}]
            gate_df = gate_df.merge(cg[keep].drop_duplicates("row_uid"), on="row_uid", how="left")
        if not traj.empty:
            tg = traj.copy()
            if "row_uid" not in tg.columns:
                tg["row_uid"] = tg["state_id"].astype(str) + "||" + tg["candidate_next_expression"].astype(str)
            keep = [c for c in tg.columns if c in {"row_uid", "basin_margin_t3", "distance_to_h_delta", "distance_to_failed_delta", "h3_lookahead_gain", "h4_lookahead_gain"}]
            gate_df = gate_df.merge(tg[keep].drop_duplicates("row_uid"), on="row_uid", how="left")

    datasets = {
        "operator": operator_df,
        "family": family_df,
        "h_failed": h_failed_df,
        "r_family": r_family_df,
        "candidate_ranking": ranking_df,
        "terminal_gate": gate_df,
    }
    if args.sample_size and args.sample_size > 0:
        for k, d in list(datasets.items()):
            if not d.empty and len(d) > args.sample_size:
                datasets[k] = d.sample(n=args.sample_size, random_state=3507).copy()

    # ---- Feature manifest ----
    manifests = []
    for k, d in datasets.items():
        manifests.append(dataset_feature_manifest(k, d))
    manifest_df = pd.concat([m for m in manifests if not m.empty], ignore_index=True) if manifests else pd.DataFrame()
    if manifest_df.empty:
        raise RuntimeError("No usable numeric features discovered for search.")
    # collapse duplicates by max stats
    manifest_df = (
        manifest_df.groupby("feature", as_index=False)
        .agg(
            source_dataset=("source_dataset", lambda s: "|".join(sorted(set(map(str, s))))),
            feature_family=("feature_family", lambda s: Counter(s).most_common(1)[0][0]),
            non_null_ratio=("non_null_ratio", "max"),
            std=("std", "max"),
        )
        .sort_values(["std", "non_null_ratio"], ascending=[False, False])
    )
    write_csv(OUT_MANIFEST, manifest_df)

    feature_pool_limit = args.feature_pool_limit if args.feature_pool_limit > 0 else 42
    pool = choose_feature_pool(manifest_df, limit=feature_pool_limit)
    if len(pool) < 10:
        raise RuntimeError(f"Feature pool too small ({len(pool)}).")

    # ---- Baseline cache ----
    baseline_cache = {"broad": 0.0, "gps_rank_top1": 0.0, "lookahead_rank_top1": np.nan}
    if not h2h.empty:
        s = h2h.copy()
        # approximate broad baseline from mean of available core tasks
        b = s[s["lens"] == "broad_morphology_geometry"]["value"]
        if not b.empty:
            baseline_cache["broad"] = float(b.mean())
    if not ranking_df.empty:
        if "score_lookahead_3_step_model" in ranking_df.columns:
            # direct baseline by choosing top per state
            dd = ranking_df.dropna(subset=["state_id", "score_lookahead_3_step_model", "label_true_h_reachable_h3"]).copy()
            hits = []
            for _, g in dd.groupby("state_id"):
                gg = g.sort_values("score_lookahead_3_step_model", ascending=False)
                hits.append(int(pd.to_numeric(gg.iloc[0]["label_true_h_reachable_h3"], errors="coerce") >= 1))
            if hits:
                baseline_cache["lookahead_rank_top1"] = float(np.mean(hits))
        if "gps_score" in ranking_df.columns:
            dd = ranking_df.dropna(subset=["state_id", "gps_score", "label_true_h_reachable_h3"]).copy()
            hits = []
            for _, g in dd.groupby("state_id"):
                gg = g.sort_values("gps_score", ascending=False)
                hits.append(int(pd.to_numeric(gg.iloc[0]["label_true_h_reachable_h3"], errors="coerce") >= 1))
            if hits:
                baseline_cache["gps_rank_top1"] = float(np.mean(hits))

    # ---- Build combo queue ----
    combo_sizes = parse_combo_sizes(args.combo_sizes)
    all_lenses: List[Tuple[str, ...]] = []
    if args.resume and OUT_QUEUE.exists():
        with OUT_QUEUE.open("rb") as f:
            all_lenses = pickle.load(f)
        write_checkpoint_state(
            next_index=resume_start_index,
            total_lenses=len(all_lenses),
            feature_pool_size=len(pool),
            combo_sizes=combo_sizes,
            stage="queue_loaded_from_cache",
            extra={"queue_cache": str(OUT_QUEUE), "queue_size": len(all_lenses), "resume_next_index": int(resume_start_index)},
        )
    else:
        exhaustive = []
        for k in combo_sizes:
            if k < 3:
                continue
            c_k = list(combinations(pool, k))
            exhaustive.extend(c_k)
            write_checkpoint_state(
                next_index=resume_start_index,
                total_lenses=len(exhaustive),
                feature_pool_size=len(pool),
                combo_sizes=combo_sizes,
                stage="building_queue_exhaustive",
                extra={"combo_size_done": int(k), "exhaustive_count": len(exhaustive), "resume_next_index": int(resume_start_index)},
            )
        max_combos = args.max_combos if args.max_combos and args.max_combos > 0 else 0
        if max_combos > 0 and len(exhaustive) > max_combos:
            rng = np.random.default_rng(3507)
            idx = rng.choice(len(exhaustive), size=max_combos, replace=False)
            exhaustive = [exhaustive[int(i)] for i in idx]
            write_checkpoint_state(
                next_index=resume_start_index,
                total_lenses=len(exhaustive),
                feature_pool_size=len(pool),
                combo_sizes=combo_sizes,
                stage="building_queue_exhaustive_subsampled",
                extra={"max_combos": int(max_combos), "resume_next_index": int(resume_start_index)},
            )

        # random larger combos
        large_combos = []
        n_large = args.random_larger_combos if args.random_larger_combos > 0 else 0
        rng = np.random.default_rng(3511)
        for i in range(n_large):
            k = int(rng.integers(6, min(11, len(pool) + 1)))
            large_combos.append(tuple(sorted(rng.choice(pool, size=k, replace=False).tolist())))
            if (i + 1) % 1000 == 0:
                write_checkpoint_state(
                    next_index=resume_start_index,
                    total_lenses=len(exhaustive) + len(large_combos),
                    feature_pool_size=len(pool),
                    combo_sizes=combo_sizes,
                    stage="building_queue_random_large",
                    extra={"random_large_done": int(i + 1), "random_large_total": int(n_large), "resume_next_index": int(resume_start_index)},
                )

        # greedy forward selection seeds
        greedy_seeds = []
        top_seed_feats = pool[: min(14, len(pool))]
        for base_i, base in enumerate(top_seed_feats[:6], start=1):
            cur = [base]
            cand = [f for f in top_seed_feats if f != base]
            for _ in range(5):
                best_add = None
                best_sc = -1e9
                for f in cand:
                    tmp = cur + [f]
                    lens_id = "greedy_tmp"
                    r, _, _, _, _ = evaluate_lens(lens_id, tmp, datasets, baseline_cache)
                    sc = float(r.get("overall_with_priors", np.nan) if pd.notna(r.get("overall_with_priors", np.nan)) else -1e9)
                    if sc > best_sc:
                        best_sc = sc
                        best_add = f
                if best_add is None:
                    break
                cur.append(best_add)
                cand = [f for f in cand if f != best_add]
            if len(cur) >= 3:
                greedy_seeds.append(tuple(sorted(cur)))
            write_checkpoint_state(
                next_index=resume_start_index,
                total_lenses=len(exhaustive) + len(large_combos) + len(greedy_seeds),
                feature_pool_size=len(pool),
                combo_sizes=combo_sizes,
                stage="building_queue_greedy",
                extra={"greedy_seed_done": int(base_i), "greedy_seed_total": int(min(6, len(top_seed_feats))), "resume_next_index": int(resume_start_index)},
            )

        # beam search expansion from top two-feature pairs
        beam = []
        pair_pool = list(combinations(top_seed_feats, 2))
        pair_rows = []
        for i, p in enumerate(pair_pool[:80], start=1):
            r, _, _, _, _ = evaluate_lens("beam_pair", p, datasets, baseline_cache)
            pair_rows.append((float(r.get("overall_with_priors", -1e9) if pd.notna(r.get("overall_with_priors", np.nan)) else -1e9), p))
            if i % 20 == 0:
                write_checkpoint_state(
                    next_index=resume_start_index,
                    total_lenses=len(exhaustive) + len(large_combos) + len(greedy_seeds),
                    feature_pool_size=len(pool),
                    combo_sizes=combo_sizes,
                    stage="building_queue_beam_pairs",
                    extra={"beam_pairs_done": int(i), "beam_pairs_total": 80, "resume_next_index": int(resume_start_index)},
                )
        pair_rows.sort(reverse=True, key=lambda t: t[0])
        beams = [tuple(sorted(p)) for _, p in pair_rows[:15]]
        for bi in range(3):
            nxt = []
            for b in beams:
                remain = [f for f in top_seed_feats if f not in b]
                for f in remain[:12]:
                    nb = tuple(sorted(b + (f,)))
                    nxt.append(nb)
            scored = []
            for b in nxt[:300]:
                r, _, _, _, _ = evaluate_lens("beam_tmp", b, datasets, baseline_cache)
                scored.append((float(r.get("overall_with_priors", -1e9) if pd.notna(r.get("overall_with_priors", np.nan)) else -1e9), b))
            scored.sort(reverse=True, key=lambda t: t[0])
            beams = [b for _, b in scored[:25]]
            write_checkpoint_state(
                next_index=resume_start_index,
                total_lenses=len(exhaustive) + len(large_combos) + len(greedy_seeds),
                feature_pool_size=len(pool),
                combo_sizes=combo_sizes,
                stage="building_queue_beam_expand",
                extra={"beam_round_done": int(bi + 1), "beam_round_total": 3, "resume_next_index": int(resume_start_index)},
            )
        beam.extend(beams)

        all_lenses = []
        seen = set()
        for c in exhaustive + large_combos + greedy_seeds + beam:
            key = tuple(sorted(c))
            if key not in seen:
                seen.add(key)
                all_lenses.append(key)
        with OUT_QUEUE.open("wb") as f:
            pickle.dump(all_lenses, f, protocol=pickle.HIGHEST_PROTOCOL)
        write_checkpoint_state(
            next_index=resume_start_index,
            total_lenses=len(all_lenses),
            feature_pool_size=len(pool),
            combo_sizes=combo_sizes,
            stage="queue_built_and_cached",
            extra={"queue_cache": str(OUT_QUEUE), "queue_size": len(all_lenses), "resume_next_index": int(resume_start_index)},
        )

    if args.full_run:
        # full-run keeps all planned combos, potentially very long
        pass
    else:
        # non-full default safety cap
        all_lenses = all_lenses[: min(len(all_lenses), 15000)]

    start_idx = 0
    results_rows = []
    stability_rows = []
    shuffled_rows = []
    pca_rows = []
    cl_rows = []

    if args.resume and OUT_CKPT.exists():
        ck = json.loads(OUT_CKPT.read_text(encoding="utf-8"))
        start_idx = int(ck.get("next_index", 0))
        if int(ck.get("resume_next_index", start_idx)) > start_idx:
            start_idx = int(ck.get("resume_next_index", start_idx))
        if OUT_SUMMARY.exists() and OUT_SUMMARY.stat().st_size > 0:
            results_rows = read_csv(OUT_SUMMARY).to_dict(orient="records")
        if OUT_STAB.exists() and OUT_STAB.stat().st_size > 0:
            stability_rows = read_csv(OUT_STAB).to_dict(orient="records")
        if OUT_SHUFFLED.exists() and OUT_SHUFFLED.stat().st_size > 0:
            shuffled_rows = read_csv(OUT_SHUFFLED).to_dict(orient="records")
        if OUT_PCA.exists() and OUT_PCA.stat().st_size > 0:
            pca_rows = read_csv(OUT_PCA).to_dict(orient="records")
        if OUT_CLUST.exists() and OUT_CLUST.stat().st_size > 0:
            cl_rows = read_csv(OUT_CLUST).to_dict(orient="records")

    if args.refresh_best_plots_only:
        summary_df = read_csv(OUT_SUMMARY)
        ck = json.loads(OUT_CKPT.read_text(encoding="utf-8")) if OUT_CKPT.exists() else {"next_index": 0, "total_lenses": 0}
        refresh_best_plots_and_manifest(
            summary_df=summary_df,
            datasets=datasets,
            checkpoint_index=int(ck.get("next_index", 0)),
            total_lenses=int(ck.get("total_lenses", len(summary_df))),
        )
        print(f"Refreshed best plots only from {OUT_SUMMARY}")
        return

    def _eval_idx(i: int, feat_tuple: Tuple[str, ...]):
        lid = f"lens_{i:08d}"
        return evaluate_lens(lid, feat_tuple, datasets, baseline_cache)

    # ---- Main long-running search loop ----
    n_jobs = args.n_jobs
    batch = max(1, int(args.checkpoint_every))
    for start in range(start_idx, len(all_lenses), batch):
        end = min(len(all_lenses), start + batch)
        chunk = all_lenses[start:end]
        out = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            delayed(_eval_idx)(start + i, ft) for i, ft in enumerate(chunk)
        )
        for r, st, sh, pc, cl in out:
            results_rows.append(r)
            stability_rows.extend(st)
            shuffled_rows.extend(sh)
            pca_rows.extend(pc)
            cl_rows.extend(cl)

        # periodic checkpoints
        write_csv(OUT_SUMMARY, pd.DataFrame(results_rows))
        write_csv(OUT_STAB, pd.DataFrame(stability_rows))
        write_csv(OUT_SHUFFLED, pd.DataFrame(shuffled_rows))
        write_csv(OUT_PCA, pd.DataFrame(pca_rows))
        write_csv(OUT_CLUST, pd.DataFrame(cl_rows))
        OUT_CKPT.write_text(
            json.dumps(
                {
                    "next_index": end,
                    "total_lenses": len(all_lenses),
                    "feature_pool_size": len(pool),
                    "combo_sizes": combo_sizes,
                    "stage": "searching",
                    "updated_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[checkpoint] evaluated {end}/{len(all_lenses)} lenses")
        if args.refresh_best_plots:
            ck_num = max(1, end // batch)
            every = max(1, int(args.best_plots_every_checkpoints))
            if ck_num % every == 0:
                summary_ck = pd.DataFrame(results_rows)
                refresh_best_plots_and_manifest(
                    summary_df=summary_ck,
                    datasets=datasets,
                    checkpoint_index=end,
                    total_lenses=len(all_lenses),
                )
                print(f"[refresh-best-plots] updated at checkpoint {end}")

    # ---- Post-processing ----
    summary = pd.DataFrame(results_rows)
    if summary.empty:
        raise RuntimeError("Search produced no results rows.")

    # task winners
    task_specs = {
        "best_operator_sector_lens": "operator_macro_f1",
        "best_shortcut_family_lens": "family_macro_f1",
        "best_h_vs_failed_lens": "hfailed_macro_f1",
        "best_r_family_lens": "rfamily_macro_f1",
        "best_move_ranking_lens": "rank_top1_true_H",
        "best_terminal_explanation_lens": "gate_top50_precision",
        "best_externally_stable_lens": "stability_score",
        "best_overall_small_geometry_lens": "overall_with_priors",
    }
    task_rows = []
    for task, metric in task_specs.items():
        s = summary.dropna(subset=[metric]).copy() if metric in summary.columns else pd.DataFrame()
        if s.empty:
            continue
        best = s.sort_values(metric, ascending=False).iloc[0]
        task_rows.append({"task": task, "metric": metric, "lens_id": best["lens_id"], "value": float(best[metric]), "features": best["features"]})
    top_by_task = pd.DataFrame(task_rows)
    write_csv(OUT_TOP_TASK, top_by_task)

    top_overall = summary.sort_values("overall_with_priors", ascending=False).head(100).copy()
    write_csv(OUT_TOP_OVERALL, top_overall)
    if args.refresh_best_plots:
        refresh_best_plots_and_manifest(
            summary_df=summary,
            datasets=datasets,
            checkpoint_index=len(summary),
            total_lenses=len(all_lenses),
        )

    # frequency of top features
    freq = Counter()
    for fs in top_overall["features"].astype(str):
        for f in fs.split("|"):
            if f:
                freq[f] += 1
    freq_df = pd.DataFrame([{"feature": k, "count_in_top100": v, "feature_family": infer_family(k)} for k, v in freq.items()]).sort_values("count_in_top100", ascending=False)
    write_csv(OUT_FREQ, freq_df)

    # compression controls
    comp_rows = []
    comp_only_feats = manifest_df[manifest_df["feature_family"] == "compression"]["feature"].tolist()
    for k in [3, 4, 5]:
        if len(comp_only_feats) >= k:
            fs = tuple(comp_only_feats[:k])
            r, _, _, _, _ = evaluate_lens(f"compression_only_{k}", fs, datasets, baseline_cache)
            comp_rows.append({"control": "compression_only", "k": k, "overall_with_priors": r.get("overall_with_priors", np.nan), "rank_top1_true_H": r.get("rank_top1_true_H", np.nan)})
    write_csv(OUT_COMPRESS, pd.DataFrame(comp_rows))

    # candidate laws (high-performing small interpretable)
    laws = summary[
        (summary["dimension"] <= 6)
        & (summary["interpretability_score"] >= 0.72)
        & (summary["overall_with_priors"] >= summary["overall_with_priors"].quantile(0.95))
    ].copy()
    if not laws.empty:
        laws["candidate_law"] = "Small interpretable geometry lens with strong cross-task performance."
    write_csv(OUT_LAWS, laws[["lens_id", "dimension", "features", "overall_with_priors", "interpretability_score", "candidate_law"]] if not laws.empty else pd.DataFrame())

    # GPS recommendations
    rec_rows = []
    for _, r in top_overall.head(60).iterrows():
        cat = "experimental_diagnostic_layer"
        if (r.get("rank_top1_true_H", np.nan) or 0.0) >= (baseline_cache.get("lookahead_rank_top1", 1.0) - 0.02):
            cat = "optional_diagnostic_layer"
        if float(r.get("overall_with_priors", 0.0)) >= float(top_overall["overall_with_priors"].quantile(0.98)):
            cat = "optional_diagnostic_layer"
        if float(r.get("stability_score", 0.0)) < 0.45:
            cat = "experimental_diagnostic_layer"
        rec_rows.append(
            {
                "lens_id": r["lens_id"],
                "dimension": int(r["dimension"]),
                "features": r["features"],
                "overall_with_priors": float(r.get("overall_with_priors", np.nan)),
                "gps_recommendation": cat,
                "grammar_dictionary_recommendation": "add_optional" if cat == "optional_diagnostic_layer" and float(r.get("interpretability_score", 0.0)) >= 0.75 else "add_experimental",
            }
        )
    rec_df = pd.DataFrame(rec_rows)
    write_csv(OUT_GPS, rec_df)

    # required questions + decision label
    q = {}
    q["q1_best_small_lenses"] = top_overall.head(10)[["lens_id", "dimension", "features", "overall_with_priors"]].to_dict(orient="records")
    hand_named = summary[summary["features"].astype(str).str.contains("SignedLogImbalance|step1_delta_positive_log_count|distance_to_h_candidate", regex=True, na=False)]
    q["q2_new_vs_hand_designed"] = "yes" if not top_overall.empty and (top_overall.iloc[0]["lens_id"] not in set(hand_named["lens_id"])) else "unclear"
    q["q3_most_frequent_top_features"] = freq_df.head(20).to_dict(orient="records") if not freq_df.empty else []
    q["q4_external_stability"] = pd.DataFrame(stability_rows).groupby("lens_id", as_index=False)["external_drift"].mean().sort_values("external_drift").head(20).to_dict(orient="records") if stability_rows else []
    q["q5_approach_lookahead_graph"] = int((summary.get("approaches_lookahead3", pd.Series(dtype=float)) == 1).sum()) if "approaches_lookahead3" in summary.columns else 0
    q["q6_new_candidate_geometric_laws"] = laws[["lens_id", "features"]].head(20).to_dict(orient="records") if not laws.empty else []
    q["q7_gps_additions"] = rec_df.head(25).to_dict(orient="records") if not rec_df.empty else []
    q["q8_grammar_dictionary_additions"] = rec_df[rec_df["grammar_dictionary_recommendation"] != "add_experimental"].head(25).to_dict(orient="records") if not rec_df.empty else []
    q["q9_broad_morphology_dilution"] = "yes" if float(summary["beats_broad_morphology"].mean()) > 0.5 else "unclear"

    # decision label
    if not top_overall.empty and float(top_overall.iloc[0].get("stability_score", 0.0)) >= 0.55 and float(top_overall.iloc[0].get("overall_with_priors", 0.0)) > 0.80:
        decision = "A. new strong focused geometry lenses found"
    elif not top_overall.empty and float(top_overall.iloc[0].get("overall_with_priors", 0.0)) > 0.70:
        decision = "C. focused geometry helps but no new robust lenses"
    elif not top_overall.empty:
        decision = "D. mostly artifacts / unstable"
    else:
        decision = "E. inconclusive due to compute/support"

    results_json = {
        "decision_label": decision,
        "required_questions": q,
        "safe_target_claim": "Exhaustive focused-geometry search tests whether EML rewrite behavior is governed by small interpretable coordinate systems that outperform broad aggregate feature spaces.",
        "caveats": [
            "Empirical exploratory evidence.",
            "No causality claim.",
            "No universality claim.",
            "No theorem claim.",
            "No Lean core or theorem-stack changes.",
        ],
        "run_config": vars(args),
        "feature_pool_size": len(pool),
        "searched_lens_count": int(len(summary)),
    }
    OUT_JSON.write_text(json.dumps(results_json, indent=2), encoding="utf-8")

    # top-lens plots for major tasks
    plot_top_lens_views("operator_sector", top_overall.sort_values("operator_macro_f1", ascending=False), datasets["operator"], "operator_label", OUT_DIR)
    plot_top_lens_views("shortcut_family", top_overall.sort_values("family_macro_f1", ascending=False), datasets["family"], "family", OUT_DIR)
    plot_top_lens_views("h_vs_failed", top_overall.sort_values("hfailed_macro_f1", ascending=False), datasets["h_failed"], "y_h_failed", OUT_DIR)
    plot_top_lens_views("candidate_move_ranking", top_overall.sort_values("rank_top1_true_H", ascending=False), datasets["candidate_ranking"], "label_true_h_reachable_h3", OUT_DIR)
    plot_top_lens_views("terminal_gate", top_overall.sort_values("gate_top50_precision", ascending=False), datasets["terminal_gate"], "terminal_expl_correct", OUT_DIR)

    # report
    report_lines = [
        "# EML Exhaustive Focused Geometry Search",
        "",
        "## Goal",
        "Search for best small interpretable geometry lenses across EML rewrite tasks using exhaustive (3-5) and heuristic (6-10) combinations.",
        "",
        "## Run summary",
        f"- Feature pool size: **{len(pool)}**",
        f"- Searched lenses: **{len(summary)}**",
        f"- Decision label: **{decision}**",
        "",
        "## Required questions",
        f"1. Best small lenses: `{q['q1_best_small_lenses'][:8]}`",
        f"2. New focused lenses outperform hand-designed set: **{q['q2_new_vs_hand_designed']}**",
        f"3. Most frequent top features: `{q['q3_most_frequent_top_features'][:12]}`",
        f"4. External stability highlights: `{q['q4_external_stability'][:12]}`",
        f"5. Lenses approaching lookahead3/graph-context in ranking count: **{q['q5_approach_lookahead_graph']}**",
        f"6. New candidate geometric laws: `{q['q6_new_candidate_geometric_laws'][:12]}`",
        f"7. GPS additions: `{q['q7_gps_additions'][:12]}`",
        f"8. Grammar dictionary additions: `{q['q8_grammar_dictionary_additions'][:12]}`",
        f"9. Broad morphology dilution signal: **{q['q9_broad_morphology_dilution']}**",
        "",
        "## Safe target claim",
        results_json["safe_target_claim"],
        "",
        "## Caveats",
        "- Empirical exploratory evidence.",
        "- No causality claim.",
        "- No universality claim.",
        "- No theorem claim.",
        "- No Lean core or theorem-stack changes.",
    ]
    OUT_REPORT.write_text("\n".join(report_lines).strip() + "\n", encoding="utf-8")

    disc_lines = [
        "# EML Discovered Focused Geometry Lenses",
        "",
        "Top automatically discovered small lenses and their interpretability/stability profiles.",
        "",
    ]
    for _, r in top_overall.head(30).iterrows():
        disc_lines.append(
            f"- `{r['lens_id']}` (k={int(r['dimension'])}, score={float(r.get('overall_with_priors', np.nan)):.4f}, interpretability={float(r.get('interpretability_score', np.nan)):.3f}, stability={float(r.get('stability_score', np.nan)):.3f}): `{r['features']}`"
        )
    OUT_DISC.write_text("\n".join(disc_lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_MANIFEST}")
    print(f"Wrote {OUT_SUMMARY}")
    print(f"Wrote {OUT_TOP_TASK}")
    print(f"Wrote {OUT_TOP_OVERALL}")
    print(f"Wrote {OUT_STAB}")
    print(f"Wrote {OUT_SHUFFLED}")
    print(f"Wrote {OUT_COMPRESS}")
    print(f"Wrote {OUT_PCA}")
    print(f"Wrote {OUT_FREQ}")
    print(f"Wrote {OUT_CLUST}")
    print(f"Wrote {OUT_LAWS}")
    print(f"Wrote {OUT_GPS}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Wrote {OUT_DISC}")


if __name__ == "__main__":
    main()

