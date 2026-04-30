import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

try:
    import plotly.express as px  # type: ignore
except Exception:
    px = None

try:
    import umap  # type: ignore
except Exception:
    umap = None

import run_eml_multiscale_phase2 as m2


SECTORS = ["ExpMinusLog", "ExpPlusLog", "XMinusLog"]
SECTOR_COLORS = {"ExpMinusLog": "blue", "ExpPlusLog": "orange", "XMinusLog": "green"}

OUT_DIR = Path("phase3_outputs") / "operator_sector_geometry_validation"
OUT_COORDS = OUT_DIR / "operator_sector_pca_coordinates.csv"
OUT_COORDS_ALIAS = OUT_DIR / "pca_3d_coordinates.csv"
OUT_PLOT_PNG = OUT_DIR / "operator_sector_pca_plot.png"
OUT_PLOT_HTML = OUT_DIR / "operator_sector_pca_plot.html"
OUT_METRICS = OUT_DIR / "operator_sector_separation_metrics.csv"
OUT_CLASSIFIER = OUT_DIR / "operator_sector_classifier_scores.csv"
OUT_CONFUSION = OUT_DIR / "operator_sector_confusion_matrix.csv"
OUT_LOADINGS = OUT_DIR / "operator_sector_pca_loadings.csv"
OUT_IMPORTANCE = OUT_DIR / "operator_sector_feature_importance.csv"
OUT_SHUFFLED = OUT_DIR / "operator_sector_shuffled_control.csv"
OUT_ABLATION = OUT_DIR / "operator_sector_feature_group_ablation.csv"
OUT_TRAJ = OUT_DIR / "operator_sector_trajectory_geometry.csv"
OUT_JSON = OUT_DIR / "operator_sector_geometry_validation_results.json"
OUT_REPORT = OUT_DIR / "EML_OPERATOR_SECTOR_GEOMETRY_VALIDATION_REPORT.md"


def f(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
        return
    df.to_csv(path, index=False)


def detect_explicit_geo_inputs() -> Tuple[pd.DataFrame, str, str]:
    candidates = [
        Path("phase3_outputs") / "operator_sector_geometry_validation" / "geoFeatureData.csv",
        Path("phase3_outputs") / "operator_sector_geometry_validation" / "geo_feature_data.csv",
        Path("phase3_outputs") / "operator_sector_geometry_validation" / "operator_sector_feature_table.csv",
        Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv",
    ]
    for p in candidates:
        d = read_csv(p)
        if d.empty:
            continue
        cols = set(d.columns)
        label_col = ""
        for c in ["geoLabels", "label", "operator_label", "operator", "sector"]:
            if c in cols:
                label_col = c
                break
        if not label_col:
            continue
        labels = set(d[label_col].astype(str).unique().tolist())
        if set(SECTORS).issubset(labels):
            return d.copy(), str(p), label_col
    return pd.DataFrame(), "", ""


def build_equivalent_operator_dataset(
    n_seeds_per_operator: int = 180, depth: int = 8, max_states_per_layer: int = 100
) -> pd.DataFrame:
    rows = []
    for op_idx, op in enumerate(SECTORS):
        rng = np.random.default_rng(3507 + op_idx * 111)
        leaves = [f"x{i}" for i in range(1, 11)]
        for seed_idx in range(n_seeds_per_operator):
            py_rng = np.random.default_rng(int(rng.integers(1, 10_000_000)))
            # Bridge numpy RNG to python-random expected APIs by deterministic seed.
            import random

            rr = random.Random(int(py_rng.integers(1, 10_000_000)))
            seed = m2.random_plus_tree(rr, leaves, max_depth=4, stop_p=0.32, d=0)
            layers = m2.gen_layers(seed, op, depth=depth, max_states_per_layer=max_states_per_layer, rng=rr)
            chain_id = f"{op}::seed{seed_idx:04d}"
            for layer_idx, states in enumerate(layers):
                agg = m2.aggregate_layer_features(states)
                row = {
                    "source_table": "equivalent_synthetic_operator_dataset",
                    "operator_label": op,
                    "chain_id": chain_id,
                    "seed_id": seed_idx,
                    "layer_index": layer_idx,
                    "layer_state_count": len(states),
                }
                row.update({k: f(v) for k, v in agg.items()})
                rows.append(row)
    return pd.DataFrame(rows)


def infer_feature_columns(df: pd.DataFrame, label_col: str) -> List[str]:
    meta_cols = {
        label_col,
        "source_table",
        "chain_id",
        "seed_id",
        "layer_index",
        "layer_state_count",
        "row_id",
        "state_id",
    }
    num_cols = []
    for c in df.columns:
        if c in meta_cols:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if float(s.notna().mean()) >= 0.90:
            num_cols.append(c)
    return sorted(num_cols)


def nearest_centroid_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    cent = {}
    for k in np.unique(y_train):
        cent[int(k)] = np.mean(x_train[y_train == k], axis=0)
    preds = []
    for x in x_test:
        best_k = None
        best_d = 1e30
        for k, c in cent.items():
            d = float(np.linalg.norm(x - c))
            if d < best_d:
                best_d = d
                best_k = int(k)
        preds.append(best_k if best_k is not None else int(y_train[0]))
    return np.asarray(preds, dtype=int)


def evaluate_models(x: np.ndarray, y: np.ndarray, rep_name: str, seed: int = 3507) -> Tuple[List[Dict], Dict[str, np.ndarray]]:
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.30, random_state=seed, stratify=y)
    rows = []
    confusion_payload = {}

    # nearest centroid
    y_hat_nc = nearest_centroid_predict(x_tr, y_tr, x_te)
    rows.append(
        {
            "representation": rep_name,
            "model": "nearest_centroid",
            "accuracy": accuracy_score(y_te, y_hat_nc),
            "macro_f1": f1_score(y_te, y_hat_nc, average="macro"),
        }
    )
    confusion_payload[f"{rep_name}::nearest_centroid"] = confusion_matrix(y_te, y_hat_nc)

    # linear classifier
    lin = LinearSVC(random_state=seed, class_weight="balanced")
    lin.fit(x_tr, y_tr)
    y_hat_lin = lin.predict(x_te)
    rows.append(
        {
            "representation": rep_name,
            "model": "linear_svc",
            "accuracy": accuracy_score(y_te, y_hat_lin),
            "macro_f1": f1_score(y_te, y_hat_lin, average="macro"),
        }
    )
    confusion_payload[f"{rep_name}::linear_svc"] = confusion_matrix(y_te, y_hat_lin)

    # logistic
    logi = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    logi.fit(x_tr, y_tr)
    y_hat_log = logi.predict(x_te)
    rows.append(
        {
            "representation": rep_name,
            "model": "logistic_regression",
            "accuracy": accuracy_score(y_te, y_hat_log),
            "macro_f1": f1_score(y_te, y_hat_log, average="macro"),
        }
    )
    confusion_payload[f"{rep_name}::logistic_regression"] = confusion_matrix(y_te, y_hat_log)

    # random forest
    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=seed,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    rf.fit(x_tr, y_tr)
    y_hat_rf = rf.predict(x_te)
    rows.append(
        {
            "representation": rep_name,
            "model": "random_forest",
            "accuracy": accuracy_score(y_te, y_hat_rf),
            "macro_f1": f1_score(y_te, y_hat_rf, average="macro"),
        }
    )
    confusion_payload[f"{rep_name}::random_forest"] = confusion_matrix(y_te, y_hat_rf)
    return rows, confusion_payload


def feature_groups(feature_cols: List[str]) -> Dict[str, List[str]]:
    head = [c for c in feature_cols if c.startswith("head_hist_")]
    depth = [c for c in feature_cols if c.startswith("depth_hist_")]
    count_basic = [c for c in feature_cols if c in {"exp_count", "total_log_count", "neg_log_count", "pos_log_count", "p_count"}]
    branch_geom = [c for c in feature_cols if c.startswith("p_depth_hist_") or c.startswith("pair_")]
    compression = [c for c in feature_cols if c in {"repeat_neg_log", "tree_depth", "internal_count", "leaf_count"}]
    out = {
        "head_histograms_only": head,
        "depth_histograms_only": depth,
        "exp_log_p_counts_only": count_basic,
        "branch_geometry_only": branch_geom,
        "compression_features_only": compression,
    }
    return {k: v for k, v in out.items() if v}


def top_loadings(pca: PCA, feature_cols: List[str], topn: int = 25) -> pd.DataFrame:
    rows = []
    comp_n = min(3, pca.components_.shape[0])
    for i in range(comp_n):
        w = pca.components_[i]
        order = np.argsort(np.abs(w))[::-1][:topn]
        for rank, idx in enumerate(order, start=1):
            rows.append(
                {
                    "component": f"PC{i+1}",
                    "feature": feature_cols[idx],
                    "loading": float(w[idx]),
                    "abs_loading": float(abs(w[idx])),
                    "rank": rank,
                }
            )
    return pd.DataFrame(rows)


def operator_enrichment(df: pd.DataFrame, feature_cols: List[str], label_col: str) -> pd.DataFrame:
    rows = []
    for op in SECTORS:
        g = df[df[label_col].astype(str) == op]
        o = df[df[label_col].astype(str) != op]
        if g.empty or o.empty:
            continue
        for c in feature_cols:
            sg = pd.to_numeric(g[c], errors="coerce").fillna(0.0)
            so = pd.to_numeric(o[c], errors="coerce").fillna(0.0)
            mu_g = float(sg.mean())
            mu_o = float(so.mean())
            sd = float(np.sqrt(0.5 * (sg.var() + so.var()) + 1e-9))
            z = (mu_g - mu_o) / max(sd, 1e-9)
            rows.append({"operator_label": op, "feature": c, "mean_diff": mu_g - mu_o, "z_effect": z})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["abs_z"] = out["z_effect"].abs()
    return out.sort_values(["operator_label", "abs_z"], ascending=[True, False]).reset_index(drop=True)


def build_pca_plot(coords: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    for op in SECTORS:
        g = coords[coords["operator_label"].astype(str) == op]
        if g.empty:
            continue
        ax.scatter(
            g["pca1"].to_numpy(),
            g["pca2"].to_numpy(),
            g["pca3"].to_numpy(),
            s=10,
            alpha=0.55,
            c=SECTOR_COLORS.get(op, "gray"),
            label=op,
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("Operator sectors in 3D PCA morphology space")
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(OUT_PLOT_PNG, dpi=180)
    plt.close(fig)

    if px is not None:
        fig_html = px.scatter_3d(
            coords,
            x="pca1",
            y="pca2",
            z="pca3",
            color="operator_label",
            color_discrete_map=SECTOR_COLORS,
            hover_data=["row_id", "chain_id", "layer_index"],
            title="Operator sectors in 3D PCA morphology space",
        )
        fig_html.write_html(str(OUT_PLOT_HTML), include_plotlyjs="cdn")


def compute_separation_metrics(coords: pd.DataFrame, y: np.ndarray, label_encoder: LabelEncoder, evr: np.ndarray) -> pd.DataFrame:
    rows = []
    x3 = coords[["pca1", "pca2", "pca3"]].to_numpy(dtype=float)
    rows.append({"metric": "pca_explained_variance_pc1", "value": float(evr[0] if len(evr) > 0 else float("nan"))})
    rows.append({"metric": "pca_explained_variance_pc2", "value": float(evr[1] if len(evr) > 1 else float("nan"))})
    rows.append({"metric": "pca_explained_variance_pc3", "value": float(evr[2] if len(evr) > 2 else float("nan"))})
    rows.append(
        {
            "metric": "pca_explained_variance_pc1_pc2_pc3_total",
            "value": float(np.sum(evr[:3])) if len(evr) >= 3 else float(np.sum(evr)),
        }
    )
    if len(np.unique(y)) >= 2 and len(coords) >= 30:
        rows.append({"metric": "silhouette_score_pca3", "value": float(silhouette_score(x3, y))})
        rows.append({"metric": "davies_bouldin_score_pca3", "value": float(davies_bouldin_score(x3, y))})

    centroids = {}
    for k in np.unique(y):
        mk = y == k
        c = np.mean(x3[mk], axis=0)
        op = str(label_encoder.inverse_transform([int(k)])[0])
        centroids[op] = c
        rows.append({"metric": f"centroid_{op}_pc1", "value": float(c[0])})
        rows.append({"metric": f"centroid_{op}_pc2", "value": float(c[1])})
        rows.append({"metric": f"centroid_{op}_pc3", "value": float(c[2])})
        within = float(np.mean(np.linalg.norm(x3[mk] - c, axis=1)))
        rows.append({"metric": f"within_cluster_variance_{op}", "value": within})

    ops = sorted(centroids.keys())
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            d = float(np.linalg.norm(centroids[ops[i]] - centroids[ops[j]]))
            rows.append({"metric": f"pairwise_centroid_distance_{ops[i]}__{ops[j]}", "value": d})
    return pd.DataFrame(rows)


def shuffled_label_control(
    x: np.ndarray,
    y: np.ndarray,
    representations: Dict[str, np.ndarray],
    repeats: int = 20,
    seed: int = 3507,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for rep_name, xr in representations.items():
        if len(xr) != len(y):
            continue
        base_scores, _ = evaluate_models(xr, y, rep_name, seed=seed)
        for m in ["nearest_centroid", "linear_svc", "logistic_regression", "random_forest"]:
            true_acc = float(next((r["accuracy"] for r in base_scores if r["model"] == m), float("nan")))
            shuf_accs = []
            for i in range(repeats):
                ys = np.asarray(y).copy()
                rng.shuffle(ys)
                sc, _ = evaluate_models(xr, ys, rep_name, seed=seed + i + 1)
                val = float(next((r["accuracy"] for r in sc if r["model"] == m), float("nan")))
                shuf_accs.append(val)
            rows.append(
                {
                    "representation": rep_name,
                    "model": m,
                    "true_accuracy": true_acc,
                    "shuffled_accuracy_mean": float(np.mean(shuf_accs)),
                    "shuffled_accuracy_std": float(np.std(shuf_accs)),
                    "accuracy_gap_vs_shuffle": true_acc - float(np.mean(shuf_accs)),
                    "shuffle_repeats": repeats,
                }
            )
    return pd.DataFrame(rows)


def trajectory_geometry(coords: pd.DataFrame) -> pd.DataFrame:
    if "chain_id" not in coords.columns or "layer_index" not in coords.columns:
        return pd.DataFrame()
    c = coords.copy()
    c["chain_id"] = c["chain_id"].astype(str)
    c = c[c["chain_id"].str.len() > 0].copy()
    if c.empty:
        return pd.DataFrame()
    c = c.sort_values(["operator_label", "chain_id", "layer_index"]).reset_index(drop=True)
    rows = []
    op_vectors = {}
    for (op, cid), g in c.groupby(["operator_label", "chain_id"]):
        if len(g) < 2:
            continue
        p = g[["pca1", "pca2", "pca3"]].to_numpy(dtype=float)
        d = np.diff(p, axis=0)
        net = p[-1] - p[0]
        path = float(np.sum(np.linalg.norm(d, axis=1)))
        net_norm = float(np.linalg.norm(net))
        straight = net_norm / max(path, 1e-9)
        rows.append(
            {
                "record_type": "chain",
                "operator_label": op,
                "chain_id": cid,
                "path_length": path,
                "net_displacement": net_norm,
                "straightness": straight,
                "flow_pc1": float(net[0]),
                "flow_pc2": float(net[1]),
                "flow_pc3": float(net[2]),
            }
        )
    chain_df = pd.DataFrame(rows)
    if chain_df.empty:
        return chain_df

    for op, g in chain_df.groupby("operator_label"):
        v = g[["flow_pc1", "flow_pc2", "flow_pc3"]].to_numpy(dtype=float)
        op_vectors[op] = np.mean(v, axis=0)
        rows.append(
            {
                "record_type": "operator_mean_flow",
                "operator_label": op,
                "chain_id": "",
                "path_length": float(g["path_length"].mean()),
                "net_displacement": float(g["net_displacement"].mean()),
                "straightness": float(g["straightness"].mean()),
                "flow_pc1": float(op_vectors[op][0]),
                "flow_pc2": float(op_vectors[op][1]),
                "flow_pc3": float(op_vectors[op][2]),
            }
        )
    ops = sorted(op_vectors.keys())
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            a = op_vectors[ops[i]]
            b = op_vectors[ops[j]]
            na = float(np.linalg.norm(a))
            nb = float(np.linalg.norm(b))
            if na < 1e-9 or nb < 1e-9:
                ang = float("nan")
            else:
                cang = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
                ang = float(math.degrees(math.acos(cang)))
            rows.append(
                {
                    "record_type": "operator_flow_pair",
                    "operator_label": f"{ops[i]}__{ops[j]}",
                    "chain_id": "",
                    "path_length": float("nan"),
                    "net_displacement": float(np.linalg.norm(a - b)),
                    "straightness": float("nan"),
                    "flow_pc1": float("nan"),
                    "flow_pc2": float("nan"),
                    "flow_pc3": float("nan"),
                    "flow_angle_deg": ang,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Load explicit geoFeatureData/geoLabels if present; else build equivalent table.
    explicit_df, src_path, label_col = detect_explicit_geo_inputs()
    if explicit_df.empty:
        df = build_equivalent_operator_dataset(n_seeds_per_operator=180, depth=8, max_states_per_layer=100)
        label_col = "operator_label"
        data_source = "equivalent_synthetic_operator_dataset_from_multiscale_generator"
    else:
        df = explicit_df.copy()
        df["operator_label"] = df[label_col].astype(str)
        label_col = "operator_label"
        data_source = f"explicit_input::{src_path}"

    df = df[df[label_col].astype(str).isin(SECTORS)].copy()
    if df.empty:
        raise RuntimeError("No rows available for operator sectors ExpMinusLog/ExpPlusLog/XMinusLog.")

    if "row_id" not in df.columns:
        df["row_id"] = np.arange(len(df)).astype(str)
    if "chain_id" not in df.columns:
        df["chain_id"] = ""
    if "layer_index" not in df.columns:
        df["layer_index"] = np.nan

    feature_cols = infer_feature_columns(df, label_col)
    if len(feature_cols) < 8:
        raise RuntimeError("Insufficient numeric morphology features for PCA/operator geometry validation.")

    x_raw = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler(with_mean=True, with_std=True)
    x_std = scaler.fit_transform(x_raw)

    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str).to_numpy())

    # 2) PCA and reconstruction plots.
    pca3 = PCA(n_components=3, random_state=3507)
    x_pca3 = pca3.fit_transform(x_std)
    coords = df[["row_id", "chain_id", "layer_index", label_col]].copy()
    coords = coords.rename(columns={label_col: "operator_label"})
    coords["pca1"] = x_pca3[:, 0]
    coords["pca2"] = x_pca3[:, 1]
    coords["pca3"] = x_pca3[:, 2]
    write_csv(OUT_COORDS, coords)
    write_csv(OUT_COORDS_ALIAS, coords)
    build_pca_plot(coords)

    # Separation metrics
    sep_df = compute_separation_metrics(coords, y, le, pca3.explained_variance_ratio_)
    write_csv(OUT_METRICS, sep_df)

    # 3) Robustness across spaces/dims
    reps: Dict[str, np.ndarray] = {"raw_standardized": x_std, "pca2": PCA(n_components=2, random_state=3507).fit_transform(x_std), "pca3": x_pca3}
    for k in [5, 10]:
        kk = min(k, x_std.shape[1])
        reps[f"pca{kk}"] = PCA(n_components=kk, random_state=3507).fit_transform(x_std)
    if umap is not None:
        try:
            reps["umap2"] = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.10, random_state=3507).fit_transform(x_std)
        except Exception:
            pass

    classifier_rows = []
    confusion_rows = []
    for rep_name, xr in reps.items():
        sc_rows, cfs = evaluate_models(xr, y, rep_name, seed=3507)
        classifier_rows.extend(sc_rows)
        for key, cm in cfs.items():
            rep, model = key.split("::")
            for i_true in range(cm.shape[0]):
                for i_pred in range(cm.shape[1]):
                    confusion_rows.append(
                        {
                            "representation": rep,
                            "model": model,
                            "true_label": le.inverse_transform([i_true])[0],
                            "pred_label": le.inverse_transform([i_pred])[0],
                            "count": int(cm[i_true, i_pred]),
                        }
                    )
    classifier_df = pd.DataFrame(classifier_rows).sort_values(["representation", "accuracy"], ascending=[True, False]).reset_index(drop=True)
    write_csv(OUT_CLASSIFIER, classifier_df)
    write_csv(OUT_CONFUSION, pd.DataFrame(confusion_rows))

    # 4) PC loadings + feature importance + enriched signatures
    load_df = top_loadings(pca3, feature_cols, topn=30)
    write_csv(OUT_LOADINGS, load_df)

    rf = RandomForestClassifier(
        n_estimators=500,
        random_state=3507,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    rf.fit(x_std, y)
    imp_df = pd.DataFrame({"feature": feature_cols, "rf_importance": rf.feature_importances_}).sort_values("rf_importance", ascending=False)
    enrich_df = operator_enrichment(df, feature_cols, label_col)
    if not enrich_df.empty:
        top_enrich = enrich_df.groupby("operator_label").head(25).copy()
        imp_out = imp_df.merge(top_enrich, on="feature", how="left")
    else:
        imp_out = imp_df.copy()
    write_csv(OUT_IMPORTANCE, imp_out)

    # 5) Shuffled controls
    shuf_df = shuffled_label_control(x_std, y, reps, repeats=20, seed=3507)
    write_csv(OUT_SHUFFLED, shuf_df)

    # 6) Feature-group ablations
    ab_rows = []
    groups = feature_groups(feature_cols)
    for gname, gcols in groups.items():
        xg = df[gcols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        xg = StandardScaler(with_mean=True, with_std=True).fit_transform(xg)
        scores, _ = evaluate_models(xg, y, rep_name=f"group::{gname}", seed=3507)
        for r in scores:
            ab_rows.append({"feature_group": gname, **r, "n_features": len(gcols)})
    ab_df = pd.DataFrame(ab_rows).sort_values(["feature_group", "accuracy"], ascending=[True, False]).reset_index(drop=True)
    write_csv(OUT_ABLATION, ab_df)

    # 7) Trajectory direction analysis (if sequential rows exist)
    traj_df = pd.DataFrame()
    if pd.to_numeric(df["layer_index"], errors="coerce").notna().sum() >= 30 and df["chain_id"].astype(str).str.len().sum() > 0:
        traj_df = trajectory_geometry(coords)
        write_csv(OUT_TRAJ, traj_df)

    # --- Required questions and law-candidate framing ---
    q1_sep = "yes" if (
        f(sep_df.loc[sep_df["metric"] == "silhouette_score_pca3", "value"].mean(), 0.0) > 0.12
        and f(classifier_df[(classifier_df["representation"] == "pca3") & (classifier_df["model"] == "nearest_centroid")]["accuracy"].mean(), 0.0) > 0.55
    ) else "weak_or_partial"
    q2_top_load = load_df.groupby("component").head(5)["feature"].tolist() if not load_df.empty else []
    q3_raw_vs_pca = "survives_in_raw_space" if (
        f(classifier_df[(classifier_df["representation"] == "raw_standardized") & (classifier_df["model"] == "logistic_regression")]["accuracy"].mean(), 0.0)
        >= f(classifier_df[(classifier_df["representation"] == "pca3") & (classifier_df["model"] == "logistic_regression")]["accuracy"].mean(), 0.0) - 0.05
    ) else "mostly_visible_in_projected_space"
    q4_shuffle = "yes" if (not shuf_df.empty and float(shuf_df["accuracy_gap_vs_shuffle"].mean()) > 0.15) else "unclear"
    flow_pairs = traj_df[traj_df["record_type"] == "operator_flow_pair"].copy() if not traj_df.empty else pd.DataFrame()
    q5_traj = "yes" if (not flow_pairs.empty and f(flow_pairs["flow_angle_deg"].mean(), 0.0) > 20.0) else "not_available_or_weak"
    q6_law = "provisional_candidate" if (q1_sep == "yes" and q4_shuffle == "yes") else "not_yet"
    q7_add_to_gps = "yes_experimental" if q6_law == "provisional_candidate" else "not_yet"

    # Comparison framing against prior geometry experiments
    comparison_note = {
        "previous_geometry_focus": ["basin geometry", "candidate move geometry"],
        "this_experiment_focus": "operator-sector geometry",
        "relationship": "complementary layer: operator-family region/flow structure on top of basin/move geometry.",
    }

    results = {
        "data_source": data_source,
        "row_count": int(len(df)),
        "feature_count": int(len(feature_cols)),
        "operator_counts": df[label_col].astype(str).value_counts().to_dict(),
        "required_questions": {
            "q1_original_pca_quantitative_separation": q1_sep,
            "q2_features_driving_separation": q2_top_load,
            "q3_separation_robust_raw_vs_pca": q3_raw_vs_pca,
            "q4_separation_survives_shuffled_controls": q4_shuffle,
            "q5_operator_trajectory_direction_differences": q5_traj,
            "q6_operator_sector_geometric_law_candidate": q6_law,
            "q7_add_operator_sector_geometry_to_grammar_gps": q7_add_to_gps,
        },
        "previous_results_comparison": comparison_note,
        "safe_target_claim": "Operator-sector geometry validation tests whether the 3D PCA separation seen in the original plots reflects real morphology-space structure separating rewrite operator families.",
        "caveat": "This is empirical geometry evidence, not a formal theorem. No Lean core or theorem-stack changes.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Report
    lines = [
        "# EML Operator-Sector Geometry Validation",
        "",
        "## Goal",
        "Reproduce and quantify 3D PCA separation between ExpMinusLog, ExpPlusLog, and XMinusLog operator sectors in morphology space.",
        "",
        "## Data source",
        f"- `{data_source}`",
        f"- Rows analyzed: `{len(df)}`",
        f"- Numeric features: `{len(feature_cols)}`",
        "",
        "## Required questions",
        f"1. Quantitative separation in original PCA geometry: **{q1_sep}**.",
        f"2. Features driving separation (top PC loadings): `{q2_top_load[:12]}`.",
        f"3. Robust in raw space vs PCA-only: **{q3_raw_vs_pca}**.",
        f"4. Survives shuffled controls: **{q4_shuffle}**.",
        f"5. Distinct trajectory directions by operator (when sequential rows available): **{q5_traj}**.",
        f"6. Operator-sector geometric law candidate status: **{q6_law}**.",
        f"7. Add to grammar/GPS: **{q7_add_to_gps}**.",
        "",
        "## Connection to prior geometry work",
        "- Earlier experiments were mainly basin geometry and candidate-move geometry.",
        "- This experiment isolates operator-sector geometry and tests whether operator families occupy and move through distinct morphology regions.",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
        "",
        "## Caveat",
        "- This is empirical geometry evidence, not a formal theorem.",
        "- No Lean core or theorem-stack changes.",
    ]
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_COORDS}")
    print(f"Wrote {OUT_COORDS_ALIAS}")
    print(f"Wrote {OUT_PLOT_PNG}")
    if OUT_PLOT_HTML.exists():
        print(f"Wrote {OUT_PLOT_HTML}")
    print(f"Wrote {OUT_METRICS}")
    print(f"Wrote {OUT_CLASSIFIER}")
    print(f"Wrote {OUT_CONFUSION}")
    print(f"Wrote {OUT_LOADINGS}")
    print(f"Wrote {OUT_IMPORTANCE}")
    print(f"Wrote {OUT_SHUFFLED}")
    print(f"Wrote {OUT_ABLATION}")
    if OUT_TRAJ.exists():
        print(f"Wrote {OUT_TRAJ}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()

