import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

try:
    import plotly.express as px  # type: ignore
except Exception:
    px = None

import run_eml_multiscale_phase2 as m2


SECTORS = ["ExpMinusLog", "ExpPlusLog", "XMinusLog"]
SECTOR_COLORS = {"ExpMinusLog": "blue", "ExpPlusLog": "orange", "XMinusLog": "green"}

OUT_DIR = Path("phase3_outputs") / "original_logsign_geometry_validation"
OUT_FEATURES = OUT_DIR / "original_logsign_feature_table.csv"
OUT_COORDS = OUT_DIR / "original_logsign_pca_coordinates.csv"
OUT_LOADINGS = OUT_DIR / "original_logsign_pca_loadings.csv"
OUT_OP_MEANS = OUT_DIR / "original_logsign_operator_means.csv"
OUT_METRICS = OUT_DIR / "original_logsign_separation_metrics.csv"
OUT_CLASS = OUT_DIR / "original_logsign_classifier_scores.csv"
OUT_SHUF = OUT_DIR / "original_logsign_shuffled_control.csv"
OUT_FLOW = OUT_DIR / "original_logsign_flow_vectors.csv"
OUT_VS_BROAD = OUT_DIR / "original_logsign_vs_broad_geometry.csv"
OUT_JSON = OUT_DIR / "original_logsign_geometry_results.json"
OUT_REPORT = OUT_DIR / "EML_ORIGINAL_LOGSIGN_GEOMETRY_VALIDATION_REPORT.md"

# optional plots
OUT_PCA2_PNG = OUT_DIR / "original_logsign_pca2_plot.png"
OUT_PCA3_PNG = OUT_DIR / "original_logsign_pca3_plot.png"
OUT_PCA3_HTML = OUT_DIR / "original_logsign_pca3_plot.html"

BROAD_CLASSIFIER = Path("phase3_outputs") / "operator_sector_geometry_validation" / "operator_sector_classifier_scores.csv"
BROAD_METRICS = Path("phase3_outputs") / "operator_sector_geometry_validation" / "operator_sector_separation_metrics.csv"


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


def log_sign_counts(expr: Tuple, sign: int = 1) -> Tuple[int, int, int]:
    op = expr[0]
    if op == "Leaf":
        return 0, 0, 0
    if op == "E":
        e, n, p = log_sign_counts(expr[1], sign)
        return e + 1, n, p
    if op == "Log":
        e, n, p = log_sign_counts(expr[1], sign)
        if sign >= 0:
            return e, n, p + 1
        return e, n + 1, p
    if op == "Sin":
        return log_sign_counts(expr[1], sign)
    if op in {"Add", "P"}:
        e1, n1, p1 = log_sign_counts(expr[1], sign)
        e2, n2, p2 = log_sign_counts(expr[2], sign)
        return e1 + e2, n1 + n2, p1 + p2
    if op == "Sub":
        e1, n1, p1 = log_sign_counts(expr[1], sign)
        e2, n2, p2 = log_sign_counts(expr[2], -sign)
        return e1 + e2, n1 + n2, p1 + p2
    return 0, 0, 0


def state_feature_vector(expr: Tuple) -> Dict[str, float]:
    exp_count, neg_log_count, pos_log_count = log_sign_counts(expr, sign=1)
    total_log = neg_log_count + pos_log_count
    signed_imbalance = pos_log_count - neg_log_count
    exp_negative_log_mix = 1.0 if (exp_count > 0 and neg_log_count > 0) else 0.0
    repeated_negative_log = 1.0 if neg_log_count >= 2 else 0.0
    return {
        "SignedLogImbalance": float(signed_imbalance),
        "ExpNegativeLogMix": float(exp_negative_log_mix),
        "TotalLogCount": float(total_log),
        "ExpCount": float(exp_count),
        "RepeatedNegativeLog": float(repeated_negative_log),
        "NegativeLogCount": float(neg_log_count),
        "PositiveLogCount": float(pos_log_count),
    }


def multiway_layers_all(seed_expr: Tuple, operator: str, depth: int) -> List[List[Tuple]]:
    layers = [[seed_expr]]
    for _ in range(depth):
        nxt = {}
        for s in layers[-1]:
            for r in m2.rewrite_anywhere(s, operator):
                nxt[m2.expr_to_str(r)] = r
        layers.append(list(nxt.values()))
    return layers


def build_operator_states(
    seed_random: int = 12345,
    n_seeds_per_operator: int = 80,
    rewrite_depth: int = 5,
) -> pd.DataFrame:
    rng = random.Random(seed_random)
    leaves = [f"x{i}" for i in range(1, 11)]
    rows = []
    row_id = 0
    for op in SECTORS:
        for sidx in range(n_seeds_per_operator):
            seed = m2.random_plus_tree(rng, leaves, max_depth=4, stop_p=0.35, d=0)
            layers = multiway_layers_all(seed, op, depth=rewrite_depth)
            chain_id = f"{op}::seed{sidx:04d}"
            for lidx, states in enumerate(layers):
                for state_idx, st in enumerate(states):
                    feat = state_feature_vector(st)
                    rows.append(
                        {
                            "row_id": str(row_id),
                            "operator_label": op,
                            "seed_id": sidx,
                            "chain_id": chain_id,
                            "layer_index": lidx,
                            "state_index_in_layer": state_idx,
                            "state_expr": m2.expr_to_str(st),
                            **feat,
                        }
                    )
                    row_id += 1
    return pd.DataFrame(rows)


def nearest_centroid_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    centroids = {}
    for k in np.unique(y_train):
        centroids[int(k)] = np.mean(x_train[y_train == k], axis=0)
    preds = []
    for x in x_test:
        best = None
        best_d = 1e30
        for k, c in centroids.items():
            d = float(np.linalg.norm(x - c))
            if d < best_d:
                best_d = d
                best = int(k)
        preds.append(best if best is not None else int(y_train[0]))
    return np.asarray(preds, dtype=int)


def evaluate_classifiers(x: np.ndarray, y: np.ndarray, representation: str, seed: int = 12345) -> Tuple[pd.DataFrame, Dict[str, float]]:
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.30, random_state=seed, stratify=y)
    rows = []

    # nearest centroid
    y_nc = nearest_centroid_predict(x_tr, y_tr, x_te)
    rows.append(
        {
            "representation": representation,
            "model": "nearest_centroid",
            "accuracy": accuracy_score(y_te, y_nc),
            "macro_f1": f1_score(y_te, y_nc, average="macro"),
        }
    )

    # logistic
    logi = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    logi.fit(x_tr, y_tr)
    y_log = logi.predict(x_te)
    rows.append(
        {
            "representation": representation,
            "model": "logistic_regression",
            "accuracy": accuracy_score(y_te, y_log),
            "macro_f1": f1_score(y_te, y_log, average="macro"),
        }
    )

    # linear svc
    lsvc = LinearSVC(class_weight="balanced", random_state=seed)
    lsvc.fit(x_tr, y_tr)
    y_lin = lsvc.predict(x_te)
    rows.append(
        {
            "representation": representation,
            "model": "linear_svc",
            "accuracy": accuracy_score(y_te, y_lin),
            "macro_f1": f1_score(y_te, y_lin, average="macro"),
        }
    )

    # random forest (for feature importance)
    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=seed,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    rf.fit(x_tr, y_tr)
    y_rf = rf.predict(x_te)
    rows.append(
        {
            "representation": representation,
            "model": "random_forest",
            "accuracy": accuracy_score(y_te, y_rf),
            "macro_f1": f1_score(y_te, y_rf, average="macro"),
        }
    )
    importance = {f"rf_importance_{i}": float(v) for i, v in enumerate(rf.feature_importances_)}
    return pd.DataFrame(rows), importance


def shuffled_control(
    x: np.ndarray,
    y: np.ndarray,
    representation: str,
    repeats: int = 20,
    seed: int = 12345,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_df, _ = evaluate_classifiers(x, y, representation=representation, seed=seed)
    out = []
    for _, br in base_df.iterrows():
        model = str(br["model"])
        true_acc = f(br["accuracy"])
        shuffled_scores = []
        for i in range(repeats):
            ys = np.asarray(y).copy()
            rng.shuffle(ys)
            df_s, _ = evaluate_classifiers(x, ys, representation=representation, seed=seed + i + 1)
            val = f(df_s[df_s["model"] == model]["accuracy"].mean(), float("nan"))
            shuffled_scores.append(val)
        out.append(
            {
                "representation": representation,
                "model": model,
                "true_accuracy": true_acc,
                "shuffled_accuracy_mean": float(np.mean(shuffled_scores)),
                "shuffled_accuracy_std": float(np.std(shuffled_scores)),
                "accuracy_gap_vs_shuffle": true_acc - float(np.mean(shuffled_scores)),
                "shuffle_repeats": repeats,
            }
        )
    return pd.DataFrame(out)


def build_plots(coords: pd.DataFrame) -> None:
    # 2D
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)
    for op in SECTORS:
        g = coords[coords["operator_label"].astype(str) == op]
        ax.scatter(g["pca2_pc1"], g["pca2_pc2"], s=8, alpha=0.55, c=SECTOR_COLORS[op], label=op)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Original 7-feature log-sign geometry (PCA2)")
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(OUT_PCA2_PNG, dpi=180)
    plt.close(fig)

    # 3D
    fig3 = plt.figure(figsize=(11, 8))
    ax3 = fig3.add_subplot(111, projection="3d")
    for op in SECTORS:
        g = coords[coords["operator_label"].astype(str) == op]
        ax3.scatter(g["pca3_pc1"], g["pca3_pc2"], g["pca3_pc3"], s=8, alpha=0.55, c=SECTOR_COLORS[op], label=op)
    ax3.set_xlabel("PC1")
    ax3.set_ylabel("PC2")
    ax3.set_zlabel("PC3")
    ax3.set_title("Original 7-feature log-sign geometry (PCA3)")
    ax3.legend(loc="best")
    plt.tight_layout()
    fig3.savefig(OUT_PCA3_PNG, dpi=180)
    plt.close(fig3)

    if px is not None:
        fig_html = px.scatter_3d(
            coords,
            x="pca3_pc1",
            y="pca3_pc2",
            z="pca3_pc3",
            color="operator_label",
            color_discrete_map=SECTOR_COLORS,
            hover_data=["row_id", "chain_id", "layer_index"],
            title="Original 7-feature log-sign geometry (PCA3)",
        )
        fig_html.write_html(str(OUT_PCA3_HTML), include_plotlyjs="cdn")


def trajectory_flow(coords: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    c = coords.copy()
    ftab = features[["row_id", "operator_label", "chain_id", "layer_index", "SignedLogImbalance", "NegativeLogCount", "PositiveLogCount", "ExpCount"]].copy()
    c = c.merge(ftab, on=["row_id", "operator_label", "chain_id", "layer_index"], how="left")
    rows = []
    # chain-wise layer centroids in PCA3
    chain_layer = (
        c.groupby(["operator_label", "chain_id", "layer_index"], as_index=False)[
            ["pca3_pc1", "pca3_pc2", "pca3_pc3", "SignedLogImbalance", "NegativeLogCount", "PositiveLogCount", "ExpCount"]
        ]
        .mean()
        .sort_values(["operator_label", "chain_id", "layer_index"])
    )
    for (op, cid), g in chain_layer.groupby(["operator_label", "chain_id"]):
        if len(g) < 2:
            continue
        p = g[["pca3_pc1", "pca3_pc2", "pca3_pc3"]].to_numpy(dtype=float)
        d = np.diff(p, axis=0)
        net = p[-1] - p[0]
        path = float(np.sum(np.linalg.norm(d, axis=1)))
        rows.append(
            {
                "record_type": "chain_flow",
                "operator_label": op,
                "chain_id": cid,
                "flow_pc1": float(net[0]),
                "flow_pc2": float(net[1]),
                "flow_pc3": float(net[2]),
                "path_length": path,
                "net_displacement": float(np.linalg.norm(net)),
                "straightness": float(np.linalg.norm(net) / max(path, 1e-9)),
            }
        )
    chain_flow = pd.DataFrame(rows)
    if chain_flow.empty:
        return chain_flow

    # operator mean flow + feature trajectories
    for op, g in chain_flow.groupby("operator_label"):
        mv = g[["flow_pc1", "flow_pc2", "flow_pc3"]].mean().to_dict()
        rows.append(
            {
                "record_type": "operator_mean_flow",
                "operator_label": op,
                "chain_id": "",
                "flow_pc1": f(mv.get("flow_pc1", 0.0)),
                "flow_pc2": f(mv.get("flow_pc2", 0.0)),
                "flow_pc3": f(mv.get("flow_pc3", 0.0)),
                "path_length": float(g["path_length"].mean()),
                "net_displacement": float(g["net_displacement"].mean()),
                "straightness": float(g["straightness"].mean()),
            }
        )
        gl = chain_layer[chain_layer["operator_label"] == op].copy().sort_values("layer_index")
        by_layer = gl.groupby("layer_index", as_index=False)[["SignedLogImbalance", "NegativeLogCount", "PositiveLogCount", "ExpCount"]].mean()
        for _, rr in by_layer.iterrows():
            rows.append(
                {
                    "record_type": "operator_layer_feature_mean",
                    "operator_label": op,
                    "chain_id": "",
                    "layer_index": int(rr["layer_index"]),
                    "SignedLogImbalance": f(rr["SignedLogImbalance"]),
                    "NegativeLogCount": f(rr["NegativeLogCount"]),
                    "PositiveLogCount": f(rr["PositiveLogCount"]),
                    "ExpCount": f(rr["ExpCount"]),
                }
            )

    # pairwise flow angles
    mean_flows = pd.DataFrame(rows)
    mean_flows = mean_flows[mean_flows["record_type"] == "operator_mean_flow"].copy()
    ops = sorted(mean_flows["operator_label"].unique().tolist())
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            a = mean_flows[mean_flows["operator_label"] == ops[i]][["flow_pc1", "flow_pc2", "flow_pc3"]].iloc[0].to_numpy(dtype=float)
            b = mean_flows[mean_flows["operator_label"] == ops[j]][["flow_pc1", "flow_pc2", "flow_pc3"]].iloc[0].to_numpy(dtype=float)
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
                    "flow_angle_deg": ang,
                    "flow_distance": float(np.linalg.norm(a - b)),
                }
            )
    return pd.DataFrame(rows)


def compare_with_broad(logsign_classifier: pd.DataFrame, logsign_metrics: pd.DataFrame) -> pd.DataFrame:
    broad_cls = read_csv(BROAD_CLASSIFIER)
    broad_met = read_csv(BROAD_METRICS)
    rows = []
    # accuracy comparison (best model over pca3/raw or all for broad)
    ls_best = f(logsign_classifier["accuracy"].max(), float("nan")) if not logsign_classifier.empty else float("nan")
    br_best = f(broad_cls["accuracy"].max(), float("nan")) if not broad_cls.empty else float("nan")
    rows.append({"metric": "best_classifier_accuracy", "logsign_original7": ls_best, "broad_geometry": br_best, "delta_logsign_minus_broad": ls_best - br_best})

    ls_nc = f(logsign_classifier[logsign_classifier["model"] == "nearest_centroid"]["accuracy"].max(), float("nan"))
    br_nc = f(broad_cls[broad_cls["model"] == "nearest_centroid"]["accuracy"].max(), float("nan")) if not broad_cls.empty else float("nan")
    rows.append({"metric": "nearest_centroid_best_accuracy", "logsign_original7": ls_nc, "broad_geometry": br_nc, "delta_logsign_minus_broad": ls_nc - br_nc})

    ls_sil = f(logsign_metrics[logsign_metrics["metric"] == "silhouette_score_pca3"]["value"].mean(), float("nan"))
    br_sil = f(broad_met[broad_met["metric"] == "silhouette_score_pca3"]["value"].mean(), float("nan")) if not broad_met.empty else float("nan")
    rows.append({"metric": "silhouette_pca3", "logsign_original7": ls_sil, "broad_geometry": br_sil, "delta_logsign_minus_broad": ls_sil - br_sil})
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1-3) build states with SeedRandom equivalent and exact seven features.
    feat_df = build_operator_states(seed_random=12345, n_seeds_per_operator=80, rewrite_depth=5)
    write_csv(OUT_FEATURES, feat_df)

    feature_cols = [
        "SignedLogImbalance",
        "ExpNegativeLogMix",
        "TotalLogCount",
        "ExpCount",
        "RepeatedNegativeLog",
        "NegativeLogCount",
        "PositiveLogCount",
    ]
    x_raw = feat_df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler(with_mean=True, with_std=True)
    x_std = scaler.fit_transform(x_raw)

    le = LabelEncoder()
    y = le.fit_transform(feat_df["operator_label"].astype(str).to_numpy())

    # 4) PCA2 + PCA3
    pca2 = PCA(n_components=2, random_state=12345)
    pca3 = PCA(n_components=3, random_state=12345)
    x_pca2 = pca2.fit_transform(x_std)
    x_pca3 = pca3.fit_transform(x_std)

    coords = feat_df[["row_id", "operator_label", "chain_id", "layer_index"]].copy()
    coords["pca2_pc1"] = x_pca2[:, 0]
    coords["pca2_pc2"] = x_pca2[:, 1]
    coords["pca3_pc1"] = x_pca3[:, 0]
    coords["pca3_pc2"] = x_pca3[:, 1]
    coords["pca3_pc3"] = x_pca3[:, 2]
    write_csv(OUT_COORDS, coords)

    # 5) plots
    build_plots(coords)

    # 6) separation metrics
    rows = []
    evr2 = pca2.explained_variance_ratio_
    evr3 = pca3.explained_variance_ratio_
    rows.append({"metric": "pca2_explained_variance_pc1", "value": float(evr2[0])})
    rows.append({"metric": "pca2_explained_variance_pc2", "value": float(evr2[1])})
    rows.append({"metric": "pca2_explained_variance_total", "value": float(np.sum(evr2))})
    rows.append({"metric": "pca3_explained_variance_pc1", "value": float(evr3[0])})
    rows.append({"metric": "pca3_explained_variance_pc2", "value": float(evr3[1])})
    rows.append({"metric": "pca3_explained_variance_pc3", "value": float(evr3[2])})
    rows.append({"metric": "pca3_explained_variance_total", "value": float(np.sum(evr3))})

    x3 = coords[["pca3_pc1", "pca3_pc2", "pca3_pc3"]].to_numpy(dtype=float)
    if len(np.unique(y)) >= 2 and len(y) > 30:
        rows.append({"metric": "silhouette_score_pca3", "value": float(silhouette_score(x3, y))})

    cent = {}
    spread = {}
    for k in np.unique(y):
        op = str(le.inverse_transform([int(k)])[0])
        mk = y == k
        c = np.mean(x3[mk], axis=0)
        s = float(np.mean(np.linalg.norm(x3[mk] - c, axis=1)))
        cent[op] = c
        spread[op] = s
        rows.append({"metric": f"centroid_{op}_pc1", "value": float(c[0])})
        rows.append({"metric": f"centroid_{op}_pc2", "value": float(c[1])})
        rows.append({"metric": f"centroid_{op}_pc3", "value": float(c[2])})
        rows.append({"metric": f"group_spread_{op}", "value": s})

    ops = sorted(cent.keys())
    ratios = []
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            d = float(np.linalg.norm(cent[ops[i]] - cent[ops[j]]))
            denom = 0.5 * (spread[ops[i]] + spread[ops[j]])
            r = d / max(denom, 1e-9)
            ratios.append(r)
            rows.append({"metric": f"pairwise_centroid_distance_{ops[i]}__{ops[j]}", "value": d})
            rows.append({"metric": f"centroid_distance_spread_ratio_{ops[i]}__{ops[j]}", "value": r})
    rows.append({"metric": "mean_centroid_distance_spread_ratio", "value": float(np.mean(ratios)) if ratios else float("nan")})
    sep_df = pd.DataFrame(rows)
    write_csv(OUT_METRICS, sep_df)

    # 6) classifiers
    cls_raw, rf_imp_raw = evaluate_classifiers(x_std, y, representation="raw_standardized", seed=12345)
    cls_pca3, _ = evaluate_classifiers(x_pca3, y, representation="pca3", seed=12345)
    cls_df = pd.concat([cls_raw, cls_pca3], ignore_index=True)
    write_csv(OUT_CLASS, cls_df)

    # shuffled control
    shuf_raw = shuffled_control(x_std, y, representation="raw_standardized", repeats=20, seed=12345)
    shuf_pca3 = shuffled_control(x_pca3, y, representation="pca3", repeats=20, seed=12345)
    shuf_df = pd.concat([shuf_raw, shuf_pca3], ignore_index=True)
    write_csv(OUT_SHUF, shuf_df)

    # 7) feature drivers: loadings + means + rf importance (+ logistic coefficients)
    load_rows = []
    for comp_idx in range(3):
        w = pca3.components_[comp_idx]
        order = np.argsort(np.abs(w))[::-1]
        for rank, idx in enumerate(order, start=1):
            load_rows.append(
                {
                    "component": f"PC{comp_idx+1}",
                    "feature": feature_cols[idx],
                    "loading": float(w[idx]),
                    "abs_loading": float(abs(w[idx])),
                    "rank": rank,
                }
            )
    load_df = pd.DataFrame(load_rows)
    write_csv(OUT_LOADINGS, load_df)

    op_means = feat_df.groupby("operator_label", as_index=False)[feature_cols].mean()
    op_stds = feat_df.groupby("operator_label", as_index=False)[feature_cols].std().rename(columns={c: f"{c}_std" for c in feature_cols})
    op_mean_df = op_means.merge(op_stds, on="operator_label", how="left")
    write_csv(OUT_OP_MEANS, op_mean_df)

    # add logistic coefficient magnitudes from raw7 model
    logi = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=12345)
    logi.fit(x_std, y)
    coef = np.abs(logi.coef_).mean(axis=0)
    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "rf_importance": [rf_imp_raw.get(f"rf_importance_{i}", 0.0) for i in range(len(feature_cols))],
            "logistic_abs_coef_mean": coef,
        }
    ).sort_values("rf_importance", ascending=False)
    # merge into loadings output space by writing extended table in same file requested? keep in JSON/report and operator means; but requested feature importance.
    # Reuse OUT_LOADINGS for pca only; append feature importance into classifier file? better add to operator means? create by extending OUT_OP_MEANS not desired.
    # Put feature importance rows into OUT_CLASS as dedicated model rows is messy; instead embed to report/json and add to OUT_OP_MEANS not ideal.
    # We include in results JSON and report; plus add in OUT_LOADINGS with component FEATURE_IMPORTANCE rows.
    imp_rows = []
    for _, r in imp_df.iterrows():
        imp_rows.append(
            {
                "component": "FEATURE_IMPORTANCE",
                "feature": str(r["feature"]),
                "loading": f(r["rf_importance"]),
                "abs_loading": f(r["logistic_abs_coef_mean"]),
                "rank": int(len(imp_rows) + 1),
            }
        )
    load_all = pd.concat([load_df, pd.DataFrame(imp_rows)], ignore_index=True)
    write_csv(OUT_LOADINGS, load_all)

    # 8) trajectory flow
    flow_df = trajectory_flow(coords, feat_df)
    write_csv(OUT_FLOW, flow_df)

    # 9) comparison with broad geometry run
    vs_broad = compare_with_broad(cls_df, sep_df)
    write_csv(OUT_VS_BROAD, vs_broad)

    # required questions
    q1 = "yes" if (
        f(sep_df[sep_df["metric"] == "mean_centroid_distance_spread_ratio"]["value"].mean(), 0.0) >= 1.05
        and f(cls_df[(cls_df["representation"] == "pca3") & (cls_df["model"] == "nearest_centroid")]["accuracy"].mean(), 0.0) >= 0.45
    ) else "weak_or_partial"
    pc1_top = load_all[(load_all["component"] == "PC1")].sort_values("abs_loading", ascending=False)["feature"].head(3).tolist()
    pc2_top = load_all[(load_all["component"] == "PC2")].sort_values("abs_loading", ascending=False)["feature"].head(3).tolist()
    pc3_top = load_all[(load_all["component"] == "PC3")].sort_values("abs_loading", ascending=False)["feature"].head(3).tolist()
    q2 = {"PC1": pc1_top, "PC2": pc2_top, "PC3": pc3_top}
    q3 = "stronger_than_broad" if (not vs_broad.empty and float(vs_broad[vs_broad["metric"] == "best_classifier_accuracy"]["delta_logsign_minus_broad"].iloc[0]) > 0.0) else "not_stronger_than_broad"
    flow_pairs = flow_df[flow_df["record_type"] == "operator_flow_pair"].copy() if not flow_df.empty else pd.DataFrame()
    q4 = "yes" if (not flow_pairs.empty and f(flow_pairs["flow_angle_deg"].mean(), 0.0) > 20.0) else "weak_or_unavailable"
    q5 = "provisional_candidate" if (q1 == "yes" and q4 == "yes") else "not_yet"
    q6 = "yes_experimental" if (q1 == "yes" and f(shuf_df["accuracy_gap_vs_shuffle"].mean(), 0.0) > 0.15) else "not_yet"

    results = {
        "counts": {
            "rows": int(len(feat_df)),
            "operators": feat_df["operator_label"].astype(str).value_counts().to_dict(),
            "n_features": 7,
        },
        "required_questions": {
            "q1_exact_original7_separates_operators": q1,
            "q2_features_drive_separation": q2,
            "q3_stronger_than_broad_morphology_run": q3,
            "q4_different_operator_flow_directions": q4,
            "q5_candidate_operator_sector_geometric_law": q5,
            "q6_add_original7_geometry_to_gps_lightweight_layer": q6,
        },
        "safe_target_claim": "Original log-sign geometry validation tests whether the visually separated 3D Mathematica plots reflect a real operator-sector structure in a focused Exp/Log/sign feature space.",
        "caveat": "This is empirical geometry evidence, not a formal theorem. No Lean core or theorem-stack changes.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # markdown report
    lines = [
        "# EML Original Log-Sign Geometry Validation",
        "",
        "## Goal",
        "Reproduce and quantify original Mathematica-style operator-sector geometry using exactly the seven-feature log-sign state vector.",
        "",
        "## Exact feature vector used",
        "1. SignedLogImbalance",
        "2. ExpNegativeLogMix",
        "3. TotalLogCount",
        "4. ExpCount",
        "5. RepeatedNegativeLog",
        "6. NegativeLogCount",
        "7. PositiveLogCount",
        "",
        "## Required questions",
        f"1. Exact seven-feature separation for ExpMinusLog/ExpPlusLog/XMinusLog: **{q1}**.",
        f"2. Features driving separation: `{q2}`.",
        f"3. Stronger than broad morphology geometry run: **{q3}**.",
        f"4. Different operator flow directions in log-sign space: **{q4}**.",
        f"5. Candidate operator-sector geometric law: **{q5}**.",
        f"6. Add seven-feature geometry to GPS lightweight layer: **{q6}**.",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
        "",
        "## Caveat",
        "- This is empirical geometry evidence, not a formal theorem.",
        "- No Lean core or theorem-stack changes.",
    ]
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_FEATURES}")
    print(f"Wrote {OUT_COORDS}")
    print(f"Wrote {OUT_LOADINGS}")
    print(f"Wrote {OUT_OP_MEANS}")
    print(f"Wrote {OUT_METRICS}")
    print(f"Wrote {OUT_CLASS}")
    print(f"Wrote {OUT_SHUF}")
    print(f"Wrote {OUT_FLOW}")
    print(f"Wrote {OUT_VS_BROAD}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()

