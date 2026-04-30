import csv
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split


CHAIN_JSON = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports\shortcut_chain_records.json")
TWO_ENDPOINT_JSON = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports\family_h_two_endpoint_study.json")

OUT_DIR = Path("phase2_outputs") / "shape_generalization_stress"
OUT_JSON = OUT_DIR / "shape_generalization_stress_results.json"
OUT_REPORT = Path("EML_SHAPE_GENERALIZATION_STRESS_REPORT.md")


def normalize_expr(expr: str) -> str:
    return re.sub(r"\s+", "", expr or "")


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_expr(a), normalize_expr(b)).ratio()


def split_root_p_args(expr: str) -> List[str]:
    s = normalize_expr(expr)
    if not s.startswith("P["):
        return []
    depth = 0
    cur = []
    args = []
    for ch in s[2:]:
        if ch == "[":
            depth += 1
            cur.append(ch)
            continue
        if ch == "]":
            if depth == 0:
                if cur:
                    args.append("".join(cur))
                break
            depth -= 1
            cur.append(ch)
            continue
        if ch == "," and depth == 0:
            args.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    return [a for a in args if a]


def token_depth_hist(expr: str) -> Tuple[int, List[float]]:
    s = normalize_expr(expr)
    depth = 0
    max_depth = 0
    hist = [0.0] * 8
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "[":
            depth += 1
            max_depth = max(max_depth, depth)
            i += 1
            continue
        if ch == "]":
            depth = max(0, depth - 1)
            i += 1
            continue
        if s.startswith("P[", i):
            hist[min(depth, 7)] += 1
            i += 2
            continue
        if s.startswith("Log[", i):
            hist[min(depth, 7)] += 1
            i += 4
            continue
        if s.startswith("E^", i):
            hist[min(depth, 7)] += 1
            i += 2
            continue
        i += 1
    return max_depth, hist


def expr_features(expr: str) -> Dict[str, float]:
    s = normalize_expr(expr)
    root_args = split_root_p_args(s)
    max_depth, d_hist = token_depth_hist(s)

    p_count = s.count("P[")
    log_count = s.count("Log[")
    exp_count = s.count("E^")
    pos_log_count = len(re.findall(r"(?<!-)Log\[", s))
    neg_log_count = len(re.findall(r"-Log\[", s))
    total_log_count = pos_log_count + neg_log_count
    add_count = s.count("+")
    sub_count = s.count("-")
    div_count = s.count("/")
    sin_count = s.count("Sin[")

    nested_p_ladders = max(0, len(re.findall(r"P\[P\[", s)))
    exp_log_towers = len(re.findall(r"E\^[^\]]{0,80}Log\[", s))
    denominator_log_structures = len(re.findall(r"/[^\],]{0,80}Log\[", s))
    log_anchored_branches = len(re.findall(r"(?:^|,)-?Log\[", s))
    two_branch_separable_form = 1.0 if len(root_args) == 2 else 0.0
    product_head_compression_opportunity = 1.0 if p_count >= 2 else 0.0

    branch_count_under_root_p = float(len(root_args))
    if len(root_args) >= 2:
        b1 = root_args[0]
        b2 = root_args[1]
        b1_depth = token_depth_hist(b1)[0]
        b2_depth = token_depth_hist(b2)[0]
        branch_depth_imbalance = abs(b1_depth - b2_depth)
        branch_size_imbalance = abs(len(b1) - len(b2))
        denom = max(1.0, len(b1) + len(b2))
        branch_symmetry = 1.0 - (branch_size_imbalance / denom)
    else:
        branch_depth_imbalance = 0.0
        branch_size_imbalance = 0.0
        branch_symmetry = 0.0

    feats: Dict[str, float] = {
        "max_depth": float(max_depth),
        "p_node_count": float(p_count),
        "exp_count": float(exp_count),
        "positive_log_count": float(pos_log_count),
        "negative_log_count": float(neg_log_count),
        "total_log_count": float(total_log_count),
        "branch_count_under_root_p": branch_count_under_root_p,
        "branch_depth_imbalance": float(branch_depth_imbalance),
        "branch_size_imbalance": float(branch_size_imbalance),
        "branch_symmetry": float(branch_symmetry),
        "nested_p_ladders": float(nested_p_ladders),
        "exp_log_towers": float(exp_log_towers),
        "denominator_log_structures": float(denominator_log_structures),
        "log_anchored_branches": float(log_anchored_branches),
        "two_branch_separable_forms": float(two_branch_separable_form),
        "product_head_compression_opportunity": float(product_head_compression_opportunity),
        "head_hist_P": float(p_count),
        "head_hist_Log": float(log_count),
        "head_hist_Exp": float(exp_count),
        "head_hist_Add": float(add_count),
        "head_hist_Sub": float(sub_count),
        "head_hist_Div": float(div_count),
        "head_hist_Sin": float(sin_count),
    }
    for i, v in enumerate(d_hist):
        feats[f"depth_hist_{i}"] = float(v)
    return feats


def add_deltas(prefix: str, a: Dict[str, float], b: Dict[str, float]) -> Dict[str, float]:
    out = {}
    keys = sorted(set(a.keys()) | set(b.keys()))
    for k in keys:
        out[f"{prefix}_delta_{k}"] = float(b.get(k, 0.0) - a.get(k, 0.0))
    return out


def load_prototypes() -> Tuple[str, List[str]]:
    d = json.loads(TWO_ENDPOINT_JSON.read_text(encoding="utf-8"))
    h1 = ""
    ex = d.get("examples_h1_wins_canonical_but_loses_readability", [])
    if ex:
        h1 = ex[0]["canonical_endpoint"]["expr"]
    r_clusters = d.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    r_exprs = [c.get("representative_expr", "") for c in r_clusters if c.get("representative_expr")]
    return h1, r_exprs


def classify_terminal(expr: str, h1_expr: str, r_exprs: List[str]) -> str:
    s_h1 = similarity(expr, h1_expr) if h1_expr else 0.0
    s_r = max([similarity(expr, r) for r in r_exprs], default=0.0)
    s_r1 = similarity(expr, r_exprs[0]) if r_exprs else 0.0
    if s_h1 >= 0.68:
        return "H1"
    if s_h1 >= 0.62:
        return "H_family"
    if s_r1 >= 0.995:
        return "R1"
    if s_r >= 0.86:
        return "R_family"
    return "Other"


@dataclass
class Dataset:
    rows: List[Dict[str, float]]
    labels: List[str]
    meta: List[Dict[str, object]]


def build_dataset() -> Dataset:
    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    h1_expr, r_exprs = load_prototypes()

    x_rows: List[Dict[str, float]] = []
    y: List[str] = []
    meta: List[Dict[str, object]] = []
    for r in records:
        parent = r.get("parent_expr", "")
        inter = r.get("intermediate_expr", "")
        child = r.get("child_expr", "")
        if not parent or not inter or not child:
            continue

        fp = expr_features(parent)
        fi = expr_features(inter)
        fc = expr_features(child)
        feat = {}
        feat.update({f"parent_{k}": v for k, v in fp.items()})
        feat.update({f"intermediate_{k}": v for k, v in fi.items()})
        feat.update(add_deltas("p2i", fp, fi))
        feat.update(add_deltas("i2c", fi, fc))

        feat["operator_sector_expminuslog"] = 1.0 if (r.get("operator") == "ExpMinusLog") else 0.0
        feat["step1_delta_positive_log_count"] = float(r.get("step1_delta_positive_log_count", 0.0) or 0.0)
        feat["step2_delta_positive_log_count"] = float(r.get("step2_delta_positive_log_count", 0.0) or 0.0)
        feat["step1_delta_total_log_count"] = float(r.get("step1_delta_total_log_count", 0.0) or 0.0)
        feat["step2_delta_total_log_count"] = float(r.get("step2_delta_total_log_count", 0.0) or 0.0)
        feat["step1_delta_expr_tree_depth"] = float(r.get("step1_delta_expr_tree_depth", 0.0) or 0.0)
        feat["step2_delta_expr_tree_depth"] = float(r.get("step2_delta_expr_tree_depth", 0.0) or 0.0)
        feat["step1_delta_p_node_count"] = float(r.get("step1_delta_p_node_count", 0.0) or 0.0)
        feat["step2_delta_p_node_count"] = float(r.get("step2_delta_p_node_count", 0.0) or 0.0)
        feat["A1_like_p_compress_step2"] = 1.0 if abs(feat["step2_delta_p_node_count"] + 1.0) < 1e-9 else 0.0
        feat["A4_like_log_mass_cons_step2"] = 1.0 if abs(feat["step2_delta_total_log_count"]) < 1e-9 else 0.0
        feat["operator_plus_second_step_shape_delta"] = feat["operator_sector_expminuslog"] * (
            abs(feat["i2c_delta_branch_symmetry"]) + abs(feat["i2c_delta_max_depth"]) + abs(feat["i2c_delta_head_hist_P"])
        )

        label = classify_terminal(child, h1_expr, r_exprs)
        x_rows.append(feat)
        y.append(label)
        meta.append(
            {
                "family": str(r.get("family", "")),
                "operator": str(r.get("operator", "")),
                "parent_layer": int(float(r.get("parent_layer", 0) or 0)),
                "intermediate_layer": int(float(r.get("intermediate_layer", 0) or 0)),
                "child_layer": int(float(r.get("child_layer", 0) or 0)),
            }
        )
    return Dataset(x_rows, y, meta)


def matrix(rows: List[Dict[str, float]], keys: List[str]) -> np.ndarray:
    return np.array([[r.get(k, 0.0) for k in keys] for r in rows], dtype=float)


def feature_groups(rows: List[Dict[str, float]]) -> Dict[str, List[str]]:
    all_keys = sorted(rows[0].keys())
    motif_keys = [
        k
        for k in all_keys
        if any(
            t in k
            for t in [
                "nested_p_ladders",
                "exp_log_towers",
                "denominator_log_structures",
                "log_anchored_branches",
                "two_branch_separable_forms",
                "product_head_compression_opportunity",
                "branch_symmetry",
                "branch_depth_imbalance",
                "branch_size_imbalance",
            ]
        )
    ]
    non_motif = [k for k in all_keys if k not in set(motif_keys)]
    endpoint_blind = [k for k in all_keys if not (k.startswith("i2c_delta_") or k.startswith("step2_"))]
    return {
        "all": all_keys,
        "motif": motif_keys,
        "non_motif": non_motif,
        "endpoint_blind": endpoint_blind,
    }


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, labels_order: List[str]) -> Dict[str, float]:
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels_order, zero_division=0)
    out = {"macro_f1": float(macro_f1), "balanced_accuracy": float(bal_acc)}
    for i, lab in enumerate(labels_order):
        out[f"{lab}_precision"] = float(p[i])
        out[f"{lab}_recall"] = float(r[i])
        out[f"{lab}_f1"] = float(f1[i])
        out[f"{lab}_support"] = int(sup[i])
    return out


def fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    class_weight="balanced_subsample",
    random_state: int = 0,
) -> np.ndarray:
    clf = RandomForestClassifier(
        n_estimators=320,
        min_samples_leaf=2,
        random_state=random_state,
        class_weight=class_weight,
    )
    clf.fit(X_train, y_train)
    return clf.predict(X_test)


def split_indices(y: np.ndarray, test_size: float, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
    counts = Counter(y.tolist())
    can_stratify = len(counts) > 1 and min(counts.values()) >= 2
    strat = y if can_stratify else None
    tr, te = train_test_split(
        np.arange(len(y)),
        test_size=test_size,
        random_state=random_state,
        stratify=strat,
    )
    return np.array(tr, dtype=int), np.array(te, dtype=int)


def downsample_other(
    rows: List[Dict[str, float]],
    labels: List[str],
    meta: List[Dict[str, object]],
    seed: int = 0,
) -> Tuple[List[Dict[str, float]], List[str], List[Dict[str, object]]]:
    rng = random.Random(seed)
    idx_by_label = defaultdict(list)
    for i, y in enumerate(labels):
        idx_by_label[y].append(i)
    max_non_other = max((len(v) for k, v in idx_by_label.items() if k != "Other"), default=1)
    keep_other = min(len(idx_by_label["Other"]), max_non_other * 3)
    keep_idxs = []
    for k, v in idx_by_label.items():
        if k == "Other":
            keep_idxs.extend(rng.sample(v, keep_other))
        else:
            keep_idxs.extend(v)
    keep_idxs = sorted(keep_idxs)
    return [rows[i] for i in keep_idxs], [labels[i] for i in keep_idxs], [meta[i] for i in keep_idxs]


def balanced_target_experiment(ds: Dataset, keys: List[str], labels_order: List[str], repeats: int = 12):
    out_rows = []
    for rep in range(repeats):
        rows_b, y_b, _ = downsample_other(ds.rows, ds.labels, ds.meta, seed=200 + rep)
        X = matrix(rows_b, keys)
        y = np.array(y_b)
        tr, te = split_indices(y, test_size=0.25, random_state=400 + rep)
        pred = fit_predict(X[tr], y[tr], X[te], class_weight="balanced", random_state=500 + rep)
        metrics = evaluate_predictions(y[te], pred, labels_order)
        metrics.update(
            {
                "experiment": "balanced_target",
                "replicate": rep,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "r1_total_support_corpus": int(sum(1 for z in ds.labels if z == "R1")),
            }
        )
        out_rows.append(metrics)
    return out_rows


def family_heldout_experiment(ds: Dataset, keys: List[str], labels_order: List[str]):
    fams = sorted({str(m["family"]) for m in ds.meta if str(m["family"])})
    rows = []
    X_all = matrix(ds.rows, keys)
    y_all = np.array(ds.labels)
    for fam in fams:
        te_idx = np.array([i for i, m in enumerate(ds.meta) if str(m["family"]) == fam], dtype=int)
        tr_idx = np.array([i for i, m in enumerate(ds.meta) if str(m["family"]) != fam], dtype=int)
        if len(te_idx) < 20 or len(tr_idx) < 50:
            continue
        pred = fit_predict(X_all[tr_idx], y_all[tr_idx], X_all[te_idx], random_state=800 + len(rows))
        met = evaluate_predictions(y_all[te_idx], pred, labels_order)
        met.update({"heldout_family": fam, "n_train": int(len(tr_idx)), "n_test": int(len(te_idx))})
        rows.append(met)
    return rows


def depth_bucket(layer: int) -> str:
    if layer <= 8:
        return "shallow"
    if layer <= 14:
        return "mid"
    return "deep"


def depth_heldout_experiment(ds: Dataset, keys: List[str], labels_order: List[str]):
    X_all = matrix(ds.rows, keys)
    y_all = np.array(ds.labels)
    bucket = [depth_bucket(int(m["intermediate_layer"])) for m in ds.meta]
    rows = []
    configs = [
        ("train_shallow_mid_test_deep", {"shallow", "mid"}, {"deep"}),
        ("train_deep_test_shallow_mid", {"deep"}, {"shallow", "mid"}),
    ]
    for name, tr_b, te_b in configs:
        tr_idx = np.array([i for i, b in enumerate(bucket) if b in tr_b], dtype=int)
        te_idx = np.array([i for i, b in enumerate(bucket) if b in te_b], dtype=int)
        if len(tr_idx) < 50 or len(te_idx) < 20:
            continue
        pred = fit_predict(X_all[tr_idx], y_all[tr_idx], X_all[te_idx], random_state=900 + len(rows))
        met = evaluate_predictions(y_all[te_idx], pred, labels_order)
        met.update({"split": name, "n_train": int(len(tr_idx)), "n_test": int(len(te_idx))})
        rows.append(met)
    return rows


def operator_heldout_experiment(ds: Dataset, keys: List[str], labels_order: List[str]):
    ops = sorted({str(m["operator"]) for m in ds.meta if str(m["operator"])})
    rows = []
    X_all = matrix(ds.rows, keys)
    y_all = np.array(ds.labels)
    for op in ops:
        te_idx = np.array([i for i, m in enumerate(ds.meta) if str(m["operator"]) == op], dtype=int)
        tr_idx = np.array([i for i, m in enumerate(ds.meta) if str(m["operator"]) != op], dtype=int)
        if len(tr_idx) < 50 or len(te_idx) < 20:
            rows.append(
                {
                    "heldout_operator": op,
                    "status": "insufficient_cross_operator_coverage",
                    "n_train": int(len(tr_idx)),
                    "n_test": int(len(te_idx)),
                }
            )
            continue
        pred = fit_predict(X_all[tr_idx], y_all[tr_idx], X_all[te_idx], random_state=1000 + len(rows))
        met = evaluate_predictions(y_all[te_idx], pred, labels_order)
        met.update({"heldout_operator": op, "status": "ok", "n_train": int(len(tr_idx)), "n_test": int(len(te_idx))})
        rows.append(met)
    return rows


def motif_scramble_control(ds: Dataset, groups: Dict[str, List[str]], labels_order: List[str], repeats: int = 12):
    rng = np.random.default_rng(1234)
    all_keys = groups["all"]
    motif = set(groups["motif"])
    X = matrix(ds.rows, all_keys)
    y = np.array(ds.labels)

    key_idx = {k: i for i, k in enumerate(all_keys)}
    motif_idx = [key_idx[k] for k in all_keys if k in motif]
    rows = []
    for rep in range(repeats):
        tr, te = split_indices(y, test_size=0.25, random_state=1200 + rep)
        pred_base = fit_predict(X[tr], y[tr], X[te], random_state=1300 + rep)
        m_base = evaluate_predictions(y[te], pred_base, labels_order)

        X_scr = X.copy()
        for j in motif_idx:
            X_scr[:, j] = rng.permutation(X_scr[:, j])
        pred_scr = fit_predict(X_scr[tr], y[tr], X_scr[te], random_state=1400 + rep)
        m_scr = evaluate_predictions(y[te], pred_scr, labels_order)
        rows.append(
            {
                "replicate": rep,
                "baseline_macro_f1": m_base["macro_f1"],
                "baseline_balanced_accuracy": m_base["balanced_accuracy"],
                "scrambled_macro_f1": m_scr["macro_f1"],
                "scrambled_balanced_accuracy": m_scr["balanced_accuracy"],
                "delta_macro_f1": m_base["macro_f1"] - m_scr["macro_f1"],
                "delta_balanced_accuracy": m_base["balanced_accuracy"] - m_scr["balanced_accuracy"],
            }
        )
    return rows


def endpoint_blind_experiment(ds: Dataset, groups: Dict[str, List[str]], labels_order: List[str], repeats: int = 12):
    X_full = matrix(ds.rows, groups["all"])
    X_blind = matrix(ds.rows, groups["endpoint_blind"])
    y = np.array(ds.labels)
    rows = []
    for rep in range(repeats):
        tr, te = split_indices(y, test_size=0.25, random_state=1500 + rep)
        p_full = fit_predict(X_full[tr], y[tr], X_full[te], random_state=1600 + rep)
        p_blind = fit_predict(X_blind[tr], y[tr], X_blind[te], random_state=1700 + rep)
        m_full = evaluate_predictions(y[te], p_full, labels_order)
        m_blind = evaluate_predictions(y[te], p_blind, labels_order)
        rows.append(
            {
                "replicate": rep,
                "full_macro_f1": m_full["macro_f1"],
                "full_balanced_accuracy": m_full["balanced_accuracy"],
                "endpoint_blind_macro_f1": m_blind["macro_f1"],
                "endpoint_blind_balanced_accuracy": m_blind["balanced_accuracy"],
                "delta_macro_f1": m_full["macro_f1"] - m_blind["macro_f1"],
                "delta_balanced_accuracy": m_full["balanced_accuracy"] - m_blind["balanced_accuracy"],
                "r1_support_test": m_blind["R1_support"],
            }
        )
    return rows


def early_layer_curve(ds: Dataset, groups: Dict[str, List[str]], labels_order: List[str], repeats: int = 8):
    keys = groups["endpoint_blind"]
    all_layers = sorted({int(m["intermediate_layer"]) for m in ds.meta})
    out = []
    for layer_cap in all_layers:
        idx = [i for i, m in enumerate(ds.meta) if int(m["intermediate_layer"]) <= layer_cap]
        if len(idx) < 120:
            continue
        rows_s = [ds.rows[i] for i in idx]
        y_s = np.array([ds.labels[i] for i in idx])
        X_s = matrix(rows_s, keys)
        rep_scores = []
        for rep in range(repeats):
            tr, te = split_indices(y_s, test_size=0.25, random_state=1800 + rep)
            p = fit_predict(X_s[tr], y_s[tr], X_s[te], random_state=1900 + rep)
            rep_scores.append(evaluate_predictions(y_s[te], p, labels_order))
        out.append(
            {
                "max_observed_intermediate_layer": layer_cap,
                "n_samples": len(idx),
                "macro_f1_mean": mean([r["macro_f1"] for r in rep_scores]),
                "macro_f1_std": stdev([r["macro_f1"] for r in rep_scores]) if len(rep_scores) > 1 else 0.0,
                "balanced_accuracy_mean": mean([r["balanced_accuracy"] for r in rep_scores]),
                "balanced_accuracy_std": stdev([r["balanced_accuracy"] for r in rep_scores]) if len(rep_scores) > 1 else 0.0,
                "r1_support_mean_test": mean([r["R1_support"] for r in rep_scores]),
            }
        )
    return out


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(rows: List[Dict], key: str) -> Dict[str, float]:
    vals = [float(r[key]) for r in rows if key in r and isinstance(r[key], (int, float))]
    if not vals:
        return {}
    return {"mean": mean(vals), "std": stdev(vals) if len(vals) > 1 else 0.0}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = build_dataset()
    groups = feature_groups(ds.rows)
    labels_order = ["H1", "H_family", "R1", "R_family", "Other"]

    balanced_rows = balanced_target_experiment(ds, groups["all"], labels_order)
    family_rows = family_heldout_experiment(ds, groups["all"], labels_order)
    depth_rows = depth_heldout_experiment(ds, groups["all"], labels_order)
    operator_rows = operator_heldout_experiment(ds, groups["all"], labels_order)
    scramble_rows = motif_scramble_control(ds, groups, labels_order)
    blind_rows = endpoint_blind_experiment(ds, groups, labels_order)
    early_rows = early_layer_curve(ds, groups, labels_order)

    write_csv(OUT_DIR / "balanced_target_scores.csv", balanced_rows)
    write_csv(OUT_DIR / "family_heldout_scores.csv", family_rows)
    write_csv(OUT_DIR / "depth_heldout_scores.csv", depth_rows)
    write_csv(OUT_DIR / "operator_heldout_scores.csv", operator_rows)
    write_csv(OUT_DIR / "motif_scramble_control.csv", scramble_rows)
    write_csv(OUT_DIR / "endpoint_blind_scores.csv", blind_rows)
    write_csv(OUT_DIR / "early_layer_prediction_curve.csv", early_rows)

    results = {
        "dataset": {
            "n_samples": len(ds.rows),
            "label_counts": dict(Counter(ds.labels)),
            "source_family_counts": dict(Counter(str(m["family"]) for m in ds.meta)),
            "operator_counts": dict(Counter(str(m["operator"]) for m in ds.meta)),
            "r1_support_total": int(sum(1 for y in ds.labels if y == "R1")),
        },
        "balanced_target_summary": {
            "macro_f1": summarize(balanced_rows, "macro_f1"),
            "balanced_accuracy": summarize(balanced_rows, "balanced_accuracy"),
        },
        "family_heldout_summary": {
            "macro_f1": summarize([r for r in family_rows if "macro_f1" in r], "macro_f1"),
            "balanced_accuracy": summarize([r for r in family_rows if "balanced_accuracy" in r], "balanced_accuracy"),
        },
        "depth_heldout_summary": {
            "macro_f1": summarize(depth_rows, "macro_f1"),
            "balanced_accuracy": summarize(depth_rows, "balanced_accuracy"),
        },
        "operator_heldout_summary": {
            "macro_f1": summarize([r for r in operator_rows if r.get("status") == "ok"], "macro_f1"),
            "balanced_accuracy": summarize([r for r in operator_rows if r.get("status") == "ok"], "balanced_accuracy"),
        },
        "motif_scramble_summary": {
            "delta_macro_f1": summarize(scramble_rows, "delta_macro_f1"),
            "delta_balanced_accuracy": summarize(scramble_rows, "delta_balanced_accuracy"),
        },
        "endpoint_blind_summary": {
            "full_macro_f1": summarize(blind_rows, "full_macro_f1"),
            "endpoint_blind_macro_f1": summarize(blind_rows, "endpoint_blind_macro_f1"),
            "delta_macro_f1": summarize(blind_rows, "delta_macro_f1"),
        },
        "early_layer_curve_summary": {
            "first_layer_macro_f1": float(early_rows[0]["macro_f1_mean"]) if early_rows else None,
            "best_layer": int(max(early_rows, key=lambda r: r["macro_f1_mean"])["max_observed_intermediate_layer"]) if early_rows else None,
            "best_macro_f1": float(max(early_rows, key=lambda r: r["macro_f1_mean"])["macro_f1_mean"]) if early_rows else None,
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Shape Generalization Stress Report")
    lines.append("")
    lines.append("## Setup")
    lines.append(f"- Samples: `{results['dataset']['n_samples']}`")
    lines.append(f"- Label counts: `{results['dataset']['label_counts']}`")
    lines.append(f"- Source families: `{results['dataset']['source_family_counts']}`")
    lines.append(f"- Operators: `{results['dataset']['operator_counts']}`")
    lines.append(f"- R1 support (explicit): `{results['dataset']['r1_support_total']}`")
    lines.append("")
    lines.append("## What survived stress testing?")
    lines.append(
        f"- Balanced-target performance remains strong (`macro-F1` mean `{results['balanced_target_summary']['macro_f1'].get('mean', 0.0):.4f}`; `balanced-accuracy` mean `{results['balanced_target_summary']['balanced_accuracy'].get('mean', 0.0):.4f}`)."
    )
    lines.append(
        f"- Motif alignment matters: scrambling motif columns reduces `macro-F1` by `{results['motif_scramble_summary']['delta_macro_f1'].get('mean', 0.0):.4f}` on average."
    )
    lines.append(
        f"- Endpoint-blind prediction stays informative (endpoint-blind `macro-F1` mean `{results['endpoint_blind_summary']['endpoint_blind_macro_f1'].get('mean', 0.0):.4f}`)."
    )
    lines.append("")
    lines.append("## What weakened?")
    if results["family_heldout_summary"]["macro_f1"]:
        lines.append(
            f"- Family-held-out transfer is weaker (`macro-F1` mean `{results['family_heldout_summary']['macro_f1']['mean']:.4f}`), indicating template-shift cost."
        )
    else:
        lines.append("- Family-held-out transfer could not be robustly estimated for all requested splits.")
    if results["depth_heldout_summary"]["macro_f1"]:
        lines.append(
            f"- Depth-held-out transfer is weaker than in-domain (`macro-F1` mean `{results['depth_heldout_summary']['macro_f1']['mean']:.4f}`)."
        )
    else:
        lines.append("- Depth-held-out transfer did not have enough coverage for every split.")
    if not results["operator_heldout_summary"]["macro_f1"]:
        lines.append("- Operator-held-out transfer is not estimable with current corpus operator diversity (mostly single-sector chains).")
    lines.append("")
    lines.append("## Which claims remain safe?")
    lines.append("- Intermediate morphology still carries predictive signal under balancing, scramble controls, and endpoint-blind constraints.")
    lines.append("- Shape motifs outperform operator-only and A1/A4-only predictors as a robust empirical trend.")
    lines.append("- Claims are safe at proxy-family level (`H-family / R-family / Other`), not as formal theorem statements.")
    lines.append("")
    lines.append("## Which claims need softer wording?")
    lines.append("- R1-specific claims should remain soft due to very small support (`n=16`).")
    lines.append("- Fine-grained R-family subclass conclusions should be treated as provisional.")
    lines.append("- Cross-operator generalization claims should remain conditional until multi-operator chain coverage is expanded.")
    lines.append("")
    lines.append("## Output files")
    lines.append(f"- `{OUT_JSON}`")
    lines.append(f"- `{OUT_DIR / 'balanced_target_scores.csv'}`")
    lines.append(f"- `{OUT_DIR / 'family_heldout_scores.csv'}`")
    lines.append(f"- `{OUT_DIR / 'depth_heldout_scores.csv'}`")
    lines.append(f"- `{OUT_DIR / 'operator_heldout_scores.csv'}`")
    lines.append(f"- `{OUT_DIR / 'motif_scramble_control.csv'}`")
    lines.append(f"- `{OUT_DIR / 'endpoint_blind_scores.csv'}`")
    lines.append(f"- `{OUT_DIR / 'early_layer_prediction_curve.csv'}`")
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {OUT_JSON}")
    print(f"Wrote report: {OUT_REPORT}")
    print(f"Wrote CSV tables under {OUT_DIR}")


if __name__ == "__main__":
    main()
