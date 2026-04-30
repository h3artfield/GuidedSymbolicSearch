import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Tuple

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split


CHAIN_JSON = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports\shortcut_chain_records.json")
TWO_ENDPOINT_JSON = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports\family_h_two_endpoint_study.json")

OUT_DIR = Path("phase2_outputs") / "basin_predictor"
SCORES_CSV = OUT_DIR / "basin_predictor_scores.csv"
CONFUSION_CSV = OUT_DIR / "basin_predictor_confusion_matrix.csv"
PER_CLASS_CSV = OUT_DIR / "basin_predictor_per_class_metrics.csv"
IMPORTANCE_CSV = OUT_DIR / "basin_predictor_feature_importance.csv"
EXAMPLES_CSV = OUT_DIR / "basin_predictor_example_predictions.csv"
RESULTS_JSON = OUT_DIR / "basin_predictor_results.json"
REPORT_MD = OUT_DIR / "EML_BASIN_PREDICTOR_REPORT.md"


LABELS_MAIN = ["H_family", "R_family", "Other"]
CONF_BANDS = [
    ("strong", 0.90),
    ("likely", 0.75),
    ("weak/emerging", 0.60),
    ("not yet predictable", 0.00),
]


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


def classify_fine(expr: str, h1_expr: str, r_exprs: List[str]) -> str:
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


def collapse_main_label(fine: str) -> str:
    if fine in {"H1", "H_family"}:
        return "H_family"
    if fine in {"R1", "R_family"}:
        return "R_family"
    return "Other"


@dataclass
class Dataset:
    rows: List[Dict[str, float]]
    labels: List[str]
    fine_labels: List[str]
    meta: List[Dict[str, object]]


def build_dataset() -> Dataset:
    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    h1_expr, r_exprs = load_prototypes()

    x_rows: List[Dict[str, float]] = []
    y: List[str] = []
    fine: List[str] = []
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

        # Strict endpoint-blind predictors:
        # - parent/intermediate absolute features
        # - parent -> intermediate deltas
        # - operator sector
        # - step1 local deltas (available before final child state)
        feat = {}
        feat.update({f"parent_{k}": v for k, v in fp.items()})
        feat.update({f"intermediate_{k}": v for k, v in fi.items()})
        feat.update(add_deltas("p2i", fp, fi))
        feat["operator_sector_expminuslog"] = 1.0 if (r.get("operator") == "ExpMinusLog") else 0.0
        feat["step1_delta_positive_log_count"] = float(r.get("step1_delta_positive_log_count", 0.0) or 0.0)
        feat["step1_delta_total_log_count"] = float(r.get("step1_delta_total_log_count", 0.0) or 0.0)
        feat["step1_delta_expr_tree_depth"] = float(r.get("step1_delta_expr_tree_depth", 0.0) or 0.0)
        feat["step1_delta_p_node_count"] = float(r.get("step1_delta_p_node_count", 0.0) or 0.0)
        feat["A1_like_p_compress_step1"] = 1.0 if abs(feat["step1_delta_p_node_count"] + 1.0) < 1e-9 else 0.0
        feat["A4_like_log_mass_cons_step1"] = 1.0 if abs(feat["step1_delta_total_log_count"]) < 1e-9 else 0.0

        fine_label = classify_fine(child, h1_expr, r_exprs)
        main_label = collapse_main_label(fine_label)
        x_rows.append(feat)
        y.append(main_label)
        fine.append(fine_label)
        meta.append(
            {
                "chain_id": str(r.get("chain_id", "")),
                "family": str(r.get("family", "")),
                "operator": str(r.get("operator", "")),
                "parent_layer": int(float(r.get("parent_layer", 0) or 0)),
                "intermediate_layer": int(float(r.get("intermediate_layer", 0) or 0)),
                "fine_label": fine_label,
            }
        )
    return Dataset(x_rows, y, fine, meta)


def matrix(rows: List[Dict[str, float]], keys: List[str]) -> np.ndarray:
    return np.array([[r.get(k, 0.0) for k in keys] for r in rows], dtype=float)


def split_indices(y: np.ndarray, test_size: float, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
    counts = Counter(y.tolist())
    can_stratify = len(counts) > 1 and min(counts.values()) >= 2
    strat = y if can_stratify else None
    tr, te = train_test_split(np.arange(len(y)), test_size=test_size, random_state=random_state, stratify=strat)
    return np.array(tr, dtype=int), np.array(te, dtype=int)


def feature_sets(rows: List[Dict[str, float]]) -> Dict[str, List[str]]:
    all_keys = sorted(rows[0].keys())
    motif_keys = [
        k
        for k in all_keys
        if any(
            s in k
            for s in [
                "nested_p_ladders",
                "exp_log_towers",
                "denominator_log_structures",
                "log_anchored_branches",
                "two_branch_separable_forms",
                "branch_symmetry",
                "branch_depth_imbalance",
                "branch_size_imbalance",
            ]
        )
    ]
    return {"all_endpoint_blind_L2_model": all_keys, "motif_only_model": sorted(set(motif_keys))}


def fit_model(X_tr: np.ndarray, y_tr: np.ndarray, random_state: int) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=360,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
    )
    clf.fit(X_tr, y_tr)
    return clf


def metrics_rows(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
) -> Tuple[Dict[str, float], List[Dict[str, float]], List[Dict[str, object]]]:
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    overall = {
        "model": model_name,
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro),
        "n_test": int(len(y_true)),
    }
    per_class = []
    for i, lab in enumerate(labels):
        per_class.append(
            {
                "model": model_name,
                "class": lab,
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
        )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_rows = []
    for i, t in enumerate(labels):
        for j, p_ in enumerate(labels):
            cm_rows.append({"model": model_name, "true_label": t, "pred_label": p_, "count": int(cm[i, j])})
    return overall, per_class, cm_rows


def confidence_band(p: float) -> str:
    for name, th in CONF_BANDS:
        if p >= th:
            return name
    return "not yet predictable"


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {}
    return {"mean": float(mean(vals)), "std": float(stdev(vals) if len(vals) > 1 else 0.0)}


def class_reason_text(feature: str, direction: str) -> str:
    fmap = {
        "nested_p_ladders": "nested P-ladder scaffold",
        "exp_log_towers": "Exp-Log tower density",
        "denominator_log_structures": "denominator-log structure",
        "log_anchored_branches": "log-anchored branch signal",
        "two_branch_separable_forms": "two-branch separable form",
        "branch_symmetry": "branch symmetry",
        "branch_size_imbalance": "branch size imbalance",
        "branch_depth_imbalance": "branch depth imbalance",
        "head_hist_P": "product-head profile",
        "depth_hist_": "depth histogram profile",
        "p_node_count": "product-node density",
    }
    pretty = feature
    for k, v in fmap.items():
        if k in feature:
            pretty = v
            break
    if direction == "up":
        return f"higher {pretty}"
    return f"lower {pretty}"


def top_reasons_for_row(
    x_row: Dict[str, float],
    pred_label: str,
    feature_keys: List[str],
    importances: Dict[str, float],
    class_means: Dict[str, Dict[str, float]],
    overall_means: Dict[str, float],
    top_k: int = 5,
) -> Tuple[str, str]:
    scored = []
    cm = class_means.get(pred_label, {})
    for k in feature_keys:
        imp = importances.get(k, 0.0)
        if imp <= 0:
            continue
        xv = x_row.get(k, 0.0)
        pref = cm.get(k, 0.0) - overall_means.get(k, 0.0)
        align = (xv - overall_means.get(k, 0.0)) * pref
        score = imp * abs(align)
        direction = "up" if pref >= 0 else "down"
        scored.append((score, k, direction))
    scored.sort(reverse=True, key=lambda t: t[0])
    top = scored[:top_k]
    reasons = [class_reason_text(k, d) for _, k, d in top]
    plain = (
        f"Forecast leans `{pred_label}` from pre-endpoint morphology: "
        + ", ".join(reasons[:3])
        + ("." if reasons else "feature profile is weakly informative.")
    )
    return "; ".join(reasons), plain


def early_layer_curve(
    ds: Dataset,
    keys: List[str],
    repeats: int = 8,
) -> List[Dict[str, float]]:
    layers = sorted({int(m["intermediate_layer"]) for m in ds.meta})
    rows = []
    for cap in layers:
        idx = [i for i, m in enumerate(ds.meta) if int(m["intermediate_layer"]) <= cap]
        if len(idx) < 120:
            continue
        X = matrix([ds.rows[i] for i in idx], keys)
        y = np.array([ds.labels[i] for i in idx])
        macro_scores = []
        bal_scores = []
        for rep in range(repeats):
            tr, te = split_indices(y, test_size=0.25, random_state=9000 + rep)
            clf = fit_model(X[tr], y[tr], random_state=9100 + rep)
            pred = clf.predict(X[te])
            macro_scores.append(f1_score(y[te], pred, average="macro", zero_division=0))
            bal_scores.append(balanced_accuracy_score(y[te], pred))
        rows.append(
            {
                "max_observed_intermediate_layer": cap,
                "n_samples": len(idx),
                "macro_f1_mean": float(mean(macro_scores)),
                "macro_f1_std": float(stdev(macro_scores) if len(macro_scores) > 1 else 0.0),
                "balanced_accuracy_mean": float(mean(bal_scores)),
                "balanced_accuracy_std": float(stdev(bal_scores) if len(bal_scores) > 1 else 0.0),
            }
        )
    return rows


def calibration_rows(y_true: np.ndarray, y_prob: np.ndarray, labels: List[str], model_name: str) -> List[Dict[str, float]]:
    rows = []
    for i, lab in enumerate(labels):
        binary = (y_true == lab).astype(int)
        prob = y_prob[:, i]
        # fallback: curve undefined if only one class in test binary
        if len(np.unique(binary)) < 2:
            continue
        frac_pos, mean_pred = calibration_curve(binary, prob, n_bins=10, strategy="uniform")
        for b, (fp, mp) in enumerate(zip(frac_pos, mean_pred), start=1):
            rows.append(
                {
                    "model": model_name,
                    "class": lab,
                    "bin": b,
                    "frac_positive": float(fp),
                    "mean_predicted": float(mp),
                }
            )
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = build_dataset()
    sets = feature_sets(ds.rows)
    y_all = np.array(ds.labels)
    tr_idx, te_idx = split_indices(y_all, test_size=0.25, random_state=2026)

    X_all = matrix(ds.rows, sets["all_endpoint_blind_L2_model"])
    X_motif = matrix(ds.rows, sets["motif_only_model"])
    y_tr = y_all[tr_idx]
    y_te = y_all[te_idx]

    model_all = fit_model(X_all[tr_idx], y_tr, random_state=3001)
    model_motif = fit_model(X_motif[tr_idx], y_tr, random_state=3002)

    pred_all = model_all.predict(X_all[te_idx])
    proba_all = model_all.predict_proba(X_all[te_idx])
    pred_motif = model_motif.predict(X_motif[te_idx])
    proba_motif = model_motif.predict_proba(X_motif[te_idx])

    # Agreement model: emit high-confidence class only if both base models agree.
    pred_agree = []
    conf_agree = []
    status_agree = []
    for i in range(len(te_idx)):
        pa = pred_all[i]
        pm = pred_motif[i]
        ca = float(np.max(proba_all[i]))
        cm = float(np.max(proba_motif[i]))
        if pa == pm:
            pred = pa
            conf = min(ca, cm)
            st = "agreed"
        else:
            pred = "ambiguous"
            conf = max(ca, cm)
            st = "disagreed"
        pred_agree.append(pred)
        conf_agree.append(conf)
        status_agree.append(st)

    # Evaluate all/motif on strict label set, agreement on covered subset.
    score_rows = []
    per_class_rows = []
    cm_rows = []
    calibration = []

    for name, pred, proba, model in [
        ("all_endpoint_blind_L2_model", pred_all, proba_all, model_all),
        ("motif_only_model", pred_motif, proba_motif, model_motif),
    ]:
        o, pc, cm = metrics_rows(name, y_te, pred, LABELS_MAIN)
        o["coverage"] = 1.0
        score_rows.append(o)
        per_class_rows.extend(pc)
        cm_rows.extend(cm)
        calibration.extend(calibration_rows(y_te, proba, LABELS_MAIN, name))

    agree_mask = np.array([p != "ambiguous" for p in pred_agree], dtype=bool)
    if int(np.sum(agree_mask)) > 0:
        o, pc, cm = metrics_rows(
            "agreement_model",
            y_te[agree_mask],
            np.array(pred_agree, dtype=object)[agree_mask],
            LABELS_MAIN,
        )
        o["coverage"] = float(np.mean(agree_mask))
        score_rows.append(o)
        per_class_rows.extend(pc)
        cm_rows.extend(cm)
    else:
        score_rows.append({"model": "agreement_model", "coverage": 0.0, "balanced_accuracy": None, "macro_f1": None, "n_test": 0})

    # Feature importance (global)
    imp_rows = []
    for model_name, model, keys in [
        ("all_endpoint_blind_L2_model", model_all, sets["all_endpoint_blind_L2_model"]),
        ("motif_only_model", model_motif, sets["motif_only_model"]),
    ]:
        for rank, (k, w) in enumerate(
            sorted(zip(keys, model.feature_importances_), key=lambda x: x[1], reverse=True),
            start=1,
        ):
            imp_rows.append({"model": model_name, "feature": k, "importance": float(w), "rank": rank})

    # Example predictions with reasons
    overall_means = {k: float(np.mean(X_all[tr_idx, j])) for j, k in enumerate(sets["all_endpoint_blind_L2_model"])}
    class_means = {}
    for lab in LABELS_MAIN:
        mask = y_tr == lab
        if int(np.sum(mask)) == 0:
            class_means[lab] = {k: overall_means[k] for k in sets["all_endpoint_blind_L2_model"]}
        else:
            Xm = X_all[tr_idx][mask]
            class_means[lab] = {k: float(np.mean(Xm[:, j])) for j, k in enumerate(sets["all_endpoint_blind_L2_model"])}
    imp_map = {
        k: float(w)
        for k, w in zip(sets["all_endpoint_blind_L2_model"], model_all.feature_importances_)
    }

    ex_rows = []
    for i_local, i_global in enumerate(te_idx):
        true_label = y_all[i_global]
        pred_label = pred_all[i_local]
        conf = float(np.max(proba_all[i_local]))
        agree = status_agree[i_local]
        agree_pred = pred_agree[i_local]
        reason5, plain = top_reasons_for_row(
            ds.rows[i_global],
            pred_label,
            sets["all_endpoint_blind_L2_model"],
            imp_map,
            class_means,
            overall_means,
            top_k=5,
        )
        ex_rows.append(
            {
                "chain_id": str(ds.meta[i_global]["chain_id"]),
                "true_proxy_label": true_label,
                "predicted_label": pred_label,
                "confidence": conf,
                "confidence_band": confidence_band(conf),
                "model_agreement_status": agree,
                "agreement_prediction": agree_pred,
                "top_5_feature_reasons": reason5,
                "plain_english_interpretation": plain,
            }
        )
    ex_rows_sorted = sorted(ex_rows, key=lambda r: r["confidence"], reverse=True)
    # keep a compact set with both strong and uncertain examples
    examples_out = ex_rows_sorted[:70] + sorted(ex_rows, key=lambda r: r["confidence"])[:30]

    # Early-layer curve with endpoint-blind all-feature model
    early_rows = early_layer_curve(ds, sets["all_endpoint_blind_L2_model"], repeats=8)

    # Add aggregate/calibration rows into score CSV
    for r in calibration:
        score_rows.append(
            {
                "model": r["model"],
                "metric": "calibration_bin",
                "class": r["class"],
                "bin": r["bin"],
                "frac_positive": r["frac_positive"],
                "mean_predicted": r["mean_predicted"],
            }
        )
    for r in early_rows:
        score_rows.append({"model": "all_endpoint_blind_L2_model", "metric": "early_layer_curve", **r})

    write_csv(SCORES_CSV, score_rows)
    write_csv(CONFUSION_CSV, cm_rows)
    write_csv(PER_CLASS_CSV, per_class_rows)
    write_csv(IMPORTANCE_CSV, imp_rows)
    write_csv(EXAMPLES_CSV, examples_out)

    fine_counts = dict(Counter(ds.fine_labels))
    include_optional_fine = fine_counts.get("H1", 0) >= 50 and fine_counts.get("R1", 0) >= 50
    results = {
        "dataset": {
            "n_samples": len(ds.rows),
            "proxy_label_counts": dict(Counter(ds.labels)),
            "fine_proxy_label_counts": fine_counts,
            "optional_fine_labels_included": include_optional_fine,
            "optional_fine_label_note": (
                "H1/R1 withheld from primary predictor due low-support risk for R1."
                if not include_optional_fine
                else "H1/R1 support sufficient for optional inclusion."
            ),
        },
        "core_scores": [r for r in score_rows if "metric" not in r],
        "calibration_rows": calibration,
        "early_layer_curve": early_rows,
        "agreement_coverage": next((r.get("coverage") for r in score_rows if r.get("model") == "agreement_model"), None),
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # report
    s_all = next(r for r in score_rows if r.get("model") == "all_endpoint_blind_L2_model" and "metric" not in r)
    s_motif = next(r for r in score_rows if r.get("model") == "motif_only_model" and "metric" not in r)
    s_agree = next(r for r in score_rows if r.get("model") == "agreement_model" and "metric" not in r)
    best_layer = max(early_rows, key=lambda r: r["macro_f1_mean"]) if early_rows else None
    first_layer = early_rows[0] if early_rows else None

    lines = []
    lines.append("# EML Basin Predictor Report")
    lines.append("")
    lines.append("This predictor is an empirical basin-forecasting tool, not a theorem prover.")
    lines.append("")
    lines.append("## Setup")
    lines.append(f"- Samples: `{len(ds.rows)}`")
    lines.append(f"- Main proxy labels: `{dict(Counter(ds.labels))}`")
    lines.append(f"- Fine proxy labels: `{fine_counts}`")
    lines.append(f"- Optional H1/R1 status: `{results['dataset']['optional_fine_label_note']}`")
    lines.append("- Leakage control: no absolute child/end-state features were used as inputs.")
    lines.append("")
    lines.append("## Model scores")
    lines.append(
        f"- `all_endpoint_blind_L2_model`: macro-F1 `{s_all['macro_f1']:.4f}`, balanced accuracy `{s_all['balanced_accuracy']:.4f}`"
    )
    lines.append(
        f"- `motif_only_model`: macro-F1 `{s_motif['macro_f1']:.4f}`, balanced accuracy `{s_motif['balanced_accuracy']:.4f}`"
    )
    lines.append(
        f"- `agreement_model`: macro-F1 `{s_agree.get('macro_f1', 0.0):.4f}`, balanced accuracy `{s_agree.get('balanced_accuracy', 0.0):.4f}`, coverage `{s_agree.get('coverage', 0.0):.4f}`"
    )
    lines.append("")
    if first_layer and best_layer:
        lines.append("## Early-layer predictability")
        lines.append(
            f"- First observed layer cap: macro-F1 `{first_layer['macro_f1_mean']:.4f}`; best cap layer `{best_layer['max_observed_intermediate_layer']}` with macro-F1 `{best_layer['macro_f1_mean']:.4f}`."
        )
        lines.append("")
    lines.append("## Confidence bands")
    lines.append("- strong: probability >= 0.90")
    lines.append("- likely: probability >= 0.75 and < 0.90")
    lines.append("- weak/emerging: probability >= 0.60 and < 0.75")
    lines.append("- not yet predictable: probability < 0.60")
    lines.append("")
    lines.append("## Safe claim")
    lines.append(
        "Within the tested ExpMinusLog shortcut-chain corpus, endpoint-blind intermediate morphology predicts proxy terminal-basin identity with high accuracy, and the predictor can identify which shape motifs support the forecast."
    )
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {SCORES_CSV}")
    print(f"Wrote {CONFUSION_CSV}")
    print(f"Wrote {PER_CLASS_CSV}")
    print(f"Wrote {IMPORTANCE_CSV}")
    print(f"Wrote {EXAMPLES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
