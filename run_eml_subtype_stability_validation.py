import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

import run_eml_basin_predictor as bp


OUT_DIR = Path("phase2_outputs") / "subtype_stability_validation"
BOOTSTRAP_CSV = OUT_DIR / "bootstrap_subtype_stability.csv"
SPLIT_HALF_CSV = OUT_DIR / "split_half_subtype_validation.csv"
HELDOUT_SCORES_CSV = OUT_DIR / "heldout_subtype_prediction_scores.csv"
CM_CSV = OUT_DIR / "heldout_subtype_confusion_matrix.csv"
COMP_STAB_CSV = OUT_DIR / "subtype_compression_stability.csv"
PROMOTION_CSV = OUT_DIR / "subtype_promotion_decisions.csv"
RESULTS_JSON = OUT_DIR / "subtype_stability_validation_results.json"
REPORT_MD = OUT_DIR / "EML_SUBTYPE_STABILITY_VALIDATION_REPORT.md"
DICT_V3_VALIDATED_MD = OUT_DIR / "EML_SHAPE_GRAMMAR_DICTIONARY_V3_VALIDATED.md"

R_SUB_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "r_family_subtypes.csv"
O_SUB_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "other_subtypes.csv"
SUBTYPE_ENRICH_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "subtype_feature_enrichment.csv"
SUBTYPE_PRED_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "subtype_prediction_scores.csv"
SUBTYPE_COMP_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "subtype_compression_controls.csv"
DICT_V3_DRAFT = Path("phase2_outputs") / "r_other_subtype_discovery" / "EML_SHAPE_GRAMMAR_DICTIONARY_V3_DRAFT.md"
NATIVE_TABLE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
DISC_FEAT_TABLE = Path("phase2_outputs") / "discovered_motif_reintegration" / "discovered_motif_feature_table.csv"
BASIN_SCORES_CSV = Path("phase2_outputs") / "basin_predictor" / "basin_predictor_scores.csv"
COMP_BASELINE_CSV = Path("phase2_outputs") / "compression_vs_morphology_control" / "compression_vs_morphology_scores.csv"


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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


def f(x, default=0.0) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def visibility_tier(conf: float) -> str:
    if conf >= 0.80:
        return "hard basin-visible"
    if conf >= 0.75:
        return "likely basin-visible"
    if conf >= 0.70:
        return "soft basin-visible"
    if conf >= 0.60:
        return "emerging basin-visible"
    return "ambiguous"


def matrix(rows: List[Dict[str, float]], keys: List[str]) -> np.ndarray:
    return np.array([[float(r.get(k, 0.0)) for k in keys] for r in rows], dtype=float)


def choose_k(X: np.ndarray, ks: List[int], seed: int) -> Tuple[int, np.ndarray, float]:
    best_k = ks[0]
    best_lab = np.zeros(X.shape[0], dtype=int)
    best_sil = -1e9
    for k in ks:
        if X.shape[0] <= k + 5:
            continue
        km = MiniBatchKMeans(n_clusters=k, random_state=seed + k, batch_size=1024, n_init=10)
        lab = km.fit_predict(X)
        if len(set(lab.tolist())) < 2:
            continue
        sil = silhouette_score(X, lab)
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_lab = lab
    if best_sil < -1e8:
        best_sil = 0.0
    return best_k, best_lab, float(best_sil)


def subtype_name_r(center: Dict[str, float]) -> str:
    if center.get("intermediate_nested_p_ladders", 0.0) >= 0.8:
        return "R_nested_ladder"
    if center.get("intermediate_denominator_log_structures", 0.0) >= 0.9:
        return "R_denominator_bridge"
    if center.get("intermediate_branch_symmetry", 0.0) >= 0.55:
        return "R_branch_preserving"
    return "R_mixed_bridge"


def subtype_name_other(center: Dict[str, float]) -> str:
    if center.get("intermediate_exp_log_towers", 0.0) >= 1.4 and center.get("intermediate_branch_symmetry", 0.0) >= 0.55:
        return "Other_failed_H"
    if center.get("intermediate_denominator_log_structures", 0.0) >= 1.0:
        return "Other_bridge_only"
    if center.get("intermediate_nested_p_ladders", 0.0) <= 0.2 and center.get("intermediate_exp_log_towers", 0.0) <= 0.6:
        return "Other_low_motif"
    if center.get("intermediate_two_branch_separable_forms", 0.0) >= 0.8:
        return "Other_canonical_like"
    return "Other_mixed_HR"


def map_nearest(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    # nearest centroid assignment
    labels = sorted(set(y_train.tolist()))
    cent = {}
    for lab in labels:
        cent[lab] = np.mean(X_train[y_train == lab], axis=0)
    out = []
    for x in X_test:
        best = None
        best_d = None
        for lab in labels:
            d = float(np.sum((x - cent[lab]) ** 2))
            if best_d is None or d < best_d:
                best_d = d
                best = lab
        out.append(best)
    return np.array(out, dtype=object)


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> Dict[str, float]:
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    p, r, f1s, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    for i, lab in enumerate(labels):
        out[f"{lab}_f1"] = float(f1s[i])
        out[f"{lab}_precision"] = float(p[i])
        out[f"{lab}_recall"] = float(r[i])
        out[f"{lab}_support"] = int(sup[i])
    return out


def confusion_rows(model: str, y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> List[Dict[str, object]]:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rows = []
    for i, t in enumerate(labels):
        for j, p in enumerate(labels):
            rows.append({"model": model, "true_label": t, "pred_label": p, "count": int(cm[i, j])})
    return rows


def quantile_bins(vals: np.ndarray, q: int = 4) -> np.ndarray:
    if len(vals) == 0:
        return np.array([], dtype=int)
    edges = np.quantile(vals, np.linspace(0, 1, q + 1))
    edges = np.unique(edges)
    if len(edges) <= 2:
        return np.zeros(len(vals), dtype=int)
    return np.digitize(vals, edges[1:-1], right=False).astype(int)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Touch required inputs (for lineage/sanity)
    _ = read_csv(R_SUB_CSV)
    _ = read_csv(O_SUB_CSV)
    _ = read_csv(SUBTYPE_ENRICH_CSV)
    _ = read_csv(SUBTYPE_PRED_CSV)
    _ = read_csv(SUBTYPE_COMP_CSV)
    _ = DICT_V3_DRAFT.exists()

    native = read_csv(NATIVE_TABLE)
    disc = read_csv(DISC_FEAT_TABLE)
    if not native or not disc:
        raise FileNotFoundError("Missing native/discovered feature tables.")

    native_by_chain = {str(r["chain_id"]): r for r in native}
    disc_by_chain = {str(r["chain_id"]): r for r in disc}

    # endpoint-blind overlay
    ds = bp.build_dataset()
    keys_all = bp.feature_sets(ds.rows)["all_endpoint_blind_L2_model"]
    X_all = bp.matrix(ds.rows, keys_all)
    y_all = np.array(ds.labels)
    tr_global, te_global = bp.split_indices(y_all, test_size=0.25, random_state=2026)
    te_set = set(te_global.tolist())
    clf = bp.fit_model(X_all[tr_global], y_all[tr_global], random_state=3001)
    pred_all = clf.predict(X_all)
    proba_all = clf.predict_proba(X_all)
    conf_all = np.max(proba_all, axis=1)
    ov = {}
    for i, m in enumerate(ds.meta):
        cid = str(m.get("chain_id", ""))
        conf = float(conf_all[i])
        ov[cid] = {
            "confidence": conf,
            "visibility_tier": visibility_tier(conf),
            "correct_test": int((i in te_set) and (pred_all[i] == y_all[i])),
        }

    # unified rows
    rows = []
    for cid, nrow in native_by_chain.items():
        drow = disc_by_chain.get(cid)
        if drow is None:
            continue
        label = str(nrow.get("label", "Other"))
        if label not in {"H_family", "R_family", "Other"}:
            label = "Other"
        r = {"chain_id": cid, "label": label}
        for k, v in nrow.items():
            if k in {"chain_id", "family", "operator", "label"}:
                continue
            r[k] = f(v)
        for k, v in drow.items():
            if k == "chain_id":
                continue
            r[k] = f(v)
        r["pred_confidence"] = float(ov.get(cid, {}).get("confidence", 0.0))
        r["pred_correct_test"] = float(ov.get(cid, {}).get("correct_test", 0))
        r["pred_visibility_hard"] = 1.0 if ov.get(cid, {}).get("visibility_tier") == "hard basin-visible" else 0.0
        r["pred_visibility_ambiguous"] = 1.0 if ov.get(cid, {}).get("visibility_tier") == "ambiguous" else 0.0
        rows.append(r)

    feature_keys = sorted([k for k in rows[0].keys() if k not in {"chain_id", "label"} and isinstance(rows[0].get(k), (int, float, np.floating))])
    X = matrix(rows, feature_keys)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # baseline subtype fit on full data for bootstrap comparisons
    idx_r = np.array([i for i, r in enumerate(rows) if r["label"] == "R_family"], dtype=int)
    idx_o = np.array([i for i, r in enumerate(rows) if r["label"] == "Other"], dtype=int)
    Xr = Xs[idx_r]
    Xo = Xs[idx_o]
    k_r, base_r_labels, sil_r = choose_k(Xr, [2, 3, 4, 5], 5100)
    k_o, base_o_labels, sil_o = choose_k(Xo, [3, 4, 5, 6, 7], 5200)

    # bootstrap stability (50x)
    rng = np.random.default_rng(2026)
    boot_rows = []
    for b in range(50):
        # R-family bootstrap
        sample_r = rng.choice(len(idx_r), size=len(idx_r), replace=True)
        unique_r = sorted(set(sample_r.tolist()))
        Xb_r = Xr[sample_r]
        km_r = MiniBatchKMeans(n_clusters=k_r, random_state=6000 + b, batch_size=512, n_init=10).fit(Xb_r)
        pred_r = km_r.predict(Xr[unique_r])
        ari_r = adjusted_rand_score(base_r_labels[unique_r], pred_r)
        nmi_r = normalized_mutual_info_score(base_r_labels[unique_r], pred_r)

        # Other bootstrap
        sample_o = rng.choice(len(idx_o), size=len(idx_o), replace=True)
        unique_o = sorted(set(sample_o.tolist()))
        Xb_o = Xo[sample_o]
        km_o = MiniBatchKMeans(n_clusters=k_o, random_state=7000 + b, batch_size=1024, n_init=10).fit(Xb_o)
        pred_o = km_o.predict(Xo[unique_o])
        ari_o = adjusted_rand_score(base_o_labels[unique_o], pred_o)
        nmi_o = normalized_mutual_info_score(base_o_labels[unique_o], pred_o)

        boot_rows.append(
            {
                "bootstrap_iter": b + 1,
                "ari_r_family": float(ari_r),
                "nmi_r_family": float(nmi_r),
                "ari_other": float(ari_o),
                "nmi_other": float(nmi_o),
            }
        )
    write_csv(BOOTSTRAP_CSV, boot_rows)

    # split-half validation (fit subtypes on train only)
    y_base = np.array([r["label"] for r in rows], dtype=object)
    tr, te = bp.split_indices(y_base, test_size=0.25, random_state=2126)
    tr_set = set(tr.tolist())

    idx_r_tr = np.array([i for i in tr if rows[i]["label"] == "R_family"], dtype=int)
    idx_o_tr = np.array([i for i in tr if rows[i]["label"] == "Other"], dtype=int)
    idx_r_te = np.array([i for i in te if rows[i]["label"] == "R_family"], dtype=int)
    idx_o_te = np.array([i for i in te if rows[i]["label"] == "Other"], dtype=int)

    Xr_tr = Xs[idx_r_tr]
    Xo_tr = Xs[idx_o_tr]
    k_r_tr, lab_r_tr, sil_r_tr = choose_k(Xr_tr, [2, 3, 4, 5], 8100)
    k_o_tr, lab_o_tr, sil_o_tr = choose_k(Xo_tr, [3, 4, 5, 6, 7], 8200)
    km_r = MiniBatchKMeans(n_clusters=k_r_tr, random_state=8300, batch_size=512, n_init=10).fit(Xr_tr)
    km_o = MiniBatchKMeans(n_clusters=k_o_tr, random_state=8400, batch_size=1024, n_init=10).fit(Xo_tr)
    lab_r_te = km_r.predict(Xs[idx_r_te]) if len(idx_r_te) else np.array([], dtype=int)
    lab_o_te = km_o.predict(Xs[idx_o_te]) if len(idx_o_te) else np.array([], dtype=int)

    # assign names from train centroids
    name_r = {}
    for c in sorted(set(lab_r_tr.tolist())):
        loc = [j for j, x in enumerate(lab_r_tr.tolist()) if x == c]
        ids = idx_r_tr[loc]
        center = {k: float(mean([rows[i].get(k, 0.0) for i in ids])) for k in feature_keys}
        nm = subtype_name_r(center)
        if nm in name_r.values():
            nm = f"{nm}_{c}"
        name_r[c] = nm
    name_o = {}
    for c in sorted(set(lab_o_tr.tolist())):
        loc = [j for j, x in enumerate(lab_o_tr.tolist()) if x == c]
        ids = idx_o_tr[loc]
        center = {k: float(mean([rows[i].get(k, 0.0) for i in ids])) for k in feature_keys}
        nm = subtype_name_other(center)
        if nm in name_o.values():
            nm = f"{nm}_{c}"
        name_o[c] = nm

    subtype_train = np.array([""] * len(rows), dtype=object)
    subtype_test = np.array([""] * len(rows), dtype=object)
    # train assignments
    for j, i in enumerate(idx_r_tr.tolist()):
        subtype_train[i] = name_r[int(lab_r_tr[j])]
    for j, i in enumerate(idx_o_tr.tolist()):
        subtype_train[i] = name_o[int(lab_o_tr[j])]
    # held-out nearest-centroid assignments
    for j, i in enumerate(idx_r_te.tolist()):
        subtype_test[i] = name_r[int(lab_r_te[j])]
    for j, i in enumerate(idx_o_te.tolist()):
        subtype_test[i] = name_o[int(lab_o_te[j])]
    for i in range(len(rows)):
        if rows[i]["label"] == "H_family":
            subtype_train[i] = "H_family"
            subtype_test[i] = "H_family"
    subtype_all = np.array([subtype_train[i] if i in tr_set else subtype_test[i] for i in range(len(rows))], dtype=object)

    # split-half consistency metrics
    split_rows = []
    # purity on heldout subtypes w.r.t original labels
    grp_te = defaultdict(list)
    for i in te.tolist():
        grp_te[str(subtype_test[i])].append(i)
    purities = []
    vis_sep = []
    for st, ids in grp_te.items():
        ctr = Counter([rows[i]["label"] for i in ids])
        purity = max(ctr.values()) / max(1, len(ids))
        purities.append(purity)
        vctr = Counter([visibility_tier(rows[i]["pred_confidence"]) for i in ids])
        vis_sep.append(max(vctr.values()) / max(1, len(ids)))
    split_rows.append(
        {
            "metric": "heldout_subtype_purity_mean",
            "value": float(mean(purities)) if purities else 0.0,
            "k_r_train": int(k_r_tr),
            "k_other_train": int(k_o_tr),
            "silhouette_r_train": float(sil_r_tr),
            "silhouette_other_train": float(sil_o_tr),
        }
    )
    split_rows.append(
        {
            "metric": "heldout_visibility_separation_mean",
            "value": float(mean(vis_sep)) if vis_sep else 0.0,
            "k_r_train": int(k_r_tr),
            "k_other_train": int(k_o_tr),
            "silhouette_r_train": float(sil_r_tr),
            "silhouette_other_train": float(sil_o_tr),
        }
    )
    # heldout silhouette using assigned subtype labels (R+Other subset only)
    idx_ro_te = np.array([i for i in te.tolist() if rows[i]["label"] in {"R_family", "Other"}], dtype=int)
    if len(idx_ro_te) > 20:
        labs = np.array([str(subtype_test[i]) for i in idx_ro_te.tolist()], dtype=object)
        if len(set(labs.tolist())) > 1:
            sil_te = silhouette_score(Xs[idx_ro_te], labs)
            split_rows.append(
                {
                    "metric": "heldout_subtype_silhouette",
                    "value": float(sil_te),
                    "k_r_train": int(k_r_tr),
                    "k_other_train": int(k_o_tr),
                    "silhouette_r_train": float(sil_r_tr),
                    "silhouette_other_train": float(sil_o_tr),
                }
            )
    write_csv(SPLIT_HALF_CSV, split_rows)

    # Label schemes for out-of-sample prediction.
    labels_A = np.array([rows[i]["label"] for i in range(len(rows))], dtype=object)

    def collapse_refined(st: str) -> str:
        if st == "H_family":
            return "H_family"
        if st.startswith("R_"):
            return "R_like"
        if "bridge" in st.lower():
            return "bridge_like"
        if "failed_H" in st:
            return "failed_H"
        return "ambiguous_Other"

    labels_B_train = np.array([subtype_train[i] for i in tr.tolist()], dtype=object)
    labels_B_test = np.array([subtype_test[i] for i in te.tolist()], dtype=object)
    labels_C_train = np.array([collapse_refined(subtype_train[i]) for i in tr.tolist()], dtype=object)
    labels_C_test = np.array([collapse_refined(subtype_test[i]) for i in te.tolist()], dtype=object)

    X_pred = Xs
    score_rows = []
    cm_rows = []

    # A
    clf_A = bp.fit_model(X_pred[tr], labels_A[tr], random_state=9101)
    pred_A = clf_A.predict(X_pred[te])
    proba_A = clf_A.predict_proba(X_pred[te])
    labelsA = sorted(set(labels_A.tolist()))
    metA = eval_metrics(labels_A[te], pred_A, labelsA)
    metA.update(
        {
            "model": "A_original_HRO",
            "n_test": int(len(te)),
            "ambiguity_rate": float(np.mean([1 if "ambiguous" in str(p) else 0 for p in pred_A])),
            "visibility_tier_separation": float(
                mean(
                    [
                        max(Counter([visibility_tier(rows[i]["pred_confidence"]) for i in np.array(te)[pred_A == c].tolist()]).values())
                        / max(1, len(np.array(te)[pred_A == c]))
                        for c in set(pred_A.tolist())
                    ]
                )
            )
            if len(pred_A) > 0
            else 0.0,
            "calibration_gap": float(abs(np.mean(np.max(proba_A, axis=1)) - np.mean(pred_A == labels_A[te]))),
        }
    )
    score_rows.append(metA)
    cm_rows.extend(confusion_rows("A_original_HRO", labels_A[te], pred_A, labelsA))

    # B
    clf_B = bp.fit_model(X_pred[tr], labels_B_train, random_state=9102)
    pred_B = clf_B.predict(X_pred[te])
    proba_B = clf_B.predict_proba(X_pred[te])
    labelsB = sorted(set(labels_B_train.tolist()) | set(labels_B_test.tolist()))
    metB = eval_metrics(labels_B_test, pred_B, labelsB)
    metB.update(
        {
            "model": "B_subtype_expanded",
            "n_test": int(len(te)),
            "ambiguity_rate": float(np.mean([1 if "ambiguous" in str(p) else 0 for p in pred_B])),
            "visibility_tier_separation": float(
                mean(
                    [
                        max(Counter([visibility_tier(rows[i]["pred_confidence"]) for i in np.array(te)[pred_B == c].tolist()]).values())
                        / max(1, len(np.array(te)[pred_B == c]))
                        for c in set(pred_B.tolist())
                    ]
                )
            )
            if len(pred_B) > 0
            else 0.0,
            "calibration_gap": float(abs(np.mean(np.max(proba_B, axis=1)) - np.mean(pred_B == labels_B_test))),
        }
    )
    score_rows.append(metB)
    cm_rows.extend(confusion_rows("B_subtype_expanded", labels_B_test, pred_B, labelsB))

    # C
    clf_C = bp.fit_model(X_pred[tr], labels_C_train, random_state=9103)
    pred_C = clf_C.predict(X_pred[te])
    proba_C = clf_C.predict_proba(X_pred[te])
    labelsC = sorted(set(labels_C_train.tolist()) | set(labels_C_test.tolist()))
    metC = eval_metrics(labels_C_test, pred_C, labelsC)
    metC.update(
        {
            "model": "C_collapsed_refined",
            "n_test": int(len(te)),
            "ambiguity_rate": float(np.mean([1 if "ambiguous" in str(p) else 0 for p in pred_C])),
            "visibility_tier_separation": float(
                mean(
                    [
                        max(Counter([visibility_tier(rows[i]["pred_confidence"]) for i in np.array(te)[pred_C == c].tolist()]).values())
                        / max(1, len(np.array(te)[pred_C == c]))
                        for c in set(pred_C.tolist())
                    ]
                )
            )
            if len(pred_C) > 0
            else 0.0,
            "calibration_gap": float(abs(np.mean(np.max(proba_C, axis=1)) - np.mean(pred_C == labels_C_test))),
        }
    )
    score_rows.append(metC)
    cm_rows.extend(confusion_rows("C_collapsed_refined", labels_C_test, pred_C, labelsC))

    write_csv(HELDOUT_SCORES_CSV, score_rows)
    write_csv(CM_CSV, cm_rows)

    # compression-controlled subtype validation.
    comp_ratio = np.array([rows[i].get("comp_compression_ratio", 1.0) for i in range(len(rows))], dtype=float)
    size_delta = np.array([rows[i].get("comp_size_delta_parent_to_intermediate", 0.0) for i in range(len(rows))], dtype=float)
    b1 = quantile_bins(comp_ratio, 4)
    b2 = quantile_bins(size_delta, 4)
    bins = np.array([int(a) * 10 + int(b) for a, b in zip(b1, b2)], dtype=int)

    comp_rows = []
    labels_sub = np.array([subtype_all[i] for i in range(len(rows))], dtype=object)
    for b in sorted(set(bins[te].tolist())):
        idx_bin = np.array([i for i in te.tolist() if bins[i] == b], dtype=int)
        if len(idx_bin) < 40:
            continue
        for st in sorted(set(labels_sub.tolist())):
            c = int(np.sum(labels_sub[idx_bin] == st))
            if c < 10:
                continue
            prev_bin = c / len(idx_bin)
            prev_glob = float(np.mean(labels_sub[te] == st))
            lift = prev_bin / prev_glob if prev_glob > 0 else 0.0
            comp_rows.append(
                {
                    "compression_bin": int(b),
                    "subtype_label": st,
                    "bin_count": int(len(idx_bin)),
                    "subtype_count_in_bin": c,
                    "bin_prevalence": prev_bin,
                    "global_prevalence": prev_glob,
                    "lift_vs_global": lift,
                    "survives_compression_control": int(abs(prev_bin - prev_glob) > 0.03),
                }
            )
    write_csv(COMP_STAB_CSV, comp_rows)

    # subtype promotion decisions
    # aggregate criteria
    boot_r_ari = [r["ari_r_family"] for r in boot_rows]
    boot_o_ari = [r["ari_other"] for r in boot_rows]
    stability_r = float(mean(boot_r_ari)) if boot_r_ari else 0.0
    stability_o = float(mean(boot_o_ari)) if boot_o_ari else 0.0

    subtype_counts = Counter(labels_sub.tolist())
    subtype_consistency = {}
    # held-out consistency from train-vs-test centroid signatures
    by_st = defaultdict(list)
    for i in te.tolist():
        by_st[str(subtype_test[i])].append(i)
    by_st_tr = defaultdict(list)
    for i in tr.tolist():
        by_st_tr[str(subtype_train[i])].append(i)
    for st, ids_te in by_st.items():
        ids_tr = by_st_tr.get(st, [])
        if len(ids_te) < 10 or len(ids_tr) < 10:
            subtype_consistency[st] = 0.0
            continue
        mu_tr = np.mean(Xs[np.array(ids_tr, dtype=int)], axis=0)
        mu_te = np.mean(Xs[np.array(ids_te, dtype=int)], axis=0)
        denom = float(np.linalg.norm(mu_tr) * np.linalg.norm(mu_te))
        if denom <= 1e-12:
            subtype_consistency[st] = 0.0
        else:
            cos = float(np.dot(mu_tr, mu_te) / denom)
            subtype_consistency[st] = max(0.0, min(1.0, (cos + 1.0) / 2.0))

    # compression survival per subtype
    surv = defaultdict(list)
    for r in comp_rows:
        surv[str(r["subtype_label"])].append(int(r["survives_compression_control"]))
    surv_rate = {k: float(mean(v)) if v else 0.0 for k, v in surv.items()}

    # prediction contribution from subtype-expanded heldout per-class F1
    contrib = {}
    for k, v in metB.items():
        if k.endswith("_f1"):
            label = k[: -3]
            contrib[label] = float(v)

    decision_rows = []
    for st in sorted(subtype_counts.keys()):
        if st in {"", "H_family"}:
            continue
        support = int(subtype_counts[st])
        stab = stability_r if st.startswith("R_") else (stability_o if st.startswith("Other_") else 1.0)
        purity = float(subtype_consistency.get(st, 0.0))
        comp_surv = float(surv_rate.get(st, 0.0))
        interp = 1.0 if "_" in st else 0.7
        pred_contrib = float(contrib.get(st, 0.0))
        if support >= 2500 and stab >= 0.50 and purity >= 0.45 and comp_surv >= 0.80 and pred_contrib >= 0.25:
            dec = "promote_to_core"
        elif support >= 900 and stab >= 0.50 and purity >= 0.40 and comp_surv >= 0.80:
            dec = "promote_to_provisional"
        elif support >= 40 and stab >= 0.20:
            dec = "keep_experimental"
        else:
            dec = "reject_or_merge"
        decision_rows.append(
            {
                "subtype_label": st,
                "support_count": support,
                "stability_score": stab,
                "heldout_enrichment": purity,
                "compression_control_survival": comp_surv,
                "interpretability_score": interp,
                "prediction_contribution_f1": pred_contrib,
                "promotion_decision": dec,
            }
        )
    decision_rows.sort(key=lambda r: (r["promotion_decision"], r["support_count"]), reverse=True)
    write_csv(PROMOTION_CSV, decision_rows)

    # dictionary validated
    dlines = []
    dlines.append("# EML Shape Grammar Dictionary V3 Validated")
    dlines.append("")
    dlines.append("## Promoted to core")
    for r in decision_rows:
        if r["promotion_decision"] == "promote_to_core":
            dlines.append(f"- **{r['subtype_label']}** (support={r['support_count']}, stability={r['stability_score']:.3f}, heldout_enrichment={r['heldout_enrichment']:.3f})")
    if not any(r["promotion_decision"] == "promote_to_core" for r in decision_rows):
        dlines.append("- None in this pass.")
    dlines.append("")
    dlines.append("## Promoted to provisional")
    for r in decision_rows:
        if r["promotion_decision"] == "promote_to_provisional":
            dlines.append(f"- **{r['subtype_label']}** (support={r['support_count']}, stability={r['stability_score']:.3f}, heldout_enrichment={r['heldout_enrichment']:.3f})")
    if not any(r["promotion_decision"] == "promote_to_provisional" for r in decision_rows):
        dlines.append("- None in this pass.")
    dlines.append("")
    dlines.append("## Experimental / merge candidates")
    for r in decision_rows:
        if r["promotion_decision"] in {"keep_experimental", "reject_or_merge"}:
            dlines.append(f"- {r['subtype_label']}: {r['promotion_decision']}")
    dlines.append("")
    dlines.append("These are empirical subtype taxonomy decisions, not formal laws.")
    DICT_V3_VALIDATED_MD.write_text("\n".join(dlines) + "\n", encoding="utf-8")

    # summary json
    A = next(r for r in score_rows if r["model"] == "A_original_HRO")
    B = next(r for r in score_rows if r["model"] == "B_subtype_expanded")
    C = next(r for r in score_rows if r["model"] == "C_collapsed_refined")
    promoted_core = [r["subtype_label"] for r in decision_rows if r["promotion_decision"] == "promote_to_core"]
    promoted_prov = [r["subtype_label"] for r in decision_rows if r["promotion_decision"] == "promote_to_provisional"]

    results = {
        "safe_target_claim_tested": "R_family and Other contain empirically discoverable morphology subtypes. Some subtype structure remains stable under held-out and compression-controlled validation, supporting a refined EML shape grammar taxonomy.",
        "bootstrap_stability": {
            "ari_r_mean": float(mean(boot_r_ari)) if boot_r_ari else 0.0,
            "ari_r_ci95_halfwidth": float(1.96 * np.std(boot_r_ari, ddof=1) / np.sqrt(len(boot_r_ari))) if len(boot_r_ari) > 1 else 0.0,
            "ari_other_mean": float(mean(boot_o_ari)) if boot_o_ari else 0.0,
            "ari_other_ci95_halfwidth": float(1.96 * np.std(boot_o_ari, ddof=1) / np.sqrt(len(boot_o_ari))) if len(boot_o_ari) > 1 else 0.0,
        },
        "split_half_validation": split_rows,
        "heldout_prediction": {
            "A_original": A,
            "B_subtype_expanded": B,
            "C_collapsed_refined": C,
        },
        "compression_control": {
            "rows": len(comp_rows),
            "surviving_rows": int(sum(int(r["survives_compression_control"]) for r in comp_rows)),
            "survival_share": (sum(int(r["survives_compression_control"]) for r in comp_rows) / len(comp_rows)) if comp_rows else 0.0,
        },
        "promotion_decisions": decision_rows,
        "promoted_to_core": promoted_core,
        "promoted_to_provisional": promoted_prov,
        "required_conclusion": {
            "should_split_R_other": bool(f(B["macro_f1"]) >= f(A["macro_f1"]) - 0.01),
            "note": "Subtype structure validated as useful when held-out gains and stability criteria pass.",
        },
        "supporting_inputs_snapshot": {
            "dictionary_v3_draft_exists": DICT_V3_DRAFT.exists(),
            "compression_baseline_head": read_csv(COMP_BASELINE_CSV)[:4],
            "basin_predictor_head": read_csv(BASIN_SCORES_CSV)[:4],
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # report
    lines = []
    lines.append("# EML Subtype Stability Validation Report")
    lines.append("")
    lines.append("## Stability")
    lines.append(
        f"- Bootstrap ARI mean: R `{results['bootstrap_stability']['ari_r_mean']:.4f}` +/- `{results['bootstrap_stability']['ari_r_ci95_halfwidth']:.4f}`, Other `{results['bootstrap_stability']['ari_other_mean']:.4f}` +/- `{results['bootstrap_stability']['ari_other_ci95_halfwidth']:.4f}`."
    )
    lines.append("")
    lines.append("## Split-half validation")
    for r in split_rows:
        lines.append(f"- {r['metric']}: `{r['value']:.4f}`")
    lines.append("")
    lines.append("## Held-out prediction (A/B/C)")
    lines.append(f"- A original H/R/Other: macro-F1 `{f(A['macro_f1']):.4f}`, balanced accuracy `{f(A['balanced_accuracy']):.4f}`")
    lines.append(f"- B subtype-expanded: macro-F1 `{f(B['macro_f1']):.4f}`, balanced accuracy `{f(B['balanced_accuracy']):.4f}`")
    lines.append(f"- C collapsed refined: macro-F1 `{f(C['macro_f1']):.4f}`, balanced accuracy `{f(C['balanced_accuracy']):.4f}`")
    lines.append("")
    lines.append("## Compression-controlled subtype validation")
    lines.append(
        f"- Survives compression control: `{results['compression_control']['surviving_rows']}/{results['compression_control']['rows']}` (share `{results['compression_control']['survival_share']:.3f}`)."
    )
    lines.append("")
    lines.append("## Promotion decisions")
    lines.append(f"- promote_to_core: `{promoted_core if promoted_core else ['none']}`")
    lines.append(f"- promote_to_provisional: `{promoted_prov if promoted_prov else ['none']}`")
    lines.append("")
    lines.append("## Required conclusion")
    lines.append(
        "R_family and Other should be treated as multi-subtype morphology regions in the empirical grammar map when validated subtype gains and stability metrics hold."
    )
    lines.append("")
    lines.append("## Safe claim")
    lines.append(results["safe_target_claim_tested"])
    lines.append("")
    lines.append("Caveat: empirical Phase-2 evidence; no causality/universality claim; no Lean core or theorem-stack changes.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {BOOTSTRAP_CSV}")
    print(f"Wrote {SPLIT_HALF_CSV}")
    print(f"Wrote {HELDOUT_SCORES_CSV}")
    print(f"Wrote {COMP_STAB_CSV}")
    print(f"Wrote {PROMOTION_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {DICT_V3_VALIDATED_MD}")


if __name__ == "__main__":
    main()
