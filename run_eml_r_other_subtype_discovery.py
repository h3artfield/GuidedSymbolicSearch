import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, silhouette_score
from sklearn.preprocessing import StandardScaler

import run_eml_basin_predictor as bp


OUT_DIR = Path("phase2_outputs") / "r_other_subtype_discovery"
R_SUB_CSV = OUT_DIR / "r_family_subtypes.csv"
O_SUB_CSV = OUT_DIR / "other_subtypes.csv"
EXAMPLES_CSV = OUT_DIR / "subtype_representative_examples.csv"
ENRICH_CSV = OUT_DIR / "subtype_feature_enrichment.csv"
SCORES_CSV = OUT_DIR / "subtype_prediction_scores.csv"
CM_CSV = OUT_DIR / "subtype_confusion_matrices.csv"
COMP_CTRL_CSV = OUT_DIR / "subtype_compression_controls.csv"
RESULTS_JSON = OUT_DIR / "r_other_subtype_discovery_results.json"
REPORT_MD = OUT_DIR / "EML_R_OTHER_SUBTYPE_DISCOVERY_REPORT.md"
DICT_V3_MD = OUT_DIR / "EML_SHAPE_GRAMMAR_DICTIONARY_V3_DRAFT.md"

NATIVE_TABLE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
DISC_FEAT_TABLE = Path("phase2_outputs") / "discovered_motif_reintegration" / "discovered_motif_feature_table.csv"
EXPR_CLUSTER_CSV = Path("phase2_outputs") / "unsupervised_shape_discovery" / "expression_shape_clusters.csv"
TRANS_CLUSTER_CSV = Path("phase2_outputs") / "unsupervised_shape_discovery" / "transition_shape_clusters.csv"
CLUSTER_ENRICH_CSV = Path("phase2_outputs") / "unsupervised_shape_discovery" / "cluster_basin_enrichment.csv"
UNKNOWN_ENRICH_CSV = Path("phase2_outputs") / "unsupervised_shape_discovery" / "unknown_motif_enrichment.csv"
SOFT_TIERS_JSON = Path("phase2_outputs") / "soft_visibility_tiers" / "soft_visibility_tiers_results.json"
COMP_BASELINE_CSV = Path("phase2_outputs") / "compression_vs_morphology_control" / "compression_vs_morphology_scores.csv"
BASIN_SCORES_CSV = Path("phase2_outputs") / "basin_predictor" / "basin_predictor_scores.csv"
DICT_V2 = Path("phase2_outputs") / "discovered_motif_reintegration" / "EML_SHAPE_GRAMMAR_DICTIONARY_V2.md"

LABELS_A = ["H_family", "R_family", "Other"]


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


def choose_kmeans(X: np.ndarray, ks: List[int], seed: int) -> Tuple[np.ndarray, int, float]:
    best_lab = None
    best_k = ks[0]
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
            best_lab = lab
            best_k = k
    if best_lab is None:
        best_lab = np.zeros(X.shape[0], dtype=int)
        best_sil = 0.0
    return best_lab, best_k, float(best_sil)


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> Dict[str, float]:
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    p, r, f1s, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    for i, lab in enumerate(labels):
        out[f"{lab}_precision"] = float(p[i])
        out[f"{lab}_recall"] = float(r[i])
        out[f"{lab}_f1"] = float(f1s[i])
        out[f"{lab}_support"] = int(sup[i])
    return out


def confusion_rows(model: str, y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> List[Dict[str, object]]:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rows = []
    for i, t in enumerate(labels):
        for j, p in enumerate(labels):
            rows.append({"model": model, "true_label": t, "pred_label": p, "count": int(cm[i, j])})
    return rows


def subtype_name_r(center: Dict[str, float]) -> str:
    if center.get("intermediate_nested_p_ladders", 0.0) >= 0.8:
        return "R_nested_ladder"
    if center.get("intermediate_denominator_log_structures", 0.0) >= 0.9:
        return "R_denominator_bridge"
    if center.get("intermediate_branch_symmetry", 0.0) >= 0.55:
        return "R_branch_preserving"
    return "R_mixed_bridge"


def subtype_name_other(center: Dict[str, float]) -> str:
    if center.get("intermediate_exp_log_towers", 0.0) >= 1.5 and center.get("intermediate_branch_symmetry", 0.0) >= 0.55:
        return "Other_failed_H"
    if center.get("intermediate_denominator_log_structures", 0.0) >= 1.0:
        return "Other_bridge_only"
    if center.get("intermediate_nested_p_ladders", 0.0) <= 0.2 and center.get("intermediate_exp_log_towers", 0.0) <= 0.6:
        return "Other_low_motif"
    if center.get("intermediate_two_branch_separable_forms", 0.0) >= 0.8:
        return "Other_canonical_like"
    return "Other_mixed_HR"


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

    native = read_csv(NATIVE_TABLE)
    disc = read_csv(DISC_FEAT_TABLE)
    expr_cluster = read_csv(EXPR_CLUSTER_CSV)
    trans_cluster = read_csv(TRANS_CLUSTER_CSV)
    cluster_enrich = read_csv(CLUSTER_ENRICH_CSV)
    unknown_enrich = read_csv(UNKNOWN_ENRICH_CSV)

    if not native or not disc:
        raise FileNotFoundError("Missing required native/discovered feature inputs.")

    native_by_chain = {str(r["chain_id"]): r for r in native}
    disc_by_chain = {str(r["chain_id"]): r for r in disc}

    expr_by_chain_role = {}
    for r in expr_cluster:
        expr_by_chain_role[(str(r["chain_id"]), str(r["state_role"]))] = int(f(r.get("expr_cluster_kmeans")))
    trans_by_chain = {}
    for r in trans_cluster:
        trans_by_chain[(str(r["chain_id"]), str(r["transition_type"]))] = int(f(r.get("transition_cluster_kmeans")))

    # Baseline predictor overlay (confidence / error status).
    ds = bp.build_dataset()
    keys_all = bp.feature_sets(ds.rows)["all_endpoint_blind_L2_model"]
    X_all = bp.matrix(ds.rows, keys_all)
    y_all = np.array(ds.labels)
    tr_idx, te_idx = bp.split_indices(y_all, test_size=0.25, random_state=2026)
    te_set = set(te_idx.tolist())
    clf = bp.fit_model(X_all[tr_idx], y_all[tr_idx], random_state=3001)
    pred_all = clf.predict(X_all)
    proba_all = clf.predict_proba(X_all)
    conf_all = np.max(proba_all, axis=1)
    overlay = {}
    for i, m in enumerate(ds.meta):
        cid = str(m.get("chain_id", ""))
        conf = float(conf_all[i])
        overlay[cid] = {
            "pred_label": str(pred_all[i]),
            "true_label": str(y_all[i]),
            "confidence": conf,
            "visibility_tier": visibility_tier(conf),
            "in_test": int(i in te_set),
            "correct_test": int((i in te_set) and (pred_all[i] == y_all[i])),
        }

    # Build unified row table.
    rows = []
    for cid, nrow in native_by_chain.items():
        drow = disc_by_chain.get(cid)
        if drow is None:
            continue
        ov = overlay.get(cid, {})
        label = str(nrow.get("label", ov.get("true_label", "Other")))
        if label not in {"H_family", "R_family", "Other"}:
            label = "Other"
        row = {"chain_id": cid, "label": label}
        # hand motifs/shape
        hand_keys = [
            "intermediate_exp_log_towers",
            "intermediate_denominator_log_structures",
            "intermediate_nested_p_ladders",
            "intermediate_log_anchored_branches",
            "intermediate_two_branch_separable_forms",
            "intermediate_branch_symmetry",
            "intermediate_branch_size_imbalance",
            "intermediate_branch_depth_imbalance",
            "intermediate_head_hist_P",
            "intermediate_head_hist_Log",
            "intermediate_head_hist_Exp",
            "intermediate_depth_hist_0",
            "intermediate_depth_hist_1",
            "intermediate_depth_hist_2",
            "intermediate_depth_hist_3",
            "intermediate_depth_hist_4",
            "p2i_delta_p_node_count",
            "p2i_delta_max_depth",
            "p2i_delta_total_log_count",
        ]
        for k in hand_keys:
            row[k] = f(nrow.get(k))
        # discovered motifs and compression controls
        for k, v in drow.items():
            if k == "chain_id":
                continue
            row[k] = f(v)
        # clusters / transition moves
        row["expr_cluster_parent"] = float(expr_by_chain_role.get((cid, "parent"), -1))
        row["expr_cluster_intermediate"] = float(expr_by_chain_role.get((cid, "intermediate"), -1))
        row["expr_cluster_child"] = float(expr_by_chain_role.get((cid, "child"), -1))
        row["transition_cluster_p2i"] = float(trans_by_chain.get((cid, "parent_to_intermediate"), -1))
        row["transition_cluster_i2c"] = float(trans_by_chain.get((cid, "intermediate_to_child"), -1))
        # confidence/error/tier
        row["pred_confidence"] = float(ov.get("confidence", 0.0))
        row["pred_correct_test"] = float(ov.get("correct_test", 0))
        row["pred_in_test"] = float(ov.get("in_test", 0))
        row["pred_visibility_hard"] = 1.0 if str(ov.get("visibility_tier", "")) == "hard basin-visible" else 0.0
        row["pred_visibility_ambiguous"] = 1.0 if str(ov.get("visibility_tier", "")) == "ambiguous" else 0.0
        row["visibility_tier"] = str(ov.get("visibility_tier", "ambiguous"))
        rows.append(row)

    # Feature groups for clustering.
    cluster_keys = sorted(
        [
            k
            for k in rows[0].keys()
            if k
            not in {
                "chain_id",
                "label",
                "visibility_tier",
            }
            and isinstance(rows[0].get(k), (int, float, np.floating))
        ]
    )
    # Remove explicit test correctness from unsupervised subtype clustering.
    cluster_keys = [k for k in cluster_keys if k not in {"pred_correct_test", "pred_in_test"}]

    # R-only and Other-only clustering.
    idx_r = [i for i, r in enumerate(rows) if r["label"] == "R_family"]
    idx_o = [i for i, r in enumerate(rows) if r["label"] == "Other"]

    X = matrix(rows, cluster_keys)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    Xr = Xs[idx_r]
    Xo = Xs[idx_o]
    lab_r, k_r, sil_r = choose_kmeans(Xr, [2, 3, 4, 5], seed=4100)
    lab_o, k_o, sil_o = choose_kmeans(Xo, [3, 4, 5, 6, 7], seed=4200)

    # subtype naming by centroid signatures.
    name_map_r = {}
    centers_r = {}
    for c in sorted(set(lab_r.tolist())):
        loc = [j for j, x in enumerate(lab_r.tolist()) if x == c]
        idx = [idx_r[j] for j in loc]
        center = {k: float(mean([rows[i].get(k, 0.0) for i in idx])) for k in cluster_keys}
        nm = subtype_name_r(center)
        # avoid collisions
        if nm in name_map_r.values():
            nm = f"{nm}_{c}"
        name_map_r[c] = nm
        centers_r[c] = center

    name_map_o = {}
    centers_o = {}
    for c in sorted(set(lab_o.tolist())):
        loc = [j for j, x in enumerate(lab_o.tolist()) if x == c]
        idx = [idx_o[j] for j in loc]
        center = {k: float(mean([rows[i].get(k, 0.0) for i in idx])) for k in cluster_keys}
        nm = subtype_name_other(center)
        if nm in name_map_o.values():
            nm = f"{nm}_{c}"
        name_map_o[c] = nm
        centers_o[c] = center

    # assign subtype labels.
    for j, i in enumerate(idx_r):
        rows[i]["subtype_label"] = name_map_r[int(lab_r[j])]
    for j, i in enumerate(idx_o):
        rows[i]["subtype_label"] = name_map_o[int(lab_o[j])]
    for i, r in enumerate(rows):
        if r["label"] == "H_family":
            rows[i]["subtype_label"] = "H_family"

    # Export subtype row tables.
    r_rows = []
    o_rows = []
    for i, r in enumerate(rows):
        out = {
            "chain_id": r["chain_id"],
            "label": r["label"],
            "subtype_label": r["subtype_label"],
            "visibility_tier": r["visibility_tier"],
            "pred_confidence": r["pred_confidence"],
            "expr_cluster_intermediate": r["expr_cluster_intermediate"],
            "transition_cluster_p2i": r["transition_cluster_p2i"],
            "transition_cluster_i2c": r["transition_cluster_i2c"],
            "comp_compression_ratio": r.get("comp_compression_ratio", 1.0),
            "comp_size_delta_parent_to_intermediate": r.get("comp_size_delta_parent_to_intermediate", 0.0),
        }
        if r["label"] == "R_family":
            r_rows.append(out)
        elif r["label"] == "Other":
            o_rows.append(out)
    write_csv(R_SUB_CSV, r_rows)
    write_csv(O_SUB_CSV, o_rows)

    # subtype representative examples + stats.
    subtype_groups = defaultdict(list)
    for i, r in enumerate(rows):
        subtype_groups[r["subtype_label"]].append(i)

    # parse representative expressions from native table columns? We only have features there, so load chain json for expressions.
    payload = json.loads(bp.CHAIN_JSON.read_text(encoding="utf-8"))
    rec_by_chain = {str(x.get("chain_id", "")): x for x in payload.get("records", [])}

    example_rows = []
    enrich_rows = []
    comp_ctrl_rows = []
    for st, idx in sorted(subtype_groups.items(), key=lambda kv: len(kv[1]), reverse=True):
        n = len(idx)
        labels = Counter([rows[i]["label"] for i in idx])
        tiers = Counter([rows[i]["visibility_tier"] for i in idx])
        mean_conf = float(mean([rows[i]["pred_confidence"] for i in idx])) if idx else 0.0
        mean_comp = float(mean([rows[i].get("comp_compression_ratio", 1.0) for i in idx])) if idx else 1.0
        mean_delta = float(mean([rows[i].get("comp_size_delta_parent_to_intermediate", 0.0) for i in idx])) if idx else 0.0

        # top distinguishing numeric features by prevalence-like z-gap.
        feat_scores = []
        other_idx = [j for j in range(len(rows)) if j not in idx]
        for k in cluster_keys:
            a = [rows[i].get(k, 0.0) for i in idx]
            b = [rows[j].get(k, 0.0) for j in other_idx]
            if not a or not b:
                continue
            ga = float(mean(a))
            gb = float(mean(b))
            feat_scores.append((abs(ga - gb), k, ga - gb))
        feat_scores.sort(reverse=True, key=lambda t: t[0])
        top_dist = feat_scores[:8]
        top_dist_txt = "; ".join([f"{k}:{d:+.3f}" for _, k, d in top_dist[:5]])

        # representative expressions (up to 3)
        sample_ids = idx[:3]
        for sidx in sample_ids:
            cid = rows[sidx]["chain_id"]
            rec = rec_by_chain.get(cid, {})
            example_rows.append(
                {
                    "subtype_label": st,
                    "chain_id": cid,
                    "label": rows[sidx]["label"],
                    "visibility_tier": rows[sidx]["visibility_tier"],
                    "pred_confidence": rows[sidx]["pred_confidence"],
                    "parent_expr": rec.get("parent_expr", ""),
                    "intermediate_expr": rec.get("intermediate_expr", ""),
                    "child_expr": rec.get("child_expr", ""),
                }
            )

        enrich_rows.append(
            {
                "subtype_label": st,
                "count": n,
                "H_family_count": labels.get("H_family", 0),
                "R_family_count": labels.get("R_family", 0),
                "Other_count": labels.get("Other", 0),
                "visibility_tier_distribution": json.dumps(dict(tiers)),
                "mean_confidence": mean_conf,
                "mean_lead_to_terminal": 1.0,
                "mean_compression_ratio": mean_comp,
                "mean_size_delta": mean_delta,
                "dominant_motifs": top_dist_txt,
                "top_distinguishing_features": top_dist_txt,
            }
        )

    write_csv(EXAMPLES_CSV, example_rows)
    write_csv(ENRICH_CSV, enrich_rows)

    # Build label schemes.
    labels_A = np.array([r["label"] for r in rows], dtype=object)
    labels_B = np.array([r["subtype_label"] for r in rows], dtype=object)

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

    labels_C = np.array([collapse_refined(str(r["subtype_label"])) for r in rows], dtype=object)

    # Feature set for supervised comparison.
    pred_keys = sorted(
        [
            k
            for k in rows[0].keys()
            if k not in {"chain_id", "label", "subtype_label", "visibility_tier"}
            and isinstance(rows[0].get(k), (int, float, np.floating))
        ]
    )
    X_pred = matrix(rows, pred_keys)

    # Split using original labels to keep comparability.
    tr, te = bp.split_indices(labels_A, test_size=0.25, random_state=2026)
    scores_rows = []
    cm_rows = []

    for model_name, y, lbls in [
        ("A_original_HRO", labels_A, sorted(set(labels_A.tolist()))),
        ("B_subtype_expanded", labels_B, sorted(set(labels_B.tolist()))),
        ("C_collapsed_refined", labels_C, sorted(set(labels_C.tolist()))),
    ]:
        clf = bp.fit_model(X_pred[tr], y[tr], random_state=6100 + len(scores_rows))
        pred = clf.predict(X_pred[te])
        met = eval_metrics(y[te], pred, lbls)
        # ambiguity proxies
        ambiguity_pred_rate = float(np.mean([1 if "ambiguous" in str(p) else 0 for p in pred]))
        # visibility separation: average dominant tier ratio per predicted class
        vis_sep = []
        by_pred = defaultdict(list)
        for j, gi in enumerate(te.tolist()):
            by_pred[pred[j]].append(rows[gi]["visibility_tier"])
        for pcls, tiers in by_pred.items():
            ctr = Counter(tiers)
            vis_sep.append(max(ctr.values()) / max(1, len(tiers)))
        met.update(
            {
                "model": model_name,
                "n_test": int(len(te)),
                "ambiguity_rate": ambiguity_pred_rate,
                "visibility_tier_separation": float(mean(vis_sep)) if vis_sep else 0.0,
            }
        )
        scores_rows.append(met)
        cm_rows.extend(confusion_rows(model_name, y[te], pred, lbls))

    # Compression control for subtype separability.
    comp_ratio = np.array([float(r.get("comp_compression_ratio", 1.0)) for r in rows], dtype=float)
    size_delta = np.array([float(r.get("comp_size_delta_parent_to_intermediate", 0.0)) for r in rows], dtype=float)
    b1 = quantile_bins(comp_ratio, 4)
    b2 = quantile_bins(size_delta, 4)
    bins = np.array([int(a) * 10 + int(b) for a, b in zip(b1, b2)], dtype=int)

    # subtype prevalence beyond bin baseline.
    for b in sorted(set(bins[te].tolist())):
        idx_bin = te[bins[te] == b]
        if len(idx_bin) < 40:
            continue
        base = Counter([labels_B[i] for i in idx_bin.tolist()])
        for st in sorted(set(labels_B.tolist())):
            count = base.get(st, 0)
            if count < 10:
                continue
            conf = count / len(idx_bin)
            global_prev = np.mean(labels_B == st)
            comp_ctrl_rows.append(
                {
                    "compression_bin": int(b),
                    "subtype_label": st,
                    "bin_count": int(len(idx_bin)),
                    "subtype_count_in_bin": int(count),
                    "bin_prevalence": conf,
                    "global_prevalence": global_prev,
                    "lift_vs_global": conf / global_prev if global_prev > 0 else 0.0,
                    "separated_beyond_compression": int(abs(conf - global_prev) > 0.03),
                }
            )
    write_csv(COMP_CTRL_CSV, comp_ctrl_rows)

    write_csv(SCORES_CSV, scores_rows)
    write_csv(CM_CSV, cm_rows)

    # Dictionary v3 draft.
    lines = []
    lines.append("# EML Shape Grammar Dictionary V3 Draft")
    lines.append("")
    lines.append("## Core H-facing motifs (kept)")
    lines.append("- Exp-Log towers")
    lines.append("- denominator-log structures")
    lines.append("- nested P ladders")
    lines.append("- log-anchored branches")
    lines.append("- two-branch separable forms")
    lines.append("- branch symmetry / imbalance")
    lines.append("")
    lines.append("## R-family subtypes (provisional)")
    for st in sorted([s for s in subtype_groups.keys() if s.startswith("R_")]):
        n = len(subtype_groups[st])
        lines.append(f"- **{st}** (n={n})")
    lines.append("")
    lines.append("## Other subtypes (provisional)")
    for st in sorted([s for s in subtype_groups.keys() if s.startswith("Other_")]):
        n = len(subtype_groups[st])
        lines.append(f"- **{st}** (n={n})")
    lines.append("")
    lines.append("These are empirical subtype candidates, not laws.")
    DICT_V3_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Result synthesis.
    score_map = {r["model"]: r for r in scores_rows}
    dec = "split_into_subtypes" if f(score_map["B_subtype_expanded"]["macro_f1"]) >= f(score_map["A_original_HRO"]["macro_f1"]) - 0.01 else "keep_broad_labels"

    results = {
        "safe_target_claim_tested": "The H-facing grammar is comparatively clear, while R_family and Other appear to contain multiple morphology subtypes. Refining these subtypes may reduce ambiguity and improve the empirical shape grammar.",
        "dataset": {
            "n_total": len(rows),
            "n_H_family": int(sum(1 for r in rows if r["label"] == "H_family")),
            "n_R_family": int(sum(1 for r in rows if r["label"] == "R_family")),
            "n_Other": int(sum(1 for r in rows if r["label"] == "Other")),
            "k_r": int(k_r),
            "k_other": int(k_o),
            "silhouette_r": float(sil_r),
            "silhouette_other": float(sil_o),
        },
        "main_questions": {
            "q1_is_R_one_or_many": f"{len([s for s in subtype_groups if s.startswith('R_')])} discovered R subtypes",
            "q2_is_Other_multiple_groups": f"{len([s for s in subtype_groups if s.startswith('Other_')])} discovered Other subtypes",
            "q3_failedH_rlike_bridge_ambiguous_present": sorted([s for s in subtype_groups.keys() if ("failed_H" in s or "bridge" in s or "mixed" in s)]),
            "q4_motifs_distinguish_R_vs_Other": sorted([r for r in enrich_rows if r["subtype_label"].startswith("R_")], key=lambda x: x["count"], reverse=True)[:4],
            "q5_highconf_vs_ambiguous_other": sorted([r for r in enrich_rows if r["subtype_label"].startswith("Other_")], key=lambda x: x["mean_confidence"], reverse=True)[:4],
            "q6_split_improves_prediction": {
                "A_macro_f1": f(score_map["A_original_HRO"]["macro_f1"]),
                "B_macro_f1": f(score_map["B_subtype_expanded"]["macro_f1"]),
                "C_macro_f1": f(score_map["C_collapsed_refined"]["macro_f1"]),
                "decision": dec,
            },
        },
        "prediction_scores": scores_rows,
        "compression_control_summary": {
            "rows": len(comp_ctrl_rows),
            "separated_rows": int(sum(int(r["separated_beyond_compression"]) for r in comp_ctrl_rows)),
            "separated_share": (sum(int(r["separated_beyond_compression"]) for r in comp_ctrl_rows) / len(comp_ctrl_rows)) if comp_ctrl_rows else 0.0,
        },
        "supporting_inputs_snapshot": {
            "cluster_basin_enrichment_head": cluster_enrich[:8],
            "unknown_motif_enrichment_head": unknown_enrich[:8],
            "soft_tiers_head": json.loads(SOFT_TIERS_JSON.read_text(encoding="utf-8")).get("five_tier_scores", [])[:5] if SOFT_TIERS_JSON.exists() else [],
            "compression_baseline_head": read_csv(COMP_BASELINE_CSV)[:4],
            "basin_predictor_head": [r for r in read_csv(BASIN_SCORES_CSV)[:4]],
            "dictionary_v2_exists": DICT_V2.exists(),
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Report.
    report = []
    report.append("# EML R/Other Subtype Discovery Report")
    report.append("")
    report.append("## Executive conclusion")
    report.append(
        f"Decision: `{dec}` based on subtype-expanded vs broad-label scores (A macro-F1={f(score_map['A_original_HRO']['macro_f1']):.4f}, B={f(score_map['B_subtype_expanded']['macro_f1']):.4f}, C={f(score_map['C_collapsed_refined']['macro_f1']):.4f})."
    )
    report.append("")
    report.append("## Subtype discovery")
    report.append(f"- R_family clustered into `{len([s for s in subtype_groups if s.startswith('R_')])}` provisional subtypes.")
    report.append(f"- Other clustered into `{len([s for s in subtype_groups if s.startswith('Other_')])}` provisional subtypes.")
    report.append(f"- Silhouette: R `{sil_r:.4f}`, Other `{sil_o:.4f}`.")
    report.append("")
    report.append("## Model comparison")
    for m in ["A_original_HRO", "B_subtype_expanded", "C_collapsed_refined"]:
        s = score_map[m]
        report.append(
            f"- {m}: macro-F1={f(s['macro_f1']):.4f}, balanced accuracy={f(s['balanced_accuracy']):.4f}, ambiguity_rate={f(s['ambiguity_rate']):.4f}, visibility_separation={f(s['visibility_tier_separation']):.4f}"
        )
    report.append("")
    report.append("## Compression controls")
    cc = results["compression_control_summary"]
    report.append(
        f"- subtype separation beyond compression in {cc['separated_rows']} / {cc['rows']} rows (share={cc['separated_share']:.3f})."
    )
    report.append("")
    report.append("## Safe claim")
    report.append(results["safe_target_claim_tested"])
    report.append("")
    report.append("## Caveats")
    report.append("- Provisional subtype labels are empirical and heuristic.")
    report.append("- No causality or universality claim.")
    report.append("- R1 remains low-support and not singled out here.")
    report.append("- No Lean core or theorem-stack changes were made.")
    REPORT_MD.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"Wrote {R_SUB_CSV}")
    print(f"Wrote {O_SUB_CSV}")
    print(f"Wrote {EXAMPLES_CSV}")
    print(f"Wrote {ENRICH_CSV}")
    print(f"Wrote {SCORES_CSV}")
    print(f"Wrote {CM_CSV}")
    print(f"Wrote {COMP_CTRL_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {DICT_V3_MD}")


if __name__ == "__main__":
    main()
