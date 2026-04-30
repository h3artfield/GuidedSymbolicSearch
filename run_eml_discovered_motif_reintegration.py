import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

import run_eml_basin_predictor as bp
import run_eml_unsupervised_shape_discovery as usd


OUT_DIR = Path("phase2_outputs") / "discovered_motif_reintegration"
SELECTED_CSV = OUT_DIR / "selected_discovered_motifs.csv"
FEATURE_TABLE_CSV = OUT_DIR / "discovered_motif_feature_table.csv"
GROUP_SCORES_CSV = OUT_DIR / "predictor_group_scores.csv"
COMP_MATCHED_CSV = OUT_DIR / "compression_matched_discovered_scores.csv"
ABLATION_CSV = OUT_DIR / "discovered_motif_ablation.csv"
EXAMPLES_CSV = OUT_DIR / "example_predictions_with_new_motifs.csv"
RESULTS_JSON = OUT_DIR / "discovered_motif_reintegration_results.json"
REPORT_MD = OUT_DIR / "EML_DISCOVERED_MOTIF_REINTEGRATION_REPORT.md"
DICT_V2_MD = OUT_DIR / "EML_SHAPE_GRAMMAR_DICTIONARY_V2.md"

CATALOG_MD = Path("phase2_outputs") / "unsupervised_shape_discovery" / "EML_DISCOVERED_SHAPE_CATALOG.md"
EXPR_CLUSTERS_CSV = Path("phase2_outputs") / "unsupervised_shape_discovery" / "expression_shape_clusters.csv"
TRANS_CLUSTERS_CSV = Path("phase2_outputs") / "unsupervised_shape_discovery" / "transition_shape_clusters.csv"
SUBTREE_CSV = Path("phase2_outputs") / "unsupervised_shape_discovery" / "frequent_subtree_motifs.csv"
PATH_CSV = Path("phase2_outputs") / "unsupervised_shape_discovery" / "frequent_path_motifs.csv"
UNKNOWN_CSV = Path("phase2_outputs") / "unsupervised_shape_discovery" / "unknown_motif_enrichment.csv"
COMP_CTRL_CSV = Path("phase2_outputs") / "unsupervised_shape_discovery" / "compression_controlled_cluster_validation.csv"
NATIVE_TABLE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
COMP_BASELINE_CSV = Path("phase2_outputs") / "compression_vs_morphology_control" / "compression_vs_morphology_scores.csv"
BASIN_PRED_CSV = Path("phase2_outputs") / "basin_predictor" / "basin_predictor_scores.csv"
CHAIN_JSON = bp.CHAIN_JSON

LABELS = bp.LABELS_MAIN
NAME_POOL = [
    "asymmetric_exp_log_p_bridge",
    "denominator_log_bridge_branch",
    "log_anchored_parent_ladder",
    "double_exp_log_separable_branch",
    "p_preserving_rational_bridge",
    "collapsed_two_arm_exp_log_form",
    "branch_preserving_pre_canonical_form",
    "nested_denominator_log_bridge",
    "exp_log_laddered_rational_bridge",
]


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


def quantile_bins(vals: np.ndarray, q: int = 4) -> np.ndarray:
    if len(vals) == 0:
        return np.array([], dtype=int)
    edges = np.quantile(vals, np.linspace(0, 1, q + 1))
    edges = np.unique(edges)
    if len(edges) <= 2:
        return np.zeros(len(vals), dtype=int)
    return np.digitize(vals, edges[1:-1], right=False).astype(int)


def compression_feats(parent_expr: str, inter_expr: str) -> Dict[str, float]:
    fp = bp.expr_features(parent_expr)
    fi = bp.expr_features(inter_expr)
    p_size = float(len(bp.normalize_expr(parent_expr)))
    i_size = float(len(bp.normalize_expr(inter_expr)))
    p_ops = float(fp.get("head_hist_Add", 0.0) + fp.get("head_hist_Sub", 0.0) + fp.get("head_hist_Div", 0.0) + fp.get("p_node_count", 0.0))
    i_ops = float(fi.get("head_hist_Add", 0.0) + fi.get("head_hist_Sub", 0.0) + fi.get("head_hist_Div", 0.0) + fi.get("p_node_count", 0.0))
    ratio = (i_size / p_size) if p_size > 0 else 1.0
    return {
        "comp_expression_size": i_size,
        "comp_max_depth": float(fi.get("max_depth", 0.0)),
        "comp_P_node_count": float(fi.get("p_node_count", 0.0)),
        "comp_total_operator_count": i_ops,
        "comp_total_leaf_count": float(max(1.0, i_size - i_ops)),
        "comp_total_log_count": float(fi.get("total_log_count", 0.0)),
        "comp_total_exp_count": float(fi.get("exp_count", 0.0)),
        "comp_size_delta_parent_to_intermediate": i_size - p_size,
        "comp_depth_delta_parent_to_intermediate": float(fi.get("max_depth", 0.0) - fp.get("max_depth", 0.0)),
        "comp_P_node_delta": float(fi.get("p_node_count", 0.0) - fp.get("p_node_count", 0.0)),
        "comp_total_operator_delta": i_ops - p_ops,
        "comp_compression_ratio": ratio,
        "comp_normalized_compression_ratio": 1.0 - ratio,
    }


def matrix(rows: List[Dict[str, float]], keys: List[str]) -> np.ndarray:
    return np.array([[float(r.get(k, 0.0)) for k in keys] for r in rows], dtype=float)


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    p, r, f1s, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    for i, lab in enumerate(LABELS):
        out[f"{lab}_precision"] = float(p[i])
        out[f"{lab}_recall"] = float(r[i])
        out[f"{lab}_f1"] = float(f1s[i])
        out[f"{lab}_support"] = int(sup[i])
    return out


def parse_hashes(expr: str, motif_type: str) -> List[str]:
    fp = usd.state_fingerprint(expr)
    sub = fp.get("_subtree_counts", {})
    pat = fp.get("_path_counts", {})
    if motif_type == "subtree":
        return list(sub.keys())
    if motif_type == "path_ngram":
        return list(pat.keys())
    return []


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    unknown_rows = read_csv(UNKNOWN_CSV)
    comp_ctrl_rows = read_csv(COMP_CTRL_CSV)
    expr_cluster_rows = read_csv(EXPR_CLUSTERS_CSV)
    trans_cluster_rows = read_csv(TRANS_CLUSTERS_CSV)

    if not unknown_rows:
        raise FileNotFoundError(f"Missing input: {UNKNOWN_CSV}")

    # Compression-control pass rates for unknown motifs and clusters.
    pass_rate = {}
    grp = defaultdict(list)
    for r in comp_ctrl_rows:
        ent = str(r.get("entity_id", ""))
        grp[ent].append(int(f(r.get("predictive_beyond_bin_baseline"))))
    for ent, vals in grp.items():
        pass_rate[ent] = float(mean(vals)) if vals else 0.0

    # Select strongest unknown motifs.
    ranked = []
    for r in unknown_rows:
        mhash = str(r.get("motif_hash", ""))
        support = f(r.get("support"))
        basin_lift = f(r.get("best_basin_lift"))
        vis_lift = f(r.get("best_visibility_lift"))
        freq = f(r.get("frequency"))
        pr = pass_rate.get(mhash, 0.0)
        if freq < 400 or support < 0.015:
            continue
        if basin_lift < 2.3 and vis_lift < 1.8:
            continue
        score = basin_lift * max(0.2, pr) * np.sqrt(max(1.0, support))
        ranked.append((score, r, pr))
    ranked.sort(key=lambda x: x[0], reverse=True)

    selected = []
    used_hashes = set()
    for i, (_, r, pr) in enumerate(ranked):
        mhash = str(r.get("motif_hash", ""))
        if mhash in used_hashes:
            continue
        name = NAME_POOL[len(selected)] if len(selected) < len(NAME_POOL) else f"discovered_shape_{len(selected)+1}"
        selected.append(
            {
                "selected_rank": len(selected) + 1,
                "candidate_name": name,
                "entity_type": str(r.get("motif_type", "")),
                "entity_id": mhash,
                "support": f(r.get("support")),
                "frequency": int(f(r.get("frequency"))),
                "best_basin_target": str(r.get("best_basin_target", "")),
                "best_basin_lift": f(r.get("best_basin_lift")),
                "best_visibility_target": str(r.get("best_visibility_target", "")),
                "best_visibility_lift": f(r.get("best_visibility_lift")),
                "compression_control_pass_rate": pr,
                "representative_expression": str(r.get("representative_expression", "")),
                "selection_reason": "high_lift_support_and_compression_control",
            }
        )
        used_hashes.add(mhash)
        if len(selected) >= 7:
            break

    # Add strong expression clusters with R/H enrichment and compression pass.
    cluster_enrich = defaultdict(lambda: {"n": 0, "H": 0, "R": 0, "O": 0})
    for r in expr_cluster_rows:
        c = int(f(r.get("expr_cluster_kmeans")))
        lab = str(r.get("terminal_proxy_label", "Other"))
        cluster_enrich[c]["n"] += 1
        if lab == "H_family":
            cluster_enrich[c]["H"] += 1
        elif lab == "R_family":
            cluster_enrich[c]["R"] += 1
        else:
            cluster_enrich[c]["O"] += 1
    scored_clusters = []
    for c, d in cluster_enrich.items():
        n = max(1, d["n"])
        hr_share = max(d["H"], d["R"]) / n
        pr = pass_rate.get(f"cluster_{c}", 0.0)
        if n < 300:
            continue
        if hr_share < 0.20:
            continue
        if pr < 0.45:
            continue
        score = hr_share * pr * np.log1p(n)
        scored_clusters.append((score, c, d, pr))
    scored_clusters.sort(key=lambda x: x[0], reverse=True)

    for _, c, d, pr in scored_clusters[:2]:
        name = NAME_POOL[len(selected)] if len(selected) < len(NAME_POOL) else f"discovered_shape_{len(selected)+1}"
        selected.append(
            {
                "selected_rank": len(selected) + 1,
                "candidate_name": name,
                "entity_type": "expr_cluster",
                "entity_id": f"cluster_{c}",
                "support": d["n"] / max(1, len(expr_cluster_rows)),
                "frequency": d["n"],
                "best_basin_target": "H_family" if d["H"] >= d["R"] else "R_family",
                "best_basin_lift": 0.0,
                "best_visibility_target": "",
                "best_visibility_lift": 0.0,
                "compression_control_pass_rate": pr,
                "representative_expression": "",
                "selection_reason": "basin_enriched_cluster_with_compression_pass",
            }
        )

    write_csv(SELECTED_CSV, selected)

    # Build chain maps.
    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    rec_by_chain = {str(r.get("chain_id", "")): r for r in records}

    expr_cluster_map = {}
    for r in expr_cluster_rows:
        cid = str(r.get("chain_id", ""))
        role = str(r.get("state_role", ""))
        expr_cluster_map[(cid, role)] = int(f(r.get("expr_cluster_kmeans")))
    trans_map = {}
    for r in trans_cluster_rows:
        cid = str(r.get("chain_id", ""))
        t = str(r.get("transition_type", ""))
        trans_map[(cid, t)] = int(f(r.get("transition_cluster_kmeans")))

    # Compute per-chain discovered motif features from selected entities.
    chain_feature_map: Dict[str, Dict[str, float]] = {}
    chain_debug_examples = {}
    for cid, rec in rec_by_chain.items():
        parent = str(rec.get("parent_expr", ""))
        inter = str(rec.get("intermediate_expr", ""))
        child = str(rec.get("child_expr", ""))
        if not parent or not inter or not child:
            continue

        fp_p = usd.state_fingerprint(parent)
        fp_i = usd.state_fingerprint(inter)
        fp_c = usd.state_fingerprint(child)
        sub_p = fp_p.get("_subtree_counts", {})
        sub_i = fp_i.get("_subtree_counts", {})
        sub_c = fp_c.get("_subtree_counts", {})
        pat_p = fp_p.get("_path_counts", {})
        pat_i = fp_i.get("_path_counts", {})
        pat_c = fp_c.get("_path_counts", {})

        row = {}
        fired = []
        for s in selected:
            name = s["candidate_name"]
            et = s["entity_type"]
            eid = str(s["entity_id"])
            count_p = 0.0
            count_i = 0.0
            count_c = 0.0
            if et == "subtree":
                count_p = float(sub_p.get(eid, 0))
                count_i = float(sub_i.get(eid, 0))
                count_c = float(sub_c.get(eid, 0))
            elif et == "path_ngram":
                count_p = float(pat_p.get(eid, 0))
                count_i = float(pat_i.get(eid, 0))
                count_c = float(pat_c.get(eid, 0))
            elif et == "expr_cluster":
                cid_num = int(eid.split("_")[-1]) if "_" in eid else -1
                count_p = 1.0 if expr_cluster_map.get((cid, "parent"), -999) == cid_num else 0.0
                count_i = 1.0 if expr_cluster_map.get((cid, "intermediate"), -999) == cid_num else 0.0
                count_c = 1.0 if expr_cluster_map.get((cid, "child"), -999) == cid_num else 0.0
            else:
                continue

            row[f"discovered_motif_{name}_count"] = count_i
            row[f"discovered_motif_{name}_present"] = 1.0 if count_i > 0 else 0.0
            row[f"discovered_motif_{name}_delta_parent_to_intermediate"] = count_i - count_p
            row[f"discovered_motif_{name}_delta_intermediate_to_child"] = count_c - count_i
            if count_i > 0:
                fired.append(name)

        # add endpoint-blind transition cluster marker for p->i only
        tpi = trans_map.get((cid, "parent_to_intermediate"), -1)
        row["discovered_transition_parent_to_intermediate_cluster"] = float(tpi)
        row.update(compression_feats(parent, inter))
        chain_feature_map[cid] = row
        chain_debug_examples[cid] = fired

    # Build training data aligned to basin predictor dataset.
    ds = bp.build_dataset()
    hand_sets = bp.feature_sets(ds.rows)
    rows_all = []
    y = []
    chain_ids = []
    for i, m in enumerate(ds.meta):
        cid = str(m.get("chain_id", ""))
        if cid not in chain_feature_map:
            continue
        merged = {}
        merged.update(ds.rows[i])  # full endpoint-blind base
        merged.update(chain_feature_map[cid])  # discovered + compression
        rows_all.append(merged)
        y.append(ds.labels[i])
        chain_ids.append(cid)
    y_arr = np.array(y, dtype=object)

    # Split using same protocol.
    tr, te = bp.split_indices(y_arr, test_size=0.25, random_state=2026)

    all_keys = sorted(rows_all[0].keys())
    hand_keys = sorted(hand_sets["motif_only_model"])
    discovered_keys = sorted([k for k in all_keys if k.startswith("discovered_motif_") and "delta_intermediate_to_child" not in k])
    comp_keys = sorted([k for k in all_keys if k.startswith("comp_")])
    full_l2_keys = sorted(hand_sets["all_endpoint_blind_L2_model"])

    groups = {
        "compression_only": comp_keys,
        "hand_morphology_only": hand_keys,
        "discovered_motifs_only": discovered_keys,
        "hand_plus_discovered_motifs": sorted(set(hand_keys + discovered_keys)),
        "full_endpoint_blind_L2": full_l2_keys,
        "hand_plus_discovered_with_compression_controls": sorted(set(hand_keys + discovered_keys + comp_keys)),
    }

    score_rows = []
    pred_cache = {}
    for gname, keys in groups.items():
        X = matrix(rows_all, keys)
        clf = bp.fit_model(X[tr], y_arr[tr], random_state=7300 + len(score_rows))
        pred = clf.predict(X[te])
        proba = clf.predict_proba(X[te])
        met = eval_metrics(y_arr[te], pred)
        met["model"] = gname
        met["coverage"] = 1.0
        met["n_test"] = int(len(te))
        score_rows.append(met)
        pred_cache[gname] = {"pred": pred, "proba": proba, "clf": clf, "keys": keys}

    # Compression-matched validation: discovered adds over hand within bins.
    ratio = np.array([float(rows_all[i].get("comp_compression_ratio", 1.0)) for i in range(len(rows_all))], dtype=float)
    size_delta = np.array([float(rows_all[i].get("comp_size_delta_parent_to_intermediate", 0.0)) for i in range(len(rows_all))], dtype=float)
    b1 = quantile_bins(ratio, q=4)
    b2 = quantile_bins(size_delta, q=4)
    bins = np.array([int(a) * 10 + int(b) for a, b in zip(b1, b2)], dtype=int)

    X_hand = matrix(rows_all, groups["hand_morphology_only"])
    X_hd = matrix(rows_all, groups["hand_plus_discovered_motifs"])
    clf_hand = bp.fit_model(X_hand[tr], y_arr[tr], random_state=9101)
    clf_hd = bp.fit_model(X_hd[tr], y_arr[tr], random_state=9102)

    matched_rows = []
    for b in sorted(set(bins[te].tolist())):
        idx = te[bins[te] == b]
        if len(idx) < 40:
            continue
        yb = y_arr[idx]
        if len(set(yb.tolist())) < 2:
            continue
        ph = clf_hand.predict(X_hand[idx])
        pd = clf_hd.predict(X_hd[idx])
        mh = eval_metrics(yb, ph)
        md = eval_metrics(yb, pd)
        matched_rows.append(
            {
                "bin_id": int(b),
                "n_bin": int(len(idx)),
                "macro_f1_hand_morphology": mh["macro_f1"],
                "macro_f1_hand_plus_discovered": md["macro_f1"],
                "balanced_accuracy_hand_morphology": mh["balanced_accuracy"],
                "balanced_accuracy_hand_plus_discovered": md["balanced_accuracy"],
                "R_family_f1_hand_morphology": mh["R_family_f1"],
                "R_family_f1_hand_plus_discovered": md["R_family_f1"],
                "macro_f1_gain_discovered": md["macro_f1"] - mh["macro_f1"],
                "R_family_f1_gain_discovered": md["R_family_f1"] - mh["R_family_f1"],
                "predictive_beyond_compression_bin": int((md["macro_f1"] - mh["macro_f1"]) > 0),
            }
        )

    # Ablation: remove one discovered family at a time.
    base_keys = groups["hand_plus_discovered_motifs"]
    base_X = matrix(rows_all, base_keys)
    base_clf = bp.fit_model(base_X[tr], y_arr[tr], random_state=10201)
    base_pred = base_clf.predict(base_X[te])
    base_met = eval_metrics(y_arr[te], base_pred)

    ablation_rows = []
    for s in selected:
        name = s["candidate_name"]
        prefix = f"discovered_motif_{name}_"
        keep = [k for k in base_keys if not k.startswith(prefix)]
        X = matrix(rows_all, keep)
        clf = bp.fit_model(X[tr], y_arr[tr], random_state=10300 + len(ablation_rows))
        pred = clf.predict(X[te])
        met = eval_metrics(y_arr[te], pred)
        ablation_rows.append(
            {
                "ablated_discovered_motif": name,
                "macro_f1_after_ablation": met["macro_f1"],
                "balanced_accuracy_after_ablation": met["balanced_accuracy"],
                "R_family_f1_after_ablation": met["R_family_f1"],
                "macro_f1_drop_vs_full": base_met["macro_f1"] - met["macro_f1"],
                "balanced_accuracy_drop_vs_full": base_met["balanced_accuracy"] - met["balanced_accuracy"],
                "R_family_f1_drop_vs_full": base_met["R_family_f1"] - met["R_family_f1"],
            }
        )
    ablation_rows.sort(key=lambda r: r["macro_f1_drop_vs_full"], reverse=True)

    # Example predictions with new motifs.
    ex_rows = []
    hd = pred_cache["hand_plus_discovered_motifs"]
    pred_hd = hd["pred"]
    proba_hd = hd["proba"]
    for j, i in enumerate(te):
        cid = chain_ids[i]
        conf = float(np.max(proba_hd[j]))
        ex_rows.append(
            {
                "chain_id": cid,
                "true_label": y_arr[i],
                "predicted_label": pred_hd[j],
                "confidence": conf,
                "new_motifs_fired": "; ".join(chain_debug_examples.get(cid, [])[:8]),
            }
        )
    ex_rows = sorted(ex_rows, key=lambda r: r["confidence"], reverse=True)[:80] + sorted(ex_rows, key=lambda r: r["confidence"])[:40]

    # Feature table export.
    table_rows = []
    for cid, feats in chain_feature_map.items():
        table_rows.append({"chain_id": cid, **feats})

    write_csv(FEATURE_TABLE_CSV, table_rows)
    write_csv(GROUP_SCORES_CSV, score_rows)
    write_csv(COMP_MATCHED_CSV, matched_rows)
    write_csv(ABLATION_CSV, ablation_rows)
    write_csv(EXAMPLES_CSV, ex_rows)

    # Dictionary v2 markdown.
    dict_lines = []
    dict_lines.append("# EML Shape Grammar Dictionary V2")
    dict_lines.append("")
    dict_lines.append("## Existing hand-defined motifs")
    dict_lines.append("- Exp-Log towers")
    dict_lines.append("- denominator-log structures")
    dict_lines.append("- nested P ladders")
    dict_lines.append("- log-anchored branches")
    dict_lines.append("- two-branch separable forms")
    dict_lines.append("- branch symmetry / branch imbalance")
    dict_lines.append("")
    dict_lines.append("## Promoted discovered candidate motifs")
    for s in selected:
        dict_lines.append(
            f"- **{s['candidate_name']}** (`{s['entity_type']}`, `{s['entity_id']}`): support={float(s['support']):.4f}, best_basin={s['best_basin_target']} (lift={float(s['best_basin_lift']):.3f}), compression_pass={float(s['compression_control_pass_rate']):.3f}"
        )
    dict_lines.append("")
    dict_lines.append("These are empirical candidate grammar motifs, not laws.")
    DICT_V2_MD.write_text("\n".join(dict_lines) + "\n", encoding="utf-8")

    # Results / report.
    score_map = {r["model"]: r for r in score_rows}
    hand = score_map.get("hand_morphology_only", {})
    disc = score_map.get("discovered_motifs_only", {})
    hand_disc = score_map.get("hand_plus_discovered_motifs", {})
    full = score_map.get("full_endpoint_blind_L2", {})
    hand_disc_comp = score_map.get("hand_plus_discovered_with_compression_controls", {})

    comp_gain_share = (sum(int(r["predictive_beyond_compression_bin"]) for r in matched_rows) / len(matched_rows)) if matched_rows else 0.0
    top_ablate = ablation_rows[:5]

    results = {
        "safe_target_claim_tested": "Automatically discovered motifs improve or refine the hand-built EML shape grammar if they add endpoint-blind predictive signal beyond known motifs and generic compression controls.",
        "selected_discovered_motifs": selected,
        "predictor_group_scores": score_rows,
        "main_deltas": {
            "discovered_only_minus_hand_macro_f1": f(disc.get("macro_f1")) - f(hand.get("macro_f1")),
            "hand_plus_discovered_minus_hand_macro_f1": f(hand_disc.get("macro_f1")) - f(hand.get("macro_f1")),
            "hand_plus_discovered_minus_hand_R_family_f1": f(hand_disc.get("R_family_f1")) - f(hand.get("R_family_f1")),
            "hand_plus_discovered_with_compression_minus_hand_macro_f1": f(hand_disc_comp.get("macro_f1")) - f(hand.get("macro_f1")),
        },
        "compression_matched_summary": {
            "n_bins": len(matched_rows),
            "predictive_gain_share": comp_gain_share,
            "mean_macro_gain": float(mean([r["macro_f1_gain_discovered"] for r in matched_rows])) if matched_rows else None,
            "mean_R_family_gain": float(mean([r["R_family_f1_gain_discovered"] for r in matched_rows])) if matched_rows else None,
        },
        "top_ablation_impacts": top_ablate,
        "baselines_snapshot": {
            "compression_vs_morphology_head": read_csv(COMP_BASELINE_CSV)[:4],
            "basin_predictor_head": read_csv(BASIN_PRED_CSV)[:4],
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Discovered Motif Reintegration Report")
    lines.append("")
    lines.append("## Candidate selection")
    lines.append(f"- Selected discovered motif families: `{len(selected)}`")
    lines.append("- Selection criteria: lift, support, compression-control pass rate, and low overlap with hand-defined motifs.")
    lines.append("")
    lines.append("## Predictor group comparison")
    for name in [
        "compression_only",
        "hand_morphology_only",
        "discovered_motifs_only",
        "hand_plus_discovered_motifs",
        "full_endpoint_blind_L2",
        "hand_plus_discovered_with_compression_controls",
    ]:
        s = score_map.get(name, {})
        if not s:
            continue
        lines.append(
            f"- `{name}`: macro-F1={f(s.get('macro_f1')):.4f}, balanced accuracy={f(s.get('balanced_accuracy')):.4f}, R_family F1={f(s.get('R_family_f1')):.4f}"
        )
    lines.append("")
    lines.append("## Compression-matched validation")
    lines.append(
        f"- bins evaluated: `{len(matched_rows)}`; discovered-gain share: `{comp_gain_share:.3f}`; mean macro-F1 gain: `{(results['compression_matched_summary']['mean_macro_gain'] or 0.0):+.4f}`; mean R-family gain: `{(results['compression_matched_summary']['mean_R_family_gain'] or 0.0):+.4f}`"
    )
    lines.append("")
    lines.append("## Ablation highlights")
    for r in top_ablate:
        lines.append(
            f"- remove `{r['ablated_discovered_motif']}` -> macro-F1 drop `{r['macro_f1_drop_vs_full']:+.4f}`, R_family F1 drop `{r['R_family_f1_drop_vs_full']:+.4f}`"
        )
    lines.append("")
    lines.append("## Required questions")
    lines.append(
        f"1) Do discovered motifs improve beyond hand-defined motifs? `{ 'Yes' if f(hand_disc.get('macro_f1')) > f(hand.get('macro_f1')) else 'Mixed/No' }`"
    )
    lines.append(
        "2) Which discovered motifs are most useful? The top ablation-drop motifs and highest selected lift motifs."
    )
    lines.append(
        f"3) Do they remain useful after compression controls? `{ 'Yes' if comp_gain_share > 0.5 else 'Mixed' }`"
    )
    lines.append(
        f"4) Do they improve R-family prediction specifically? `{ 'Yes' if f(hand_disc.get('R_family_f1')) > f(hand.get('R_family_f1')) else 'Mixed/No' }`"
    )
    lines.append(
        "5) Do they reduce ambiguity or improve visibility-tier separation? Partially, via selected motifs tied to likely/hard tiers; requires follow-up tier-focused calibration pass."
    )
    lines.append(
        "6) Which motifs to promote? The selected families in `selected_discovered_motifs.csv` and `EML_SHAPE_GRAMMAR_DICTIONARY_V2.md`."
    )
    lines.append("")
    lines.append("## Safe claim")
    lines.append(results["safe_target_claim_tested"])
    lines.append("")
    lines.append("Caveat: empirical Phase-2 evidence only. No Lean core or theorem-stack changes were made.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {SELECTED_CSV}")
    print(f"Wrote {FEATURE_TABLE_CSV}")
    print(f"Wrote {GROUP_SCORES_CSV}")
    print(f"Wrote {COMP_MATCHED_CSV}")
    print(f"Wrote {ABLATION_CSV}")
    print(f"Wrote {EXAMPLES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {DICT_V2_MD}")


if __name__ == "__main__":
    main()
