import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

import run_eml_basin_predictor as bp


OUT_DIR = Path("phase2_outputs") / "compression_vs_morphology_control"
SCORES_CSV = OUT_DIR / "compression_vs_morphology_scores.csv"
MATCHED_CSV = OUT_DIR / "compression_matched_bin_scores.csv"
SHUFFLED_CSV = OUT_DIR / "shuffled_morphology_control.csv"
IMPORTANCE_CSV = OUT_DIR / "feature_group_importance.csv"
RESULTS_JSON = OUT_DIR / "compression_vs_morphology_results.json"
REPORT_MD = OUT_DIR / "EML_COMPRESSION_VS_MORPHOLOGY_CONTROL_REPORT.md"

CHAIN_JSON = bp.CHAIN_JSON
LABELS = bp.LABELS_MAIN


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


def token_count(expr: str) -> int:
    s = bp.normalize_expr(expr)
    if not s:
        return 0
    toks = re.findall(r"(P\[|Log\[|Sin\[|E\^|[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[\+\-\*/\[\],])", s)
    return len(toks)


def tree_node_count(expr: str) -> int:
    s = bp.normalize_expr(expr)
    return s.count("P[") + s.count("Log[") + s.count("Sin[") + s.count("E^")


def leaf_count(expr: str) -> int:
    s = bp.normalize_expr(expr)
    atoms = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?", s)
    # remove function heads if they appear as bare names (defensive)
    return sum(1 for a in atoms if a not in {"P", "Log", "Sin", "E"})


def compression_features(parent_expr: str, inter_expr: str) -> Dict[str, float]:
    fp = bp.expr_features(parent_expr)
    fi = bp.expr_features(inter_expr)

    p_size = float(len(bp.normalize_expr(parent_expr)))
    i_size = float(len(bp.normalize_expr(inter_expr)))
    p_tok = float(token_count(parent_expr))
    i_tok = float(token_count(inter_expr))
    p_nodes = float(tree_node_count(parent_expr))
    i_nodes = float(tree_node_count(inter_expr))
    p_leaf = float(leaf_count(parent_expr))
    i_leaf = float(leaf_count(inter_expr))
    p_ops = float(fp.get("head_hist_Add", 0.0) + fp.get("head_hist_Sub", 0.0) + fp.get("head_hist_Div", 0.0) + fp.get("p_node_count", 0.0))
    i_ops = float(fi.get("head_hist_Add", 0.0) + fi.get("head_hist_Sub", 0.0) + fi.get("head_hist_Div", 0.0) + fi.get("p_node_count", 0.0))

    size_delta = i_size - p_size
    depth_delta = float(fi.get("max_depth", 0.0) - fp.get("max_depth", 0.0))
    p_delta = float(fi.get("p_node_count", 0.0) - fp.get("p_node_count", 0.0))
    op_delta = i_ops - p_ops
    ratio = (i_size / p_size) if p_size > 0 else 1.0
    norm_ratio = 1.0 - ratio

    return {
        "expression_size": i_size,
        "token_count": i_tok,
        "tree_node_count": i_nodes,
        "max_depth": float(fi.get("max_depth", 0.0)),
        "P_node_count": float(fi.get("p_node_count", 0.0)),
        "total_operator_count": i_ops,
        "total_leaf_count": i_leaf,
        "total_log_count": float(fi.get("total_log_count", 0.0)),
        "total_exp_count": float(fi.get("exp_count", 0.0)),
        "size_delta_parent_to_intermediate": size_delta,
        "depth_delta_parent_to_intermediate": depth_delta,
        "P_node_delta": p_delta,
        "total_operator_delta": op_delta,
        "compression_ratio": ratio,
        "normalized_compression_ratio": norm_ratio,
    }


def morphology_features_from_row(row: Dict[str, float]) -> Dict[str, float]:
    feats: Dict[str, float] = {}
    # Keep morphology/shape descriptors, avoid raw size/compression stats.
    prefixes = ["intermediate_", "p2i_delta_"]
    keep_core = [
        "exp_log_towers",
        "denominator_log_structures",
        "nested_p_ladders",
        "log_anchored_branches",
        "two_branch_separable_forms",
        "branch_symmetry",
        "branch_size_imbalance",
        "branch_depth_imbalance",
        "head_hist_",
        "depth_hist_",
    ]
    for k, v in row.items():
        if not isinstance(v, (int, float)):
            continue
        if not any(k.startswith(p) for p in prefixes):
            continue
        if any(t in k for t in keep_core):
            feats[k] = float(v)
    return feats


def split_indices(y: np.ndarray, test_size: float = 0.25, random_state: int = 2026) -> Tuple[np.ndarray, np.ndarray]:
    return bp.split_indices(y, test_size=test_size, random_state=random_state)


def fit(X_tr: np.ndarray, y_tr: np.ndarray, random_state: int) -> RandomForestClassifier:
    return bp.fit_model(X_tr, y_tr, random_state=random_state)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    bal = float(balanced_accuracy_score(y_true, y_pred))
    _, _, f1s, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    per_class = {f"{lab}_f1": float(f1s[i]) for i, lab in enumerate(LABELS)}
    return macro, bal, per_class


def matrix(rows: List[Dict[str, float]], keys: List[str]) -> np.ndarray:
    return np.array([[float(r.get(k, 0.0)) for k in keys] for r in rows], dtype=float)


def build_rows() -> Tuple[List[Dict[str, float]], np.ndarray, List[Dict[str, object]]]:
    ds = bp.build_dataset()
    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    by_chain = {str(r.get("chain_id", "")): r for r in payload.get("records", [])}

    rows = []
    labels = []
    meta = []
    for i, m in enumerate(ds.meta):
        cid = str(m.get("chain_id", ""))
        rec = by_chain.get(cid)
        if not rec:
            continue
        parent = rec.get("parent_expr", "")
        inter = rec.get("intermediate_expr", "")
        child = rec.get("child_expr", "")
        if not parent or not inter or not child:
            continue
        base_row = ds.rows[i]
        comp = compression_features(parent, inter)
        morph = morphology_features_from_row(base_row)
        row = {}
        row.update({f"comp_{k}": v for k, v in comp.items()})
        row.update({f"morph_{k}": v for k, v in morph.items()})
        rows.append(row)
        labels.append(ds.labels[i])
        meta.append({"chain_id": cid, "intermediate_layer": int(m.get("intermediate_layer", 0) or 0)})
    return rows, np.array(labels, dtype=object), meta


def quantile_bins(values: np.ndarray, q: int = 4) -> np.ndarray:
    if len(values) == 0:
        return np.array([], dtype=int)
    edges = np.quantile(values, np.linspace(0, 1, q + 1))
    # prevent duplicate edges from producing invalid bins
    edges = np.unique(edges)
    if len(edges) <= 2:
        return np.zeros(len(values), dtype=int)
    idx = np.digitize(values, edges[1:-1], right=False)
    return idx.astype(int)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows, y, meta = build_rows()
    tr, te = split_indices(y, test_size=0.25, random_state=2026)

    comp_keys = sorted([k for k in rows[0].keys() if k.startswith("comp_")])
    morph_keys = sorted([k for k in rows[0].keys() if k.startswith("morph_")])
    plus_keys = sorted(comp_keys + morph_keys)

    X_comp = matrix(rows, comp_keys)
    X_morph = matrix(rows, morph_keys)
    X_plus = matrix(rows, plus_keys)

    model_comp = fit(X_comp[tr], y[tr], random_state=4101)
    model_morph = fit(X_morph[tr], y[tr], random_state=4102)
    model_plus = fit(X_plus[tr], y[tr], random_state=4103)

    pred_comp = model_comp.predict(X_comp[te])
    pred_morph = model_morph.predict(X_morph[te])
    pred_plus = model_plus.predict(X_plus[te])

    macro_comp, bal_comp, pc_comp = metrics(y[te], pred_comp)
    macro_morph, bal_morph, pc_morph = metrics(y[te], pred_morph)
    macro_plus, bal_plus, pc_plus = metrics(y[te], pred_plus)

    score_rows = [
        {"model": "compression_only", "macro_f1": macro_comp, "balanced_accuracy": bal_comp, **pc_comp, "n_test": int(len(te))},
        {"model": "morphology_only", "macro_f1": macro_morph, "balanced_accuracy": bal_morph, **pc_morph, "n_test": int(len(te))},
        {"model": "compression_plus_morphology", "macro_f1": macro_plus, "balanced_accuracy": bal_plus, **pc_plus, "n_test": int(len(te))},
    ]

    # Shuffled morphology control (repeat for stability)
    rng = np.random.default_rng(2026)
    shuf_rows = []
    shuf_macros = []
    shuf_bals = []
    X_morph_all = X_morph.copy()
    for rep in range(10):
        perm = rng.permutation(len(rows))
        X_morph_shuf = X_morph_all[perm]
        X_shuf_plus = np.concatenate([X_comp, X_morph_shuf], axis=1)
        model = fit(X_shuf_plus[tr], y[tr], random_state=4200 + rep)
        pred = model.predict(X_shuf_plus[te])
        macro, bal, pc = metrics(y[te], pred)
        shuf_rows.append(
            {
                "repeat": rep,
                "model": "shuffled_morphology_control",
                "macro_f1": macro,
                "balanced_accuracy": bal,
                **pc,
                "n_test": int(len(te)),
            }
        )
        shuf_macros.append(macro)
        shuf_bals.append(bal)

    shuf_macro_mean = float(mean(shuf_macros))
    shuf_bal_mean = float(mean(shuf_bals))
    score_rows.append(
        {
            "model": "shuffled_morphology_control_mean",
            "macro_f1": shuf_macro_mean,
            "balanced_accuracy": shuf_bal_mean,
            "n_test": int(len(te)),
        }
    )

    # Size/compression matched-bin control:
    # Bin by compression ratio + size delta quantiles; evaluate within-bin gain.
    comp_ratio = X_comp[:, comp_keys.index("comp_compression_ratio")]
    size_delta = X_comp[:, comp_keys.index("comp_size_delta_parent_to_intermediate")]
    b1 = quantile_bins(comp_ratio, q=4)
    b2 = quantile_bins(size_delta, q=4)
    combo_bin = np.array([int(a) * 10 + int(b) for a, b in zip(b1, b2)], dtype=int)

    matched_rows = []
    for b in sorted(set(combo_bin[te].tolist())):
        idx = te[combo_bin[te] == b]
        if len(idx) < 20:
            continue
        yb = y[idx]
        if len(set(yb.tolist())) < 2:
            continue
        pred_c = model_comp.predict(X_comp[idx])
        pred_m = model_morph.predict(X_morph[idx])
        pred_p = model_plus.predict(X_plus[idx])
        m_c, bal_c, _ = metrics(yb, pred_c)
        m_m, bal_m, _ = metrics(yb, pred_m)
        m_p, bal_p, _ = metrics(yb, pred_p)
        matched_rows.append(
            {
                "bin_id": int(b),
                "n_bin": int(len(idx)),
                "macro_f1_compression_only": m_c,
                "macro_f1_morphology_only": m_m,
                "macro_f1_compression_plus_morphology": m_p,
                "balanced_accuracy_compression_only": bal_c,
                "balanced_accuracy_morphology_only": bal_m,
                "balanced_accuracy_compression_plus_morphology": bal_p,
                "gain_morphology_minus_compression": m_m - m_c,
                "gain_plus_minus_compression": m_p - m_c,
            }
        )

    # Feature importance with group labels from plus model
    imp_rows = []
    group_totals = {"compression": 0.0, "morphology": 0.0}
    for rank, (k, w) in enumerate(sorted(zip(plus_keys, model_plus.feature_importances_), key=lambda x: x[1], reverse=True), start=1):
        g = "compression" if k.startswith("comp_") else "morphology"
        group_totals[g] += float(w)
        imp_rows.append({"feature": k, "group": g, "importance": float(w), "rank": rank})
    for g, total in group_totals.items():
        imp_rows.append({"feature": "__group_total__", "group": g, "importance": float(total), "rank": 0})

    gains = {
        "morphology_only_minus_compression_only_macro_f1": macro_morph - macro_comp,
        "compression_plus_morphology_minus_compression_only_macro_f1": macro_plus - macro_comp,
        "compression_plus_morphology_minus_shuffled_morphology_control_macro_f1": macro_plus - shuf_macro_mean,
    }

    matched_summary = {
        "n_bins_evaluated": len(matched_rows),
        "mean_gain_morphology_minus_compression": float(mean([r["gain_morphology_minus_compression"] for r in matched_rows])) if matched_rows else None,
        "mean_gain_plus_minus_compression": float(mean([r["gain_plus_minus_compression"] for r in matched_rows])) if matched_rows else None,
        "bins_where_plus_beats_compression": int(sum(1 for r in matched_rows if r["gain_plus_minus_compression"] > 0)),
    }

    write_csv(SCORES_CSV, score_rows)
    write_csv(MATCHED_CSV, matched_rows)
    write_csv(SHUFFLED_CSV, shuf_rows)
    write_csv(IMPORTANCE_CSV, imp_rows)

    results = {
        "dataset": {
            "n_samples": len(rows),
            "label_counts": dict(Counter(y.tolist())),
            "n_test": int(len(te)),
            "endpoint_blind": True,
        },
        "scores": score_rows,
        "incremental_gain": gains,
        "matched_bin_summary": matched_summary,
        "matched_bins": matched_rows,
        "safe_interpretation_rule": (
            "If compression_only performs close to morphology_only, basin signal may largely be generic condensation. "
            "If morphology_only clearly outperforms compression_only and morphology helps within compression-matched bins, "
            "this supports basin-facing morphology beyond mere condensation."
        ),
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Report
    q1 = "Yes" if macro_comp >= (macro_morph - 0.03) else "No"
    q2 = "Yes" if macro_morph > macro_comp else "No"
    q3 = "Yes" if gains["compression_plus_morphology_minus_compression_only_macro_f1"] > 0 else "No"
    q4 = "Yes" if gains["compression_plus_morphology_minus_shuffled_morphology_control_macro_f1"] > 0 else "No"
    q5 = "Yes" if (matched_summary["mean_gain_plus_minus_compression"] or 0.0) > 0 else "No"

    lines = []
    lines.append("# EML Compression vs Morphology Control Report")
    lines.append("")
    lines.append("This is an empirical Phase-2 control study in endpoint-blind mode (not a Lean theorem).")
    lines.append("")
    lines.append("## Models")
    lines.append(f"- compression_only: macro-F1 `{macro_comp:.4f}`, balanced accuracy `{bal_comp:.4f}`")
    lines.append(f"- morphology_only: macro-F1 `{macro_morph:.4f}`, balanced accuracy `{bal_morph:.4f}`")
    lines.append(f"- compression_plus_morphology: macro-F1 `{macro_plus:.4f}`, balanced accuracy `{bal_plus:.4f}`")
    lines.append(f"- shuffled_morphology_control (mean over 10 shuffles): macro-F1 `{shuf_macro_mean:.4f}`, balanced accuracy `{shuf_bal_mean:.4f}`")
    lines.append("")
    lines.append("## Incremental gain (macro-F1)")
    lines.append(
        f"- morphology_only - compression_only = `{gains['morphology_only_minus_compression_only_macro_f1']:+.4f}`"
    )
    lines.append(
        f"- compression_plus_morphology - compression_only = `{gains['compression_plus_morphology_minus_compression_only_macro_f1']:+.4f}`"
    )
    lines.append(
        f"- compression_plus_morphology - shuffled_morphology_control = `{gains['compression_plus_morphology_minus_shuffled_morphology_control_macro_f1']:+.4f}`"
    )
    lines.append("")
    lines.append("## Compression-matched bin control")
    lines.append(f"- bins evaluated: `{matched_summary['n_bins_evaluated']}`")
    lines.append(
        f"- mean gain (morphology_only - compression_only): `{(matched_summary['mean_gain_morphology_minus_compression'] or 0.0):+.4f}`"
    )
    lines.append(
        f"- mean gain (compression_plus_morphology - compression_only): `{(matched_summary['mean_gain_plus_minus_compression'] or 0.0):+.4f}`"
    )
    lines.append(f"- bins where plus beats compression: `{matched_summary['bins_where_plus_beats_compression']}`")
    lines.append("")
    lines.append("## Main questions")
    lines.append(f"1) Is compression_only enough? `{q1}`")
    lines.append(f"2) Does morphology_only outperform compression_only? `{q2}`")
    lines.append(f"3) Does morphology add predictive power after controlling for compression? `{q3}`")
    lines.append(f"4) Does shuffling morphology destroy added signal? `{q4}`")
    lines.append(f"5) Within compression-matched bins, do motifs still distinguish outcomes? `{q5}`")
    lines.append("")
    lines.append("## Safe interpretation")
    lines.append(results["safe_interpretation_rule"])
    lines.append("")
    lines.append("Caveat: empirical Phase-2 evidence over the tested corpus and proxy labels only; no Lean core or theorem-stack changes were made.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {SCORES_CSV}")
    print(f"Wrote {MATCHED_CSV}")
    print(f"Wrote {SHUFFLED_CSV}")
    print(f"Wrote {IMPORTANCE_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
