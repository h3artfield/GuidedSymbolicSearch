import csv
import glob
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

import run_eml_basin_predictor as bp


EXPORTS_DIR = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports")
OUT_DIR = Path("phase2_outputs") / "basin_leadtime_prediction"

SCORES_CSV = OUT_DIR / "leadtime_scores.csv"
THRESH_CSV = OUT_DIR / "leadtime_threshold_sweep.csv"
AGREE_CSV = OUT_DIR / "leadtime_agreement_scores.csv"
PER_CLASS_CSV = OUT_DIR / "leadtime_per_class_metrics.csv"
EXAMPLES_CSV = OUT_DIR / "leadtime_example_predictions.csv"
RESULTS_JSON = OUT_DIR / "basin_leadtime_prediction_results.json"
REPORT_MD = OUT_DIR / "EML_BASIN_LEADTIME_PREDICTION_REPORT.md"

LABELS = bp.LABELS_MAIN
LEAD_BINS = [1, 2, 3, 4, 5]  # 5 means 5+.
THRESHOLDS = [0.80, 0.90]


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


def chain_records_from_exports() -> List[Dict]:
    chains = {}

    def walk(x, source_file: str, path: str):
        if isinstance(x, dict):
            ce = x.get("chain_exprs")
            if isinstance(ce, list) and len(ce) >= 2 and all(isinstance(z, str) and z for z in ce):
                key = "||".join(ce)
                hid = hashlib.sha1(key.encode("utf-8")).hexdigest()
                if hid not in chains:
                    chains[hid] = {
                        "chain_id": f"leadchain::{source_file}::{hid[:16]}",
                        "source_file": source_file,
                        "source_path": path,
                        "chain_exprs": ce,
                    }
            for k, v in x.items():
                walk(v, source_file, f"{path}.{k}")
        elif isinstance(x, list):
            for i, it in enumerate(x):
                walk(it, source_file, f"{path}[{i}]")

    for p in glob.glob(str(EXPORTS_DIR / "*.json")):
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        walk(d, Path(p).name, "root")
    return list(chains.values())


def lead_bin(lead: int) -> int:
    return 5 if lead >= 5 else lead


def metric_block(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    if len(y_true) == 0:
        overall = {"macro_f1": None, "balanced_accuracy": None}
        per_class = []
        return overall, per_class
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal = balanced_accuracy_score(y_true, y_pred)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    overall = {"macro_f1": float(macro), "balanced_accuracy": float(bal)}
    per_class = []
    for i, lab in enumerate(LABELS):
        per_class.append(
            {
                "class": lab,
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
        )
    return overall, per_class


def build_leadtime_dataset() -> List[Dict]:
    chains = chain_records_from_exports()
    h1_expr, r_exprs = bp.load_prototypes()
    rows = []
    for ch in chains:
        exprs = ch["chain_exprs"]
        terminal_idx = len(exprs) - 1
        terminal_expr = exprs[-1]
        fine = bp.classify_fine(terminal_expr, h1_expr, r_exprs)
        main_label = bp.collapse_main_label(fine)

        for i, cur in enumerate(exprs[:-1]):
            lead = terminal_idx - i
            b = lead_bin(lead)
            prev = exprs[i - 1] if i > 0 else cur
            f_prev = bp.expr_features(prev)
            f_cur = bp.expr_features(cur)

            # strict endpoint-blind: only state-at-time and prior delta.
            feat = {}
            feat.update({f"parent_{k}": v for k, v in f_prev.items()})
            feat.update({f"intermediate_{k}": v for k, v in f_cur.items()})
            feat.update(bp.add_deltas("p2i", f_prev, f_cur))
            feat["operator_sector_expminuslog"] = 1.0
            feat["step1_delta_positive_log_count"] = float(f_cur.get("positive_log_count", 0.0) - f_prev.get("positive_log_count", 0.0))
            feat["step1_delta_total_log_count"] = float(f_cur.get("total_log_count", 0.0) - f_prev.get("total_log_count", 0.0))
            feat["step1_delta_expr_tree_depth"] = float(f_cur.get("max_depth", 0.0) - f_prev.get("max_depth", 0.0))
            feat["step1_delta_p_node_count"] = float(f_cur.get("p_node_count", 0.0) - f_prev.get("p_node_count", 0.0))
            feat["A1_like_p_compress_step1"] = 1.0 if abs(feat["step1_delta_p_node_count"] + 1.0) < 1e-9 else 0.0
            feat["A4_like_log_mass_cons_step1"] = 1.0 if abs(feat["step1_delta_total_log_count"]) < 1e-9 else 0.0

            rows.append(
                {
                    "chain_id": ch["chain_id"],
                    "source_file": ch["source_file"],
                    "prefix_index": i,
                    "terminal_index": terminal_idx,
                    "lead_steps": lead,
                    "lead_bin": b,
                    "label": main_label,
                    "fine_label": fine,
                    "features": feat,
                }
            )
    return rows


def class_means_from_train(X_train: np.ndarray, y_train: np.ndarray, keys: List[str]) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    overall = {k: float(np.mean(X_train[:, j])) for j, k in enumerate(keys)}
    cm = {}
    for lab in LABELS:
        mask = y_train == lab
        if int(np.sum(mask)) == 0:
            cm[lab] = {k: overall[k] for k in keys}
        else:
            Xm = X_train[mask]
            cm[lab] = {k: float(np.mean(Xm[:, j])) for j, k in enumerate(keys)}
    return cm, overall


def run_leadtime_eval(rows: List[Dict]):
    all_scores = []
    threshold_scores = []
    agreement_scores = []
    per_class_scores = []
    examples = []

    all_keys = sorted(rows[0]["features"].keys())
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
                "branch_symmetry",
                "branch_depth_imbalance",
                "branch_size_imbalance",
            ]
        )
    ]

    total_chains = len({r["chain_id"] for r in rows})
    lead_summary = {}

    for lb in LEAD_BINS:
        subset = [r for r in rows if r["lead_bin"] == lb]
        if len(subset) < 20:
            continue
        chains_available = len({r["chain_id"] for r in subset})
        chain_coverage = chains_available / max(1, total_chains)

        X_all = bp.matrix([r["features"] for r in subset], all_keys)
        X_motif = bp.matrix([r["features"] for r in subset], motif_keys)
        y = np.array([r["label"] for r in subset])

        # split per lead-time; distance-to-terminal is NOT used as a feature.
        tr, te = bp.split_indices(y, test_size=0.35, random_state=12000 + lb)
        if len(tr) < 10 or len(te) < 10:
            continue
        y_tr, y_te = y[tr], y[te]

        model_all = bp.fit_model(X_all[tr], y_tr, random_state=13000 + lb)
        model_motif = bp.fit_model(X_motif[tr], y_tr, random_state=14000 + lb)

        pred_all = model_all.predict(X_all[te])
        prob_all = model_all.predict_proba(X_all[te])
        pred_motif = model_motif.predict(X_motif[te])
        prob_motif = model_motif.predict_proba(X_motif[te])

        maxp_all = np.max(prob_all, axis=1)
        maxp_motif = np.max(prob_motif, axis=1)
        agrees = pred_all == pred_motif

        # baseline scores
        overall_all, pc_all = metric_block(y_te, pred_all)
        overall_motif, pc_motif = metric_block(y_te, pred_motif)
        all_scores.extend(
            [
                {
                    "lead_bin": lb if lb < 5 else "5+",
                    "model": "all_endpoint_blind_L2_model",
                    "n_samples_available": len(subset),
                    "n_test": int(len(te)),
                    "chain_coverage": chain_coverage,
                    **overall_all,
                },
                {
                    "lead_bin": lb if lb < 5 else "5+",
                    "model": "motif_only_model",
                    "n_samples_available": len(subset),
                    "n_test": int(len(te)),
                    "chain_coverage": chain_coverage,
                    **overall_motif,
                },
            ]
        )
        for r in pc_all:
            per_class_scores.append({"lead_bin": lb if lb < 5 else "5+", "model": "all_endpoint_blind_L2_model", **r})
        for r in pc_motif:
            per_class_scores.append({"lead_bin": lb if lb < 5 else "5+", "model": "motif_only_model", **r})

        # threshold sweeps (0.80 and 0.90)
        for th in THRESHOLDS:
            for model_name, pred, maxp in [
                ("all_endpoint_blind_L2_model", pred_all, maxp_all),
                ("motif_only_model", pred_motif, maxp_motif),
            ]:
                mask = maxp >= th
                met, _ = metric_block(y_te[mask], pred[mask])
                threshold_scores.append(
                    {
                        "lead_bin": lb if lb < 5 else "5+",
                        "model": model_name,
                        "threshold": th,
                        "coverage": float(np.mean(mask)),
                        "abstention_rate": float(1.0 - np.mean(mask)),
                        "n_covered": int(np.sum(mask)),
                        "n_test": int(len(te)),
                        **met,
                    }
                )

        # agreement model baseline and thresholded
        agree_mask_base = agrees
        met_base, _ = metric_block(y_te[agree_mask_base], pred_all[agree_mask_base])
        agreement_scores.append(
            {
                "lead_bin": lb if lb < 5 else "5+",
                "mode": "agreement_only",
                "threshold": None,
                "coverage": float(np.mean(agree_mask_base)),
                "n_covered": int(np.sum(agree_mask_base)),
                "n_test": int(len(te)),
                **met_base,
            }
        )
        for th in THRESHOLDS:
            mask = agrees & (maxp_all >= th) & (maxp_motif >= th)
            met, _ = metric_block(y_te[mask], pred_all[mask])
            agreement_scores.append(
                {
                    "lead_bin": lb if lb < 5 else "5+",
                    "mode": "agreement_plus_threshold",
                    "threshold": th,
                    "coverage": float(np.mean(mask)),
                    "n_covered": int(np.sum(mask)),
                    "n_test": int(len(te)),
                    **met,
                }
            )

        # examples with reasons
        cm, om = class_means_from_train(X_all[tr], y_tr, all_keys)
        imp_map = {k: float(w) for k, w in zip(all_keys, model_all.feature_importances_)}
        for i_local, i_test in enumerate(te):
            global_rec = subset[i_test]
            reasons, plain = bp.top_reasons_for_row(
                global_rec["features"], pred_all[i_local], all_keys, imp_map, cm, om, top_k=5
            )
            examples.append(
                {
                    "lead_bin": lb if lb < 5 else "5+",
                    "chain_id": global_rec["chain_id"],
                    "source_file": global_rec["source_file"],
                    "prefix_index": global_rec["prefix_index"],
                    "lead_steps": global_rec["lead_steps"],
                    "true_proxy_label": y_te[i_local],
                    "predicted_label_all": pred_all[i_local],
                    "confidence_all": float(maxp_all[i_local]),
                    "predicted_label_motif": pred_motif[i_local],
                    "confidence_motif": float(maxp_motif[i_local]),
                    "agreement": bool(agrees[i_local]),
                    "top_5_feature_reasons": reasons,
                    "plain_english_interpretation": plain,
                }
            )

        lead_summary[str(lb if lb < 5 else "5+")] = {
            "n_samples": len(subset),
            "chain_coverage": chain_coverage,
            "label_counts": dict(Counter(y.tolist())),
            "baseline_macro_f1_all": overall_all["macro_f1"],
            "baseline_bal_acc_all": overall_all["balanced_accuracy"],
        }

    return {
        "scores": all_scores,
        "threshold_scores": threshold_scores,
        "agreement_scores": agreement_scores,
        "per_class": per_class_scores,
        "examples": examples,
        "lead_summary": lead_summary,
        "n_total_chains": total_chains,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_leadtime_dataset()
    if not rows:
        raise RuntimeError("No lead-time rows built from exports.")

    res = run_leadtime_eval(rows)

    write_csv(SCORES_CSV, res["scores"])
    write_csv(THRESH_CSV, res["threshold_scores"])
    write_csv(AGREE_CSV, res["agreement_scores"])
    write_csv(PER_CLASS_CSV, res["per_class"])

    # keep representative examples: top confidence + low confidence by lead bin
    ex = res["examples"]
    by_lead = defaultdict(list)
    for r in ex:
        by_lead[str(r["lead_bin"])].append(r)
    ex_out = []
    for k, vals in by_lead.items():
        vals_sorted = sorted(vals, key=lambda r: r["confidence_all"], reverse=True)
        ex_out.extend(vals_sorted[:12])
        ex_out.extend(sorted(vals, key=lambda r: r["confidence_all"])[:8])
    write_csv(EXAMPLES_CSV, ex_out)

    # build compact answer to 5 report questions
    def best_threshold_rows(lead_label: str):
        rows_th = [r for r in res["threshold_scores"] if str(r["lead_bin"]) == lead_label and r["model"] == "all_endpoint_blind_L2_model"]
        if not rows_th:
            return None
        return max(rows_th, key=lambda r: (-1 if r["macro_f1"] is None else r["macro_f1"]))

    lead_labels = ["1", "2", "3", "4", "5+"]
    q_summary = {}
    for ll in lead_labels:
        q_summary[ll] = {
            "baseline": next((r for r in res["scores"] if str(r["lead_bin"]) == ll and r["model"] == "all_endpoint_blind_L2_model"), None),
            "best_threshold": best_threshold_rows(ll),
            "agreement_0_90": next((r for r in res["agreement_scores"] if str(r["lead_bin"]) == ll and r["mode"] == "agreement_plus_threshold" and r["threshold"] == 0.9), None),
        }

    # earliest reliable lead (>=2) under threshold 0.90 with coverage >=0.2 and macroF1 >=0.8
    earliest_reliable = None
    for ll in ["5+", "4", "3", "2"]:
        r = q_summary.get(ll, {}).get("best_threshold")
        if r and r.get("threshold") == 0.9 and (r.get("coverage") or 0) >= 0.2 and (r.get("macro_f1") or 0) >= 0.8:
            earliest_reliable = ll
    # fallback search all threshold rows
    if earliest_reliable is None:
        for ll in ["5+", "4", "3", "2"]:
            candidates = [
                r
                for r in res["threshold_scores"]
                if str(r["lead_bin"]) == ll and r["model"] == "all_endpoint_blind_L2_model" and (r.get("coverage") or 0) >= 0.2 and (r.get("macro_f1") or 0) >= 0.8
            ]
            if candidates:
                earliest_reliable = ll
                break

    out_json = {
        "n_rows": len(rows),
        "n_total_chains": res["n_total_chains"],
        "lead_summary": res["lead_summary"],
        "question_summary": q_summary,
        "earliest_reliable_lead_bin": earliest_reliable,
    }
    RESULTS_JSON.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # report
    lines = []
    lines.append("# EML Basin Lead-Time Prediction Report")
    lines.append("")
    lines.append("This is an empirical lead-time forecasting study, not a theorem proof.")
    lines.append("")
    lines.append("## Setup")
    lines.append(f"- Trajectories used: `{res['n_total_chains']}` (multi-step chains harvested from existing exports).")
    lines.append(f"- Lead-time rows: `{len(rows)}`.")
    lines.append("- Predictors are strict endpoint-blind at each lead time; distance-to-terminal is used only for grouping.")
    lines.append("")
    lines.append("## 1) How early before terminal convergence can basin identity be predicted?")
    lines.append(f"- Earliest lead bin meeting strong thresholded reliability criterion (coverage >= 0.20 and macro-F1 >= 0.80): `{earliest_reliable}`.")
    lines.append("")
    lines.append("## 2) Does performance collapse at 2+ or 3+ lead?")
    for ll in ["1", "2", "3", "4", "5+"]:
        b = q_summary.get(ll, {}).get("baseline")
        if b:
            lines.append(
                f"- Lead `{ll}` baseline: macro-F1 `{b['macro_f1']:.4f}`, balanced accuracy `{b['balanced_accuracy']:.4f}`, n `{b['n_test']}`."
            )
    lines.append("")
    lines.append("## 3) Are high-confidence predictions reliable before visually obvious terminal states?")
    for ll in ["2", "3", "4", "5+"]:
        th = q_summary.get(ll, {}).get("best_threshold")
        if th and th.get("macro_f1") is not None:
            lines.append(
                f"- Lead `{ll}` best thresholded row (`th={th['threshold']}`): macro-F1 `{th['macro_f1']:.4f}`, balanced accuracy `{th['balanced_accuracy']:.4f}`, coverage `{th['coverage']:.4f}`."
            )
    lines.append("")
    lines.append("## 4) Which motifs appear earliest?")
    lines.append(
        "- Earliest high-confidence examples and feature-reason traces are exported in `leadtime_example_predictions.csv` (with top-5 motif/shape reasons per prediction)."
    )
    lines.append("")
    lines.append("## 5) Which motifs appear only near terminal convergence?")
    lines.append(
        "- Compare lead-bin rows in `leadtime_example_predictions.csv`: motifs that dominate only at lead `1` but not `3+` indicate near-basin recognition rather than earlier precursor morphology."
    )
    lines.append("")
    lines.append("## Safe interpretation")
    lines.append(
        "If strong thresholded performance persists at lead `2+` or `3+`, this supports genuine precursor morphology. If it only peaks at lead `1`, the effect is mostly near-basin recognition."
    )

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {SCORES_CSV}")
    print(f"Wrote {THRESH_CSV}")
    print(f"Wrote {AGREE_CSV}")
    print(f"Wrote {PER_CLASS_CSV}")
    print(f"Wrote {EXAMPLES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
