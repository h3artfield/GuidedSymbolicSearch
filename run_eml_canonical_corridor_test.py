import csv
import glob
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

import run_eml_basin_predictor as bp


EXPORTS_DIR = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports")
OUT_DIR = Path("phase2_outputs") / "canonical_corridor_test"

SCORES_BY_CHAIN_CSV = OUT_DIR / "corridor_scores_by_chain.csv"
FIRST_ENTRY_CSV = OUT_DIR / "first_corridor_entry.csv"
THRESH_SWEEP_CSV = OUT_DIR / "corridor_threshold_sweep.csv"
VS_BASIN_CSV = OUT_DIR / "corridor_vs_basin_metrics.csv"
H3_H1_EX_CSV = OUT_DIR / "h3_to_h1_transition_examples.csv"
RESULTS_JSON = OUT_DIR / "canonical_corridor_results.json"
REPORT_MD = OUT_DIR / "EML_CANONICAL_CORRIDOR_REPORT.md"

THRESHOLDS = [0.60, 0.70, 0.80, 0.90]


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


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def collect_chain_trajectories() -> List[Dict]:
    chains = {}

    def walk(x, source_file: str, path: str, inherited: Dict[str, object]):
        local = dict(inherited)
        if isinstance(x, dict):
            # carry family/mode hints when present
            if "family" in x and isinstance(x["family"], str):
                local["family"] = x["family"]
            if "mode" in x and isinstance(x["mode"], str):
                local["mode"] = x["mode"]
            if "candidate_type" in x and isinstance(x["candidate_type"], str):
                local["candidate_type"] = x["candidate_type"]

            ce = x.get("chain_exprs")
            if isinstance(ce, list) and len(ce) >= 2 and all(isinstance(z, str) and z for z in ce):
                key = "||".join(ce)
                hid = hashlib.sha1(key.encode("utf-8")).hexdigest()
                if hid not in chains:
                    chains[hid] = {
                        "chain_id": f"corridor::{source_file}::{hid[:16]}",
                        "source_file": source_file,
                        "source_path": path,
                        "chain_exprs": ce,
                        "family_hint": local.get("family", ""),
                        "mode_hint": local.get("mode", ""),
                        "candidate_type_hint": local.get("candidate_type", ""),
                    }
            for k, v in x.items():
                walk(v, source_file, f"{path}.{k}", local)
        elif isinstance(x, list):
            for i, it in enumerate(x):
                walk(it, source_file, f"{path}[{i}]", local)

    for p in glob.glob(str(EXPORTS_DIR / "*.json")):
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        walk(d, Path(p).name, "root", {})
    return list(chains.values())


def motif_components(cur_f: Dict[str, float], prev_f: Dict[str, float]) -> Dict[str, float]:
    # 1) balanced two-branch P form
    m1 = 1.0 if (cur_f.get("branch_count_under_root_p", 0.0) == 2.0 and cur_f.get("branch_symmetry", 0.0) >= 0.70) else 0.0

    # 2) branch asymmetry reduction
    prev_imb = prev_f.get("branch_size_imbalance", 0.0)
    cur_imb = cur_f.get("branch_size_imbalance", 0.0)
    denom = max(1.0, prev_imb + 1.0)
    m2 = clamp01((prev_imb - cur_imb) / denom + 0.5)

    # 3) denominator-log rationalization proxy
    m3 = 1.0 if (cur_f.get("denominator_log_structures", 0.0) > 0 and cur_f.get("exp_count", 0.0) >= 2) else 0.0

    # 4) Exp-Log tower formation
    m4 = 1.0 if cur_f.get("exp_log_towers", 0.0) > 0 else 0.0

    # 5) P-node compression (local)
    dp = cur_f.get("p_node_count", 0.0) - prev_f.get("p_node_count", 0.0)
    m5 = 1.0 if dp < 0 else 0.0

    # 6) log-mass conservation (local)
    dl = cur_f.get("total_log_count", 0.0) - prev_f.get("total_log_count", 0.0)
    m6 = 1.0 if abs(dl) < 1e-9 else clamp01(1.0 - abs(dl) / 3.0)

    # 7) depth reduction or controlled stabilization
    dd = cur_f.get("max_depth", 0.0) - prev_f.get("max_depth", 0.0)
    if dd <= 0:
        m7 = 1.0
    elif dd == 1:
        m7 = 0.5
    else:
        m7 = 0.0

    return {
        "motif_balanced_two_branch_p": float(m1),
        "motif_asymmetry_reduction": float(m2),
        "motif_denominator_log_rationalization": float(m3),
        "motif_exp_log_tower": float(m4),
        "motif_p_node_compression": float(m5),
        "motif_log_mass_conservation": float(m6),
        "motif_depth_control": float(m7),
    }


def corridor_score(m: Dict[str, float]) -> float:
    # Slightly emphasize 1,2,5,6 as "corridor backbone".
    score = (
        0.18 * m["motif_balanced_two_branch_p"]
        + 0.16 * m["motif_asymmetry_reduction"]
        + 0.14 * m["motif_denominator_log_rationalization"]
        + 0.12 * m["motif_exp_log_tower"]
        + 0.16 * m["motif_p_node_compression"]
        + 0.14 * m["motif_log_mass_conservation"]
        + 0.10 * m["motif_depth_control"]
    )
    return clamp01(score)


def summarize_entry(per_chain_threshold_rows: List[Dict], label: str, threshold: float) -> Dict[str, float]:
    rows = [r for r in per_chain_threshold_rows if r["terminal_proxy_label"] == label and abs(r["threshold"] - threshold) < 1e-12]
    if not rows:
        return {}
    entered = [r for r in rows if r["entered_corridor"]]
    return {
        "n_chains": len(rows),
        "entry_rate": len(entered) / len(rows),
        "mean_first_entry_layer": mean([r["first_corridor_entry_layer"] for r in entered]) if entered else None,
        "mean_lead_to_terminal": mean([r["lead_to_terminal"] for r in entered]) if entered else None,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chains = collect_chain_trajectories()
    h1_expr, r_exprs = bp.load_prototypes()

    layer_rows = []
    first_entry_rows = []
    h3_h1_examples = []

    # for q3: corridor vs generic L2 predictive comparison (H_family vs non-H)
    chain_level_predict = []

    for ch in chains:
        exprs = ch["chain_exprs"]
        terminal_layer = len(exprs) - 1
        terminal_expr = exprs[-1]
        fine = bp.classify_fine(terminal_expr, h1_expr, r_exprs)
        label = bp.collapse_main_label(fine)

        first_h3 = None
        first_h1norm = None
        chain_scores = []

        for layer_idx, expr in enumerate(exprs):
            cur_f = bp.expr_features(expr)
            prev_f = bp.expr_features(exprs[layer_idx - 1] if layer_idx > 0 else expr)
            motifs = motif_components(cur_f, prev_f)
            cscore = corridor_score(motifs)
            lead_to_terminal = terminal_layer - layer_idx

            if motifs["motif_denominator_log_rationalization"] > 0 and first_h3 is None:
                first_h3 = layer_idx
            if motifs["motif_balanced_two_branch_p"] > 0 and first_h1norm is None:
                first_h1norm = layer_idx

            row = {
                "chain_id": ch["chain_id"],
                "source_file": ch["source_file"],
                "family_hint": ch["family_hint"],
                "terminal_proxy_label": label,
                "terminal_fine_label": fine,
                "terminal_layer": terminal_layer,
                "layer": layer_idx,
                "lead_to_terminal": lead_to_terminal,
                "corridor_score": cscore,
                **motifs,
            }
            for t in THRESHOLDS:
                row[f"H_corridor_flag_{t:.2f}"] = int(cscore >= t)
            layer_rows.append(row)
            chain_scores.append(cscore)

        # first corridor entry per threshold
        for t in THRESHOLDS:
            entries = [r for r in layer_rows if r["chain_id"] == ch["chain_id"] and r["corridor_score"] >= t]
            if entries:
                first = min(entries, key=lambda r: r["layer"])
                first_entry_rows.append(
                    {
                        "chain_id": ch["chain_id"],
                        "terminal_proxy_label": label,
                        "terminal_fine_label": fine,
                        "threshold": t,
                        "entered_corridor": True,
                        "first_corridor_entry_layer": int(first["layer"]),
                        "terminal_layer": terminal_layer,
                        "lead_to_terminal": int(terminal_layer - first["layer"]),
                    }
                )
            else:
                first_entry_rows.append(
                    {
                        "chain_id": ch["chain_id"],
                        "terminal_proxy_label": label,
                        "terminal_fine_label": fine,
                        "threshold": t,
                        "entered_corridor": False,
                        "first_corridor_entry_layer": None,
                        "terminal_layer": terminal_layer,
                        "lead_to_terminal": None,
                    }
                )

        if first_h3 is not None and first_h1norm is not None:
            h3_h1_examples.append(
                {
                    "chain_id": ch["chain_id"],
                    "terminal_proxy_label": label,
                    "terminal_fine_label": fine,
                    "first_h3_layer": first_h3,
                    "first_h1_normalization_layer": first_h1norm,
                    "h3_precedes_h1": bool(first_h3 < first_h1norm),
                    "lead_h3_to_terminal": int(terminal_layer - first_h3),
                    "lead_h1_to_terminal": int(terminal_layer - first_h1norm),
                    "expr_h3": exprs[first_h3],
                    "expr_h1_normalization": exprs[first_h1norm],
                }
            )

        # chain-level summary features for q3
        chain_layer = [r for r in layer_rows if r["chain_id"] == ch["chain_id"]]
        max_row = max(chain_layer, key=lambda r: r["corridor_score"])
        chain_level_predict.append(
            {
                "chain_id": ch["chain_id"],
                "label_h_binary": int(label == "H_family"),
                "corridor_max": max([r["corridor_score"] for r in chain_layer]),
                "corridor_mean": mean([r["corridor_score"] for r in chain_layer]),
                "first_entry_070": min([r["layer"] for r in chain_layer if r["corridor_score"] >= 0.70], default=terminal_layer + 1),
                "m_balanced_mean": mean([r["motif_balanced_two_branch_p"] for r in chain_layer]),
                "m_asym_reduction_mean": mean([r["motif_asymmetry_reduction"] for r in chain_layer]),
                "m_denom_log_mean": mean([r["motif_denominator_log_rationalization"] for r in chain_layer]),
                "m_exp_log_mean": mean([r["motif_exp_log_tower"] for r in chain_layer]),
                "m_pcompress_mean": mean([r["motif_p_node_compression"] for r in chain_layer]),
                "m_logmass_mean": mean([r["motif_log_mass_conservation"] for r in chain_layer]),
                "m_depthctrl_mean": mean([r["motif_depth_control"] for r in chain_layer]),
                "generic_max_depth_at_peak": max_row["motif_depth_control"],  # cheap proxy to avoid endpoint leakage
                "generic_balanced_branch_at_peak": max_row["motif_balanced_two_branch_p"],
            }
        )

    # Q1/Q2 threshold sweep per basin label
    threshold_sweep_rows = []
    for t in THRESHOLDS:
        for lab in ["H_family", "R_family", "Other"]:
            s = summarize_entry(first_entry_rows, lab, t)
            if not s:
                continue
            threshold_sweep_rows.append(
                {
                    "threshold": t,
                    "terminal_proxy_label": lab,
                    **s,
                }
            )

    # Q3 predictive comparison: corridor summary vs generic summary for H_family binary
    y = np.array([r["label_h_binary"] for r in chain_level_predict], dtype=int)
    X_corr = np.array(
        [
            [
                r["corridor_max"],
                r["corridor_mean"],
                r["first_entry_070"],
                r["m_balanced_mean"],
                r["m_asym_reduction_mean"],
                r["m_denom_log_mean"],
                r["m_exp_log_mean"],
                r["m_pcompress_mean"],
                r["m_logmass_mean"],
                r["m_depthctrl_mean"],
            ]
            for r in chain_level_predict
        ],
        dtype=float,
    )
    X_generic = np.array(
        [
            [
                r["corridor_mean"],
                r["m_balanced_mean"],
                r["generic_max_depth_at_peak"],
                r["generic_balanced_branch_at_peak"],
                r["first_entry_070"],
            ]
            for r in chain_level_predict
        ],
        dtype=float,
    )
    # fixed split
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.30, random_state=2603, stratify=y if len(set(y.tolist())) > 1 else None)
    clf_corr = RandomForestClassifier(n_estimators=280, min_samples_leaf=2, random_state=26031, class_weight="balanced_subsample")
    clf_gen = RandomForestClassifier(n_estimators=280, min_samples_leaf=2, random_state=26032, class_weight="balanced_subsample")
    clf_corr.fit(X_corr[tr], y[tr])
    clf_gen.fit(X_generic[tr], y[tr])
    p_corr = clf_corr.predict(X_corr[te])
    p_gen = clf_gen.predict(X_generic[te])
    corr_f1 = f1_score(y[te], p_corr, zero_division=0)
    gen_f1 = f1_score(y[te], p_gen, zero_division=0)
    corr_bal = balanced_accuracy_score(y[te], p_corr)
    gen_bal = balanced_accuracy_score(y[te], p_gen)
    vs_basin_rows = [
        {"model": "corridor_score_model", "task": "H_family_vs_nonH", "f1": float(corr_f1), "balanced_accuracy": float(corr_bal), "n_test": int(len(te))},
        {"model": "generic_L2_model", "task": "H_family_vs_nonH", "f1": float(gen_f1), "balanced_accuracy": float(gen_bal), "n_test": int(len(te))},
    ]

    # Q4 H4 detour proxy: long H-family chains (>=5 rewrites) entering corridor later
    # chain length known from chain_exprs
    chain_len_map = {ch["chain_id"]: len(ch["chain_exprs"]) - 1 for ch in chains}
    h_rows_080 = [r for r in first_entry_rows if r["threshold"] == 0.80 and r["terminal_proxy_label"] == "H_family" and r["entered_corridor"]]
    h4_like = [r for r in h_rows_080 if chain_len_map.get(r["chain_id"], 0) >= 5]
    non_h4_like = [r for r in h_rows_080 if chain_len_map.get(r["chain_id"], 0) < 5]

    # Q5 H3 precedes H1?
    h3h1_valid = [r for r in h3_h1_examples if r["terminal_proxy_label"] == "H_family"]
    h3_precede_rate = (
        sum(1 for r in h3h1_valid if r["h3_precedes_h1"]) / len(h3h1_valid)
        if h3h1_valid
        else None
    )

    # write outputs
    write_csv(SCORES_BY_CHAIN_CSV, layer_rows)
    write_csv(FIRST_ENTRY_CSV, first_entry_rows)
    write_csv(THRESH_SWEEP_CSV, threshold_sweep_rows)
    write_csv(VS_BASIN_CSV, vs_basin_rows)
    write_csv(H3_H1_EX_CSV, h3_h1_examples[:120])

    # Build result summary
    def entry_rate(label: str, t: float) -> Optional[float]:
        rows = [r for r in first_entry_rows if r["terminal_proxy_label"] == label and abs(r["threshold"] - t) < 1e-12]
        if not rows:
            return None
        return sum(1 for r in rows if r["entered_corridor"]) / len(rows)

    q1 = {lab: entry_rate(lab, 0.80) for lab in ["H_family", "R_family", "Other"]}
    h_leads = [
        r["lead_to_terminal"]
        for r in first_entry_rows
        if r["terminal_proxy_label"] == "H_family" and r["threshold"] == 0.80 and r["entered_corridor"] and r["lead_to_terminal"] is not None
    ]
    q2 = {
        "H_family_mean_lead_to_terminal_at_0_80": (mean(h_leads) if h_leads else None)
    }
    q3 = {"corridor_model_f1": float(corr_f1), "generic_model_f1": float(gen_f1), "corridor_model_bal_acc": float(corr_bal), "generic_model_bal_acc": float(gen_bal)}
    q4 = {
        "H4_like_n": len(h4_like),
        "non_H4_like_n": len(non_h4_like),
        "H4_like_mean_entry_layer": mean([r["first_corridor_entry_layer"] for r in h4_like]) if h4_like else None,
        "non_H4_like_mean_entry_layer": mean([r["first_corridor_entry_layer"] for r in non_h4_like]) if non_h4_like else None,
    }
    q5 = {
        "H_family_h3_h1_examples_n": len(h3h1_valid),
        "h3_precedes_h1_rate": h3_precede_rate,
    }

    results = {
        "n_chains": len(chains),
        "label_counts": dict(Counter([bp.collapse_main_label(bp.classify_fine(ch["chain_exprs"][-1], h1_expr, r_exprs)) for ch in chains])),
        "questions": {
            "q1_corridor_entry_rates_at_0_80": q1,
            "q2_entry_lead_time": q2,
            "q3_corridor_vs_generic_predictive_power": q3,
            "q4_h4_detour_then_corridor": q4,
            "q5_h3_precedes_h1": q5,
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # report
    lines = []
    lines.append("# EML Canonical Corridor Report")
    lines.append("")
    lines.append("This is an empirical corridor-structure study, not a theorem proof.")
    lines.append("")
    lines.append("## Canonical corridor definition")
    lines.append("- balanced two-branch P form")
    lines.append("- branch asymmetry reduction")
    lines.append("- denominator-log rationalization")
    lines.append("- Exp-Log tower formation")
    lines.append("- P-node compression")
    lines.append("- log-mass conservation")
    lines.append("- depth reduction/control")
    lines.append("")
    lines.append("## Q1: Do H-family chains enter corridor more often?")
    lines.append(
        f"- Entry rate @0.80: H_family `{q1.get('H_family')}`, R_family `{q1.get('R_family')}`, Other `{q1.get('Other')}`."
    )
    lines.append("")
    lines.append("## Q2: How many steps before terminal does entry happen?")
    lines.append(f"- H_family mean lead-to-terminal @0.80: `{q2.get('H_family_mean_lead_to_terminal_at_0_80')}`.")
    lines.append("")
    lines.append("## Q3: Corridor score vs generic L2")
    lines.append(
        f"- Corridor model: F1 `{q3['corridor_model_f1']:.4f}`, balanced accuracy `{q3['corridor_model_bal_acc']:.4f}`."
    )
    lines.append(
        f"- Generic model: F1 `{q3['generic_model_f1']:.4f}`, balanced accuracy `{q3['generic_model_bal_acc']:.4f}`."
    )
    lines.append("")
    lines.append("## Q4: H4 detours entering same corridor")
    lines.append(
        f"- H4-like (>=5 rewrites) n `{q4['H4_like_n']}`, mean entry layer `{q4['H4_like_mean_entry_layer']}`; non-H4 mean entry layer `{q4['non_H4_like_mean_entry_layer']}`."
    )
    lines.append("")
    lines.append("## Q5: Does H3 usually precede H1 normalization?")
    lines.append(
        f"- H-family examples with both motifs: n `{q5['H_family_h3_h1_examples_n']}`, precedence rate `{q5['h3_precedes_h1_rate']}`."
    )
    lines.append("")
    lines.append("## Output artifacts")
    lines.append(f"- `{SCORES_BY_CHAIN_CSV}`")
    lines.append(f"- `{FIRST_ENTRY_CSV}`")
    lines.append(f"- `{THRESH_SWEEP_CSV}`")
    lines.append(f"- `{VS_BASIN_CSV}`")
    lines.append(f"- `{H3_H1_EX_CSV}`")
    lines.append(f"- `{RESULTS_JSON}`")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {SCORES_BY_CHAIN_CSV}")
    print(f"Wrote {FIRST_ENTRY_CSV}")
    print(f"Wrote {THRESH_SWEEP_CSV}")
    print(f"Wrote {VS_BASIN_CSV}")
    print(f"Wrote {H3_H1_EX_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
