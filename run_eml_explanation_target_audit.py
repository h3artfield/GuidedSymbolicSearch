import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


IN_V61_DIR = Path("phase3_outputs") / "v6_explanation_error_refinement"
IN_EXEMPLAR_DIR = Path("phase3_outputs") / "exemplar_based_explanations"

V61_ASSIGNMENTS_CSV = IN_V61_DIR / "v61_explanation_assignments.csv"
EXEMPLAR_ASSIGNMENTS_CSV = IN_EXEMPLAR_DIR / "exemplar_explanation_assignments.csv"

OUT_DIR = Path("phase3_outputs") / "explanation_target_audit"
LOCAL_TRUTH_CSV = OUT_DIR / "local_move_explanation_truth.csv"
TRAJ_TRUTH_CSV = OUT_DIR / "trajectory_explanation_truth.csv"
TERM_TRUTH_CSV = OUT_DIR / "terminal_explanation_truth.csv"
PRECISION_BY_LEVEL_CSV = OUT_DIR / "explanation_precision_by_target_level.csv"
TAXONOMY_CSV = OUT_DIR / "explanation_type_taxonomy.csv"
WORDING_MD = OUT_DIR / "gps_explanation_wording_recommendations.md"
RESULTS_JSON = OUT_DIR / "explanation_target_audit_results.json"
REPORT_MD = OUT_DIR / "EML_EXPLANATION_TARGET_AUDIT_REPORT.md"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
        return
    df.to_csv(path, index=False)


def f(v, default=0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def has_label(labels: str, label: str) -> bool:
    if not isinstance(labels, str):
        return False
    return label in [x for x in labels.split("|") if x]


def prepare_base() -> pd.DataFrame:
    d = read_csv(V61_ASSIGNMENTS_CSV)
    if d.empty:
        return d
    if "row_uid" not in d.columns:
        d["row_uid"] = d["state_id"].astype(str) + "||" + d["candidate_next_expression"].astype(str)
    needed_numeric = [
        "branch_imbalance_t0",
        "branch_imbalance_t1",
        "branch_imbalance_t2",
        "branch_imbalance_t3",
        "denominator_log_obstruction_t0",
        "denominator_log_obstruction_t1",
        "denominator_log_obstruction_t2",
        "denominator_log_obstruction_t3",
        "exp_log_tower_t0",
        "exp_log_tower_t1",
        "exp_log_tower_t2",
        "exp_log_tower_t3",
        "log_mass_conservation_t0",
        "log_mass_conservation_t1",
        "log_mass_conservation_t2",
        "log_mass_conservation_t3",
        "p_node_compression_t0",
        "p_node_compression_t1",
        "p_node_compression_t2",
        "p_node_compression_t3",
        "visibility_t0",
        "visibility_t1",
        "visibility_t2",
        "visibility_t3",
        "failed_h_t0",
        "failed_h_t1",
        "failed_h_t2",
        "failed_h_t3",
        "true_h_t0",
        "true_h_t1",
        "true_h_t2",
        "true_h_t3",
        "label_true_h",
        "label_failed_h",
    ]
    for c in needed_numeric:
        if c not in d.columns:
            d[c] = 0.0
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    if "h3_best_outcome_eval_only" not in d.columns:
        d["h3_best_outcome_eval_only"] = np.where(d["label_true_h"] == 1, "true_H", np.where(d["label_failed_h"] == 1, "Other_failed_H", "Other"))
    return d


def build_truth_tables(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = df.copy()
    # Local objective truths
    local = pd.DataFrame(
        {
            "row_uid": d["row_uid"],
            "state_id": d["state_id"],
            "chain_id": d.get("chain_id", ""),
            "corpus_split": d.get("corpus_split", ""),
            "local_denominator_log_obstruction_decreased": ((d["denominator_log_obstruction_t1"] - d["denominator_log_obstruction_t0"]) < 0).astype(int),
            "local_branch_imbalance_decreased": ((d["branch_imbalance_t1"] - d["branch_imbalance_t0"]) < 0).astype(int),
            "local_exp_log_tower_increased": ((d["exp_log_tower_t1"] - d["exp_log_tower_t0"]) > 0).astype(int),
            "local_log_mass_conservation_increased": ((d["log_mass_conservation_t1"] - d["log_mass_conservation_t0"]) > 0).astype(int),
            "local_p_node_compression_increased": ((d["p_node_compression_t1"] - d["p_node_compression_t0"]) > 0).astype(int),
        }
    )
    local["local_any_positive_change"] = (
        local[
            [
                "local_denominator_log_obstruction_decreased",
                "local_branch_imbalance_decreased",
                "local_exp_log_tower_increased",
                "local_log_mass_conservation_increased",
                "local_p_node_compression_increased",
            ]
        ].sum(axis=1)
        > 0
    ).astype(int)

    # Trajectory objective truths (1-3 step)
    traj = pd.DataFrame(
        {
            "row_uid": d["row_uid"],
            "state_id": d["state_id"],
            "chain_id": d.get("chain_id", ""),
            "corpus_split": d.get("corpus_split", ""),
            "traj_obstruction_resolves_2_3": (
                (d["denominator_log_obstruction_t1"] > 0)
                & ((d["denominator_log_obstruction_t2"] < d["denominator_log_obstruction_t1"]) | (d["denominator_log_obstruction_t3"] < d["denominator_log_obstruction_t1"]))
            ).astype(int),
            "traj_visibility_improves_2_3": ((d["visibility_t2"] > d["visibility_t1"]) | (d["visibility_t3"] > d["visibility_t1"])).astype(int),
            "traj_failed_h_risk_decreases_2_3": ((d["failed_h_t2"] < d["failed_h_t1"]) | (d["failed_h_t3"] < d["failed_h_t1"])).astype(int),
            "traj_true_h_likelihood_increases_2_3": ((d["true_h_t2"] > d["true_h_t1"]) | (d["true_h_t3"] > d["true_h_t1"])).astype(int),
            "traj_branch_imbalance_declines_2_3": ((d["branch_imbalance_t2"] < d["branch_imbalance_t1"]) | (d["branch_imbalance_t3"] < d["branch_imbalance_t1"])).astype(int),
        }
    )
    traj["traj_any_recovery_pattern"] = (
        traj[
            [
                "traj_obstruction_resolves_2_3",
                "traj_visibility_improves_2_3",
                "traj_failed_h_risk_decreases_2_3",
                "traj_true_h_likelihood_increases_2_3",
                "traj_branch_imbalance_declines_2_3",
            ]
        ].sum(axis=1)
        > 0
    ).astype(int)

    term = pd.DataFrame(
        {
            "row_uid": d["row_uid"],
            "state_id": d["state_id"],
            "chain_id": d.get("chain_id", ""),
            "corpus_split": d.get("corpus_split", ""),
            "terminal_true_H": (d["h3_best_outcome_eval_only"].astype(str) == "true_H").astype(int),
            "terminal_other_failed_H": (d["h3_best_outcome_eval_only"].astype(str) == "Other_failed_H").astype(int),
            "terminal_other": (d["h3_best_outcome_eval_only"].astype(str) == "Other").astype(int),
            "terminal_R": (d["h3_best_outcome_eval_only"].astype(str) == "R_family").astype(int),
        }
    )
    return local, traj, term


def level_claim_truth(row: pd.Series, method: str) -> Dict[str, float]:
    # Returns whether explanation is correct at local / trajectory / terminal target levels.
    # NaN means method made no clear claim at that target level for this row.
    local_ok = float("nan")
    traj_ok = float("nan")
    term_ok = float("nan")

    if method == "V5":
        ex = str(row.get("v5_top_explanation", "none"))
        pred = str(row.get("v5_top_predicted_outcome", "none"))
        if ex == "H_completion_indicator":
            local_ok = float(row["local_exp_log_tower_increased"] == 1 or row["local_p_node_compression_increased"] == 1)
            traj_ok = float(row["traj_true_h_likelihood_increases_2_3"] == 1)
            term_ok = float(row["terminal_true_H"] == 1 if pred == "true_H" else row["terminal_other_failed_H"] == 1)
        elif ex == "H_failure_or_obstruction_indicator":
            local_ok = float(not bool(row["local_denominator_log_obstruction_decreased"]))
            traj_ok = float(not bool(row["traj_failed_h_risk_decreases_2_3"]))
            term_ok = float(row["terminal_other_failed_H"] == 1)
        elif ex == "bridge_or_corridor_motif":
            local_ok = float(row["local_any_positive_change"] == 1)
            traj_ok = float(row["traj_any_recovery_pattern"] == 1)
            term_ok = float(row["terminal_true_H"] == 1)
        elif ex == "generic_failed_H_risk":
            local_ok = float(not bool(row["local_any_positive_change"]))
            traj_ok = float(not bool(row["traj_any_recovery_pattern"]))
            term_ok = float(row["terminal_other_failed_H"] == 1)
    elif method == "V6":
        labels = str(row.get("v6_explanation_labels", ""))
        top = str(row.get("v6_top_explanation", "none"))
        if "obstruction_resolves_by_step_2" in labels or "denominator_log_to_exp_log_cleanup" in labels:
            local_ok = float(row["local_denominator_log_obstruction_decreased"] == 1)
            traj_ok = float(row["traj_obstruction_resolves_2_3"] == 1)
        if "delayed_H_completion" in labels or "temporary_R_bridge_to_H" in labels or "recoverable_H_bridge" in labels:
            if math.isnan(local_ok):
                local_ok = float(row["local_any_positive_change"] == 1)
            traj_ok = float(row["traj_any_recovery_pattern"] == 1)
        if "terminal_obstruction_risk" in labels or "false_H_jump_then_failure" in labels or "persistent_branch_imbalance_warning" in labels or "unresolved_log_anchor_warning" in labels:
            if math.isnan(local_ok):
                local_ok = float(not bool(row["local_branch_imbalance_decreased"]))
            traj_ok = float(not bool(row["traj_branch_imbalance_declines_2_3"]))
        if top != "none":
            if top in {"terminal_obstruction_risk", "false_H_jump_then_failure", "persistent_branch_imbalance_warning", "unresolved_log_anchor_warning"}:
                term_ok = float(row["terminal_other_failed_H"] == 1)
            else:
                term_ok = float(row["terminal_true_H"] == 1)
    elif method == "V61":
        labels = str(row.get("v61_explanation_labels", ""))
        top = str(row.get("v61_top_explanation", "none"))
        if "recoverable_H_bridge_guarded" in labels or "delayed_H_completion_guarded" in labels:
            local_ok = float(row["local_any_positive_change"] == 1)
            traj_ok = float(row["traj_any_recovery_pattern"] == 1)
        if "terminal_obstruction_risk_guarded" in labels or "false_H_jump_guarded" in labels:
            local_ok = float(not bool(row["local_branch_imbalance_decreased"]))
            traj_ok = float(not bool(row["traj_branch_imbalance_declines_2_3"]))
        if "temporary_R_bridge_guarded" in labels:
            local_ok = float(row["local_any_positive_change"] == 1)
            traj_ok = float(row["traj_visibility_improves_2_3"] == 1)
        if top != "none":
            if "terminal_obstruction_risk_guarded" in top or "false_H_jump_guarded" in top:
                term_ok = float(row["terminal_other_failed_H"] == 1)
            else:
                term_ok = float(row["terminal_true_H"] == 1)
    elif method == "EXEMPLAR":
        label = str(row.get("exemplar_explanation_label", "insufficiently_similar"))
        pred = str(row.get("predicted_outcome", "none"))
        if label == "resembles_success":
            local_ok = float(row["local_any_positive_change"] == 1)
            traj_ok = float(row["traj_any_recovery_pattern"] == 1)
            term_ok = float(row["terminal_true_H"] == 1)
        elif label == "resembles_failure":
            local_ok = float(not bool(row["local_any_positive_change"]))
            traj_ok = float(not bool(row["traj_any_recovery_pattern"]))
            term_ok = float(row["terminal_other_failed_H"] == 1 if pred == "Other_failed_H" else 0.0)
        elif label == "insufficiently_similar":
            local_ok = float("nan")
            traj_ok = float("nan")
            term_ok = float("nan")
    return {"local": local_ok, "trajectory": traj_ok, "terminal": term_ok}


def evaluate_methods(base: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    methods = ["V5", "V6", "V61", "EXEMPLAR"]
    rows = []
    tax_rows = []
    for method in methods:
        local_vals = []
        traj_vals = []
        term_vals = []
        coverage_vals = []
        for _, r in base.iterrows():
            out = level_claim_truth(r, method)
            local_vals.append(out["local"])
            traj_vals.append(out["trajectory"])
            term_vals.append(out["terminal"])
            coverage_vals.append(int(not (math.isnan(out["local"]) and math.isnan(out["trajectory"]) and math.isnan(out["terminal"]))))
        arr_local = np.array(local_vals, dtype=float)
        arr_traj = np.array(traj_vals, dtype=float)
        arr_term = np.array(term_vals, dtype=float)
        coverage = float(np.mean(coverage_vals))
        for level, arr in [("local", arr_local), ("trajectory", arr_traj), ("terminal", arr_term)]:
            valid = arr[~np.isnan(arr)]
            precision = float(np.mean(valid)) if len(valid) else float("nan")
            rows.append(
                {
                    "method": method,
                    "target_level": level,
                    "precision": precision,
                    "support_rows": int(len(valid)),
                    "coverage_overall": coverage,
                }
            )
        # taxonomy
        pl = float(np.nanmean(arr_local)) if np.sum(~np.isnan(arr_local)) else float("nan")
        pt = float(np.nanmean(arr_traj)) if np.sum(~np.isnan(arr_traj)) else float("nan")
        pterm = float(np.nanmean(arr_term)) if np.sum(~np.isnan(arr_term)) else float("nan")
        if math.isnan(pl) and math.isnan(pt) and math.isnan(pterm):
            cat = "unsupported"
        elif not math.isnan(pl) and pl >= 0.60 and (math.isnan(pt) or pt < 0.55) and (math.isnan(pterm) or pterm < 0.50):
            cat = "local_valid_only"
        elif not math.isnan(pt) and pt >= 0.60 and (math.isnan(pterm) or pterm < 0.55):
            cat = "trajectory_valid"
        elif not math.isnan(pterm) and pterm >= 0.60:
            cat = "terminal_predictive"
        elif (not math.isnan(pterm) and pterm < 0.45) or (not math.isnan(pt) and pt < 0.45):
            cat = "misleading"
        else:
            cat = "underspecified"
        tax_rows.append(
            {
                "method": method,
                "local_precision": pl,
                "trajectory_precision": pt,
                "terminal_precision": pterm,
                "taxonomy_class": cat,
                "coverage_overall": coverage,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(tax_rows)


def write_wording_recommendations(taxonomy: pd.DataFrame, precision_df: pd.DataFrame) -> None:
    lines = []
    lines.append("# GPS Explanation Wording Recommendations")
    lines.append("")
    lines.append("## Target-level wording")
    lines.append("- Use local wording: \"This move locally reduces denominator-log obstruction.\"")
    lines.append("- Use trajectory wording: \"This move shows a 3-step recovery pattern.\"")
    lines.append("- Use association wording: \"This move is associated with higher true_H outcomes in similar cases.\"")
    lines.append("- Add scope disclaimer: \"This explanation is local only and does not guarantee terminal outcome.\"")
    lines.append("")
    lines.append("## Recommended policy")
    lines.append("- Avoid direct terminal-causal phrasing unless terminal-level precision is strong for that explanation method.")
    lines.append("- Attach confidence badges by target level (local/trajectory/terminal).")
    lines.append("- Prefer abstention over over-confident terminal claims when target-level support is weak.")
    lines.append("")
    if not taxonomy.empty:
        lines.append("## Method taxonomy snapshot")
        for _, r in taxonomy.iterrows():
            lines.append(
                f"- {r['method']}: {r['taxonomy_class']} (local={f(r['local_precision'], float('nan')):.3f}, trajectory={f(r['trajectory_precision'], float('nan')):.3f}, terminal={f(r['terminal_precision'], float('nan')):.3f})."
            )
    WORDING_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def build_report(precision_df: pd.DataFrame, taxonomy_df: pd.DataFrame, conclusion: str) -> str:
    def m(method: str, level: str) -> str:
        d = precision_df[(precision_df["method"] == method) & (precision_df["target_level"] == level)]
        if d.empty:
            return "n/a"
        v = float(d.iloc[0]["precision"])
        if math.isnan(v):
            return "n/a"
        return f"{v:.3f}"
    lines = []
    lines.append("# EML Explanation Target Audit Report")
    lines.append("")
    lines.append("## Core distinction")
    lines.append("- local move explanation")
    lines.append("- short-horizon trajectory explanation")
    lines.append("- terminal outcome explanation")
    lines.append("")
    lines.append("## Precision by target level")
    for method in ["V5", "V6", "V61", "EXEMPLAR"]:
        lines.append(f"- {method}: local={m(method,'local')}, trajectory={m(method,'trajectory')}, terminal={m(method,'terminal')}")
    lines.append("")
    lines.append("## Taxonomy")
    if not taxonomy_df.empty:
        for _, r in taxonomy_df.iterrows():
            lines.append(f"- {r['method']}: {r['taxonomy_class']}")
    lines.append("")
    lines.append("## Required conclusion")
    lines.append(f"- {conclusion}")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append("Explanation validation must distinguish local move explanations, short-horizon trajectory explanations, and terminal outcome explanations. A locally correct explanation may not be terminally predictive.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [V61_ASSIGNMENTS_CSV, EXEMPLAR_ASSIGNMENTS_CSV]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    base = prepare_base()
    if base.empty:
        raise RuntimeError("No v61 assignment rows to audit.")

    ex = read_csv(EXEMPLAR_ASSIGNMENTS_CSV)
    if not ex.empty:
        keep = ["row_uid", "predicted_outcome", "abstain", "exemplar_explanation_label", "success_margin", "exemplar_explanation_text"]
        keep = [c for c in keep if c in ex.columns]
        base = base.merge(ex[keep], on="row_uid", how="left")
    else:
        base["predicted_outcome"] = "none"
        base["abstain"] = 1
        base["exemplar_explanation_label"] = "insufficiently_similar"
        base["success_margin"] = 0.0
    base["predicted_outcome"] = base["predicted_outcome"].fillna("none")
    base["exemplar_explanation_label"] = base["exemplar_explanation_label"].fillna("insufficiently_similar")

    local_df, traj_df, term_df = build_truth_tables(base)
    write_csv(LOCAL_TRUTH_CSV, local_df)
    write_csv(TRAJ_TRUTH_CSV, traj_df)
    write_csv(TERM_TRUTH_CSV, term_df)

    merged = base.merge(local_df, on=["row_uid", "state_id", "chain_id", "corpus_split"], how="left")
    merged = merged.merge(traj_df, on=["row_uid", "state_id", "chain_id", "corpus_split"], how="left")
    merged = merged.merge(term_df, on=["row_uid", "state_id", "chain_id", "corpus_split"], how="left")

    precision_df, taxonomy_df = evaluate_methods(merged)
    write_csv(PRECISION_BY_LEVEL_CSV, precision_df)
    write_csv(TAXONOMY_CSV, taxonomy_df)

    write_wording_recommendations(taxonomy_df, precision_df)

    # conclusion logic
    tax = {str(r["method"]): str(r["taxonomy_class"]) for _, r in taxonomy_df.iterrows()}
    pterm = {
        str(r["method"]): float(r["terminal_precision"]) if not math.isnan(float(r["terminal_precision"])) else 0.0
        for _, r in taxonomy_df.iterrows()
    }
    # Determine likely failure cause
    if all(v < 0.45 for v in pterm.values() if not math.isnan(v)):
        conclusion = "B: bad/mixed explanation targets"
    elif any(v >= 0.60 for v in pterm.values()):
        conclusion = "A: bad explanation methods"
    else:
        conclusion = "E: mixed"
    # refine using coverage/support signals
    if "EXEMPLAR" in tax and tax["EXEMPLAR"] in {"unsupported", "underspecified"}:
        conclusion = "D: insufficient support"
    if any(t in {"local_valid_only", "trajectory_valid"} for t in tax.values()) and all(t != "terminal_predictive" for t in tax.values()):
        conclusion = "B: bad/mixed explanation targets"

    report = build_report(precision_df, taxonomy_df, conclusion)
    REPORT_MD.write_text(report, encoding="utf-8")

    results = {
        "counts": {
            "rows": int(len(merged)),
            "states": int(merged["state_id"].astype(str).nunique()),
        },
        "precision_by_target_level": precision_df.to_dict(orient="records"),
        "taxonomy": taxonomy_df.to_dict(orient="records"),
        "required_conclusion": conclusion,
        "safe_target_claim": "Explanation validation must distinguish local move explanations, short-horizon trajectory explanations, and terminal outcome explanations. A locally correct explanation may not be terminally predictive.",
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(report)
    print(f"Wrote {LOCAL_TRUTH_CSV}")
    print(f"Wrote {TRAJ_TRUTH_CSV}")
    print(f"Wrote {TERM_TRUTH_CSV}")
    print(f"Wrote {PRECISION_BY_LEVEL_CSV}")
    print(f"Wrote {TAXONOMY_CSV}")
    print(f"Wrote {WORDING_MD}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

