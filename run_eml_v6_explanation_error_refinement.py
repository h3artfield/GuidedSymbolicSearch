import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


IN_V6_DIR = Path("phase3_outputs") / "v6_explanation_validation"
IN_TRAJ_DIR = Path("phase3_outputs") / "lookahead_trajectory_motif_mining"
IN_EXT_DIR = Path("phase3_outputs") / "external_fork_lookahead_validation"

V6_ASSIGNMENTS_CSV = IN_V6_DIR / "v6_explanation_assignments.csv"
V6_RELIABILITY_CSV = IN_V6_DIR / "v6_explanation_reliability.csv"
MISLEADING_CSV = IN_V6_DIR / "misleading_v6_explanations.csv"
V6_PROMOTION_CSV = IN_V6_DIR / "v6_explanation_promotion_decisions.csv"
TRAJ_FEATURES_CSV = IN_TRAJ_DIR / "trajectory_motif_features.csv"
LOOKAHEAD_SIGNALS_CSV = IN_TRAJ_DIR / "lookahead_only_signals.csv"
EXT_SUCCESS_CSV = IN_EXT_DIR / "external_fork_success_cases.csv"
EXT_FAILURE_CSV = IN_EXT_DIR / "external_fork_failure_cases.csv"

OUT_DIR = Path("phase3_outputs") / "v6_explanation_error_refinement"
MISLEADING_TYPE_SUMMARY_CSV = OUT_DIR / "misleading_explanation_type_summary.csv"
DIFFS_CSV = OUT_DIR / "correct_vs_misleading_feature_differences.csv"
GUARDS_CSV = OUT_DIR / "v61_guard_conditions.csv"
V61_ASSIGNMENTS_CSV = OUT_DIR / "v61_explanation_assignments.csv"
COMPARE_CSV = OUT_DIR / "v61_vs_v6_vs_v5_comparison.csv"
PROMOTION_DECISIONS_CSV = OUT_DIR / "v61_promotion_decisions.csv"
RESULTS_JSON = OUT_DIR / "v6_explanation_error_refinement_results.json"
REPORT_MD = OUT_DIR / "EML_V6_EXPLANATION_ERROR_REFINEMENT_REPORT.md"
V61_GRAMMAR_MD = OUT_DIR / "EML_SHAPE_GRAMMAR_DICTIONARY_V6_1_DRAFT.md"


TRUE_H_CLASSES = {
    "recoverable_H_bridge",
    "delayed_H_completion",
    "denominator_log_to_exp_log_cleanup",
    "obstruction_resolves_by_step_2",
    "temporary_R_bridge_to_H",
}
FAIL_CLASSES = {
    "terminal_obstruction_risk",
    "false_H_jump_then_failure",
    "persistent_branch_imbalance_warning",
    "unresolved_log_anchor_warning",
}
V61_CLASS_MAP = {
    "recoverable_H_bridge": "V6.1 recoverable_H_bridge_guarded",
    "delayed_H_completion": "V6.1 delayed_H_completion_guarded",
    "terminal_obstruction_risk": "V6.1 terminal_obstruction_risk_guarded",
    "false_H_jump_then_failure": "V6.1 false_H_jump_guarded",
    "temporary_R_bridge_to_H": "V6.1 temporary_R_bridge_guarded",
}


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
    if not isinstance(labels, str) or not labels:
        return False
    parts = [x for x in labels.split("|") if x]
    return label in parts


def load_base() -> pd.DataFrame:
    v6 = read_csv(V6_ASSIGNMENTS_CSV)
    traj = read_csv(TRAJ_FEATURES_CSV)
    if v6.empty:
        return pd.DataFrame()
    if not traj.empty:
        merge_cols = [
            "state_id",
            "candidate_next_expression",
            "visibility_t0",
            "visibility_t1",
            "visibility_t2",
            "visibility_t3",
            "true_h_t0",
            "true_h_t1",
            "true_h_t2",
            "true_h_t3",
            "failed_h_t0",
            "failed_h_t1",
            "failed_h_t2",
            "failed_h_t3",
            "branch_imbalance_t0",
            "branch_imbalance_t1",
            "branch_imbalance_t2",
            "branch_imbalance_t3",
            "denominator_log_obstruction_t0",
            "denominator_log_obstruction_t1",
            "denominator_log_obstruction_t2",
            "denominator_log_obstruction_t3",
            "log_anchor_obstruction_t0",
            "log_anchor_obstruction_t1",
            "log_anchor_obstruction_t2",
            "log_anchor_obstruction_t3",
            "exp_log_tower_t0",
            "exp_log_tower_t1",
            "exp_log_tower_t2",
            "exp_log_tower_t3",
            "log_mass_conservation_t0",
            "log_mass_conservation_t1",
            "log_mass_conservation_t2",
            "log_mass_conservation_t3",
            "obstruction_resolves_by_step_2",
            "denominator_log_to_exp_log_cleanup",
            "delayed_H_completion",
            "temporary_R_bridge_to_H",
            "false_H_jump_then_failure",
        ]
        keep = [c for c in merge_cols if c in traj.columns]
        t = traj[keep].drop_duplicates(subset=["state_id", "candidate_next_expression"])
        v6 = v6.merge(t, on=["state_id", "candidate_next_expression"], how="left", suffixes=("", "_traj"))
    for c in [
        "label_true_h",
        "label_failed_h",
        "h2_lookahead_gain",
        "h3_lookahead_gain",
        "delta_true_H_likelihood_proxy",
        "delta_failed_H_risk_proxy",
        "delta_failure_score",
        "delta_completion_score",
        "current_branch_symmetry",
        "candidate_branch_symmetry",
        "current_failure_score",
        "candidate_failure_score",
    ]:
        if c not in v6.columns:
            v6[c] = 0.0
        v6[c] = pd.to_numeric(v6[c], errors="coerce").fillna(0.0)
    if "corpus_split" not in v6.columns:
        v6["corpus_split"] = "overall"
    return v6


def add_misleading_types(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    labels = d["v6_explanation_labels"].astype(str)
    d["misleading_delayed_H_completion_without_true_H"] = (
        labels.map(lambda x: has_label(x, "delayed_H_completion")) & (d["label_true_h"] == 0)
    ).astype(int)
    d["misleading_terminal_obstruction_risk_but_true_H"] = (
        labels.map(lambda x: has_label(x, "terminal_obstruction_risk")) & (d["label_true_h"] == 1)
    ).astype(int)
    d["misleading_recoverable_H_bridge_but_failed_H"] = (
        labels.map(lambda x: has_label(x, "recoverable_H_bridge")) & (d["label_failed_h"] == 1)
    ).astype(int)
    d["misleading_obstruction_resolves_but_no_recovery"] = (
        labels.map(lambda x: has_label(x, "obstruction_resolves_by_step_2")) & (d["label_true_h"] == 0)
    ).astype(int)
    d["misleading_temporary_R_bridge_but_not_H"] = (
        labels.map(lambda x: has_label(x, "temporary_R_bridge_to_H")) & (d["label_true_h"] == 0)
    ).astype(int)
    return d


def make_misleading_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    mapping = [
        ("delayed_H_completion_without_true_H", "misleading_delayed_H_completion_without_true_H"),
        ("terminal_obstruction_risk_but_true_H", "misleading_terminal_obstruction_risk_but_true_H"),
        ("recoverable_H_bridge_but_failed_H", "misleading_recoverable_H_bridge_but_failed_H"),
        ("obstruction_resolves_but_no_recovery", "misleading_obstruction_resolves_but_no_recovery"),
        ("temporary_R_bridge_but_not_H", "misleading_temporary_R_bridge_but_not_H"),
    ]
    for name, col in mapping:
        sub = df[df[col] == 1]
        rows.append(
            {
                "misleading_type": name,
                "count_rows": int(len(sub)),
                "count_states": int(sub["state_id"].astype(str).nunique()),
                "external01_rows": int((sub["corpus_split"].astype(str) == "external01").sum()),
                "external02_rows": int((sub["corpus_split"].astype(str) == "external02").sum()),
                "mean_v6_confidence": float(pd.to_numeric(sub.get("v6_top_confidence", 0.0), errors="coerce").fillna(0.0).mean())
                if len(sub)
                else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values("count_rows", ascending=False)


def class_intended(class_name: str) -> str:
    return "true_H" if class_name in TRUE_H_CLASSES else "Other_failed_H"


def compute_feature_differences(df: pd.DataFrame) -> pd.DataFrame:
    features = [
        "visibility_t1",
        "visibility_t2",
        "visibility_t3",
        "failed_h_t1",
        "failed_h_t2",
        "failed_h_t3",
        "branch_imbalance_t1",
        "branch_imbalance_t2",
        "branch_imbalance_t3",
        "denominator_log_obstruction_t1",
        "denominator_log_obstruction_t2",
        "denominator_log_obstruction_t3",
        "log_anchor_obstruction_t1",
        "log_anchor_obstruction_t2",
        "log_anchor_obstruction_t3",
        "exp_log_tower_t1",
        "exp_log_tower_t2",
        "exp_log_tower_t3",
        "true_h_t1",
        "true_h_t2",
        "true_h_t3",
    ]
    rows = []
    for cls in sorted(TRUE_H_CLASSES | FAIL_CLASSES):
        mask = df["v6_explanation_labels"].astype(str).map(lambda x: has_label(x, cls))
        sub = df[mask].copy()
        if sub.empty:
            continue
        intended = class_intended(cls)
        if intended == "true_H":
            correct = sub[sub["label_true_h"] == 1]
            misleading = sub[sub["label_true_h"] == 0]
        else:
            correct = sub[sub["label_failed_h"] == 1]
            misleading = sub[sub["label_failed_h"] == 0]
        outcome_dist = sub["h3_best_outcome_eval_only"].astype(str).value_counts(normalize=True).to_dict()
        for feat in features:
            if feat not in sub.columns:
                continue
            cmean = float(pd.to_numeric(correct.get(feat, 0.0), errors="coerce").fillna(0.0).mean()) if len(correct) else float("nan")
            mmean = float(pd.to_numeric(misleading.get(feat, 0.0), errors="coerce").fillna(0.0).mean()) if len(misleading) else float("nan")
            rows.append(
                {
                    "explanation_class": cls,
                    "intended_outcome": intended,
                    "support_total": int(len(sub)),
                    "support_correct": int(len(correct)),
                    "support_misleading": int(len(misleading)),
                    "feature": feat,
                    "mean_correct": cmean,
                    "mean_misleading": mmean,
                    "difference_correct_minus_misleading": cmean - mmean if not math.isnan(cmean) and not math.isnan(mmean) else float("nan"),
                    "true_H_rate": float(sub["label_true_h"].mean()),
                    "failed_H_rate": float(sub["label_failed_h"].mean()),
                    "terminal_outcome_distribution_json": json.dumps(outcome_dist, ensure_ascii=True),
                }
            )
    return pd.DataFrame(rows)


def assign_v61(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    rows = []
    for _, r in d.iterrows():
        labels = str(r.get("v6_explanation_labels", ""))
        parts = [x for x in labels.split("|") if x]
        keep = []
        evidence = {}
        # Guard rules requested
        if "recoverable_H_bridge" in parts:
            cond = (
                (f(r.get("obstruction_resolves_by_step_2"), 0.0) >= 1.0)
                and (f(r.get("visibility_t3"), 0.0) >= f(r.get("visibility_t1"), 0.0) + 0.08)
                and (f(r.get("failed_h_t3"), 1.0) <= f(r.get("failed_h_t1"), 1.0) + 0.02)
            )
            if cond:
                keep.append(V61_CLASS_MAP["recoverable_H_bridge"])
                evidence[V61_CLASS_MAP["recoverable_H_bridge"]] = {
                    "obstruction_resolves_by_step_2": f(r.get("obstruction_resolves_by_step_2"), 0.0),
                    "visibility_gain_t3_t1": f(r.get("visibility_t3"), 0.0) - f(r.get("visibility_t1"), 0.0),
                    "failed_h_delta_t3_t1": f(r.get("failed_h_t3"), 0.0) - f(r.get("failed_h_t1"), 0.0),
                }
        if "delayed_H_completion" in parts:
            cond = (
                (f(r.get("h3_lookahead_gain"), 0.0) >= 0.10)
                and (f(r.get("failed_h_t3"), 1.0) <= f(r.get("failed_h_t1"), 1.0) - 0.03)
                and (f(r.get("visibility_t3"), 0.0) >= f(r.get("visibility_t1"), 0.0) + 0.05)
            )
            if cond:
                keep.append(V61_CLASS_MAP["delayed_H_completion"])
                evidence[V61_CLASS_MAP["delayed_H_completion"]] = {
                    "h3_lookahead_gain": f(r.get("h3_lookahead_gain"), 0.0),
                    "failed_h_delta_t3_t1": f(r.get("failed_h_t3"), 0.0) - f(r.get("failed_h_t1"), 0.0),
                    "visibility_gain_t3_t1": f(r.get("visibility_t3"), 0.0) - f(r.get("visibility_t1"), 0.0),
                }
        if "terminal_obstruction_risk" in parts:
            suppress = (
                (f(r.get("log_mass_conservation_t3"), 0.0) > f(r.get("log_mass_conservation_t1"), 0.0) + 0.04)
                and (f(r.get("true_h_t3"), 0.0) > f(r.get("true_h_t1"), 0.0) + 0.08)
            )
            cond = (
                (not suppress)
                and (f(r.get("branch_imbalance_t3"), 0.0) >= f(r.get("branch_imbalance_t1"), 0.0) - 0.02)
                and (f(r.get("denominator_log_obstruction_t3"), 0.0) >= f(r.get("denominator_log_obstruction_t1"), 0.0) - 0.01)
            )
            if cond:
                keep.append(V61_CLASS_MAP["terminal_obstruction_risk"])
                evidence[V61_CLASS_MAP["terminal_obstruction_risk"]] = {
                    "branch_imbalance_t3": f(r.get("branch_imbalance_t3"), 0.0),
                    "denominator_log_obstruction_t3": f(r.get("denominator_log_obstruction_t3"), 0.0),
                    "suppress_flag": int(suppress),
                }
        if "false_H_jump_then_failure" in parts:
            cond = (
                (f(r.get("delta_true_H_likelihood_proxy"), 0.0) >= 0.06)
                and (f(r.get("delta_failed_H_risk_proxy"), 0.0) >= 0.03)
                and (f(r.get("failed_h_t3"), 0.0) >= f(r.get("failed_h_t1"), 0.0) - 0.02)
            )
            if cond:
                keep.append(V61_CLASS_MAP["false_H_jump_then_failure"])
                evidence[V61_CLASS_MAP["false_H_jump_then_failure"]] = {
                    "delta_true_H_likelihood_proxy": f(r.get("delta_true_H_likelihood_proxy"), 0.0),
                    "delta_failed_H_risk_proxy": f(r.get("delta_failed_H_risk_proxy"), 0.0),
                    "failed_h_delta_t3_t1": f(r.get("failed_h_t3"), 0.0) - f(r.get("failed_h_t1"), 0.0),
                }
        if "temporary_R_bridge_to_H" in parts:
            cond = (
                (f(r.get("h1_best_utility"), 0.0) < 1.0)
                and (f(r.get("h3_best_utility"), 0.0) >= 1.0)
                and (f(r.get("visibility_t3"), 0.0) >= f(r.get("visibility_t1"), 0.0) + 0.10)
            )
            if cond:
                keep.append(V61_CLASS_MAP["temporary_R_bridge_to_H"])
                evidence[V61_CLASS_MAP["temporary_R_bridge_to_H"]] = {
                    "h1_best_utility": f(r.get("h1_best_utility"), 0.0),
                    "h3_best_utility": f(r.get("h3_best_utility"), 0.0),
                    "visibility_gain_t3_t1": f(r.get("visibility_t3"), 0.0) - f(r.get("visibility_t1"), 0.0),
                }

        # confidence proxy from kept evidence strength
        conf = 0.0
        if keep:
            conf = min(0.99, 0.45 + 0.12 * len(keep) + 0.6 * max(0.0, f(r.get("h3_lookahead_gain"), 0.0)))
        top = keep[0] if keep else "none"
        pred = "none"
        if top in {V61_CLASS_MAP["recoverable_H_bridge"], V61_CLASS_MAP["delayed_H_completion"], V61_CLASS_MAP["temporary_R_bridge_to_H"]}:
            pred = "true_H"
        if top in {V61_CLASS_MAP["terminal_obstruction_risk"], V61_CLASS_MAP["false_H_jump_then_failure"]}:
            pred = "Other_failed_H"

        rows.append(
            {
                **r.to_dict(),
                "v61_explanation_labels": "|".join(keep),
                "v61_label_count": int(len(keep)),
                "v61_top_explanation": top,
                "v61_top_predicted_outcome": pred,
                "v61_top_confidence": float(conf),
                "v61_supporting_evidence_json": json.dumps(evidence.get(top, {}), ensure_ascii=True),
                "v61_has_any_label": int(len(keep) > 0),
                "v61_is_ambiguous": int(len(keep) > 1),
            }
        )
    return pd.DataFrame(rows)


def intended_match(pred: str, is_true: int, is_failed: int) -> int:
    if pred == "true_H":
        return int(is_true == 1)
    if pred == "Other_failed_H":
        return int(is_failed == 1)
    return 0


def framework_summary(df: pd.DataFrame, framework: str, label_col: str, pred_col: str, has_col: str, ambig_col: str) -> List[Dict]:
    out = []
    d = df.copy()
    top_correct = [
        intended_match(str(p), int(t), int(fh))
        for p, t, fh in zip(d[pred_col].astype(str), d["label_true_h"].astype(int), d["label_failed_h"].astype(int))
    ]
    d["top_correct_tmp"] = top_correct
    for seg_name, seg_df in [("overall", d)] + [(f"corpus::{s}", g) for s, g in d.groupby(d["corpus_split"].astype(str))]:
        out.append({"framework": framework, "segment": seg_name, "metric": "precision", "value": float(seg_df["top_correct_tmp"].mean())})
        out.append({"framework": framework, "segment": seg_name, "metric": "coverage", "value": float(pd.to_numeric(seg_df[has_col], errors="coerce").fillna(0.0).mean())})
        out.append({"framework": framework, "segment": seg_name, "metric": "wrong_explanation_rate", "value": float(1.0 - seg_df["top_correct_tmp"].mean())})
        out.append(
            {
                "framework": framework,
                "segment": seg_name,
                "metric": "ambiguous_explanation_rate",
                "value": float(pd.to_numeric(seg_df[ambig_col], errors="coerce").fillna(0.0).mean()),
            }
        )
    return out


def class_reliability(df: pd.DataFrame, framework: str, classes: List[str], label_col: str) -> List[Dict]:
    rows = []
    for cls in classes:
        if framework == "V61":
            intended = "true_H" if "terminal" not in cls and "false_H_jump" not in cls else "Other_failed_H"
        else:
            intended = class_intended(cls)
        mask = df[label_col].astype(str).map(lambda x: has_label(x, cls))
        sub = df[mask]
        if sub.empty:
            rows.append(
                {
                    "framework": framework,
                    "class_name": cls,
                    "segment": "overall",
                    "support": 0,
                    "precision": float("nan"),
                    "lift": float("nan"),
                    "intended_outcome": intended,
                }
            )
            continue
        if intended == "true_H":
            precision = float(sub["label_true_h"].mean())
            baseline = float(df["label_true_h"].mean())
        else:
            precision = float(sub["label_failed_h"].mean())
            baseline = float(df["label_failed_h"].mean())
        rows.append(
            {
                "framework": framework,
                "class_name": cls,
                "segment": "overall",
                "support": int(len(sub)),
                "precision": precision,
                "lift": (precision / baseline) if baseline > 0 else float("nan"),
                "intended_outcome": intended,
            }
        )
        for seg, g in sub.groupby(sub["corpus_split"].astype(str)):
            base_g = df[df["corpus_split"].astype(str) == str(seg)]
            if intended == "true_H":
                p = float(g["label_true_h"].mean())
                b = float(base_g["label_true_h"].mean()) if not base_g.empty else float("nan")
            else:
                p = float(g["label_failed_h"].mean())
                b = float(base_g["label_failed_h"].mean()) if not base_g.empty else float("nan")
            rows.append(
                {
                    "framework": framework,
                    "class_name": cls,
                    "segment": f"corpus::{seg}",
                    "support": int(len(g)),
                    "precision": p,
                    "lift": (p / b) if (not math.isnan(b) and b > 0) else float("nan"),
                    "intended_outcome": intended,
                }
            )
    return rows


def build_guard_table(df_v6: pd.DataFrame, df_v61: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for old_cls, new_cls in V61_CLASS_MAP.items():
        old_mask = df_v6["v6_explanation_labels"].astype(str).map(lambda x: has_label(x, old_cls))
        new_mask = df_v61["v61_explanation_labels"].astype(str).map(lambda x: has_label(x, new_cls))
        old_sub = df_v6[old_mask]
        new_sub = df_v61[new_mask]
        intended_true = old_cls in TRUE_H_CLASSES
        old_precision = float(old_sub["label_true_h"].mean()) if intended_true else float(old_sub["label_failed_h"].mean())
        new_precision = float(new_sub["label_true_h"].mean()) if intended_true else float(new_sub["label_failed_h"].mean())
        rows.append(
            {
                "v6_class": old_cls,
                "v61_class": new_cls,
                "v6_support": int(len(old_sub)),
                "v61_support": int(len(new_sub)),
                "support_retention_rate": (float(len(new_sub)) / float(len(old_sub))) if len(old_sub) else float("nan"),
                "v6_precision": old_precision,
                "v61_precision": new_precision,
                "precision_gain_v61_minus_v6": new_precision - old_precision if (not math.isnan(old_precision) and not math.isnan(new_precision)) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def promotion_decisions(v61_rel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cls in V61_CLASS_MAP.values():
        d = v61_rel[(v61_rel["framework"] == "V61") & (v61_rel["class_name"] == cls) & (v61_rel["segment"] == "overall")]
        if d.empty:
            continue
        r = d.iloc[0]
        support = int(r["support"])
        precision = f(r["precision"], 0.0)
        lift = f(r["lift"], 0.0)
        d1 = v61_rel[(v61_rel["framework"] == "V61") & (v61_rel["class_name"] == cls) & (v61_rel["segment"] == "corpus::external01")]
        d2 = v61_rel[(v61_rel["framework"] == "V61") & (v61_rel["class_name"] == cls) & (v61_rel["segment"] == "corpus::external02")]
        consistent = 0
        if not d1.empty and not d2.empty:
            consistent = int(abs(f(d1.iloc[0]["precision"], 0.0) - f(d2.iloc[0]["precision"], 0.0)) <= 0.15)
        decision = "keep_experimental"
        reason = "limited support or weak reliability gain"
        if support >= 1200 and precision >= 0.67 and lift >= 1.12 and consistent == 1:
            decision = "promote_to_core"
            reason = "high support + precision + lift + split consistency"
        elif support >= 400 and precision >= 0.56 and lift >= 1.04:
            decision = "promote_to_provisional"
            reason = "moderate reliability and positive lift"
        elif support >= 150 and precision < 0.45:
            decision = "reject_or_merge"
            reason = "low precision despite support"
        rows.append(
            {
                "v61_explanation_class": cls,
                "support": support,
                "precision": precision,
                "lift": lift,
                "external_consistency_flag": consistent,
                "promotion_decision": decision,
                "decision_reason": reason,
            }
        )
    return pd.DataFrame(rows).sort_values(["promotion_decision", "precision", "support"], ascending=[True, False, False])


def build_report(compare_df: pd.DataFrame, guards_df: pd.DataFrame, mis_summary: pd.DataFrame, promo_df: pd.DataFrame, decision: str) -> str:
    def m(framework: str, metric: str) -> str:
        d = compare_df[(compare_df["framework"] == framework) & (compare_df["segment"] == "overall") & (compare_df["metric"] == metric)]
        if d.empty:
            return "n/a"
        return f"{float(d.iloc[0]['value']):.3f}"

    lines = []
    lines.append("# EML V6 Explanation Error Refinement Report")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- misleading rows analyzed: {int(mis_summary['count_rows'].sum()) if not mis_summary.empty else 0}")
    lines.append(f"- V6 precision: {m('V6','precision')}, coverage: {m('V6','coverage')}")
    lines.append(f"- V6.1 precision: {m('V61','precision')}, coverage: {m('V61','coverage')}")
    lines.append(f"- Required conclusion label: {decision}")
    lines.append("")
    lines.append("## Misleading explanation types")
    if not mis_summary.empty:
        for _, r in mis_summary.iterrows():
            lines.append(f"- {r['misleading_type']}: rows={int(r['count_rows'])}, states={int(r['count_states'])}")
    else:
        lines.append("- None found.")
    lines.append("")
    lines.append("## Guard condition impact")
    if not guards_df.empty:
        for _, r in guards_df.iterrows():
            lines.append(
                f"- {r['v61_class']}: support {int(r['v6_support'])}->{int(r['v61_support'])}, precision {float(r['v6_precision']):.3f}->{float(r['v61_precision']):.3f} (gain {float(r['precision_gain_v61_minus_v6']):+.3f})"
            )
    else:
        lines.append("- Guard impact table unavailable.")
    lines.append("")
    lines.append("## Promotion decisions")
    if not promo_df.empty:
        for _, r in promo_df.iterrows():
            lines.append(f"- {r['v61_explanation_class']}: {r['promotion_decision']} ({r['decision_reason']})")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append("V6.1 explanation refinement tests whether misleading trajectory explanations can be reduced by adding guard conditions based on risk, visibility, and obstruction trajectories.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("- Empirical exploratory evidence over held-out EML fork cases.")
    lines.append("- No causal proof.")
    lines.append("- No universality claim.")
    lines.append("- No theorem.")
    lines.append("- No Lean core or theorem-stack changes.")
    return "\n".join(lines).strip() + "\n"


def write_v61_grammar_md(guards_df: pd.DataFrame, promo_df: pd.DataFrame) -> None:
    lines = []
    lines.append("# EML Shape Grammar Dictionary V6.1 Draft")
    lines.append("")
    lines.append("## Purpose")
    lines.append("- Reduce misleading V6 trajectory explanations with guard conditions.")
    lines.append("")
    lines.append("## Guarded rules")
    lines.append("- V6.1 recoverable_H_bridge_guarded")
    lines.append("- V6.1 delayed_H_completion_guarded")
    lines.append("- V6.1 terminal_obstruction_risk_guarded")
    lines.append("- V6.1 false_H_jump_guarded")
    lines.append("- V6.1 temporary_R_bridge_guarded")
    lines.append("")
    if not guards_df.empty:
        lines.append("## Observed guard impact")
        for _, r in guards_df.iterrows():
            lines.append(
                f"- {r['v61_class']}: support retention={float(r['support_retention_rate']):.3f}, precision gain={float(r['precision_gain_v61_minus_v6']):+.3f}."
            )
        lines.append("")
    if not promo_df.empty:
        lines.append("## Promotion guidance")
        for _, r in promo_df.iterrows():
            lines.append(f"- {r['v61_explanation_class']}: {r['promotion_decision']}")
        lines.append("")
    lines.append("## Safety framing")
    lines.append("- Empirical exploratory evidence; not a theorem or causal guarantee.")
    lines.append("- No Lean core or theorem-stack changes.")
    V61_GRAMMAR_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        V6_ASSIGNMENTS_CSV,
        V6_RELIABILITY_CSV,
        MISLEADING_CSV,
        V6_PROMOTION_CSV,
        TRAJ_FEATURES_CSV,
        LOOKAHEAD_SIGNALS_CSV,
        EXT_SUCCESS_CSV,
        EXT_FAILURE_CSV,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    base = load_base()
    if base.empty:
        raise RuntimeError("No V6 assignment rows found.")
    base = add_misleading_types(base)

    mis_summary = make_misleading_summary(base)
    write_csv(MISLEADING_TYPE_SUMMARY_CSV, mis_summary)

    diffs = compute_feature_differences(base)
    write_csv(DIFFS_CSV, diffs)

    v61 = assign_v61(base)
    write_csv(V61_ASSIGNMENTS_CSV, v61)

    guards = build_guard_table(base, v61)
    write_csv(GUARDS_CSV, guards)

    compare_rows = []
    compare_rows.extend(framework_summary(base, "V5", "v5_labels", "v5_top_predicted_outcome", "v5_has_any_label", "v5_is_ambiguous"))
    compare_rows.extend(framework_summary(base, "V6", "v6_explanation_labels", "v6_top_predicted_outcome", "v6_has_any_label", "v6_is_ambiguous"))
    compare_rows.extend(framework_summary(v61, "V61", "v61_explanation_labels", "v61_top_predicted_outcome", "v61_has_any_label", "v61_is_ambiguous"))

    v5_classes = ["H_completion_indicator", "H_failure_or_obstruction_indicator", "bridge_or_corridor_motif", "generic_failed_H_risk"]
    v6_classes = sorted(TRUE_H_CLASSES | FAIL_CLASSES)
    v61_classes = list(V61_CLASS_MAP.values())
    compare_rows.extend(class_reliability(base, "V5", v5_classes, "v5_labels"))
    compare_rows.extend(class_reliability(base, "V6", v6_classes, "v6_explanation_labels"))
    compare_rows.extend(class_reliability(v61, "V61", v61_classes, "v61_explanation_labels"))
    compare_df = pd.DataFrame(compare_rows)
    write_csv(COMPARE_CSV, compare_df)

    promo_df = promotion_decisions(compare_df)
    write_csv(PROMOTION_DECISIONS_CSV, promo_df)

    # Required conclusion
    v5_prec = compare_df[(compare_df["framework"] == "V5") & (compare_df["segment"] == "overall") & (compare_df["metric"] == "precision")]
    v6_prec = compare_df[(compare_df["framework"] == "V6") & (compare_df["segment"] == "overall") & (compare_df["metric"] == "precision")]
    v61_prec = compare_df[(compare_df["framework"] == "V61") & (compare_df["segment"] == "overall") & (compare_df["metric"] == "precision")]
    pv5 = float(v5_prec.iloc[0]["value"]) if not v5_prec.empty else float("nan")
    pv6 = float(v6_prec.iloc[0]["value"]) if not v6_prec.empty else float("nan")
    pv61 = float(v61_prec.iloc[0]["value"]) if not v61_prec.empty else float("nan")
    if not math.isnan(pv61) and not math.isnan(pv6) and pv61 - pv6 >= 0.02:
        decision = "A: improves enough for beyond provisional"
    elif not math.isnan(pv61) and not math.isnan(pv6) and pv61 > pv6:
        decision = "B: modest precision improvement; keep mostly provisional"
    else:
        decision = "C: does not improve precision enough; remain provisional/experimental"

    report = build_report(compare_df, guards, mis_summary, promo_df, decision)
    REPORT_MD.write_text(report, encoding="utf-8")
    write_v61_grammar_md(guards, promo_df)

    results = {
        "counts": {
            "rows": int(len(base)),
            "states": int(base["state_id"].astype(str).nunique()),
            "misleading_rows": int(mis_summary["count_rows"].sum()) if not mis_summary.empty else 0,
        },
        "precision_overall": {"V5": pv5, "V6": pv6, "V61": pv61},
        "required_conclusion": decision,
        "guard_impact": guards.to_dict(orient="records") if not guards.empty else [],
        "promotion_decisions": promo_df.to_dict(orient="records") if not promo_df.empty else [],
        "safe_target_claim": "V6.1 explanation refinement tests whether misleading trajectory explanations can be reduced by adding guard conditions based on risk, visibility, and obstruction trajectories.",
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(report)
    print(f"Wrote {MISLEADING_TYPE_SUMMARY_CSV}")
    print(f"Wrote {DIFFS_CSV}")
    print(f"Wrote {GUARDS_CSV}")
    print(f"Wrote {V61_ASSIGNMENTS_CSV}")
    print(f"Wrote {COMPARE_CSV}")
    print(f"Wrote {PROMOTION_DECISIONS_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {V61_GRAMMAR_MD}")


if __name__ == "__main__":
    main()

