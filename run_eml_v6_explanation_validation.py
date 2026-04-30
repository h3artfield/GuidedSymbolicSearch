import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


IN_TRAJ_DIR = Path("phase3_outputs") / "lookahead_trajectory_motif_mining"
IN_EXT_DIR = Path("phase3_outputs") / "external_fork_lookahead_validation"
IN_CONTROLLED_DIR = Path("phase3_outputs") / "controlled_fork_dataset"

GPS_TEMPLATES_MD = IN_TRAJ_DIR / "gps_v6_explanation_templates.md"
V6_RULES_CSV = IN_TRAJ_DIR / "v6_trajectory_rule_candidates.csv"
LOOKAHEAD_RESCUES_CSV = IN_TRAJ_DIR / "lookahead_rescue_cases.csv"
LOOKAHEAD_FAILURES_CSV = IN_TRAJ_DIR / "lookahead_failure_cases.csv"
EXT_SUCCESS_CSV = IN_EXT_DIR / "external_fork_success_cases.csv"
EXT_FAILURE_CSV = IN_EXT_DIR / "external_fork_failure_cases.csv"
EXT_MISSING_RULES_CSV = IN_EXT_DIR / "external_fork_missing_rule_candidates.csv"
FORK_EXAMPLES_CSV = IN_CONTROLLED_DIR / "fork_move_examples.csv"
V6_DICT_MD = IN_TRAJ_DIR / "EML_SHAPE_GRAMMAR_DICTIONARY_V6_DRAFT.md"

OUT_DIR = Path("phase3_outputs") / "v6_explanation_validation"
ASSIGNMENTS_CSV = OUT_DIR / "v6_explanation_assignments.csv"
RELIABILITY_CSV = OUT_DIR / "v6_explanation_reliability.csv"
V5_V6_CSV = OUT_DIR / "v5_vs_v6_explanation_comparison.csv"
MISLEADING_CSV = OUT_DIR / "misleading_v6_explanations.csv"
PROMOTION_CSV = OUT_DIR / "v6_explanation_promotion_decisions.csv"
RESULTS_JSON = OUT_DIR / "v6_explanation_validation_results.json"
REPORT_MD = OUT_DIR / "EML_V6_EXPLANATION_VALIDATION_REPORT.md"


V6_CLASSES = [
    "recoverable_H_bridge",
    "terminal_obstruction_risk",
    "false_H_jump_then_failure",
    "delayed_H_completion",
    "denominator_log_to_exp_log_cleanup",
    "obstruction_resolves_by_step_2",
    "temporary_R_bridge_to_H",
    "persistent_branch_imbalance_warning",
    "unresolved_log_anchor_warning",
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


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


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def load_inputs() -> Dict[str, pd.DataFrame]:
    return {
        "rescues": read_csv(LOOKAHEAD_RESCUES_CSV),
        "failures": read_csv(LOOKAHEAD_FAILURES_CSV),
        "ext_success": read_csv(EXT_SUCCESS_CSV),
        "ext_failure": read_csv(EXT_FAILURE_CSV),
        "missing_rules": read_csv(EXT_MISSING_RULES_CSV),
        "fork_examples": read_csv(FORK_EXAMPLES_CSV),
        "v6_rules": read_csv(V6_RULES_CSV),
    }


def combine_case_rows(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name in ["rescues", "failures", "ext_success", "ext_failure"]:
        d = data[name].copy()
        if d.empty:
            continue
        d["source_table"] = name
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    d = pd.concat(rows, ignore_index=True)
    d["row_uid"] = (
        d["state_id"].astype(str)
        + "||"
        + d["candidate_next_expression"].astype(str)
        + "||"
        + d["source_table"].astype(str)
    )
    d = d.drop_duplicates(subset=["row_uid"]).copy()
    if "corpus_split" not in d.columns:
        d["corpus_split"] = "overall"
    d["label_true_h"] = pd.to_numeric(d.get("label_true_h_reachable_h3", 0.0), errors="coerce").fillna(0.0).astype(int)
    d["label_failed_h"] = np.where(d.get("h3_best_outcome_eval_only", "").astype(str) == "Other_failed_H", 1, 0)
    d["has_h_outcome"] = (d["label_true_h"] == 1).astype(int)
    return d


def compute_v6_assignments(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    d = df.copy()
    rows = []
    for _, r in d.iterrows():
        current_failure = f(r.get("current_failure_score"), 0.0)
        candidate_failure = f(r.get("candidate_failure_score"), current_failure)
        current_completion = f(r.get("current_completion_score"), 0.0)
        candidate_completion = f(r.get("candidate_completion_score"), 0.0)
        h2_gain = f(r.get("h2_lookahead_gain"), 0.0)
        h3_gain = f(r.get("h3_lookahead_gain"), 0.0)
        current_sym = f(r.get("current_branch_symmetry"), 0.0)
        candidate_sym = f(r.get("candidate_branch_symmetry"), current_sym)
        delta_fail = f(r.get("delta_failure_score"), candidate_failure - current_failure)
        delta_comp = f(r.get("delta_completion_score"), candidate_completion - current_completion)
        delta_branch = f(r.get("delta_branch_symmetry"), candidate_sym - current_sym)
        delta_failed_h = f(r.get("delta_failed_H_risk_proxy"), 0.0)
        delta_true_h = f(r.get("delta_true_H_likelihood_proxy"), 0.0)
        token_j = f(r.get("token_jaccard"), 0.0)
        motif_delta = f(r.get("grammar_motif_delta"), 0.0)
        score_l3 = f(r.get("score_lookahead_3_step_model"), 0.0)

        # Proxy motif flags based on available held-out features.
        obstruction_resolves = int((current_failure >= 0.20) and (delta_fail <= -0.03 or h2_gain >= 0.05))
        denom_cleanup = int((delta_fail <= -0.03) and (h3_gain >= 0.03) and (motif_delta >= 0.0))
        persistent_imbalance = int((current_sym <= 0.42) and (candidate_sym <= 0.45) and (delta_branch <= 0.02))
        unresolved_log_anchor = int((token_j <= 0.55) and (current_failure >= 0.25) and (h3_gain <= 0.02))
        delayed_h_completion = int((candidate_completion <= 0.45) and (h3_gain >= 0.12))
        temp_r_bridge = int((f(r.get("h1_best_utility"), 0.0) < 1.0) and (f(r.get("h3_best_utility"), 0.0) >= 1.0))
        false_h_jump = int((delta_true_h >= 0.08 or h2_gain >= 0.08) and (delta_failed_h >= 0.02))
        recoverable_bridge = int((obstruction_resolves == 1) and (h3_gain >= 0.05 or delta_true_h >= 0.05))
        terminal_risk = int((persistent_imbalance == 1) and (delta_fail >= -0.01) and (h3_gain <= 0.03))

        labels = []
        evidence = {}
        predicted_outcomes = {}

        def add_label(name: str, cond: int, pred_outcome: str, conf_val: float, ev: Dict):
            if cond:
                labels.append((name, conf_val))
                evidence[name] = ev
                predicted_outcomes[name] = pred_outcome

        add_label(
            "recoverable_H_bridge",
            recoverable_bridge,
            "true_H",
            sigmoid(4.0 * h3_gain + 2.0 * max(0.0, -delta_fail)),
            {"h3_lookahead_gain": h3_gain, "delta_failure_score": delta_fail, "current_failure_score": current_failure},
        )
        add_label(
            "terminal_obstruction_risk",
            terminal_risk,
            "Other_failed_H",
            sigmoid(4.0 * max(0.0, current_failure) + 2.0 * max(0.0, -h3_gain)),
            {"current_failure_score": current_failure, "h3_lookahead_gain": h3_gain, "current_branch_symmetry": current_sym},
        )
        add_label(
            "false_H_jump_then_failure",
            false_h_jump,
            "Other_failed_H",
            sigmoid(3.0 * delta_true_h + 3.0 * delta_failed_h),
            {"delta_true_H_likelihood_proxy": delta_true_h, "delta_failed_H_risk_proxy": delta_failed_h, "h2_lookahead_gain": h2_gain},
        )
        add_label(
            "delayed_H_completion",
            delayed_h_completion,
            "true_H",
            sigmoid(4.0 * h3_gain + 1.5 * max(0.0, -delta_fail)),
            {"candidate_completion_score": candidate_completion, "h3_lookahead_gain": h3_gain},
        )
        add_label(
            "denominator_log_to_exp_log_cleanup",
            denom_cleanup,
            "true_H",
            sigmoid(3.0 * h3_gain + 2.0 * max(0.0, -delta_fail)),
            {"delta_failure_score": delta_fail, "h3_lookahead_gain": h3_gain, "grammar_motif_delta": motif_delta},
        )
        add_label(
            "obstruction_resolves_by_step_2",
            obstruction_resolves,
            "true_H",
            sigmoid(2.5 * h2_gain + 2.0 * max(0.0, -delta_fail)),
            {"h2_lookahead_gain": h2_gain, "delta_failure_score": delta_fail, "current_failure_score": current_failure},
        )
        add_label(
            "temporary_R_bridge_to_H",
            temp_r_bridge,
            "true_H",
            sigmoid(3.0 * h3_gain + 0.8),
            {"h1_best_utility": f(r.get("h1_best_utility"), 0.0), "h3_best_utility": f(r.get("h3_best_utility"), 0.0)},
        )
        add_label(
            "persistent_branch_imbalance_warning",
            persistent_imbalance,
            "Other_failed_H",
            sigmoid(3.0 * max(0.0, 0.5 - candidate_sym) + 2.0 * max(0.0, current_failure)),
            {"current_branch_symmetry": current_sym, "candidate_branch_symmetry": candidate_sym, "delta_branch_symmetry": delta_branch},
        )
        add_label(
            "unresolved_log_anchor_warning",
            unresolved_log_anchor,
            "Other_failed_H",
            sigmoid(2.0 * max(0.0, 0.6 - token_j) + 2.0 * max(0.0, current_failure) + max(0.0, score_l3)),
            {"token_jaccard": token_j, "current_failure_score": current_failure, "h3_lookahead_gain": h3_gain},
        )

        labels_sorted = sorted(labels, key=lambda x: x[1], reverse=True)
        top_label = labels_sorted[0][0] if labels_sorted else "none"
        top_conf = float(labels_sorted[0][1]) if labels_sorted else 0.0
        top_pred = predicted_outcomes.get(top_label, "none")
        top_evidence = evidence.get(top_label, {})
        rows.append(
            {
                **r.to_dict(),
                "v6_explanation_labels": "|".join([x[0] for x in labels_sorted]),
                "v6_label_count": int(len(labels_sorted)),
                "v6_top_explanation": top_label,
                "v6_top_confidence": top_conf,
                "v6_top_predicted_outcome": top_pred,
                "v6_top_supporting_evidence_json": json.dumps(top_evidence, ensure_ascii=True),
                "v6_is_ambiguous": int(len(labels_sorted) > 1),
                "v6_has_any_label": int(len(labels_sorted) > 0),
            }
        )
    return pd.DataFrame(rows)


def assign_v5_category(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    d = df.copy()
    rows = []
    for _, r in d.iterrows():
        comp = f(r.get("candidate_completion_score"), 0.0)
        fail = f(r.get("candidate_failure_score"), 0.0)
        dcomp = f(r.get("delta_completion_score"), 0.0)
        dfail = f(r.get("delta_failure_score"), 0.0)
        h2 = f(r.get("h2_lookahead_gain"), 0.0)
        h3 = f(r.get("h3_lookahead_gain"), 0.0)
        dr = f(r.get("delta_failed_H_risk_proxy"), 0.0)

        labels = []
        if comp >= 0.12 or dcomp >= 0.04:
            labels.append(("H_completion_indicator", "true_H", sigmoid(3.0 * comp + 2.0 * max(0.0, dcomp))))
        if fail >= 0.18 or dfail >= 0.03:
            labels.append(("H_failure_or_obstruction_indicator", "Other_failed_H", sigmoid(3.0 * fail + 2.0 * max(0.0, dfail))))
        if h2 >= 0.04 or h3 >= 0.06:
            labels.append(("bridge_or_corridor_motif", "true_H", sigmoid(3.0 * h3 + 2.0 * h2)))
        if dr >= 0.03:
            labels.append(("generic_failed_H_risk", "Other_failed_H", sigmoid(4.0 * dr)))

        labels = sorted(labels, key=lambda x: x[2], reverse=True)
        top = labels[0] if labels else ("none", "none", 0.0)
        rows.append(
            {
                **r.to_dict(),
                "v5_labels": "|".join([x[0] for x in labels]),
                "v5_label_count": int(len(labels)),
                "v5_top_explanation": top[0],
                "v5_top_predicted_outcome": top[1],
                "v5_top_confidence": float(top[2]),
                "v5_has_any_label": int(len(labels) > 0),
                "v5_is_ambiguous": int(len(labels) > 1),
            }
        )
    return pd.DataFrame(rows)


def intended_match(pred_outcome: str, is_true_h: int, is_failed_h: int) -> int:
    if pred_outcome == "true_H":
        return int(is_true_h == 1)
    if pred_outcome == "Other_failed_H":
        return int(is_failed_h == 1)
    return 0


def class_metrics(df: pd.DataFrame, class_name: str) -> pd.DataFrame:
    d = df[df["v6_explanation_labels"].astype(str).str.contains(class_name, regex=False)].copy()
    if d.empty:
        return pd.DataFrame(
            [
                {
                    "explanation_class": class_name,
                    "segment": "overall",
                    "support_count": 0,
                    "true_h_rate": float("nan"),
                    "other_failed_h_rate": float("nan"),
                    "precision_for_intended_outcome": float("nan"),
                    "recall_for_intended_outcome": float("nan"),
                    "lift_over_baseline": float("nan"),
                    "mean_confidence": float("nan"),
                    "calibration_abs_error": float("nan"),
                }
            ]
        )

    intended = "true_H"
    if class_name in {"terminal_obstruction_risk", "false_H_jump_then_failure", "persistent_branch_imbalance_warning", "unresolved_log_anchor_warning"}:
        intended = "Other_failed_H"

    base_true = float(df["label_true_h"].mean())
    base_fail = float(df["label_failed_h"].mean())
    precision = (
        float(d["label_true_h"].mean()) if intended == "true_H" else float(d["label_failed_h"].mean())
    )
    denom_recall = float((df["label_true_h"] == 1).sum()) if intended == "true_H" else float((df["label_failed_h"] == 1).sum())
    numer_recall = float((d["label_true_h"] == 1).sum()) if intended == "true_H" else float((d["label_failed_h"] == 1).sum())
    recall = numer_recall / denom_recall if denom_recall > 0 else float("nan")
    baseline = base_true if intended == "true_H" else base_fail
    lift = precision / baseline if baseline > 0 else float("nan")

    # Calibration proxy: compare confidence to realized intended outcome.
    if class_name == "none":
        conf = pd.Series(dtype=float)
        cal_err = float("nan")
    else:
        conf = pd.to_numeric(d["v6_top_confidence"], errors="coerce").fillna(0.0)
        y = np.array([intended_match(intended, int(x), int(yf)) for x, yf in zip(d["label_true_h"], d["label_failed_h"])], dtype=float)
        cal_err = float(np.mean(np.abs(conf.to_numpy() - y))) if len(y) else float("nan")

    out_rows = []
    for seg_name, seg_df in [("overall", d)] + [(f"corpus::{s}", g) for s, g in d.groupby(d["corpus_split"].astype(str))]:
        p = float(seg_df["label_true_h"].mean()) if intended == "true_H" else float(seg_df["label_failed_h"].mean())
        b = float(df[df["corpus_split"].astype(str) == seg_name.replace("corpus::", "")]["label_true_h"].mean()) if intended == "true_H" and seg_name.startswith("corpus::") else (
            float(df[df["corpus_split"].astype(str) == seg_name.replace("corpus::", "")]["label_failed_h"].mean()) if seg_name.startswith("corpus::") else baseline
        )
        out_rows.append(
            {
                "explanation_class": class_name,
                "segment": seg_name,
                "support_count": int(len(seg_df)),
                "true_h_rate": float(seg_df["label_true_h"].mean()),
                "other_failed_h_rate": float(seg_df["label_failed_h"].mean()),
                "precision_for_intended_outcome": p,
                "recall_for_intended_outcome": recall if seg_name == "overall" else float("nan"),
                "lift_over_baseline": (p / b) if b > 0 else float("nan"),
                "mean_confidence": float(pd.to_numeric(seg_df["v6_top_confidence"], errors="coerce").fillna(0.0).mean()),
                "calibration_abs_error": cal_err if seg_name == "overall" else float("nan"),
                "intended_outcome": intended,
            }
        )
    return pd.DataFrame(out_rows)


def v5_vs_v6_comparison(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    def top_correct(prefix: str, row) -> int:
        pred = str(row.get(f"{prefix}_top_predicted_outcome", "none"))
        return intended_match(pred, int(row.get("label_true_h", 0)), int(row.get("label_failed_h", 0)))

    d = df.copy()
    d["v5_top_correct"] = d.apply(lambda r: top_correct("v5", r), axis=1)
    d["v6_top_correct"] = d.apply(lambda r: top_correct("v6", r), axis=1)

    rows = []
    for model in ["v5", "v6"]:
        has_any = pd.to_numeric(d[f"{model}_has_any_label"], errors="coerce").fillna(0.0)
        ambig = pd.to_numeric(d[f"{model}_is_ambiguous"], errors="coerce").fillna(0.0)
        top_correct_mean = pd.to_numeric(d[f"{model}_top_correct"], errors="coerce").fillna(0.0).mean()
        wrong = 1.0 - top_correct_mean
        # Specificity proxy by category granularity: unique top categories / rows with labels.
        labeled = d[d[f"{model}_has_any_label"] == 1]
        uniq = labeled[f"{model}_top_explanation"].astype(str).nunique() if not labeled.empty else 0
        specificity = float(uniq / 9.0) if model == "v6" else float(uniq / 4.0)  # normalized by category family size
        rows.append(
            {
                "framework": model.upper(),
                "explanation_precision": float(top_correct_mean),
                "explanation_coverage": float(has_any.mean()),
                "wrong_explanation_rate": float(wrong),
                "ambiguous_explanation_rate": float(ambig.mean()),
                "specificity_score_proxy": specificity,
            }
        )
    return pd.DataFrame(rows)


def misleading_cases(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = []
    for _, r in df.iterrows():
        labels = set([x for x in str(r.get("v6_explanation_labels", "")).split("|") if x])
        is_true = int(r.get("label_true_h", 0)) == 1
        is_failed = int(r.get("label_failed_h", 0)) == 1

        reasons = []
        if "recoverable_H_bridge" in labels and is_failed:
            reasons.append("recoverable_H_bridge_but_failed_H")
        if "terminal_obstruction_risk" in labels and is_true:
            reasons.append("terminal_obstruction_risk_but_true_H")
        if "false_H_jump_then_failure" in labels and not is_failed:
            reasons.append("false_H_jump_guard_failed_to_match_failure")
        if "delayed_H_completion" in labels and not is_true:
            reasons.append("delayed_H_completion_without_true_H")
        if reasons:
            rows.append(
                {
                    "state_id": r.get("state_id", ""),
                    "chain_id": r.get("chain_id", ""),
                    "corpus_split": r.get("corpus_split", ""),
                    "current_expression": r.get("current_expression", ""),
                    "candidate_next_expression": r.get("candidate_next_expression", ""),
                    "v6_explanation_labels": r.get("v6_explanation_labels", ""),
                    "v6_top_explanation": r.get("v6_top_explanation", ""),
                    "h3_best_outcome_eval_only": r.get("h3_best_outcome_eval_only", ""),
                    "label_true_h": int(r.get("label_true_h", 0)),
                    "label_failed_h": int(r.get("label_failed_h", 0)),
                    "misleading_reason": "|".join(reasons),
                }
            )
    return pd.DataFrame(rows)


def promotion_decisions(rel_df: pd.DataFrame) -> pd.DataFrame:
    if rel_df.empty:
        return pd.DataFrame()
    rows = []
    for cls in V6_CLASSES:
        d = rel_df[(rel_df["explanation_class"] == cls) & (rel_df["segment"] == "overall")]
        if d.empty:
            continue
        r = d.iloc[0]
        support = int(r["support_count"])
        precision = f(r["precision_for_intended_outcome"], 0.0)
        lift = f(r["lift_over_baseline"], 0.0)
        cal_err = f(r["calibration_abs_error"], 1.0)
        ext_ok = 0
        d1 = rel_df[(rel_df["explanation_class"] == cls) & (rel_df["segment"] == "corpus::external01")]
        d2 = rel_df[(rel_df["explanation_class"] == cls) & (rel_df["segment"] == "corpus::external02")]
        if not d1.empty and not d2.empty:
            p1 = f(d1.iloc[0]["precision_for_intended_outcome"], 0.0)
            p2 = f(d2.iloc[0]["precision_for_intended_outcome"], 0.0)
            ext_ok = int(abs(p1 - p2) <= 0.15)

        decision = "keep_experimental"
        reason = "insufficient support or weak precision/lift"
        if support >= 2000 and precision >= 0.62 and lift >= 1.10 and ext_ok == 1 and cal_err <= 0.45:
            decision = "promote_to_core"
            reason = "high support, strong precision/lift, stable externally"
        elif support >= 500 and precision >= 0.55 and lift >= 1.03:
            decision = "promote_to_provisional"
            reason = "moderate support with positive precision/lift"
        elif support >= 200 and precision < 0.45:
            decision = "reject_or_merge"
            reason = "supported but misleading or low precision"
        rows.append(
            {
                "explanation_class": cls,
                "support_count": support,
                "precision_for_intended_outcome": precision,
                "lift_over_baseline": lift,
                "external_consistency_flag": ext_ok,
                "calibration_abs_error": cal_err,
                "promotion_decision": decision,
                "decision_reason": reason,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["promotion_decision", "precision_for_intended_outcome", "support_count"],
        ascending=[True, False, False],
    )


def build_report(
    rel_df: pd.DataFrame,
    cmp_df: pd.DataFrame,
    misleading_df: pd.DataFrame,
    decisions_df: pd.DataFrame,
) -> str:
    def val(df: pd.DataFrame, cls: str, metric: str) -> str:
        d = df[(df["explanation_class"] == cls) & (df["segment"] == "overall")]
        if d.empty:
            return "n/a"
        v = float(d.iloc[0][metric])
        if math.isnan(v):
            return "n/a"
        return f"{v:.3f}"

    reliable = []
    if not decisions_df.empty:
        reliable = decisions_df[decisions_df["promotion_decision"].isin(["promote_to_core", "promote_to_provisional"])]["explanation_class"].astype(str).tolist()
    misleading_types = []
    if not misleading_df.empty:
        misleading_types = (
            misleading_df["misleading_reason"].astype(str).str.split("|").explode().value_counts().head(4).index.tolist()
        )

    lines = []
    lines.append("# EML V6 Explanation Validation Report")
    lines.append("")
    lines.append("## Required questions")
    lines.append("1. Which V6 explanations are reliable?")
    if reliable:
        for x in reliable:
            lines.append(
                f"- {x}: precision={val(rel_df, x, 'precision_for_intended_outcome')}, lift={val(rel_df, x, 'lift_over_baseline')}."
            )
    else:
        lines.append("- No V6 classes met promotion criteria.")
    lines.append("2. Which explanations are misleading?")
    if misleading_types:
        for x in misleading_types:
            lines.append(f"- {x}")
    else:
        lines.append("- No major misleading patterns found.")
    lines.append("3. Does V6 explain lookahead successes better than V5?")
    if not cmp_df.empty:
        v5 = cmp_df[cmp_df["framework"] == "V5"]
        v6 = cmp_df[cmp_df["framework"] == "V6"]
        if not v5.empty and not v6.empty:
            lines.append(
                f"- precision: V5={float(v5.iloc[0]['explanation_precision']):.3f}, V6={float(v6.iloc[0]['explanation_precision']):.3f}; "
                f"coverage: V5={float(v5.iloc[0]['explanation_coverage']):.3f}, V6={float(v6.iloc[0]['explanation_coverage']):.3f}."
            )
    lines.append("4. Should recoverable_H_bridge be core or provisional?")
    rec = decisions_df[decisions_df["explanation_class"] == "recoverable_H_bridge"]
    if not rec.empty:
        lines.append(f"- {rec.iloc[0]['promotion_decision']}.")
    else:
        lines.append("- n/a")
    lines.append("5. Should false_H_jump_then_failure be a guard rule?")
    fhj = decisions_df[decisions_df["explanation_class"] == "false_H_jump_then_failure"]
    if not fhj.empty:
        lines.append(f"- {fhj.iloc[0]['promotion_decision']}.")
    else:
        lines.append("- n/a")
    lines.append("6. What GPS explanation text should be changed?")
    lines.append("- Keep recoverable-bridge and terminal-obstruction text; gate them by trajectory confidence and show warning text when explanations conflict.")
    lines.append("- Keep delayed-cleanup and risky-now/H-visible text as provisional explanations with confidence note.")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append("V6 explanation validation tests whether trajectory motifs improve the interpretability of lookahead steering, not merely its ranking performance.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("- Empirical exploratory evidence over held-out EML fork cases.")
    lines.append("- No causal proof.")
    lines.append("- No universality claim.")
    lines.append("- No theorem.")
    lines.append("- No Lean core or theorem-stack changes.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        GPS_TEMPLATES_MD,
        V6_RULES_CSV,
        LOOKAHEAD_RESCUES_CSV,
        LOOKAHEAD_FAILURES_CSV,
        EXT_SUCCESS_CSV,
        EXT_FAILURE_CSV,
        EXT_MISSING_RULES_CSV,
        FORK_EXAMPLES_CSV,
        V6_DICT_MD,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    data = load_inputs()
    combined = combine_case_rows(data)
    if combined.empty:
        raise RuntimeError("No held-out candidate rows available for explanation validation.")

    v6 = compute_v6_assignments(combined)
    both = assign_v5_category(v6)
    write_csv(ASSIGNMENTS_CSV, both)

    rel_rows = []
    for cls in V6_CLASSES:
        rel_rows.append(class_metrics(both, cls))
    rel_df = pd.concat(rel_rows, ignore_index=True) if rel_rows else pd.DataFrame()
    write_csv(RELIABILITY_CSV, rel_df)

    cmp_df = v5_vs_v6_comparison(both)
    write_csv(V5_V6_CSV, cmp_df)

    misleading_df = misleading_cases(both)
    write_csv(MISLEADING_CSV, misleading_df)

    decisions_df = promotion_decisions(rel_df)
    write_csv(PROMOTION_CSV, decisions_df)

    report = build_report(rel_df, cmp_df, misleading_df, decisions_df)
    REPORT_MD.write_text(report, encoding="utf-8")

    results = {
        "counts": {
            "rows_validated": int(len(both)),
            "states": int(both["state_id"].astype(str).nunique()),
            "misleading_rows": int(len(misleading_df)),
        },
        "v6_reliable_classes": decisions_df[
            decisions_df["promotion_decision"].isin(["promote_to_core", "promote_to_provisional"])
        ]["explanation_class"].astype(str).tolist()
        if not decisions_df.empty
        else [],
        "v5_vs_v6": cmp_df.to_dict(orient="records") if not cmp_df.empty else [],
        "promotion_decisions": decisions_df.to_dict(orient="records") if not decisions_df.empty else [],
        "safe_target_claim": "V6 explanation validation tests whether trajectory motifs improve the interpretability of lookahead steering, not merely its ranking performance.",
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(report)
    print(f"Wrote {ASSIGNMENTS_CSV}")
    print(f"Wrote {RELIABILITY_CSV}")
    print(f"Wrote {V5_V6_CSV}")
    print(f"Wrote {MISLEADING_CSV}")
    print(f"Wrote {PROMOTION_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

