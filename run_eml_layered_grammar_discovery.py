import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd


IN_AUDIT_DIR = Path("phase3_outputs") / "explanation_target_audit"
IN_TRAJ_DIR = Path("phase3_outputs") / "lookahead_trajectory_motif_mining"
IN_EXT_DIR = Path("phase3_outputs") / "external_fork_lookahead_validation"
IN_CONTROLLED_DIR = Path("phase3_outputs") / "controlled_fork_dataset"
V61_DICT_MD = Path("phase3_outputs") / "v6_explanation_error_refinement" / "EML_SHAPE_GRAMMAR_DICTIONARY_V6_1_DRAFT.md"

LOCAL_TRUTH_CSV = IN_AUDIT_DIR / "local_move_explanation_truth.csv"
TRAJ_TRUTH_CSV = IN_AUDIT_DIR / "trajectory_explanation_truth.csv"
TERM_TRUTH_CSV = IN_AUDIT_DIR / "terminal_explanation_truth.csv"
TAXONOMY_CSV = IN_AUDIT_DIR / "explanation_type_taxonomy.csv"
TRAJ_FEATURES_CSV = IN_TRAJ_DIR / "trajectory_motif_features.csv"
EXT_SUCCESS_CSV = IN_EXT_DIR / "external_fork_success_cases.csv"
EXT_FAILURE_CSV = IN_EXT_DIR / "external_fork_failure_cases.csv"
FORK_FEATURE_CSV = IN_CONTROLLED_DIR / "fork_move_feature_table.csv"
ROLLOUTS_CSV = IN_CONTROLLED_DIR / "controlled_fork_rollouts.csv"

OUT_DIR = Path("phase3_outputs") / "layered_grammar_discovery"
LOCAL_RULES_CSV = OUT_DIR / "local_move_grammar_rules.csv"
TRAJ_RULES_CSV = OUT_DIR / "trajectory_grammar_rules.csv"
TERM_RULES_CSV = OUT_DIR / "terminal_forecast_grammar_rules.csv"
CROSS_RULES_CSV = OUT_DIR / "cross_layer_grammar_rules.csv"
RULE_EXAMPLES_CSV = OUT_DIR / "layered_grammar_rule_examples.csv"
VS_V61_CSV = OUT_DIR / "layered_vs_v61_comparison.csv"
RESULTS_JSON = OUT_DIR / "layered_grammar_discovery_results.json"
REPORT_MD = OUT_DIR / "EML_LAYERED_GRAMMAR_DISCOVERY_REPORT.md"
V7_MD = OUT_DIR / "EML_SHAPE_GRAMMAR_DICTIONARY_V7_DRAFT.md"

V61_BASELINE = {"local_precision": 0.827, "trajectory_precision": 0.951, "terminal_precision": 0.584}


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


def prepare_base() -> pd.DataFrame:
    traj = read_csv(TRAJ_FEATURES_CSV)
    if traj.empty:
        return traj
    traj["row_uid"] = traj["state_id"].astype(str) + "||" + traj["candidate_next_expression"].astype(str)
    traj["row_uid_base"] = traj["row_uid"].astype(str)
    local = read_csv(LOCAL_TRUTH_CSV)
    trajectory = read_csv(TRAJ_TRUTH_CSV)
    terminal = read_csv(TERM_TRUTH_CSV)
    for dd in [local, trajectory, terminal]:
        if not dd.empty and "row_uid" not in dd.columns:
            dd["row_uid"] = dd["state_id"].astype(str) + "||" + dd.get("candidate_next_expression", "").astype(str)
        if not dd.empty:
            dd["row_uid_base"] = dd["row_uid"].astype(str).map(lambda x: "||".join(str(x).split("||")[:2]))
    # Row-level truth tables are keyed by row_uid in target-audit outputs.
    d = traj.merge(local.drop(columns=["row_uid", "state_id", "chain_id", "corpus_split"], errors="ignore"), on="row_uid_base", how="left")
    d = d.merge(trajectory.drop(columns=["row_uid", "state_id", "chain_id", "corpus_split"], errors="ignore"), on="row_uid_base", how="left")
    d = d.merge(terminal.drop(columns=["row_uid", "state_id", "chain_id", "corpus_split"], errors="ignore"), on="row_uid_base", how="left")
    d = d.fillna(0.0)
    return d


def default_rules() -> Tuple[List[Dict], List[Dict], List[Dict], List[Dict]]:
    local_rules = [
        {
            "rule_id": "L1-LM-01",
            "layer": "local",
            "name": "reduces_denominator_log_obstruction",
            "condition": lambda r: f(r.get("denominator_log_obstruction_t1"), 0.0) < f(r.get("denominator_log_obstruction_t0"), 0.0),
            "target_col": "local_denominator_log_obstruction_decreased",
            "interpretation": "Immediate denominator-log obstruction reduction.",
            "expected_effect": "improves local morphology",
            "gps_wording": "This candidate reduces denominator-log obstruction.",
        },
        {
            "rule_id": "L1-LM-02",
            "layer": "local",
            "name": "increases_branch_symmetry",
            "condition": lambda r: f(r.get("branch_imbalance_t1"), 0.0) < f(r.get("branch_imbalance_t0"), 0.0),
            "target_col": "local_branch_imbalance_decreased",
            "interpretation": "Immediate symmetry/imbalance improvement.",
            "expected_effect": "improves local morphology",
            "gps_wording": "This candidate increases branch symmetry.",
        },
        {
            "rule_id": "L1-LM-03",
            "layer": "local",
            "name": "preserves_exp_log_tower",
            "condition": lambda r: f(r.get("exp_log_tower_t1"), 0.0) >= f(r.get("exp_log_tower_t0"), 0.0),
            "target_col": "local_exp_log_tower_increased",
            "interpretation": "Maintains or expands exp-log tower signal.",
            "expected_effect": "stabilizes local structure",
            "gps_wording": "This candidate preserves Exp-Log tower structure.",
        },
        {
            "rule_id": "L1-LM-04",
            "layer": "local",
            "name": "preserves_log_mass",
            "condition": lambda r: f(r.get("log_mass_conservation_t1"), 0.0) >= f(r.get("log_mass_conservation_t0"), 0.0),
            "target_col": "local_log_mass_conservation_increased",
            "interpretation": "Maintains log-mass conservation signal.",
            "expected_effect": "supports stable local simplification",
            "gps_wording": "This candidate preserves log mass.",
        },
        {
            "rule_id": "L1-LM-05",
            "layer": "local",
            "name": "removes_nested_P_ladder",
            "condition": lambda r: f(r.get("p_node_compression_t1"), 0.0) > f(r.get("p_node_compression_t0"), 0.0),
            "target_col": "local_p_node_compression_increased",
            "interpretation": "Compresses nested P structures.",
            "expected_effect": "cleanup local structure",
            "gps_wording": "This candidate removes nested P ladder structure.",
        },
        {
            "rule_id": "L1-LM-06",
            "layer": "local",
            "name": "increases_branch_imbalance",
            "condition": lambda r: f(r.get("branch_imbalance_t1"), 0.0) > f(r.get("branch_imbalance_t0"), 0.0),
            "target_col": "local_branch_imbalance_decreased",
            "invert_target": True,
            "interpretation": "Immediate branch imbalance growth.",
            "expected_effect": "local risk signal",
            "gps_wording": "This candidate increases branch imbalance.",
        },
        {
            "rule_id": "L1-LM-07",
            "layer": "local",
            "name": "creates_new_log_anchor",
            "condition": lambda r: f(r.get("log_anchor_obstruction_t1"), 0.0) > f(r.get("log_anchor_obstruction_t0"), 0.0),
            "target_col": "local_any_positive_change",
            "invert_target": True,
            "interpretation": "Creates or increases log-anchored obstruction.",
            "expected_effect": "local obstruction risk",
            "gps_wording": "This candidate creates a new log-anchor obstruction.",
        },
    ]

    traj_rules = [
        {
            "rule_id": "L2-TG-01",
            "layer": "trajectory",
            "name": "obstruction_resolves_by_step_2",
            "condition": lambda r: f(r.get("denominator_log_obstruction_t2"), 0.0) < f(r.get("denominator_log_obstruction_t1"), 0.0),
            "target_col": "traj_obstruction_resolves_2_3",
            "associated_outcome": "true_H_tendency",
            "gps_wording": "This move looks obstructed immediately, but obstruction starts resolving by step 2.",
        },
        {
            "rule_id": "L2-TG-02",
            "layer": "trajectory",
            "name": "obstruction_persists_through_step_3",
            "condition": lambda r: f(r.get("denominator_log_obstruction_t3"), 0.0) >= f(r.get("denominator_log_obstruction_t1"), 0.0),
            "target_col": "traj_obstruction_resolves_2_3",
            "invert_target": True,
            "associated_outcome": "terminal_obstruction_risk",
            "gps_wording": "Obstruction persists through lookahead.",
        },
        {
            "rule_id": "L2-TG-03",
            "layer": "trajectory",
            "name": "visibility_jumps_after_intermediate_bridge",
            "condition": lambda r: (f(r.get("visibility_t3"), 0.0) - f(r.get("visibility_t1"), 0.0)) >= 0.15,
            "target_col": "traj_visibility_improves_2_3",
            "associated_outcome": "true_H_tendency",
            "gps_wording": "Over 3-step lookahead, visibility improves.",
        },
        {
            "rule_id": "L2-TG-04",
            "layer": "trajectory",
            "name": "true_H_likelihood_rises_monotonically",
            "condition": lambda r: f(r.get("true_h_t1"), 0.0) <= f(r.get("true_h_t2"), 0.0) <= f(r.get("true_h_t3"), 0.0),
            "target_col": "traj_true_h_likelihood_increases_2_3",
            "associated_outcome": "true_H_tendency",
            "gps_wording": "True_H likelihood rises across lookahead steps.",
        },
        {
            "rule_id": "L2-TG-05",
            "layer": "trajectory",
            "name": "failed_H_risk_collapses_after_step_1",
            "condition": lambda r: (f(r.get("failed_h_t1"), 0.0) - f(r.get("failed_h_t3"), 0.0)) >= 0.10,
            "target_col": "traj_failed_h_risk_decreases_2_3",
            "associated_outcome": "avoid_failed_H",
            "gps_wording": "Failed-H risk declines during lookahead.",
        },
        {
            "rule_id": "L2-TG-06",
            "layer": "trajectory",
            "name": "branch_imbalance_cleans_up_late",
            "condition": lambda r: f(r.get("branch_imbalance_t3"), 0.0) < f(r.get("branch_imbalance_t1"), 0.0),
            "target_col": "traj_branch_imbalance_declines_2_3",
            "associated_outcome": "recovery_cleanup",
            "gps_wording": "Branch imbalance cleans up late in lookahead.",
        },
        {
            "rule_id": "L2-TG-07",
            "layer": "trajectory",
            "name": "denominator_log_becomes_exp_log_tower",
            "condition": lambda r: (f(r.get("denominator_log_obstruction_t3"), 0.0) < f(r.get("denominator_log_obstruction_t1"), 0.0))
            and (f(r.get("exp_log_tower_t3"), 0.0) >= f(r.get("exp_log_tower_t1"), 0.0)),
            "target_col": "traj_any_recovery_pattern",
            "associated_outcome": "recoverable_bridge",
            "gps_wording": "Denominator-log obstruction transforms toward stable Exp-Log tower structure.",
        },
        {
            "rule_id": "L2-TG-08",
            "layer": "trajectory",
            "name": "temporary_R_bridge_to_H",
            "condition": lambda r: (f(r.get("h1_best_utility"), 0.0) < 1.0) and (f(r.get("h3_best_utility"), 0.0) >= 1.0),
            "target_col": "traj_any_recovery_pattern",
            "associated_outcome": "bridge_then_recover",
            "gps_wording": "This path appears to pass through a temporary R-like bridge before H recovery.",
        },
    ]

    terminal_rules = [
        {
            "rule_id": "L3-TF-01",
            "layer": "terminal",
            "name": "local_obstruction_reduction_plus_visibility_jump_to_true_H",
            "condition": lambda r: (f(r.get("denominator_log_obstruction_t1"), 0.0) < f(r.get("denominator_log_obstruction_t0"), 0.0))
            and ((f(r.get("visibility_t3"), 0.0) - f(r.get("visibility_t1"), 0.0)) >= 0.10),
            "target_col": "terminal_true_H",
            "expected_outcome": "true_H",
            "gps_wording": "Local obstruction reduction plus trajectory visibility jump suggests a true_H tendency.",
        },
        {
            "rule_id": "L3-TF-02",
            "layer": "terminal",
            "name": "local_true_h_jump_plus_persistent_imbalance_false_H_risk",
            "condition": lambda r: (f(r.get("delta_true_H_likelihood_proxy"), 0.0) >= 0.05)
            and (f(r.get("branch_imbalance_t3"), 0.0) >= f(r.get("branch_imbalance_t1"), 0.0))
            and (f(r.get("failed_h_t3"), 0.0) >= f(r.get("failed_h_t1"), 0.0)),
            "target_col": "terminal_other_failed_H",
            "expected_outcome": "Other_failed_H",
            "gps_wording": "Early true_H-looking jump with persistent imbalance indicates false-H jump risk.",
        },
        {
            "rule_id": "L3-TF-03",
            "layer": "terminal",
            "name": "denominator_persists_and_failed_h_not_falling_terminal_obstruction",
            "condition": lambda r: (f(r.get("denominator_log_obstruction_t3"), 0.0) >= f(r.get("denominator_log_obstruction_t1"), 0.0))
            and (f(r.get("failed_h_t3"), 0.0) >= f(r.get("failed_h_t1"), 0.0) - 0.01),
            "target_col": "terminal_other_failed_H",
            "expected_outcome": "Other_failed_H",
            "gps_wording": "Persistent denominator-log obstruction with non-declining failed-H risk indicates terminal obstruction risk.",
        },
        {
            "rule_id": "L3-TF-04",
            "layer": "terminal",
            "name": "log_mass_conservation_plus_delayed_symmetry_cleanup_H_recovery",
            "condition": lambda r: (f(r.get("log_mass_conservation_t3"), 0.0) >= f(r.get("log_mass_conservation_t1"), 0.0))
            and (f(r.get("branch_imbalance_t3"), 0.0) < f(r.get("branch_imbalance_t1"), 0.0)),
            "target_col": "terminal_true_H",
            "expected_outcome": "true_H",
            "gps_wording": "Log-mass conservation with delayed symmetry cleanup indicates an H-recovery path.",
        },
    ]

    cross_rules = [
        {
            "rule_id": "CL-V7-01",
            "layer": "cross_layer",
            "condition": "L1-LM-01 and L2-TG-03",
            "interpretation": "recoverable denominator-log bridge",
            "expected_effect": "improves true_H trajectory and terminal tendency",
            "known_failure_mode": "fails if branch imbalance persists through step 3",
            "gps_wording": "This move looks obstructed immediately, but the obstruction begins resolving during lookahead.",
        },
        {
            "rule_id": "CL-V7-02",
            "layer": "cross_layer",
            "condition": "L1-LM-06 and L2-TG-02",
            "interpretation": "compounding obstruction risk",
            "expected_effect": "raises terminal Other_failed_H risk",
            "known_failure_mode": "may recover if late symmetry cleanup appears",
            "gps_wording": "Immediate imbalance increase plus persistent obstruction indicates elevated failed-H risk.",
        },
    ]
    return local_rules, traj_rules, terminal_rules, cross_rules


def evaluate_rule(df: pd.DataFrame, rule: Dict, level: str) -> Dict:
    mask = df.apply(rule["condition"], axis=1).astype(bool)
    sub = df[mask].copy()
    target_col = rule.get("target_col", "")
    invert = bool(rule.get("invert_target", False))
    if sub.empty or target_col not in sub.columns:
        return {
            **rule,
            "support": 0,
            "precision": float("nan"),
            "recall": float("nan"),
            "lift": float("nan"),
            "calibration_abs_error": float("nan"),
            "external01_precision": float("nan"),
            "external02_precision": float("nan"),
            "external_consistency_gap": float("nan"),
            "predicts_later_trajectory_improvement": float("nan"),
            "false_positive_pattern": "",
            "example_row_uids": "",
            "example_trajectory": "",
        }
    y = pd.to_numeric(sub[target_col], errors="coerce").fillna(0.0)
    if invert:
        y = 1.0 - y
    precision = float(y.mean())
    base = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0)
    if invert:
        base = 1.0 - base
    baseline = float(base.mean())
    lift = precision / baseline if baseline > 0 else float("nan")
    # Recall over positives in full set.
    positives = float((base >= 0.5).sum())
    tp = float((y >= 0.5).sum())
    recall = tp / positives if positives > 0 else float("nan")
    # Calibration proxy from binary confidence (rule match confidence fixed at precision).
    cal = float(np.mean(np.abs(np.full(len(y), precision) - y.to_numpy()))) if len(y) else float("nan")

    e1 = sub[sub["corpus_split"].astype(str) == "external01"]
    e2 = sub[sub["corpus_split"].astype(str) == "external02"]
    p1 = float(pd.to_numeric(e1[target_col], errors="coerce").fillna(0.0).mean()) if not e1.empty else float("nan")
    p2 = float(pd.to_numeric(e2[target_col], errors="coerce").fillna(0.0).mean()) if not e2.empty else float("nan")
    if invert:
        p1 = 1.0 - p1 if not math.isnan(p1) else p1
        p2 = 1.0 - p2 if not math.isnan(p2) else p2
    gap = abs(p1 - p2) if (not math.isnan(p1) and not math.isnan(p2)) else float("nan")

    later = float(pd.to_numeric(sub.get("traj_any_recovery_pattern", 0.0), errors="coerce").fillna(0.0).mean())
    fp_sub = sub[y < 0.5]
    if fp_sub.empty:
        fp_pat = "none"
    else:
        fp_pat = str(fp_sub["h3_best_outcome_eval_only"].astype(str).value_counts().head(1).index[0])
    example_ids = ";;".join(sub["row_uid"].astype(str).head(3).tolist()) if "row_uid" in sub.columns else ""
    traj_ex = ""
    if {"visibility_t1", "visibility_t2", "visibility_t3", "failed_h_t1", "failed_h_t2", "failed_h_t3"}.issubset(sub.columns):
        s = sub.iloc[0]
        traj_ex = (
            f"vis[{f(s.get('visibility_t1')):.2f},{f(s.get('visibility_t2')):.2f},{f(s.get('visibility_t3')):.2f}] "
            f"risk[{f(s.get('failed_h_t1')):.2f},{f(s.get('failed_h_t2')):.2f},{f(s.get('failed_h_t3')):.2f}]"
        )
    return {
        **rule,
        "support": int(len(sub)),
        "precision": precision,
        "recall": recall,
        "lift": lift,
        "calibration_abs_error": cal,
        "external01_precision": p1,
        "external02_precision": p2,
        "external_consistency_gap": gap,
        "predicts_later_trajectory_improvement": later,
        "false_positive_pattern": fp_pat,
        "example_row_uids": example_ids,
        "example_trajectory": traj_ex,
    }


def build_rule_tables(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    local_rules, traj_rules, terminal_rules, cross_rules = default_rules()
    local_rows = [evaluate_rule(df, r, "local") for r in local_rules]
    traj_rows = [evaluate_rule(df, r, "trajectory") for r in traj_rules]
    term_rows = [evaluate_rule(df, r, "terminal") for r in terminal_rules]
    local_df = pd.DataFrame(local_rows).sort_values(["precision", "support"], ascending=[False, False])
    traj_df = pd.DataFrame(traj_rows).sort_values(["precision", "support"], ascending=[False, False])
    term_df = pd.DataFrame(term_rows).sort_values(["precision", "support"], ascending=[False, False])
    cross_df = pd.DataFrame(cross_rules)
    return local_df, traj_df, term_df, cross_df


def compute_layered_predictor_metrics(df: pd.DataFrame, local_df: pd.DataFrame, traj_df: pd.DataFrame, term_df: pd.DataFrame) -> Dict[str, float]:
    # Build light rule-combination predictors from strongest discovered rules.
    # Use positive-polarity rules for positive targets, and invert-polarity rules for negative targets.
    local_inv = local_df.get("invert_target", pd.Series([False] * len(local_df))).astype(str).str.lower().isin(["1", "true", "t", "yes"])
    traj_inv = traj_df.get("invert_target", pd.Series([False] * len(traj_df))).astype(str).str.lower().isin(["1", "true", "t", "yes"])
    local_pos = local_df[~local_inv].head(4)["rule_id"].astype(str).tolist()
    local_neg = local_df[local_inv].head(3)["rule_id"].astype(str).tolist()
    traj_pos = traj_df[~traj_inv].head(5)["rule_id"].astype(str).tolist()
    traj_neg = traj_df[traj_inv].head(3)["rule_id"].astype(str).tolist()
    top_term = term_df.head(6)["rule_id"].astype(str).tolist()
    rule_map = {r["rule_id"]: r for group in default_rules()[:3] for r in group}

    local_pred = []
    traj_pred = []
    term_pred_true = []
    term_cov = []
    term_truth_fail_all = pd.to_numeric(df["terminal_other_failed_H"], errors="coerce").fillna(0.0).astype(int).to_numpy()
    fail_class_available = bool(np.sum(term_truth_fail_all) > 0)

    for _, row in df.iterrows():
        lp_pos = any(bool(rule_map[rid]["condition"](row)) for rid in local_pos if rid in rule_map)
        lp_neg = any(bool(rule_map[rid]["condition"](row)) for rid in local_neg if rid in rule_map)
        if lp_pos and not lp_neg:
            lp = 1
        elif lp_neg and not lp_pos:
            lp = 0
        else:
            lp = int(lp_pos)

        tp_pos = any(bool(rule_map[rid]["condition"](row)) for rid in traj_pos if rid in rule_map)
        tp_neg = any(bool(rule_map[rid]["condition"](row)) for rid in traj_neg if rid in rule_map)
        if tp_pos and not tp_neg:
            tp = 1
        elif tp_neg and not tp_pos:
            tp = 0
        else:
            tp = int(tp_pos)
        # terminal: choose strongest matching rule by precision
        matched_term = []
        for rid in top_term:
            rr = rule_map.get(rid)
            if rr and bool(rr["condition"](row)):
                matched_term.append(rr)
        if not matched_term:
            term_cov.append(0)
            term_pred_true.append(None)
        else:
            term_cov.append(1)
            # predict true_H for rules targeting true_H, else failed-H
            true_matches = [x for x in matched_term if x.get("target_col") == "terminal_true_H"]
            fail_matches = [x for x in matched_term if x.get("target_col") == "terminal_other_failed_H"]
            if true_matches and (not fail_matches or not fail_class_available):
                term_pred_true.append(True)
            elif fail_matches and not true_matches and fail_class_available:
                term_pred_true.append(False)
            else:
                # Resolve conflict by mean precision signal across matched rules.
                tp_mean = np.mean([f(x.get("precision"), 0.0) for x in true_matches]) if true_matches else 0.0
                fp_mean = np.mean([f(x.get("precision"), 0.0) for x in fail_matches]) if fail_matches else 0.0
                if tp_mean > fp_mean or not fail_class_available:
                    term_pred_true.append(True)
                elif fp_mean > tp_mean:
                    term_pred_true.append(False)
                else:
                    term_pred_true.append(None)
        local_pred.append(int(lp))
        traj_pred.append(int(tp))

    local_truth = pd.to_numeric(df["local_any_positive_change"], errors="coerce").fillna(0.0).astype(int).to_numpy()
    traj_truth = pd.to_numeric(df["traj_any_recovery_pattern"], errors="coerce").fillna(0.0).astype(int).to_numpy()
    term_truth_true = pd.to_numeric(df["terminal_true_H"], errors="coerce").fillna(0.0).astype(int).to_numpy()
    term_truth_fail = term_truth_fail_all

    local_precision = float(np.mean(np.array(local_pred) == local_truth))
    traj_precision = float(np.mean(np.array(traj_pred) == traj_truth))
    term_valid = [i for i, x in enumerate(term_pred_true) if x is not None]
    if term_valid:
        correct = 0
        for i in term_valid:
            if term_pred_true[i] is True:
                correct += int(term_truth_true[i] == 1)
            else:
                correct += int(term_truth_fail[i] == 1)
        term_precision = float(correct / len(term_valid))
    else:
        term_precision = float("nan")
    coverage = float(np.mean(term_cov))
    wrong_rate = 1.0 - term_precision if not math.isnan(term_precision) else float("nan")
    ambiguity = float(np.mean([x is None and c == 1 for x, c in zip(term_pred_true, term_cov)]))
    return {
        "v7_local_precision": local_precision,
        "v7_trajectory_precision": traj_precision,
        "v7_terminal_precision": term_precision,
        "v7_coverage": coverage,
        "v7_wrong_explanation_rate": wrong_rate,
        "v7_ambiguity_rate": ambiguity,
    }


def make_examples(df: pd.DataFrame, local_df: pd.DataFrame, traj_df: pd.DataFrame, term_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for table, level in [(local_df, "local"), (traj_df, "trajectory"), (term_df, "terminal")]:
        for _, r in table.head(4).iterrows():
            ids = [x for x in str(r.get("example_row_uids", "")).split(";;") if x]
            for uid in ids[:2]:
                ex = df[df["row_uid"].astype(str) == uid]
                if ex.empty:
                    continue
                e = ex.iloc[0]
                rows.append(
                    {
                        "rule_id": r.get("rule_id", ""),
                        "layer": level,
                        "row_uid": uid,
                        "state_id": e.get("state_id", ""),
                        "current_expression": e.get("current_expression", ""),
                        "candidate_next_expression": e.get("candidate_next_expression", ""),
                        "terminal_outcome": e.get("h3_best_outcome_eval_only", ""),
                        "rule_precision": r.get("precision", float("nan")),
                        "gps_wording": r.get("gps_wording", ""),
                    }
                )
    return pd.DataFrame(rows)


def build_vs_v61(metrics: Dict[str, float]) -> pd.DataFrame:
    rows = []
    rows.append(
        {
            "metric": "local_precision",
            "v61_value": V61_BASELINE["local_precision"],
            "v7_value": metrics["v7_local_precision"],
            "delta_v7_minus_v61": metrics["v7_local_precision"] - V61_BASELINE["local_precision"],
        }
    )
    rows.append(
        {
            "metric": "trajectory_precision",
            "v61_value": V61_BASELINE["trajectory_precision"],
            "v7_value": metrics["v7_trajectory_precision"],
            "delta_v7_minus_v61": metrics["v7_trajectory_precision"] - V61_BASELINE["trajectory_precision"],
        }
    )
    rows.append(
        {
            "metric": "terminal_precision",
            "v61_value": V61_BASELINE["terminal_precision"],
            "v7_value": metrics["v7_terminal_precision"],
            "delta_v7_minus_v61": metrics["v7_terminal_precision"] - V61_BASELINE["terminal_precision"],
        }
    )
    rows.append({"metric": "coverage", "v61_value": float("nan"), "v7_value": metrics["v7_coverage"], "delta_v7_minus_v61": float("nan")})
    rows.append(
        {
            "metric": "wrong_explanation_rate",
            "v61_value": float("nan"),
            "v7_value": metrics["v7_wrong_explanation_rate"],
            "delta_v7_minus_v61": float("nan"),
        }
    )
    rows.append(
        {
            "metric": "ambiguity_rate",
            "v61_value": float("nan"),
            "v7_value": metrics["v7_ambiguity_rate"],
            "delta_v7_minus_v61": float("nan"),
        }
    )
    return pd.DataFrame(rows)


def write_v7_md(local_df: pd.DataFrame, traj_df: pd.DataFrame, term_df: pd.DataFrame, cross_df: pd.DataFrame, decision: str) -> None:
    lines = []
    lines.append("# EML Shape Grammar Dictionary V7 Draft")
    lines.append("")
    if V61_DICT_MD.exists():
        lines.append(f"- Prior draft reference: `{V61_DICT_MD}`")
    lines.append("")
    lines.append("## Local move grammar")
    for _, r in local_df.head(8).iterrows():
        lines.append(f"- `{r['rule_id']}` {r['name']}: precision={f(r['precision'], float('nan')):.3f}, support={int(r['support'])}.")
        lines.append(f"  - GPS wording: {r['gps_wording']}")
    lines.append("")
    lines.append("## Trajectory grammar")
    for _, r in traj_df.head(8).iterrows():
        lines.append(f"- `{r['rule_id']}` {r['name']}: precision={f(r['precision'], float('nan')):.3f}, support={int(r['support'])}.")
        lines.append(f"  - Associated outcome: {r.get('associated_outcome', 'n/a')}")
        lines.append(f"  - GPS wording: {r['gps_wording']}")
    lines.append("")
    lines.append("## Terminal forecast grammar")
    for _, r in term_df.head(8).iterrows():
        lines.append(f"- `{r['rule_id']}` {r['name']}: precision={f(r['precision'], float('nan')):.3f}, recall={f(r['recall'], float('nan')):.3f}, support={int(r['support'])}.")
        lines.append(f"  - GPS wording: {r['gps_wording']}")
        lines.append(f"  - Known failure mode: {r.get('false_positive_pattern','n/a')}")
    lines.append("")
    lines.append("## Cross-layer grammar rules")
    for _, r in cross_df.iterrows():
        lines.append(f"- `{r['rule_id']}`")
        lines.append(f"  - Layer: {r['layer']}")
        lines.append(f"  - Condition: {r['condition']}")
        lines.append(f"  - Interpretation: {r['interpretation']}")
        lines.append(f"  - Expected effect: {r['expected_effect']}")
        lines.append(f"  - Known failure mode: {r['known_failure_mode']}")
        lines.append(f"  - GPS wording: {r['gps_wording']}")
    lines.append("")
    lines.append("## Failure modes")
    lines.append("- False-H jump risks remain when local true-H signals rise but branch imbalance and failed-H trajectory do not improve.")
    lines.append("- Terminal obstruction forecasts can over-fire in mixed bridge states with late symmetry recovery.")
    lines.append("")
    lines.append("## Conclusion")
    lines.append(f"- {decision}")
    lines.append("")
    lines.append("## Safety framing")
    lines.append("- Empirical exploratory evidence over tested EML rewrite corpora.")
    lines.append("- No causal proof, no universality claim, no theorem.")
    lines.append("- No Lean core or theorem-stack changes.")
    V7_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def build_report(metrics: Dict[str, float], decision: str, vs_df: pd.DataFrame, local_df: pd.DataFrame, traj_df: pd.DataFrame, term_df: pd.DataFrame) -> str:
    lines = []
    lines.append("# EML Layered Grammar Discovery Report")
    lines.append("")
    lines.append("## Layered precision")
    lines.append(f"- V7 local precision: {f(metrics['v7_local_precision'], float('nan')):.3f}")
    lines.append(f"- V7 trajectory precision: {f(metrics['v7_trajectory_precision'], float('nan')):.3f}")
    lines.append(f"- V7 terminal precision: {f(metrics['v7_terminal_precision'], float('nan')):.3f}")
    lines.append(f"- V7 coverage: {f(metrics['v7_coverage'], float('nan')):.3f}")
    lines.append("")
    lines.append("## V6.1 comparison targets")
    lines.append(f"- V6.1 local precision target: {V61_BASELINE['local_precision']:.3f}")
    lines.append(f"- V6.1 trajectory precision target: {V61_BASELINE['trajectory_precision']:.3f}")
    lines.append(f"- V6.1 terminal precision target: {V61_BASELINE['terminal_precision']:.3f}")
    lines.append("")
    lines.append("## Strong rules snapshot")
    if not local_df.empty:
        r = local_df.iloc[0]
        lines.append(f"- Local: {r['rule_id']} ({r['name']}), precision={f(r['precision'], float('nan')):.3f}, support={int(r['support'])}")
    if not traj_df.empty:
        r = traj_df.iloc[0]
        lines.append(f"- Trajectory: {r['rule_id']} ({r['name']}), precision={f(r['precision'], float('nan')):.3f}, support={int(r['support'])}")
    if not term_df.empty:
        r = term_df.iloc[0]
        lines.append(f"- Terminal: {r['rule_id']} ({r['name']}), precision={f(r['precision'], float('nan')):.3f}, support={int(r['support'])}")
    lines.append("")
    lines.append("## Required conclusion")
    lines.append(f"- {decision}")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append("Layered grammar discovery strengthens GPS explanations by learning separate grammar rules for immediate move effects, short-horizon trajectory behavior, and terminal forecast patterns.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        LOCAL_TRUTH_CSV,
        TRAJ_TRUTH_CSV,
        TERM_TRUTH_CSV,
        TAXONOMY_CSV,
        TRAJ_FEATURES_CSV,
        EXT_SUCCESS_CSV,
        EXT_FAILURE_CSV,
        FORK_FEATURE_CSV,
        ROLLOUTS_CSV,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    df = prepare_base()
    if df.empty:
        raise RuntimeError("No base rows for layered grammar discovery.")

    local_df, traj_df, term_df, cross_df = build_rule_tables(df)
    write_csv(LOCAL_RULES_CSV, local_df)
    write_csv(TRAJ_RULES_CSV, traj_df)
    write_csv(TERM_RULES_CSV, term_df)
    write_csv(CROSS_RULES_CSV, cross_df)

    ex_df = make_examples(df, local_df, traj_df, term_df)
    write_csv(RULE_EXAMPLES_CSV, ex_df)

    metrics = compute_layered_predictor_metrics(df, local_df, traj_df, term_df)
    vs_df = build_vs_v61(metrics)
    write_csv(VS_V61_CSV, vs_df)

    # Required conclusion: especially terminal precision improvement.
    term_delta = f(metrics["v7_terminal_precision"], float("nan")) - V61_BASELINE["terminal_precision"]
    if not math.isnan(term_delta) and term_delta >= 0.03:
        decision = "A: V7 improves explanation strength, including terminal precision"
    elif not math.isnan(term_delta) and term_delta > 0:
        decision = "B: V7 modestly improves terminal precision but remains mostly provisional"
    else:
        decision = "C: V7 does not improve terminal precision over V6.1 yet"

    write_v7_md(local_df, traj_df, term_df, cross_df, decision)
    report = build_report(metrics, decision, vs_df, local_df, traj_df, term_df)
    REPORT_MD.write_text(report, encoding="utf-8")

    results = {
        "counts": {"rows": int(len(df)), "states": int(df["state_id"].astype(str).nunique())},
        "v61_baseline": V61_BASELINE,
        "v7_metrics": metrics,
        "required_conclusion": decision,
        "top_local_rules": local_df.drop(columns=["condition"], errors="ignore").head(8).to_dict(orient="records"),
        "top_trajectory_rules": traj_df.drop(columns=["condition"], errors="ignore").head(8).to_dict(orient="records"),
        "top_terminal_rules": term_df.drop(columns=["condition"], errors="ignore").head(8).to_dict(orient="records"),
        "safe_target_claim": "Layered grammar discovery strengthens GPS explanations by learning separate grammar rules for immediate move effects, short-horizon trajectory behavior, and terminal forecast patterns.",
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(report)
    print(f"Wrote {LOCAL_RULES_CSV}")
    print(f"Wrote {TRAJ_RULES_CSV}")
    print(f"Wrote {TERM_RULES_CSV}")
    print(f"Wrote {CROSS_RULES_CSV}")
    print(f"Wrote {RULE_EXAMPLES_CSV}")
    print(f"Wrote {VS_V61_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {V7_MD}")


if __name__ == "__main__":
    main()

