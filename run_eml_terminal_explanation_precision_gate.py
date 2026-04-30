import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


IN_AUDIT_DIR = Path("phase3_outputs") / "explanation_target_audit"
IN_V61_DIR = Path("phase3_outputs") / "v6_explanation_error_refinement"
IN_LAYERED_DIR = Path("phase3_outputs") / "layered_grammar_discovery"
IN_EXT_DIR = Path("phase3_outputs") / "external_fork_lookahead_validation"

PREC_BY_LEVEL_CSV = IN_AUDIT_DIR / "explanation_precision_by_target_level.csv"
V61_ASSIGN_CSV = IN_V61_DIR / "v61_explanation_assignments.csv"
LAYERED_VS_V61_CSV = IN_LAYERED_DIR / "layered_vs_v61_comparison.csv"
TERM_RULES_CSV = IN_LAYERED_DIR / "terminal_forecast_grammar_rules.csv"
EXT_SUCCESS_CSV = IN_EXT_DIR / "external_fork_success_cases.csv"
EXT_FAILURE_CSV = IN_EXT_DIR / "external_fork_failure_cases.csv"

OUT_DIR = Path("phase3_outputs") / "terminal_explanation_precision_gate"
GATE_FEATURES_CSV = OUT_DIR / "terminal_explanation_gate_features.csv"
GATE_SCORES_CSV = OUT_DIR / "terminal_explanation_gate_scores.csv"
PC_CURVE_CSV = OUT_DIR / "precision_coverage_curve.csv"
COMPARE_CSV = OUT_DIR / "gated_vs_ungated_explanation_comparison.csv"
EXAMPLES_CSV = OUT_DIR / "gated_terminal_explanation_examples.csv"
RESULTS_JSON = OUT_DIR / "terminal_explanation_precision_gate_results.json"
REPORT_MD = OUT_DIR / "EML_TERMINAL_EXPLANATION_PRECISION_GATE_REPORT.md"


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


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def prepare_features() -> pd.DataFrame:
    d = read_csv(V61_ASSIGN_CSV)
    if d.empty:
        return d
    # Keep held-out external rows only.
    d = d[d["corpus_split"].astype(str).isin(["external01", "external02"])].copy()
    if d.empty:
        return d

    # Ensure numeric columns.
    for c in [
        "v61_top_confidence",
        "label_true_h",
        "label_failed_h",
        "true_h_t1",
        "true_h_t2",
        "true_h_t3",
        "failed_h_t1",
        "failed_h_t2",
        "failed_h_t3",
        "visibility_t1",
        "visibility_t2",
        "visibility_t3",
        "denominator_log_obstruction_t1",
        "denominator_log_obstruction_t2",
        "denominator_log_obstruction_t3",
        "branch_imbalance_t1",
        "branch_imbalance_t2",
        "branch_imbalance_t3",
        "score_lookahead_3_step_model",
        "score_graph_context_model",
        "score_current_gps",
        "h3_lookahead_gain",
    ]:
        if c not in d.columns:
            d[c] = 0.0
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)

    d["v61_pred_true_h"] = (d["v61_top_predicted_outcome"].astype(str) == "true_H").astype(int)
    d["v61_pred_failed_h"] = (d["v61_top_predicted_outcome"].astype(str) == "Other_failed_H").astype(int)
    d["v61_pred_has_terminal"] = ((d["v61_pred_true_h"] + d["v61_pred_failed_h"]) > 0).astype(int)

    d["terminal_expl_correct"] = np.where(
        d["v61_pred_true_h"] == 1,
        d["label_true_h"],
        np.where(d["v61_pred_failed_h"] == 1, d["label_failed_h"], np.nan),
    )
    d["terminal_expl_correct"] = pd.to_numeric(d["terminal_expl_correct"], errors="coerce")

    d["visibility_trajectory_strength"] = d["visibility_t3"] - d["visibility_t1"]
    d["failed_h_risk_trajectory_strength"] = d["failed_h_t1"] - d["failed_h_t3"]
    d["obstruction_persistence"] = d["denominator_log_obstruction_t3"] - d["denominator_log_obstruction_t1"]
    d["branch_imbalance_persistence"] = d["branch_imbalance_t3"] - d["branch_imbalance_t1"]
    d["true_h_trajectory_strength"] = d["true_h_t3"] - d["true_h_t1"]
    d["lookahead_model_margin"] = d["score_lookahead_3_step_model"] - d["score_current_gps"]
    d["graph_context_margin"] = d["score_graph_context_model"] - d["score_lookahead_3_step_model"]

    # agreement between local/trajectory/terminal signals
    positive_local = (
        (d["visibility_trajectory_strength"] > 0.05)
        | (d["failed_h_risk_trajectory_strength"] > 0.03)
        | (d["obstruction_persistence"] < -0.03)
    ).astype(int)
    negative_local = (
        (d["obstruction_persistence"] > 0.03)
        | (d["branch_imbalance_persistence"] > 0.03)
        | (d["failed_h_risk_trajectory_strength"] < -0.02)
    ).astype(int)
    d["signal_agreement"] = np.where(
        d["v61_pred_true_h"] == 1,
        positive_local,
        np.where(d["v61_pred_failed_h"] == 1, negative_local, 0),
    )

    # external calibration confidence from training split (external01) by top explanation class.
    train_ref = d[(d["corpus_split"] == "external01") & (d["v61_pred_has_terminal"] == 1)].copy()
    if train_ref.empty:
        class_prec = {}
    else:
        class_prec = (
            train_ref.groupby("v61_top_explanation")["terminal_expl_correct"]
            .mean()
            .fillna(0.0)
            .to_dict()
        )
    d["external_calibration_confidence"] = d["v61_top_explanation"].astype(str).map(class_prec).fillna(0.5)
    return d


def model_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    cols = [
        "v61_top_confidence",
        "true_h_t3",
        "failed_h_t3",
        "visibility_trajectory_strength",
        "failed_h_risk_trajectory_strength",
        "obstruction_persistence",
        "branch_imbalance_persistence",
        "signal_agreement",
        "lookahead_model_margin",
        "graph_context_margin",
        "external_calibration_confidence",
    ]
    x = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.to_numeric(df["terminal_expl_correct"], errors="coerce").fillna(0.0).astype(int).to_numpy()
    return x, y


def fit_models(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    x_train, y_train = model_features(train)
    x_test, _ = model_features(test)

    out = pd.DataFrame({"row_uid": test["row_uid"].astype(str).tolist()})

    # threshold gate score (handcrafted confidence aggregation)
    th_score = (
        0.28 * train["v61_top_confidence"].mean()
    )  # constant component from train mean
    out["score_threshold_gate"] = (
        0.24 * pd.to_numeric(test["v61_top_confidence"], errors="coerce").fillna(0.0)
        + 0.16 * pd.to_numeric(test["true_h_t3"], errors="coerce").fillna(0.0)
        + 0.14 * (1.0 - pd.to_numeric(test["failed_h_t3"], errors="coerce").fillna(0.0))
        + 0.10 * sigmoid_arr(4.0 * pd.to_numeric(test["visibility_trajectory_strength"], errors="coerce").fillna(0.0).to_numpy())
        + 0.10 * sigmoid_arr(4.0 * pd.to_numeric(test["failed_h_risk_trajectory_strength"], errors="coerce").fillna(0.0).to_numpy())
        + 0.08 * sigmoid_arr(-4.0 * pd.to_numeric(test["obstruction_persistence"], errors="coerce").fillna(0.0).to_numpy())
        + 0.06 * pd.to_numeric(test["signal_agreement"], errors="coerce").fillna(0.0)
        + 0.06 * sigmoid_arr(3.0 * pd.to_numeric(test["lookahead_model_margin"], errors="coerce").fillna(0.0).to_numpy())
        + 0.06 * sigmoid_arr(3.0 * pd.to_numeric(test["graph_context_margin"], errors="coerce").fillna(0.0).to_numpy())
        + 0.04 * pd.to_numeric(test["external_calibration_confidence"], errors="coerce").fillna(0.0)
        + float(th_score)
    ) / 2.0

    # agreement gate score
    out["score_agreement_gate"] = (
        0.65 * pd.to_numeric(test["signal_agreement"], errors="coerce").fillna(0.0)
        + 0.35 * pd.to_numeric(test["v61_top_confidence"], errors="coerce").fillna(0.0)
    )

    # logistic and calibrated logistic and tree models
    if len(np.unique(y_train)) >= 2:
        logit = LogisticRegression(max_iter=500, random_state=2081)
        logit.fit(x_train, y_train)
        out["score_logistic_gate"] = logit.predict_proba(x_test)[:, 1]

        cal = CalibratedClassifierCV(
            estimator=LogisticRegression(max_iter=500, random_state=2082),
            method="sigmoid",
            cv=3,
        )
        cal.fit(x_train, y_train)
        out["score_calibrated_gate"] = cal.predict_proba(x_test)[:, 1]

        rf = RandomForestClassifier(
            n_estimators=300,
            random_state=2083,
            class_weight="balanced_subsample",
            min_samples_leaf=3,
        )
        rf.fit(x_train, y_train)
        out["score_random_forest_gate"] = rf.predict_proba(x_test)[:, 1]

        gb = GradientBoostingClassifier(random_state=2084)
        gb.fit(x_train, y_train)
        out["score_gradient_boosting_gate"] = gb.predict_proba(x_test)[:, 1]
    else:
        fallback = pd.to_numeric(test["v61_top_confidence"], errors="coerce").fillna(0.0).to_numpy()
        out["score_logistic_gate"] = fallback
        out["score_calibrated_gate"] = fallback
        out["score_random_forest_gate"] = fallback
        out["score_gradient_boosting_gate"] = fallback
    return out


def eval_at_coverage(df: pd.DataFrame, score_col: str, coverage_target: float) -> Dict[str, float]:
    if df.empty:
        return {"precision": float("nan"), "coverage": float("nan"), "wrong_rate": float("nan"), "abstention_rate": float("nan"), "threshold": float("nan")}
    d = df.sort_values(score_col, ascending=False).copy()
    n = len(d)
    k = max(1, int(round(coverage_target * n)))
    sel = d.head(k)
    precision = float(pd.to_numeric(sel["terminal_expl_correct"], errors="coerce").fillna(0.0).mean())
    coverage = float(k / n)
    return {
        "precision": precision,
        "coverage": coverage,
        "wrong_rate": 1.0 - precision,
        "abstention_rate": 1.0 - coverage,
        "threshold": float(pd.to_numeric(sel[score_col], errors="coerce").fillna(0.0).min()),
    }


def coverage_at_precision(df: pd.DataFrame, score_col: str, precision_target: float) -> float:
    if df.empty:
        return float("nan")
    d = df.sort_values(score_col, ascending=False).copy()
    y = pd.to_numeric(d["terminal_expl_correct"], errors="coerce").fillna(0.0).to_numpy()
    best_cov = 0.0
    for k in range(1, len(d) + 1):
        p = float(np.mean(y[:k]))
        c = float(k / len(d))
        if p >= precision_target and c > best_cov:
            best_cov = c
    return best_cov


def build_curves(df: pd.DataFrame, model_cols: List[str]) -> pd.DataFrame:
    rows = []
    for m in model_cols:
        d = df.sort_values(m, ascending=False).copy()
        y = pd.to_numeric(d["terminal_expl_correct"], errors="coerce").fillna(0.0).to_numpy()
        s = pd.to_numeric(d[m], errors="coerce").fillna(0.0).to_numpy()
        for q in np.linspace(0.02, 1.0, 50):
            k = max(1, int(round(q * len(d))))
            yk = y[:k]
            rows.append(
                {
                    "model": m,
                    "threshold": float(s[k - 1]),
                    "coverage": float(k / len(d)),
                    "precision": float(np.mean(yk)),
                    "wrong_explanation_rate": float(1.0 - np.mean(yk)),
                    "abstention_rate": float(1.0 - (k / len(d))),
                }
            )
    return pd.DataFrame(rows)


def compare_models(all_rows: pd.DataFrame, gate_scores: pd.DataFrame, layered_vs_v61: pd.DataFrame) -> pd.DataFrame:
    d = all_rows.merge(gate_scores, on="row_uid", how="left")
    d = d[d["v61_pred_has_terminal"] == 1].copy()
    model_map = {
        "V6.1 + terminal gate": "score_threshold_gate",
        "V6.1 + agreement gate": "score_agreement_gate",
        "V6.1 + calibrated gate": "score_calibrated_gate",
    }
    rows = []

    # Ungated V6.1 baseline
    if not d.empty:
        p0 = float(pd.to_numeric(d["terminal_expl_correct"], errors="coerce").fillna(0.0).mean())
        c0 = float(len(d) / len(all_rows))
        rows.append(
            {
                "model": "V6.1 ungated",
                "precision": p0,
                "coverage": c0,
                "wrong_explanation_rate": 1.0 - p0,
                "abstention_rate": 1.0 - c0,
                "coverage_at_precision_0_70": float(c0 if p0 >= 0.70 else 0.0),
                "coverage_at_precision_0_80": float(c0 if p0 >= 0.80 else 0.0),
                "precision_at_25_coverage": float("nan"),
                "precision_at_50_coverage": float("nan"),
                "precision_at_75_coverage": float("nan"),
                "precision_at_100_coverage": p0,
            }
        )

    # V7 ungated baseline from layered comparison artifact
    v7p = layered_vs_v61[layered_vs_v61["metric"] == "terminal_precision"]
    v7c = layered_vs_v61[layered_vs_v61["metric"] == "coverage"]
    if not v7p.empty:
        p = float(v7p.iloc[0]["v7_value"])
        c = float(v7c.iloc[0]["v7_value"]) if not v7c.empty else float("nan")
        rows.append(
            {
                "model": "V7 ungated",
                "precision": p,
                "coverage": c,
                "wrong_explanation_rate": 1.0 - p if not math.isnan(p) else float("nan"),
                "abstention_rate": 1.0 - c if not math.isnan(c) else float("nan"),
                "coverage_at_precision_0_70": float(c if (not math.isnan(p) and p >= 0.70) else 0.0),
                "coverage_at_precision_0_80": float(c if (not math.isnan(p) and p >= 0.80) else 0.0),
                "precision_at_25_coverage": float("nan"),
                "precision_at_50_coverage": float("nan"),
                "precision_at_75_coverage": float("nan"),
                "precision_at_100_coverage": p,
            }
        )

    for name, col in model_map.items():
        if col not in d.columns:
            continue
        c25 = eval_at_coverage(d, col, 0.25)
        c50 = eval_at_coverage(d, col, 0.50)
        c75 = eval_at_coverage(d, col, 0.75)
        c100 = eval_at_coverage(d, col, 1.00)
        rows.append(
            {
                "model": name,
                "precision": c100["precision"],
                "coverage": c100["coverage"] * (len(d) / len(all_rows)),
                "wrong_explanation_rate": c100["wrong_rate"],
                "abstention_rate": 1.0 - (c100["coverage"] * (len(d) / len(all_rows))),
                "coverage_at_precision_0_70": coverage_at_precision(d, col, 0.70) * (len(d) / len(all_rows)),
                "coverage_at_precision_0_80": coverage_at_precision(d, col, 0.80) * (len(d) / len(all_rows)),
                "precision_at_25_coverage": c25["precision"],
                "precision_at_50_coverage": c50["precision"],
                "precision_at_75_coverage": c75["precision"],
                "precision_at_100_coverage": c100["precision"],
            }
        )
    return pd.DataFrame(rows)


def build_examples(d_eval: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    d = d_eval.merge(scores, on="row_uid", how="left")
    d = d[d["v61_pred_has_terminal"] == 1].copy()
    if d.empty:
        return pd.DataFrame()
    # choose calibrated gate threshold for top ~50% eligible
    col = "score_calibrated_gate" if "score_calibrated_gate" in d.columns else "score_threshold_gate"
    d = d.sort_values(col, ascending=False).reset_index(drop=True)
    k = max(1, int(0.5 * len(d)))
    thr = float(pd.to_numeric(d.iloc[k - 1][col], errors="coerce"))
    d["gate_pass"] = (pd.to_numeric(d[col], errors="coerce").fillna(0.0) >= thr).astype(int)
    out_rows = []
    for _, r in pd.concat([d[d["gate_pass"] == 1].head(15), d[d["gate_pass"] == 0].head(15)], ignore_index=True).iterrows():
        if r["gate_pass"] == 1:
            wording = "This trajectory pattern is associated with true_H completion / terminal obstruction."
        else:
            wording = "Local and trajectory effects are available, but terminal implication is uncertain."
        out_rows.append(
            {
                "row_uid": r["row_uid"],
                "state_id": r.get("state_id", ""),
                "chain_id": r.get("chain_id", ""),
                "corpus_split": r.get("corpus_split", ""),
                "v61_top_explanation": r.get("v61_top_explanation", ""),
                "v61_top_predicted_outcome": r.get("v61_top_predicted_outcome", ""),
                "terminal_expl_correct": f(r.get("terminal_expl_correct"), 0.0),
                "gate_model": col,
                "gate_score": f(r.get(col), 0.0),
                "gate_pass": int(r["gate_pass"]),
                "wording_if_used": wording,
            }
        )
    return pd.DataFrame(out_rows)


def build_report(comp: pd.DataFrame, conclusion: str) -> str:
    def metric(model: str, col: str) -> str:
        d = comp[comp["model"] == model]
        if d.empty:
            return "n/a"
        v = float(d.iloc[0][col])
        if math.isnan(v):
            return "n/a"
        return f"{v:.3f}"

    lines = []
    lines.append("# EML Terminal Explanation Precision Gate Report")
    lines.append("")
    lines.append("## Precision/coverage snapshot")
    for m in ["V6.1 ungated", "V7 ungated", "V6.1 + terminal gate", "V6.1 + agreement gate", "V6.1 + calibrated gate"]:
        if m not in comp["model"].astype(str).tolist():
            continue
        lines.append(
            f"- {m}: precision={metric(m,'precision')}, coverage={metric(m,'coverage')}, wrong={metric(m,'wrong_explanation_rate')}, abstention={metric(m,'abstention_rate')}."
        )
    lines.append("")
    lines.append("## Coverage at high precision")
    for m in ["V6.1 + terminal gate", "V6.1 + agreement gate", "V6.1 + calibrated gate"]:
        if m not in comp["model"].astype(str).tolist():
            continue
        lines.append(
            f"- {m}: coverage@precision>=0.70={metric(m,'coverage_at_precision_0_70')}, coverage@precision>=0.80={metric(m,'coverage_at_precision_0_80')}."
        )
    lines.append("")
    lines.append("## Required conclusion")
    lines.append(f"- {conclusion}")
    lines.append("")
    lines.append("## Safe target claim")
    lines.append(
        "Terminal explanations are less reliable than local and trajectory explanations. A precision-gated V6.1 explanation layer tests whether the GPS can provide strong terminal explanations selectively while abstaining when terminal implications are uncertain."
    )
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        PREC_BY_LEVEL_CSV,
        V61_ASSIGN_CSV,
        LAYERED_VS_V61_CSV,
        TERM_RULES_CSV,
        EXT_SUCCESS_CSV,
        EXT_FAILURE_CSV,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    d = prepare_features()
    if d.empty:
        raise RuntimeError("No rows available for terminal explanation gate.")
    write_csv(GATE_FEATURES_CSV, d)

    eligible = d[d["v61_pred_has_terminal"] == 1].copy()
    if eligible.empty:
        raise RuntimeError("No V6.1 terminal predictions available to gate.")

    train = eligible[eligible["corpus_split"].astype(str) == "external01"].copy()
    test = eligible[eligible["corpus_split"].astype(str) == "external02"].copy()
    if train.empty or test.empty:
        # fallback split
        idx = np.arange(len(eligible))
        np.random.seed(2080)
        np.random.shuffle(idx)
        cut = max(1, int(0.6 * len(idx)))
        train = eligible.iloc[idx[:cut]].copy()
        test = eligible.iloc[idx[cut:]].copy()

    score_test = fit_models(train, test)
    # Also score train for full curve on all eligible rows
    score_train = fit_models(train, train)
    gate_scores = pd.concat([score_train, score_test], ignore_index=True).drop_duplicates(subset=["row_uid"], keep="last")
    write_csv(GATE_SCORES_CSV, gate_scores)

    eval_df = eligible.merge(gate_scores, on="row_uid", how="left")
    model_cols = [
        "score_threshold_gate",
        "score_agreement_gate",
        "score_logistic_gate",
        "score_calibrated_gate",
        "score_random_forest_gate",
        "score_gradient_boosting_gate",
    ]
    model_cols = [c for c in model_cols if c in eval_df.columns]
    curve_df = build_curves(eval_df, model_cols)
    write_csv(PC_CURVE_CSV, curve_df)

    layered_vs_v61 = read_csv(LAYERED_VS_V61_CSV)
    comp_df = compare_models(d, gate_scores, layered_vs_v61)
    write_csv(COMPARE_CSV, comp_df)

    ex_df = build_examples(d, gate_scores)
    write_csv(EXAMPLES_CSV, ex_df)

    # Required conclusion: should gated V6.1 replace ungated?
    ung = comp_df[comp_df["model"] == "V6.1 ungated"]
    cal = comp_df[comp_df["model"] == "V6.1 + calibrated gate"]
    if not ung.empty and not cal.empty:
        p_ung = float(ung.iloc[0]["precision"])
        p_cal = float(cal.iloc[0]["precision_at_50_coverage"])
        c70 = float(cal.iloc[0]["coverage_at_precision_0_70"])
        if p_cal >= p_ung + 0.08 and c70 >= 0.20:
            decision = "A: gated V6.1 should replace ungated V6.1 for terminal explanations"
        elif p_cal > p_ung and c70 > 0.10:
            decision = "B: gated V6.1 should be default for high-confidence terminal explanations, with fallback to uncertain wording"
        else:
            decision = "C: gating helps selectively but not enough to fully replace ungated V6.1 yet"
    else:
        decision = "D: inconclusive due to support"

    report = build_report(comp_df, decision)
    REPORT_MD.write_text(report, encoding="utf-8")

    results = {
        "counts": {"rows_total": int(len(d)), "rows_with_terminal_prediction": int(len(eligible))},
        "comparison": comp_df.to_dict(orient="records"),
        "required_conclusion": decision,
        "safe_target_claim": "Terminal explanations are less reliable than local and trajectory explanations. A precision-gated V6.1 explanation layer tests whether the GPS can provide strong terminal explanations selectively while abstaining when terminal implications are uncertain.",
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(report)
    print(f"Wrote {GATE_FEATURES_CSV}")
    print(f"Wrote {GATE_SCORES_CSV}")
    print(f"Wrote {PC_CURVE_CSV}")
    print(f"Wrote {COMPARE_CSV}")
    print(f"Wrote {EXAMPLES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

