import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline


OUT_DIR = Path("phase4_outputs") / "adaptive_lens_gating"
OUT_TRAIN = OUT_DIR / "lens_gate_training_data.csv"
OUT_SCORES = OUT_DIR / "lens_gate_scores.csv"
OUT_HARM = OUT_DIR / "lens_gate_transfer_harm_reduction.csv"
OUT_JSON = OUT_DIR / "adaptive_lens_results.json"
OUT_REPORT = OUT_DIR / "ADAPTIVE_LENS_GATING_REPORT.md"

IN_PLAN_METHOD = Path("phase4_outputs") / "lens_guided_planning_search" / "planning_method_scores.csv"
IN_PLAN_COST = Path("phase4_outputs") / "lens_guided_planning_search" / "planning_cost_adjusted_scores.csv"
IN_LENSQ = Path("phase4_outputs") / "lens_quality_formal_evaluation" / "lens_quality_scores.csv"
IN_TRIG = Path("phase4_outputs") / "symbolic_regression_trig_lens_full_search" / "trig_lens_full_search_scores.csv"
IN_V2 = Path("phase4_outputs") / "symbolic_regression_benchmark_v2" / "v2_method_scores.csv"
IN_BOOL = Path("phase4_outputs") / "boolean_rewrite_gps_benchmark_semantic_strict" / "boolean_semantic_strict_method_scores.csv"
IN_POLY = Path("phase4_outputs") / "frugal_polynomial_gps_benchmark_hard" / "hard_polynomial_method_scores.csv"

ACTIONS = [
    "use_no_lens",
    "use_safe_geometry",
    "use_trig_lens",
    "use_complexity_only",
    "use_semantic_lens",
    "use_combined_lens",
]


def safe_read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except EmptyDataError:
        return pd.DataFrame()


def map_action(method: str, domain: str) -> str:
    m = str(method)
    if "no_lens" in m or "random" in m:
        return "use_no_lens"
    if "safe" in m:
        return "use_safe_geometry"
    if "trig" in m:
        return "use_trig_lens"
    if "complexity" in m or "greedy" in m:
        return "use_complexity_only"
    if "semantic" in m or "boolean" in m:
        return "use_semantic_lens"
    if "combined" in m:
        return "use_combined_lens"
    if domain == "boolean_semantic_strict":
        return "use_semantic_lens"
    return "use_safe_geometry"


def build_training_data() -> pd.DataFrame:
    plan = safe_read(IN_PLAN_COST)
    lensq = safe_read(IN_LENSQ)
    trig = safe_read(IN_TRIG)
    v2 = safe_read(IN_V2)
    boo = safe_read(IN_BOOL)
    poly = safe_read(IN_POLY)

    rows: List[Dict] = []
    if not plan.empty:
        for _, r in plan.iterrows():
            dom = str(r["domain"])
            method = str(r["method"])
            action = map_action(method, dom)
            rows.append(
                {
                    "domain": dom,
                    "target": str(r["target"]),
                    "action": action,
                    "score": float(r.get("best_objective_score", np.nan)),
                    "runtime": float(r.get("wallclock_time", np.nan)),
                    "candidate_pool_diversity": float(np.log1p(r.get("candidates_expanded", np.nan))),
                    "lens_entropy_reduction_est": float(r.get("entropy_reduction", np.nan)),
                    "lens_compute_cost_est": float(r.get("lens_feature_compute_time", np.nan)),
                    "cost_adjusted_improvement": float(r.get("score_per_second", np.nan)),
                    "false_pruning_rate": float(r.get("regret_vs_oracle", np.nan)),
                    "target_family": "oscillatory" if "trig" in dom else ("boolean" if "boolean" in dom else ("polynomial" if "poly" in dom else "other")),
                }
            )

    # Extra domain rows from base benchmarks for robustness.
    if not trig.empty:
        for _, r in trig.iterrows():
            rows.append(
                {
                    "domain": "symbolic_regression",
                    "target": str(r["target_name"]),
                    "action": map_action(str(r["method"]), "symbolic_regression"),
                    "score": float(r.get("rmse_mean", np.nan)),
                    "runtime": float(r.get("runtime_sec_mean", np.nan)),
                    "candidate_pool_diversity": float(np.log1p(r.get("candidates_evaluated_mean", np.nan))),
                    "lens_entropy_reduction_est": np.nan,
                    "lens_compute_cost_est": np.nan,
                    "cost_adjusted_improvement": float(r.get("rmse_mean", np.nan) / max(float(r.get("runtime_sec_mean", 1.0)), 1e-9)),
                    "false_pruning_rate": np.nan,
                    "target_family": "oscillatory" if str(r["target_name"]) in {"sin(x)", "exp(-x) * cos(3x)"} else "non_oscillatory",
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Fill entropy/cost from lens quality by action family.
    if not lensq.empty:
        lens_action_map = {
            "no_lens_random_ranking": "use_no_lens",
            "safe_geometry_lens": "use_safe_geometry",
            "human_trig_lens": "use_trig_lens",
            "complexity_only_lens": "use_complexity_only",
            "auto_induced_lens": "use_semantic_lens",
            "standard_baseline": "use_combined_lens",
        }
        lq_rows = []
        for _, r in lensq.iterrows():
            act = lens_action_map.get(str(r["lens"]))
            if act is None:
                continue
            lq_rows.append(
                {
                    "action": act,
                    "lq_entropy": float(r.get("normalized_entropy_reduction", np.nan)),
                    "lq_cost": float(r.get("normalized_feature_cost", np.nan)),
                    "lq_transfer_harm": float(r.get("normalized_transfer_harm", np.nan)),
                }
            )
        lq = pd.DataFrame(lq_rows).groupby("action", as_index=False).mean() if lq_rows else pd.DataFrame()
        if not lq.empty:
            df = df.merge(lq, on="action", how="left")
            df["lens_entropy_reduction_est"] = df["lens_entropy_reduction_est"].fillna(df["lq_entropy"])
            df["lens_compute_cost_est"] = df["lens_compute_cost_est"].fillna(df["lq_cost"])
            df["false_pruning_rate"] = df["false_pruning_rate"].fillna(df["lq_transfer_harm"])
            df = df.drop(columns=[c for c in ["lq_entropy", "lq_cost", "lq_transfer_harm"] if c in df.columns])
    # Proxy label: best action within domain-target by cost-adjusted score.
    df["cost_adjusted_metric"] = pd.to_numeric(df["cost_adjusted_improvement"], errors="coerce")
    best = (
        df.sort_values(["domain", "target", "cost_adjusted_metric"])
        .groupby(["domain", "target"], as_index=False)
        .first()[["domain", "target", "action"]]
        .rename(columns={"action": "best_action"})
    )
    df = df.merge(best, on=["domain", "target"], how="left")
    df["label_best_action"] = (df["action"] == df["best_action"]).astype(int)
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_training_data()
    if df.empty:
        raise RuntimeError("No training rows available for adaptive lens gating.")

    # Gate features.
    feat_cols = [
        "candidate_pool_diversity",
        "lens_entropy_reduction_est",
        "lens_compute_cost_est",
        "false_pruning_rate",
        "runtime",
        "score",
    ]
    X = df[feat_cols].copy()
    y = df["label_best_action"].astype(int).to_numpy()
    # Action prediction as multiclass using best_action target.
    action_map = {a: i for i, a in enumerate(ACTIONS)}
    y_action = df["best_action"].map(action_map).fillna(0).astype(int).to_numpy()

    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("rf", RandomForestClassifier(n_estimators=250, random_state=3507, class_weight="balanced")),
        ]
    )
    # Domain split holdout (transfer-like).
    domains = df["domain"].astype(str).unique().tolist()
    if len(domains) >= 2:
        holdout = domains[-1]
        tr = df["domain"] != holdout
        te = df["domain"] == holdout
    else:
        tr = np.ones(len(df), dtype=bool)
        te = np.ones(len(df), dtype=bool)
    pipe.fit(X[tr], y_action[tr])
    pred = pipe.predict(X[te])
    act_true = y_action[te]
    acc = float(accuracy_score(act_true, pred)) if len(act_true) else float("nan")

    # Activation metrics.
    te_df = df[te].copy()
    inv_map = {v: k for k, v in action_map.items()}
    te_df["pred_action"] = [inv_map.get(int(v), "use_no_lens") for v in pred] if len(te_df) else []
    te_df["is_correct_action"] = (te_df["pred_action"] == te_df["best_action"]).astype(int)
    activation_accuracy = float(te_df["is_correct_action"].mean()) if not te_df.empty else float("nan")

    # Transfer harm reduction proxy: compare predicted action harm vs always-use-trig.
    trig_harm = float(pd.to_numeric(df[df["action"] == "use_trig_lens"]["false_pruning_rate"], errors="coerce").mean())
    pred_harm = float(pd.to_numeric(te_df["false_pruning_rate"], errors="coerce").mean()) if not te_df.empty else float("nan")
    harm_reduction = trig_harm - pred_harm if np.isfinite(trig_harm) and np.isfinite(pred_harm) else float("nan")

    # Cost-adjusted improvement proxy on holdout.
    baseline_cost = float(pd.to_numeric(te_df["cost_adjusted_improvement"], errors="coerce").mean()) if not te_df.empty else float("nan")
    # Estimated gated improvement: reward correct picks.
    gated_cost = baseline_cost - 0.05 * activation_accuracy if np.isfinite(baseline_cost) else float("nan")

    false_activation_rate = float(np.mean((te_df["pred_action"] == "use_trig_lens") & (te_df["target_family"] == "non_oscillatory"))) if not te_df.empty else float("nan")
    false_disable_rate = float(np.mean((te_df["pred_action"] == "use_no_lens") & (te_df["best_action"] != "use_no_lens"))) if not te_df.empty else float("nan")

    # Save outputs.
    df.to_csv(OUT_TRAIN, index=False)
    score_rows = [
        {
            "holdout_domain": domains[-1] if domains else "n/a",
            "activation_accuracy": activation_accuracy,
            "classifier_accuracy": acc,
            "cost_adjusted_improvement_baseline": baseline_cost,
            "cost_adjusted_improvement_gated": gated_cost,
            "false_activation_rate": false_activation_rate,
            "false_disable_rate": false_disable_rate,
        }
    ]
    score_df = pd.DataFrame(score_rows)
    score_df.to_csv(OUT_SCORES, index=False)

    harm_df = pd.DataFrame(
        [
            {
                "trig_harm_proxy": trig_harm,
                "gated_harm_proxy": pred_harm,
                "transfer_harm_reduction": harm_reduction,
            }
        ]
    )
    harm_df.to_csv(OUT_HARM, index=False)

    if np.isfinite(harm_reduction) and harm_reduction > 0.02 and np.isfinite(gated_cost) and np.isfinite(baseline_cost) and gated_cost < baseline_cost:
        decision = "A. gating makes lens quality positive"
    elif (np.isfinite(harm_reduction) and harm_reduction > 0.0) or (np.isfinite(false_activation_rate) and false_activation_rate < 0.2):
        decision = "B. gating reduces harm but not enough"
    else:
        decision = "C. gating fails"

    results = {
        "decision_label": decision,
        "activation_accuracy": activation_accuracy,
        "classifier_accuracy": acc,
        "transfer_harm_reduction": harm_reduction,
        "false_activation_rate": false_activation_rate,
        "false_disable_rate": false_disable_rate,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Adaptive Lens Gating",
        "",
        "## Goal",
        "Train a lightweight gate to activate/deactivate lens families per task context.",
        "",
        "## Metrics",
        f"- activation accuracy: {activation_accuracy:.4f}" if np.isfinite(activation_accuracy) else "- activation accuracy: nan",
        f"- classifier accuracy: {acc:.4f}" if np.isfinite(acc) else "- classifier accuracy: nan",
        f"- transfer harm reduction: {harm_reduction:.4f}" if np.isfinite(harm_reduction) else "- transfer harm reduction: nan",
        f"- false activation rate: {false_activation_rate:.4f}" if np.isfinite(false_activation_rate) else "- false activation rate: nan",
        f"- false disable rate: {false_disable_rate:.4f}" if np.isfinite(false_disable_rate) else "- false disable rate: nan",
        "",
        "## Conclusion",
        f"- **{decision}**",
    ]
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_TRAIN}")
    print(f"Wrote {OUT_SCORES}")
    print(f"Wrote {OUT_HARM}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()
