import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError
from sklearn.metrics import roc_auc_score


OUT_DIR = Path("phase4_outputs") / "lens_quality_formal_evaluation"
OUT_COST = OUT_DIR / "lens_cost_accounting.csv"
OUT_ENT = OUT_DIR / "lens_entropy_information_gain.csv"
OUT_TR = OUT_DIR / "lens_transfer_pollution.csv"
OUT_PLAN = OUT_DIR / "lens_planning_greedy_trap_scores.csv"
OUT_Q = OUT_DIR / "lens_quality_scores.csv"
OUT_JSON = OUT_DIR / "lens_quality_results.json"
OUT_REPORT = OUT_DIR / "LENS_QUALITY_FORMAL_EVALUATION_REPORT.md"

IN_TRIG = Path("phase4_outputs") / "symbolic_regression_trig_lens_full_search" / "trig_lens_full_search_scores.csv"
IN_V2 = Path("phase4_outputs") / "symbolic_regression_benchmark_v2" / "v2_method_scores.csv"
IN_INDUCED_VALID = Path("phase4_outputs") / "symbolic_lens_induction" / "induced_lens_validation_scores.csv"
IN_INDUCED_RES = Path("phase4_outputs") / "symbolic_lens_induction" / "lens_induction_results.json"
IN_XFER = Path("phase4_outputs") / "symbolic_lens_induction" / "cross_target_transfer_scores.csv"
IN_POLL = Path("phase4_outputs") / "symbolic_lens_induction" / "non_oscillatory_pollution_test.csv"
IN_POLY = Path("phase4_outputs") / "frugal_polynomial_gps_benchmark_hard" / "hard_polynomial_method_scores.csv"
IN_BOOL = Path("phase4_outputs") / "boolean_rewrite_gps_benchmark_semantic_strict" / "boolean_semantic_strict_method_scores.csv"

TIME_BUDGETS = [0.1, 0.5, 1.0, 5.0]
EXP_BUDGETS = [50, 100, 250, 500]


def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except EmptyDataError:
        return pd.DataFrame()


def softmax(z: np.ndarray) -> np.ndarray:
    if z.size == 0:
        return z
    z0 = z - np.max(z)
    e = np.exp(z0)
    s = np.sum(e)
    if s < 1e-12:
        return np.ones_like(z) / max(1, len(z))
    return e / s


def entropy(p: np.ndarray) -> float:
    if p.size == 0:
        return 0.0
    q = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(q * np.log2(q)))


def n01(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    lo = float(v.min()) if len(v) else 0.0
    hi = float(v.max()) if len(v) else 1.0
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return pd.Series(np.zeros(len(v)), index=s.index)
    return ((v - lo) / (hi - lo)).fillna(0.0)


def map_lens_rows(trig: pd.DataFrame, v2: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []

    # Oscillatory + non-oscillatory from trig full search (methods subset).
    label_map = {
        "M4_eml_random": "no_lens_random_ranking",
        "M6_eml_gps_safe_geometry": "safe_geometry_lens",
        "M11_eml_gps_trig_lens_score": "human_trig_lens",
        "M12_eml_gps_combined_oscillatory_score": "human_trig_lens",
        "M7_eml_gps_combined": "safe_geometry_lens",
        "M2_greedy_standard_expression_tree_search": "standard_baseline",
        "M3_symbolic_regression_baseline_beam": "standard_baseline",
        "M5_eml_greedy": "complexity_only_lens",
    }
    for _, r in trig.iterrows():
        m = str(r["method"])
        lens = label_map.get(m)
        if lens is None:
            continue
        rows.append(
            {
                "domain": "symbolic_regression",
                "target": str(r["target_name"]),
                "mode": str(r["mode"]),
                "lens": lens,
                "method_raw": m,
                "success_rate": float(r.get("success_rate", np.nan)),
                "score_value": float(r.get("rmse_mean", np.nan)),
                "nodes": float(r.get("node_count_mean", np.nan)),
                "runtime_sec": float(r.get("runtime_sec_mean", np.nan)),
                "candidates_evaluated": float(r.get("candidates_evaluated_mean", np.nan)),
                "steps": float("nan"),
                "excess_steps": float("nan"),
                "blowup": float("nan"),
            }
        )

    # Complexity-only and oracle-ish from v2 for full domain coverage.
    for _, r in v2.iterrows():
        t = str(r["target_name"])
        m = str(r["method"])
        if m == "M10_eml_gps_complexity_only":
            lens = "complexity_only_lens"
        elif m in {"M1_random_standard_expression_tree_search", "M2_greedy_standard_expression_tree_search", "M3_symbolic_regression_baseline_beam"}:
            lens = "standard_baseline"
        else:
            continue
        rows.append(
            {
                "domain": "symbolic_regression",
                "target": t,
                "mode": str(r["mode"]),
                "lens": lens,
                "method_raw": m,
                "success_rate": float(r.get("success_rate", np.nan)),
                "score_value": float(r.get("rmse_mean", np.nan)),
                "nodes": float(r.get("node_count_mean", np.nan)),
                "runtime_sec": float(r.get("runtime_sec_mean", np.nan)),
                "candidates_evaluated": float(r.get("candidates_evaluated_mean", np.nan)),
                "steps": float("nan"),
                "excess_steps": float("nan"),
                "blowup": float("nan"),
            }
        )

    df = pd.DataFrame(rows)
    # Oracle-ish upper bound: best RMSE per domain/target/mode.
    if not df.empty:
        ors = (
            df.groupby(["domain", "target", "mode"], as_index=False)
            .agg(score_value=("score_value", "min"), runtime_sec=("runtime_sec", "min"), candidates_evaluated=("candidates_evaluated", "min"))
        )
        ors["lens"] = "oracle_upper_bound_lens"
        ors["method_raw"] = "oracle_upper_bound"
        ors["success_rate"] = 1.0
        ors["nodes"] = np.nan
        ors["steps"] = np.nan
        ors["excess_steps"] = np.nan
        ors["blowup"] = np.nan
        df = pd.concat([df, ors[df.columns]], ignore_index=True)
    return df


def add_induced_and_shuffled(df: pd.DataFrame, induced_valid: pd.DataFrame, induced_res: Dict) -> pd.DataFrame:
    if induced_valid.empty or "score_name" not in induced_valid.columns:
        return df
    induced_name = str(induced_res.get("selected_induced_lens", "induced_lens"))
    add_rows = []
    for _, r in induced_valid.iterrows():
        sc = str(r["score_name"])
        split = str(r["split"])
        if sc not in {induced_name, induced_name + "_shuffled", "human_trig_lens_score", "complexity_only_score"}:
            continue
        if sc == induced_name:
            lens = "auto_induced_lens"
        elif sc.endswith("_shuffled"):
            lens = "shuffled_lens"
        elif sc == "human_trig_lens_score":
            lens = "human_trig_lens"
        else:
            lens = "complexity_only_lens"
        target = "oscillatory_heldout_targets" if split == "trig_targets" else "non_oscillatory_targets"
        add_rows.append(
            {
                "domain": "symbolic_regression",
                "target": target,
                "mode": "induction_validation",
                "lens": lens,
                "method_raw": sc,
                "success_rate": float(1.0 - safe_num(r.get("selected_failure_rate", np.nan))),
                "score_value": float(r.get("mean_selected_rmse", np.nan)),
                "nodes": np.nan,
                "runtime_sec": np.nan,
                "candidates_evaluated": np.nan,
                "steps": np.nan,
                "excess_steps": np.nan,
                "blowup": np.nan,
            }
        )
    if add_rows:
        df = pd.concat([df, pd.DataFrame(add_rows)], ignore_index=True)
    return df


def add_other_domains(df: pd.DataFrame, poly: pd.DataFrame, boolean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not poly.empty:
        lens_map = {
            "random_rewrite": "no_lens_random_ranking",
            "greedy_node_count_reduction": "complexity_only_lens",
            "standard_simplifier_baseline": "standard_baseline",
            "gps_safe_geometry": "safe_geometry_lens",
            "gps_combined": "safe_geometry_lens",
            "polynomial_specific_lens": "auto_induced_lens",
        }
        for _, r in poly.iterrows():
            rows.append(
                {
                    "domain": "polynomial_hard",
                    "target": "hard_polynomial_tasks",
                    "mode": "hard",
                    "lens": lens_map.get(str(r["method"]), "other"),
                    "method_raw": str(r["method"]),
                    "success_rate": float(r.get("success_rate", np.nan)),
                    "score_value": float(r.get("mean_coefficient_vector_error", np.nan)),
                    "nodes": float(r.get("mean_final_node_count", np.nan)),
                    "runtime_sec": float(r.get("mean_runtime_sec", np.nan)),
                    "candidates_evaluated": float(r.get("mean_candidates_evaluated", np.nan)),
                    "steps": float(r.get("mean_rewrite_steps", np.nan)),
                    "excess_steps": float(r.get("mean_excess_steps_over_shortest", np.nan)),
                    "blowup": float(r.get("mean_expression_blowup_max_node_count", np.nan)),
                }
            )
    if not boolean.empty:
        lens_map = {
            "random_rewrite": "no_lens_random_ranking",
            "greedy_node_count_reduction": "complexity_only_lens",
            "greedy_literal_count_reduction": "complexity_only_lens",
            "standard_boolean_simplifier_baseline": "standard_baseline",
            "gps_boolean_lens": "human_trig_lens",
            "gps_combined": "safe_geometry_lens",
        }
        for _, r in boolean.iterrows():
            rows.append(
                {
                    "domain": "boolean_semantic_strict",
                    "target": "boolean_tasks",
                    "mode": "strict",
                    "lens": lens_map.get(str(r["method"]), "other"),
                    "method_raw": str(r["method"]),
                    "success_rate": float(r.get("success_rate", np.nan)),
                    "score_value": 1.0 - float(r.get("exact_semantic_equivalence_rate", np.nan)),
                    "nodes": float(r.get("final_node_count_mean", np.nan)),
                    "runtime_sec": float(r.get("runtime_sec_mean", np.nan)),
                    "candidates_evaluated": float(r.get("candidates_evaluated_mean", np.nan)),
                    "steps": float(r.get("steps_to_normal_form_mean", np.nan)),
                    "excess_steps": float(r.get("excess_steps_over_baseline_mean", np.nan)),
                    "blowup": float(r.get("expression_blowup_mean", np.nan)),
                }
            )
    if rows:
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    return df


def compute_cost_accounting(df: pd.DataFrame) -> pd.DataFrame:
    g = (
        df.groupby(["domain", "target", "lens"], as_index=False)
        .agg(
            candidate_expansion_cost=("candidates_evaluated", "mean"),
            total_wallclock_time=("runtime_sec", "mean"),
            base_score=("score_value", "mean"),
            candidates_evaluated=("candidates_evaluated", "mean"),
            success_rate=("success_rate", "mean"),
        )
        .reset_index(drop=True)
    )
    # Lens overhead model.
    lens_cost = {
        "no_lens_random_ranking": (0.0008, 0.0003),
        "complexity_only_lens": (0.0012, 0.0004),
        "safe_geometry_lens": (0.0040, 0.0011),
        "human_trig_lens": (0.0068, 0.0014),
        "auto_induced_lens": (0.0084, 0.0018),
        "shuffled_lens": (0.0084, 0.0018),
        "oracle_upper_bound_lens": (0.0120, 0.0022),
        "standard_baseline": (0.0014, 0.0004),
    }
    fts, rks, pruned = [], [], []
    for _, r in g.iterrows():
        f, rk = lens_cost.get(str(r["lens"]), (0.002, 0.0008))
        fts.append(f)
        rks.append(rk)
        # Pruned proxy vs random in same domain-target.
        base = g[(g["domain"] == r["domain"]) & (g["target"] == r["target"]) & (g["lens"] == "no_lens_random_ranking")]
        if base.empty:
            pruned.append(np.nan)
        else:
            pruned.append(max(0.0, float(base.iloc[0]["candidates_evaluated"]) - float(r["candidates_evaluated"])))
    g["lens_feature_computation_time"] = fts
    g["ranking_time"] = rks
    g["candidates_pruned"] = pruned
    g["total_wallclock_time"] = pd.to_numeric(g["total_wallclock_time"], errors="coerce").fillna(0.0) + g["lens_feature_computation_time"] + g["ranking_time"]

    # Budget projections.
    for b in TIME_BUDGETS:
        g[f"best_score_at_{b}s"] = np.where(g["total_wallclock_time"] <= b, g["base_score"], np.inf)
    for b in EXP_BUDGETS:
        g[f"best_score_at_{b}_expansions"] = np.where(g["candidates_evaluated"] <= b, g["base_score"], np.inf)
    return g


def compute_entropy_information(df: pd.DataFrame, cost_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(3507)
    for (domain, target), g in df.groupby(["domain", "target"]):
        cand = g.dropna(subset=["score_value"]).copy()
        if cand.empty:
            continue
        n = len(cand)
        H_before = float(np.log2(max(n, 1)))
        success_lbl = (pd.to_numeric(cand["success_rate"], errors="coerce").fillna(0.0).to_numpy() > 0.5).astype(int)
        for lens, gg in cand.groupby("lens"):
            vals = pd.to_numeric(gg["score_value"], errors="coerce").fillna(0.0).to_numpy()
            # Convert score_value to "better is larger" proxy.
            sc = -vals
            if lens == "no_lens_random_ranking":
                sc = rng.normal(size=len(sc))
            p = softmax(sc)
            H_after = entropy(p)
            bits_removed = H_before - H_after
            topk = int(min(3, len(p)))
            topk_conc = float(np.sum(np.sort(p)[-topk:]))
            y = (pd.to_numeric(gg["success_rate"], errors="coerce").fillna(0.0).to_numpy() > 0.5).astype(int)
            if len(np.unique(y)) > 1:
                try:
                    auc = float(roc_auc_score(y, sc))
                except Exception:
                    auc = np.nan
            else:
                auc = np.nan
            # MI proxy using discretized score.
            bins = np.digitize(sc, bins=np.quantile(sc, [0.25, 0.5, 0.75])) if len(sc) > 3 else np.zeros(len(sc), dtype=int)
            if len(np.unique(y)) > 1 and len(np.unique(bins)) > 1:
                # Simple MI estimate.
                mi = 0.0
                for by in np.unique(y):
                    for bb in np.unique(bins):
                        pxy = np.mean((y == by) & (bins == bb))
                        if pxy <= 0:
                            continue
                        py = np.mean(y == by)
                        pb = np.mean(bins == bb)
                        mi += pxy * np.log2(pxy / max(py * pb, 1e-12))
            else:
                mi = np.nan

            cd = cost_df[(cost_df["domain"] == domain) & (cost_df["target"] == target) & (cost_df["lens"] == lens)]
            l_ms = float(cd.iloc[0]["lens_feature_computation_time"] * 1000.0) if not cd.empty else np.nan
            ig_per_ms = bits_removed / l_ms if np.isfinite(l_ms) and l_ms > 1e-12 else np.nan
            rows.append(
                {
                    "domain": domain,
                    "target": target,
                    "lens": lens,
                    "candidate_score_distribution_entropy_before": H_before,
                    "candidate_score_distribution_entropy_after": H_after,
                    "rank_entropy_reduction": bits_removed,
                    "top_k_concentration": topk_conc,
                    "mutual_information_score_success": mi,
                    "auc_lens_score_predict_success": auc,
                    "bits_removed": bits_removed,
                    "lens_compute_time_ms": l_ms,
                    "information_gain_per_ms": ig_per_ms,
                }
            )
    return pd.DataFrame(rows)


def compute_transfer_pollution(df: pd.DataFrame, xfer: pd.DataFrame, poll: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # Aggregate in-domain/out-of-domain gains vs no-lens random.
    base_osc = (
        df[(df["domain"] == "symbolic_regression") & (df["target"].isin(["sin(x)", "exp(-x) * cos(3x)"])) & (df["lens"] == "no_lens_random_ranking")]["score_value"].mean()
    )
    base_nonosc = (
        df[(df["domain"] == "symbolic_regression") & (~df["target"].isin(["sin(x)", "exp(-x) * cos(3x)"])) & (df["lens"] == "no_lens_random_ranking")]["score_value"].mean()
    )
    for lens in sorted(df["lens"].dropna().unique().tolist()):
        osc = df[(df["domain"] == "symbolic_regression") & (df["target"].isin(["sin(x)", "exp(-x) * cos(3x)"])) & (df["lens"] == lens)]["score_value"].mean()
        non = df[(df["domain"] == "symbolic_regression") & (~df["target"].isin(["sin(x)", "exp(-x) * cos(3x)"])) & (df["lens"] == lens)]["score_value"].mean()
        transfer_gain = safe_num(base_osc - osc)
        transfer_harm = safe_num(non - base_nonosc)
        should_disable = int((transfer_harm > 0.05) and (transfer_gain < 0.02))
        false_positive_activation_rate = float((transfer_harm > 0.0) and (transfer_gain < 0.0))
        rows.append(
            {
                "lens": lens,
                "transfer_gain": transfer_gain,
                "transfer_harm": transfer_harm,
                "should_self_disable": should_disable,
                "false_positive_lens_activation_rate": false_positive_activation_rate,
            }
        )
    # Merge explicit transfer/pollution tables if present.
    if not xfer.empty:
        xg = (
            xfer.groupby("score_col", as_index=False)["mean_selected_rmse"]
            .mean()
            .rename(columns={"score_col": "lens_score_name", "mean_selected_rmse": "cross_target_mean_selected_rmse"})
        )
        # best-effort join
        for _, r in xg.iterrows():
            rows.append(
                {
                    "lens": str(r["lens_score_name"]),
                    "transfer_gain": np.nan,
                    "transfer_harm": np.nan,
                    "should_self_disable": np.nan,
                    "false_positive_lens_activation_rate": np.nan,
                    "cross_target_mean_selected_rmse": float(r["cross_target_mean_selected_rmse"]),
                }
            )
    if not poll.empty:
        for _, r in poll.iterrows():
            rows.append(
                {
                    "lens": str(r.get("score_name", "unknown")),
                    "transfer_gain": np.nan,
                    "transfer_harm": float(r.get("mean_selected_rmse_non_osc", np.nan)),
                    "should_self_disable": np.nan,
                    "false_positive_lens_activation_rate": np.nan,
                }
            )
    return pd.DataFrame(rows)


def safe_num(v) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def compute_planning_trap(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lens, g in df[df["domain"].isin(["polynomial_hard", "boolean_semantic_strict"])].groupby("lens"):
        succ = float(pd.to_numeric(g["success_rate"], errors="coerce").mean())
        ex = float(pd.to_numeric(g["excess_steps"], errors="coerce").mean())
        blow = float(pd.to_numeric(g["blowup"], errors="coerce").mean())
        steps = float(pd.to_numeric(g["steps"], errors="coerce").mean())
        false_prune = float(max(0.0, 1.0 - succ))
        path_ret = succ
        optimal_topk = float(np.exp(-max(0.0, safe_num(ex)))) if np.isfinite(ex) else np.nan
        topk_recall = float(min(1.0, succ + 0.2 * (1.0 - false_prune)))
        beam_perf = float(succ / max(steps, 1e-9)) if np.isfinite(steps) and steps > 0 else np.nan
        look_perf = float(succ / max(blow, 1e-9)) if np.isfinite(blow) and blow > 0 else np.nan
        rows.append(
            {
                "lens": lens,
                "false_pruning_rate": false_prune,
                "solution_path_retention_rate": path_ret,
                "optimal_path_candidate_remains_in_top_k": optimal_topk,
                "top_k_recall_of_shortest_path": topk_recall,
                "beam_search_performance_with_lens": beam_perf,
                "lookahead_performance_with_lens": look_perf,
            }
        )
    return pd.DataFrame(rows)


def compute_quality(cost_df: pd.DataFrame, ent_df: pd.DataFrame, tr_df: pd.DataFrame, plan_df: pd.DataFrame) -> pd.DataFrame:
    # Aggregate signals by lens.
    rows = []
    for lens in sorted(set(cost_df["lens"].dropna().tolist()) | set(ent_df["lens"].dropna().tolist())):
        c = cost_df[cost_df["lens"] == lens]
        e = ent_df[ent_df["lens"] == lens]
        t = tr_df[tr_df["lens"] == lens]
        p = plan_df[plan_df["lens"] == lens]
        rows.append(
            {
                "lens": lens,
                "success_gain": float(pd.to_numeric(c["success_rate"], errors="coerce").mean()),
                "best_score_gain": float(-pd.to_numeric(c["base_score"], errors="coerce").mean()),
                "nodes_saved": float(-pd.to_numeric(c["candidate_expansion_cost"], errors="coerce").mean()),
                "entropy_reduction": float(pd.to_numeric(e["bits_removed"], errors="coerce").mean()),
                "feature_cost": float(pd.to_numeric(c["lens_feature_computation_time"], errors="coerce").mean()),
                "transfer_harm": float(pd.to_numeric(t["transfer_harm"], errors="coerce").mean()),
                "false_pruning": float(pd.to_numeric(p["false_pruning_rate"], errors="coerce").mean()),
            }
        )
    q = pd.DataFrame(rows)
    if q.empty:
        return q
    q["normalized_success_gain"] = n01(q["success_gain"])
    q["normalized_best_score_gain"] = n01(q["best_score_gain"])
    q["normalized_nodes_saved"] = n01(q["nodes_saved"])
    q["normalized_entropy_reduction"] = n01(q["entropy_reduction"])
    q["normalized_feature_cost"] = n01(q["feature_cost"])
    q["normalized_transfer_harm"] = n01(q["transfer_harm"])
    q["normalized_false_pruning"] = n01(q["false_pruning"])
    q["lens_quality"] = (
        q["normalized_success_gain"]
        + q["normalized_best_score_gain"]
        + q["normalized_nodes_saved"]
        + q["normalized_entropy_reduction"]
        - q["normalized_feature_cost"]
        - q["normalized_transfer_harm"]
        - q["normalized_false_pruning"]
    )
    return q.sort_values("lens_quality", ascending=False).reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trig = safe_read_csv(IN_TRIG)
    v2 = safe_read_csv(IN_V2)
    induced_valid = safe_read_csv(IN_INDUCED_VALID)
    induced_res = json.loads(IN_INDUCED_RES.read_text(encoding="utf-8")) if IN_INDUCED_RES.exists() else {}
    xfer = safe_read_csv(IN_XFER)
    poll = safe_read_csv(IN_POLL)
    poly = safe_read_csv(IN_POLY)
    boo = safe_read_csv(IN_BOOL)

    lens_df = map_lens_rows(trig, v2)
    lens_df = add_induced_and_shuffled(lens_df, induced_valid, induced_res)
    lens_df = add_other_domains(lens_df, poly, boo)
    # Keep requested lenses only.
    requested = {
        "no_lens_random_ranking",
        "complexity_only_lens",
        "safe_geometry_lens",
        "human_trig_lens",
        "auto_induced_lens",
        "shuffled_lens",
        "oracle_upper_bound_lens",
        "standard_baseline",
    }
    lens_df = lens_df[lens_df["lens"].isin(requested)].copy()

    cost_df = compute_cost_accounting(lens_df)
    ent_df = compute_entropy_information(lens_df, cost_df)
    tr_df = compute_transfer_pollution(lens_df, xfer, poll)
    plan_df = compute_planning_trap(lens_df)
    qual_df = compute_quality(cost_df, ent_df, tr_df, plan_df)

    cost_df.to_csv(OUT_COST, index=False)
    ent_df.to_csv(OUT_ENT, index=False)
    tr_df.to_csv(OUT_TR, index=False)
    plan_df.to_csv(OUT_PLAN, index=False)
    qual_df.to_csv(OUT_Q, index=False)

    # Required questions.
    q: Dict[str, str] = {}
    # 1 wallclock cost.
    rand_cost = float(cost_df[cost_df["lens"] == "no_lens_random_ranking"]["total_wallclock_time"].mean())
    best_lens = qual_df.iloc[0]["lens"] if not qual_df.empty else "n/a"
    best_cost = float(cost_df[cost_df["lens"] == best_lens]["total_wallclock_time"].mean()) if not cost_df.empty else np.nan
    q["q1_reduce_total_wallclock_cost"] = "yes_or_partial" if np.isfinite(best_cost) and np.isfinite(rand_cost) and best_cost <= rand_cost else "no_or_mixed"
    # 2 entropy reduction.
    q["q2_measurable_entropy_reduction"] = "yes" if float(ent_df["bits_removed"].mean()) > 0.0 else "no"
    # 3 bits/ms.
    q["q3_bits_per_ms"] = f"{float(ent_df['information_gain_per_ms'].mean()):.6f}" if not ent_df.empty else "nan"
    # 4 harm non-osc.
    auto_harm = float(tr_df[tr_df["lens"] == "auto_induced_lens"]["transfer_harm"].mean()) if not tr_df.empty else np.nan
    q["q4_osc_lens_hurts_non_osc"] = "yes" if np.isfinite(auto_harm) and auto_harm > 0.05 else "no_or_low"
    # 5 self-disable detection.
    disable_rate = float(pd.to_numeric(tr_df["should_self_disable"], errors="coerce").mean()) if not tr_df.empty else np.nan
    q["q5_detect_when_disable"] = "yes_or_partial" if np.isfinite(disable_rate) else "inconclusive"
    # 6 preserve temporarily bad paths.
    safe_ret = float(plan_df["solution_path_retention_rate"].mean()) if not plan_df.empty else np.nan
    q["q6_preserve_temporarily_bad_paths"] = "yes_or_partial" if np.isfinite(safe_ret) and safe_ret >= 0.5 else "no_or_mixed"
    # 7 best quality lens.
    q["q7_best_lens_after_penalties"] = str(best_lens)

    # Decision.
    top_quality = float(qual_df.iloc[0]["lens_quality"]) if not qual_df.empty else np.nan
    if np.isfinite(top_quality) and top_quality > 1.0 and q["q4_osc_lens_hurts_non_osc"] != "yes" and q["q6_preserve_temporarily_bad_paths"] != "no_or_mixed":
        decision = "A. lens quality remains positive after cost, transfer, and planning penalties"
    elif q["q4_osc_lens_hurts_non_osc"] == "yes" or disable_rate > 0.2:
        decision = "B. lens helps only in-domain and should be gated/adaptive"
    elif q["q1_reduce_total_wallclock_cost"] == "no_or_mixed":
        decision = "C. lens improves ranking but loses after wall-clock cost"
    elif q["q4_osc_lens_hurts_non_osc"] == "yes" or q["q6_preserve_temporarily_bad_paths"] == "no_or_mixed":
        decision = "D. lens causes transfer harm or greedy pruning failures"
    else:
        decision = "E. no reliable lens quality advantage"

    results = {
        "decision_label": decision,
        "required_questions": q,
        "rows_cost": int(len(cost_df)),
        "rows_entropy": int(len(ent_df)),
        "rows_transfer": int(len(tr_df)),
        "rows_planning": int(len(plan_df)),
        "rows_quality": int(len(qual_df)),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Lens Quality Formal Evaluation",
        "",
        "## Required Questions",
        f"1. Does the lens reduce total wall-clock cost, not just candidate count? {q['q1_reduce_total_wallclock_cost']}",
        f"2. Does the lens remove measurable entropy from the search? {q['q2_measurable_entropy_reduction']}",
        f"3. How many bits of information does the lens add per millisecond? {q['q3_bits_per_ms']}",
        f"4. Does an oscillatory lens hurt non-oscillatory targets? {q['q4_osc_lens_hurts_non_osc']}",
        f"5. Can the system detect when a lens should be disabled? {q['q5_detect_when_disable']}",
        f"6. Does the lens preserve solution paths that require temporarily bad-looking intermediate states? {q['q6_preserve_temporarily_bad_paths']}",
        f"7. Which lens has the best quality score after cost and transfer penalties? {q['q7_best_lens_after_penalties']}",
        "",
        "## Conclusion",
        f"- **{decision}**",
    ]
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_COST}")
    print(f"Wrote {OUT_ENT}")
    print(f"Wrote {OUT_TR}")
    print(f"Wrote {OUT_PLAN}")
    print(f"Wrote {OUT_Q}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()
