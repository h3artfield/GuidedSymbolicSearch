import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


IN_TRIAGE_DIR = Path("phase3_outputs") / "candidate_law_triage"
IN_TRIAGE = IN_TRIAGE_DIR / "provisional_law_triage_table.csv"
IN_STRESS = IN_TRIAGE_DIR / "top_law_stress_tests.csv"
IN_FORECAST = IN_TRIAGE_DIR / "law_forecasting_contribution.csv"

OUT_DIR = Path("phase3_outputs") / "candidate_law_sensitivity"
OUT_THRESHOLD = OUT_DIR / "law_threshold_sensitivity.csv"
OUT_RANK = OUT_DIR / "law_rank_stability.csv"
OUT_TRANSITIONS = OUT_DIR / "law_classification_transitions.csv"
OUT_PERSIST = OUT_DIR / "persistent_top_candidates.csv"
OUT_JSON = OUT_DIR / "candidate_law_sensitivity_results.json"
OUT_REPORT = OUT_DIR / "EML_CANDIDATE_LAW_SENSITIVITY_REPORT.md"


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


def norm_col(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").fillna(0.0)
    if len(x) == 0:
        return x
    mn, mx = float(x.min()), float(x.max())
    if abs(mx - mn) < 1e-12:
        return pd.Series([0.0] * len(x), index=x.index, dtype=float)
    return (x - mn) / (mx - mn)


def prepare_table(triage: pd.DataFrame, stress: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    d = triage.copy()
    if d.empty:
        return d
    for c in [
        "support",
        "effect_size",
        "replication_min",
        "shuffle_zscore",
        "compression_control_survival",
        "simplicity_score",
        "interpretability_score",
        "forecasting_relevance_proxy",
    ]:
        if c not in d.columns:
            d[c] = 0.0
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)

    # Stability summaries from stress tests (available for top triage subset; default to neutral).
    if not stress.empty:
        s = stress.copy()
        s["support"] = pd.to_numeric(s["support"], errors="coerce").fillna(0.0)
        s["replication_split_positive"] = (
            (s["dataset_split"].astype(str).isin(["external01", "external02"]))
            & (pd.to_numeric(s["effect_size"], errors="coerce").fillna(0.0).abs() >= 0.02)
        ).astype(int)
        ss = (
            s.groupby("law_id")
            .agg(
                replication_stability=("replication_split_positive", "mean"),
                compression_survival_stability=("compression_control_survival_recomputed", "mean"),
                support_sensitivity=("support_sensitivity_range", "mean"),
                threshold_sensitivity=("threshold_sensitivity_std", "mean"),
            )
            .reset_index()
        )
        d = d.merge(ss, on="law_id", how="left")
    else:
        d["replication_stability"] = np.nan
        d["compression_survival_stability"] = np.nan
        d["support_sensitivity"] = np.nan
        d["threshold_sensitivity"] = np.nan

    # Forecast contribution stability from contribution output (available for top subset).
    if not forecast.empty:
        fc = forecast.copy()
        for c in ["forecasting_relevance_score", "calibration_gain_sum"]:
            if c not in fc.columns:
                fc[c] = 0.0
            fc[c] = pd.to_numeric(fc[c], errors="coerce").fillna(0.0)
        fc["forecasting_contribution_stability"] = (
            0.55 * fc["forecasting_relevance_score"] + 0.45 * fc["calibration_gain_sum"]
        )
        d = d.merge(fc[["law_id", "forecasting_relevance_score", "forecasting_contribution_stability"]], on="law_id", how="left")
    else:
        d["forecasting_relevance_score"] = np.nan
        d["forecasting_contribution_stability"] = np.nan

    # Fill missing stability metrics conservatively using available proxy columns.
    d["replication_stability"] = pd.to_numeric(d["replication_stability"], errors="coerce").fillna(
        pd.to_numeric(d["replication_min"], errors="coerce").fillna(0.0)
    )
    d["compression_survival_stability"] = pd.to_numeric(d["compression_survival_stability"], errors="coerce").fillna(
        pd.to_numeric(d["compression_control_survival"], errors="coerce").fillna(0.0)
    )
    d["forecasting_contribution_stability"] = pd.to_numeric(d["forecasting_contribution_stability"], errors="coerce").fillna(
        pd.to_numeric(d["forecasting_relevance_proxy"], errors="coerce").fillna(0.0)
    )
    d["support_sensitivity"] = pd.to_numeric(d["support_sensitivity"], errors="coerce").fillna(0.0)
    d["threshold_sensitivity"] = pd.to_numeric(d["threshold_sensitivity"], errors="coerce").fillna(0.0)

    # Normalized score columns used by all threshold regimes.
    d["support_n"] = norm_col(np.log1p(d["support"]))
    d["effect_n"] = norm_col(d["effect_size"].abs())
    d["replication_n"] = norm_col(d["replication_min"])
    d["shuffle_n"] = norm_col(d["shuffle_zscore"])
    d["compression_n"] = norm_col(d["compression_control_survival"])
    d["simplicity_n"] = norm_col(d["simplicity_score"])
    d["interpretability_n"] = norm_col(d["interpretability_score"])
    d["forecast_n"] = norm_col(d["forecasting_contribution_stability"])
    d["replication_stability_n"] = norm_col(d["replication_stability"])
    d["compression_stability_n"] = norm_col(d["compression_survival_stability"])
    d["support_sensitivity_n"] = norm_col(d["support_sensitivity"])
    d["threshold_sensitivity_n"] = norm_col(d["threshold_sensitivity"])
    return d


def regime_score(df: pd.DataFrame, regime: str) -> pd.Series:
    if regime == "strict":
        return (
            0.12 * df["support_n"]
            + 0.08 * df["effect_n"]
            + 0.18 * df["replication_n"]
            + 0.16 * df["compression_n"]
            + 0.12 * df["shuffle_n"]
            + 0.10 * df["forecast_n"]
            + 0.10 * df["simplicity_n"]
            + 0.08 * df["interpretability_n"]
            + 0.06 * df["replication_stability_n"]
        )
    if regime == "exploratory":
        return (
            0.18 * df["support_n"]
            + 0.18 * df["effect_n"]
            + 0.10 * df["replication_n"]
            + 0.06 * df["compression_n"]
            + 0.06 * df["shuffle_n"]
            + 0.18 * df["forecast_n"]
            + 0.08 * df["simplicity_n"]
            + 0.06 * df["interpretability_n"]
            + 0.10 * (1.0 - 0.5 * (df["support_sensitivity_n"] + df["threshold_sensitivity_n"]))
        )
    # standard
    return (
        0.18 * df["support_n"]
        + 0.16 * df["effect_n"]
        + 0.15 * df["replication_n"]
        + 0.10 * df["shuffle_n"]
        + 0.11 * df["compression_n"]
        + 0.10 * df["simplicity_n"]
        + 0.08 * df["interpretability_n"]
        + 0.12 * df["forecast_n"]
    )


def classify_regime(row: pd.Series, regime: str) -> str:
    support = f(row.get("support", 0.0), 0.0)
    effect = abs(f(row.get("effect_size", 0.0), 0.0))
    repl = f(row.get("replication_min", 0.0), 0.0)
    comp = f(row.get("compression_control_survival", 0.0), 0.0)
    shuf = f(row.get("shuffle_zscore", 0.0), 0.0)
    frel = f(row.get("forecasting_contribution_stability", 0.0), 0.0)
    simp = f(row.get("simplicity_score", 0.0), 0.0)
    interp = f(row.get("interpretability_score", 0.0), 0.0)

    if regime == "strict":
        if support >= 1000 and effect >= 0.08 and repl >= 0.55 and comp >= 0.18 and shuf >= 1.5 and frel >= 0.01 and simp >= 0.75 and interp >= 0.75:
            return "robust_exploratory_target"
        if support < 300 or repl < 0.40 or comp < 0.12 or shuf < 0.5:
            return "likely_artifact_or_weak_pattern"
        return "needs_more_empirical_support"

    if regime == "exploratory":
        if support >= 400 and effect >= 0.04 and repl >= 0.20 and comp >= 0.00 and (shuf >= -0.25) and frel >= -0.01:
            return "exploratory_law_target"
        if support < 150 or effect < 0.015:
            return "weak_pattern"
        return "likely_artifact_or_weak_pattern"

    # standard
    if support >= 800 and effect >= 0.06 and repl >= 0.45 and comp >= 0.12 and shuf >= 0.9 and frel >= 0.005:
        return "robust_exploratory_target"
    if support < 250 or repl < 0.35 or comp < 0.10 or shuf < 0.25:
        return "likely_artifact_or_weak_pattern"
    if effect >= 0.03:
        return "needs_more_empirical_support"
    return "weak_pattern"


def build_threshold_table(d: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    for regime in ["strict", "standard", "exploratory"]:
        tmp = d.copy()
        tmp["regime_score"] = regime_score(tmp, regime)
        tmp = tmp.sort_values(["regime_score", "support"], ascending=[False, False]).reset_index(drop=True)
        tmp["regime_rank"] = np.arange(1, len(tmp) + 1)
        tmp["regime_top10"] = (tmp["regime_rank"] <= 10).astype(int)
        tmp["regime_classification"] = tmp.apply(lambda r: classify_regime(r, regime), axis=1)
        for _, r in tmp.iterrows():
            rows.append(
                {
                    "law_id": r["law_id"],
                    "law_family": r.get("law_family", ""),
                    "law_family_group": r.get("law_family_group", ""),
                    "threshold_regime": regime,
                    "regime_score": f(r["regime_score"]),
                    "regime_rank": int(r["regime_rank"]),
                    "regime_top10": int(r["regime_top10"]),
                    "regime_classification": r["regime_classification"],
                    "support": f(r.get("support", 0.0)),
                    "effect_size": f(r.get("effect_size", 0.0)),
                    "replication_min": f(r.get("replication_min", 0.0)),
                    "compression_control_survival": f(r.get("compression_control_survival", 0.0)),
                    "shuffle_zscore": f(r.get("shuffle_zscore", 0.0)),
                    "forecasting_contribution_stability": f(r.get("forecasting_contribution_stability", 0.0)),
                    "replication_stability": f(r.get("replication_stability", 0.0)),
                    "compression_survival_stability": f(r.get("compression_survival_stability", 0.0)),
                }
            )
    return pd.DataFrame(rows)


def build_rank_stability(threshold_df: pd.DataFrame) -> pd.DataFrame:
    p = threshold_df.pivot_table(index="law_id", columns="threshold_regime", values="regime_rank", aggfunc="first").reset_index()
    for c in ["strict", "standard", "exploratory"]:
        if c not in p.columns:
            p[c] = np.nan
    p["rank_range"] = p[["strict", "standard", "exploratory"]].max(axis=1) - p[["strict", "standard", "exploratory"]].min(axis=1)
    p["rank_std"] = p[["strict", "standard", "exploratory"]].std(axis=1)
    p["rank_stability_score"] = 1.0 / (1.0 + p["rank_std"].fillna(999.0))
    p["top10_count"] = (
        (p["strict"] <= 10).astype(int) + (p["standard"] <= 10).astype(int) + (p["exploratory"] <= 10).astype(int)
    )
    p["top10_membership_stability"] = p["top10_count"] / 3.0
    return p.sort_values(["top10_count", "rank_stability_score"], ascending=[False, False]).reset_index(drop=True)


def build_transition_table(threshold_df: pd.DataFrame) -> pd.DataFrame:
    p = threshold_df.pivot_table(index="law_id", columns="threshold_regime", values="regime_classification", aggfunc="first").reset_index()
    for c in ["strict", "standard", "exploratory"]:
        if c not in p.columns:
            p[c] = "unclassified"
    p["transition_pattern"] = p["strict"].astype(str) + " -> " + p["standard"].astype(str) + " -> " + p["exploratory"].astype(str)
    p["classification_changes"] = ((p["strict"] != p["standard"]).astype(int) + (p["standard"] != p["exploratory"]).astype(int))
    p["is_fully_stable"] = ((p["classification_changes"] == 0)).astype(int)
    return p.sort_values(["classification_changes", "law_id"], ascending=[False, True]).reset_index(drop=True)


def build_persistent_top(threshold_df: pd.DataFrame, rank_df: pd.DataFrame, transition_df: pd.DataFrame) -> pd.DataFrame:
    meta = threshold_df.groupby("law_id").first().reset_index()[["law_id", "law_family", "law_family_group"]]
    r = rank_df.rename(
        columns={
            "strict": "strict_rank",
            "standard": "standard_rank",
            "exploratory": "exploratory_rank",
        }
    )
    out = (
        r.merge(transition_df[["law_id", "strict", "standard", "exploratory", "transition_pattern"]], on="law_id", how="left")
        .merge(meta, on="law_id", how="left")
    )
    out["is_persistent_top_candidate"] = (out["top10_count"] >= 2).astype(int)
    out["is_robust_exploratory_target"] = (
        ((out["strict"] == "robust_exploratory_target") | (out["standard"] == "robust_exploratory_target"))
        & (out["top10_count"] >= 2)
    ).astype(int)
    out["sensitivity_flag"] = np.where(
        out["top10_count"] == 3,
        "stable_top10",
        np.where(out["top10_count"] == 2, "semi_stable_top10", "not_persistent"),
    )
    keep = out[(out["is_persistent_top_candidate"] == 1) | (out["is_robust_exploratory_target"] == 1)].copy()
    if keep.empty:
        keep = out.head(0).copy()
    return keep.sort_values(["is_robust_exploratory_target", "top10_count", "rank_stability_score"], ascending=[False, False, False]).reset_index(drop=True)


def top10_jaccard(threshold_df: pd.DataFrame, a: str, b: str) -> float:
    sa = set(threshold_df[(threshold_df["threshold_regime"] == a) & (threshold_df["regime_top10"] == 1)]["law_id"].astype(str).tolist())
    sb = set(threshold_df[(threshold_df["threshold_regime"] == b) & (threshold_df["regime_top10"] == 1)]["law_id"].astype(str).tolist())
    if not sa and not sb:
        return 1.0
    den = len(sa | sb)
    if den == 0:
        return 0.0
    return float(len(sa & sb) / den)


def choose_conclusion(
    threshold_df: pd.DataFrame, rank_df: pd.DataFrame, transition_df: pd.DataFrame, persistent_df: pd.DataFrame
) -> str:
    if threshold_df.empty:
        return "D. inconclusive"
    cls = threshold_df["regime_classification"].astype(str)
    weak_like = cls.isin(["likely_artifact_or_weak_pattern", "weak_pattern"]).mean()
    robust_exp = cls.isin(["robust_exploratory_target", "exploratory_law_target"]).mean()

    stable_cls = float(transition_df["is_fully_stable"].mean()) if not transition_df.empty else 0.0
    stable_top_share = float((rank_df["top10_count"] == 3).mean()) if not rank_df.empty else 0.0
    j_ss = top10_jaccard(threshold_df, "strict", "standard")
    j_se = top10_jaccard(threshold_df, "strict", "exploratory")
    j_stde = top10_jaccard(threshold_df, "standard", "exploratory")
    j_mean = float(np.mean([j_ss, j_se, j_stde]))
    heavy_threshold_dependence = (j_mean < 0.40) or (stable_cls < 0.30)

    robust_persistent = int(
        (
            (persistent_df.get("is_robust_exploratory_target", pd.Series(dtype=int)).fillna(0).astype(int) == 1)
        ).sum()
    )

    if weak_like >= 0.70 and not heavy_threshold_dependence and robust_persistent == 0:
        return "A. conclusion is stable: mostly weak/artifact"
    if robust_persistent >= 1 and (weak_like >= 0.50):
        return "B. a few candidates are robust exploratory targets"
    if heavy_threshold_dependence:
        return "C. threshold choice heavily determines conclusion"
    return "D. inconclusive"


def write_report(
    threshold_df: pd.DataFrame,
    rank_df: pd.DataFrame,
    transition_df: pd.DataFrame,
    persistent_df: pd.DataFrame,
    conclusion: str,
) -> None:
    def cls_count(regime: str, label: str) -> int:
        d = threshold_df[(threshold_df["threshold_regime"] == regime) & (threshold_df["regime_classification"] == label)]
        return int(len(d))

    j_ss = top10_jaccard(threshold_df, "strict", "standard")
    j_se = top10_jaccard(threshold_df, "strict", "exploratory")
    j_stde = top10_jaccard(threshold_df, "standard", "exploratory")

    lines = [
        "# EML Candidate Law Sensitivity Report",
        "",
        "## Goal",
        "Test whether the law-triage conclusion remains stable under strict, standard, and exploratory threshold regimes.",
        "",
        "## Regime classification counts",
        f"- strict: robust_exploratory_target={cls_count('strict','robust_exploratory_target')}, needs_more_empirical_support={cls_count('strict','needs_more_empirical_support')}, likely/weak={cls_count('strict','likely_artifact_or_weak_pattern') + cls_count('strict','weak_pattern')}",
        f"- standard: robust_exploratory_target={cls_count('standard','robust_exploratory_target')}, needs_more_empirical_support={cls_count('standard','needs_more_empirical_support')}, likely/weak={cls_count('standard','likely_artifact_or_weak_pattern') + cls_count('standard','weak_pattern')}",
        f"- exploratory: exploratory_law_target={cls_count('exploratory','exploratory_law_target')}, likely/weak={cls_count('exploratory','likely_artifact_or_weak_pattern') + cls_count('exploratory','weak_pattern')}",
        "",
        "## Stability checks",
        f"- top-10 Jaccard strict vs standard: {j_ss:.3f}",
        f"- top-10 Jaccard strict vs exploratory: {j_se:.3f}",
        f"- top-10 Jaccard standard vs exploratory: {j_stde:.3f}",
        f"- full classification stability share: {float(transition_df['is_fully_stable'].mean()) if not transition_df.empty else float('nan'):.3f}",
        f"- persistent top candidates (>=2 regimes): {int((rank_df['top10_count'] >= 2).sum()) if not rank_df.empty else 0}",
        "",
        "## Robust exploratory targets",
    ]
    if persistent_df.empty:
        lines.append("- None met persistent robust exploratory-target criteria.")
    else:
        for _, r in persistent_df.head(12).iterrows():
            lines.append(
                f"- `{r.get('law_id','')}`: top10_count={int(f(r.get('top10_count',0),0))}, strict={r.get('strict','')}, standard={r.get('standard','')}, exploratory={r.get('exploratory','')}"
            )
    lines.extend(
        [
            "",
            "## Required conclusion",
            f"- {conclusion}",
            "",
            "## Guardrail",
            "- Relaxed/exploratory positives are not promoted as laws; they are only exploratory law targets.",
            "",
            "## Safe claim",
            "Candidate law triage sensitivity checks whether provisional regularities remain stable across strict, standard, and exploratory thresholds before any formalization attempt.",
        ]
    )
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [IN_TRIAGE, IN_STRESS, IN_FORECAST]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    triage = read_csv(IN_TRIAGE)
    stress = read_csv(IN_STRESS)
    forecast = read_csv(IN_FORECAST)
    if triage.empty:
        raise RuntimeError("provisional_law_triage_table.csv is empty; cannot run sensitivity analysis.")

    base = prepare_table(triage, stress, forecast)
    threshold_df = build_threshold_table(base)
    rank_df = build_rank_stability(threshold_df)
    transition_df = build_transition_table(threshold_df)
    persistent_df = build_persistent_top(threshold_df, rank_df, transition_df)

    write_csv(OUT_THRESHOLD, threshold_df)
    write_csv(OUT_RANK, rank_df)
    write_csv(OUT_TRANSITIONS, transition_df)
    write_csv(OUT_PERSIST, persistent_df)

    conclusion = choose_conclusion(threshold_df, rank_df, transition_df, persistent_df)
    write_report(threshold_df, rank_df, transition_df, persistent_df, conclusion)

    results = {
        "counts": {
            "provisional_candidates": int(base["law_id"].nunique()),
            "threshold_rows": int(len(threshold_df)),
            "persistent_top_candidates": int(len(persistent_df)),
        },
        "top10_jaccard": {
            "strict_vs_standard": top10_jaccard(threshold_df, "strict", "standard"),
            "strict_vs_exploratory": top10_jaccard(threshold_df, "strict", "exploratory"),
            "standard_vs_exploratory": top10_jaccard(threshold_df, "standard", "exploratory"),
        },
        "classification_stability": {
            "fully_stable_share": float(transition_df["is_fully_stable"].mean()) if not transition_df.empty else float("nan"),
            "mean_classification_changes": float(transition_df["classification_changes"].mean()) if not transition_df.empty else float("nan"),
        },
        "required_conclusion": conclusion,
        "important_note": "Do not promote relaxed candidates as laws. At most call them exploratory law targets.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Wrote {OUT_THRESHOLD}")
    print(f"Wrote {OUT_RANK}")
    print(f"Wrote {OUT_TRANSITIONS}")
    print(f"Wrote {OUT_PERSIST}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Required conclusion: {conclusion}")


if __name__ == "__main__":
    main()

