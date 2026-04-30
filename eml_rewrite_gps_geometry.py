import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from eml_rewrite_gps import f, format_markdown_output, normalize_expr, run_gps_analysis, sigmoid, write_csv
from eml_rewrite_gps_lookahead import run_gps_lookahead_analysis


GEOM_DIR = Path("phase3_outputs") / "morphology_space_geometry"
DEEP_DIR = Path("phase3_outputs") / "geometric_law_candidate_deep_dive"

IN_BASIN_CENTROIDS = GEOM_DIR / "basin_centroids.csv"
IN_TRAJ_GEOM = GEOM_DIR / "trajectory_geometry_features.csv"
IN_CAND_GEOM = GEOM_DIR / "candidate_move_geometry_features.csv"
IN_SUMMARY = DEEP_DIR / "geometric_candidate_summary.csv"
IN_ROBUST = DEEP_DIR / "embedding_robustness_tests.csv"

OUT_DIR = Path("phase3_outputs") / "rewrite_gps_geometry_demo"
OUT_JSON = OUT_DIR / "gps_geometry_example.json"
OUT_CSV = OUT_DIR / "gps_geometry_candidate_rankings.csv"
OUT_README = OUT_DIR / "EML_REWRITE_GPS_GEOMETRY_README.md"


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


class GeometryContext:
    def __init__(self) -> None:
        self.ready = False
        self.pair_stats = pd.DataFrame()
        self.current_stats = pd.DataFrame()
        self.candidate_stats = pd.DataFrame()
        self.g2_conf_base = 0.5
        self.g2_effect = 0.0
        self.g2_replication = 0.0
        self.g2_robust_space_count = 1.0

    def load(self) -> None:
        if self.ready:
            return
        cand_cols = [
            "row_uid",
            "current_expression",
            "candidate_next_expression",
            "distance_to_h_current",
            "distance_to_h_candidate",
            "distance_to_failed_current",
            "distance_to_failed_candidate",
            "distance_increase_from_failed",
            "distance_improvement_toward_h",
            "projection_toward_h",
            "projection_away_failed_h",
            "local_neighborhood_density",
        ]
        traj_cols = [
            "row_uid",
            "distance_to_h_delta",
            "monotonic_h_distance_reduction_ratio",
            "distance_to_r_t0",
            "distance_to_r_t3",
            "distance_to_h_t0",
            "distance_to_failed_t0",
        ]
        cand = _read_csv(IN_CAND_GEOM)
        traj = _read_csv(IN_TRAJ_GEOM)
        if not cand.empty:
            cand = cand[[c for c in cand_cols if c in cand.columns]].copy()
            cand["cur_norm"] = cand["current_expression"].astype(str).map(normalize_expr)
            cand["cand_norm"] = cand["candidate_next_expression"].astype(str).map(normalize_expr)
            if not traj.empty:
                traj = traj[[c for c in traj_cols if c in traj.columns]].copy()
                cand = cand.merge(traj, on="row_uid", how="left")

            agg_fields = [
                "distance_to_h_current",
                "distance_to_h_candidate",
                "distance_to_failed_current",
                "distance_to_failed_candidate",
                "distance_increase_from_failed",
                "distance_improvement_toward_h",
                "projection_toward_h",
                "projection_away_failed_h",
                "distance_to_h_delta",
                "monotonic_h_distance_reduction_ratio",
                "distance_to_r_t0",
                "distance_to_r_t3",
                "distance_to_h_t0",
                "distance_to_failed_t0",
                "local_neighborhood_density",
            ]
            agg_fields = [c for c in agg_fields if c in cand.columns]
            self.pair_stats = (
                cand.groupby(["cur_norm", "cand_norm"], as_index=False)[agg_fields]
                .median(numeric_only=True)
                .reset_index(drop=True)
            )
            self.current_stats = (
                cand.groupby("cur_norm", as_index=False)[[c for c in agg_fields if c.endswith("_current") or c in {"distance_to_h_t0", "distance_to_failed_t0", "distance_to_r_t0"}]]
                .median(numeric_only=True)
                .reset_index(drop=True)
            )
            self.candidate_stats = (
                cand.groupby("cand_norm", as_index=False)[[c for c in agg_fields if c.endswith("_candidate") or c in {"projection_toward_h", "projection_away_failed_h", "distance_to_h_delta", "distance_to_r_t3"}]]
                .median(numeric_only=True)
                .reset_index(drop=True)
            )

        summary = _read_csv(IN_SUMMARY)
        if not summary.empty:
            g2 = summary[summary["law_id"].astype(str) == "geom_true_h_monotonic_distance_reduction"]
            if not g2.empty:
                r = g2.iloc[0]
                self.g2_effect = f(r.get("effect_size", 0.0))
                self.g2_replication = min(f(r.get("external01_result", 0.0)), f(r.get("external02_result", 0.0)))
                self.g2_conf_base = float(
                    np.clip(
                        sigmoid(6.0 * self.g2_effect + 2.0 * self.g2_replication + 1.0 * f(r.get("compression_control_result", 0.0))),
                        0.05,
                        0.98,
                    )
                )
                self.g2_robust_space_count = max(1.0, f(r.get("robust_embedding_space_count", 1.0)))

        robust = _read_csv(IN_ROBUST)
        if not robust.empty:
            g2r = robust[robust["law_id"].astype(str) == "geom_true_h_monotonic_distance_reduction"]
            if not g2r.empty:
                n_space = float(g2r["embedding_space"].astype(str).nunique())
                self.g2_robust_space_count = max(self.g2_robust_space_count, n_space)
        self.ready = True

    def _pair_row(self, current_expr: str, candidate_expr: str) -> pd.Series:
        if self.pair_stats.empty:
            return pd.Series(dtype=float)
        cur = normalize_expr(current_expr)
        cand = normalize_expr(candidate_expr)
        r = self.pair_stats[(self.pair_stats["cur_norm"] == cur) & (self.pair_stats["cand_norm"] == cand)]
        if not r.empty:
            return r.iloc[0]
        return pd.Series(dtype=float)

    def _current_row(self, current_expr: str) -> pd.Series:
        if self.current_stats.empty:
            return pd.Series(dtype=float)
        cur = normalize_expr(current_expr)
        r = self.current_stats[self.current_stats["cur_norm"] == cur]
        return r.iloc[0] if not r.empty else pd.Series(dtype=float)

    def _candidate_row(self, candidate_expr: str) -> pd.Series:
        if self.candidate_stats.empty:
            return pd.Series(dtype=float)
        cand = normalize_expr(candidate_expr)
        r = self.candidate_stats[self.candidate_stats["cand_norm"] == cand]
        return r.iloc[0] if not r.empty else pd.Series(dtype=float)

    def compute_features(
        self,
        current_expr: str,
        candidate_expr: str,
        delta_true_h_like: float,
        delta_failed_h_risk: float,
    ) -> Dict[str, float]:
        self.load()
        p = self._pair_row(current_expr, candidate_expr)
        c = self._current_row(current_expr)
        n = self._candidate_row(candidate_expr)

        distance_to_h_current = f(p.get("distance_to_h_current", c.get("distance_to_h_current", 0.0)))
        distance_to_h_candidate = f(p.get("distance_to_h_candidate", n.get("distance_to_h_candidate", distance_to_h_current - 0.75 * delta_true_h_like)))
        distance_to_failed_current = f(p.get("distance_to_failed_current", c.get("distance_to_failed_current", 0.0)))
        distance_to_failed_candidate = f(
            p.get(
                "distance_to_failed_candidate",
                n.get("distance_to_failed_candidate", distance_to_failed_current + 0.75 * (-delta_failed_h_risk)),
            )
        )
        distance_to_r_region = f(p.get("distance_to_r_t0", c.get("distance_to_r_t0", 0.5 * (distance_to_h_current + distance_to_failed_current))))
        h_proj = f(p.get("projection_toward_h", n.get("projection_toward_h", delta_true_h_like)))
        failed_proj = f(p.get("projection_away_failed_h", n.get("projection_away_failed_h", -delta_failed_h_risk)))
        delta_h = float(distance_to_h_candidate - distance_to_h_current)
        delta_failed = float(distance_to_failed_candidate - distance_to_failed_current)
        trend_h3 = f(p.get("distance_to_h_delta", 1.5 * delta_h))
        mono_ratio = f(p.get("monotonic_h_distance_reduction_ratio", 1.0 if (trend_h3 < 0 and h_proj > 0) else 0.0))
        g2_flag = bool((mono_ratio >= 0.67) and (trend_h3 <= 0.0))
        # Confidence balances observed embedding robustness and candidate-local alignment.
        local_alignment = sigmoid(2.0 * h_proj + 1.5 * (-trend_h3) + 1.2 * (0.0 - delta_h) + 0.9 * failed_proj)
        robust_factor = min(1.0, self.g2_robust_space_count / 3.0)
        g2_boost = 1.12 if g2_flag else 0.88
        conf = float(np.clip((0.42 * self.g2_conf_base + 0.38 * local_alignment + 0.20 * robust_factor) * g2_boost, 0.02, 0.99))

        geo_score = float(
            np.clip(
                sigmoid(
                    1.8 * h_proj
                    + 1.6 * failed_proj
                    + 1.5 * (0.0 - delta_h)
                    + 1.1 * delta_failed
                    + 1.2 * (0.0 - trend_h3)
                    + 0.8 * (1.0 if g2_flag else -0.25)
                ),
                0.0,
                1.0,
            )
        )
        return {
            "distance_to_H_region": distance_to_h_candidate,
            "distance_to_failed_H_region": distance_to_failed_candidate,
            "distance_to_R_region": distance_to_r_region,
            "H_direction_projection": h_proj,
            "failed_H_direction_projection": failed_proj,
            "candidate_delta_distance_to_H": delta_h,
            "candidate_delta_distance_to_failed_H": delta_failed,
            "3_step_distance_to_H_trend": trend_h3,
            "G2_monotonic_H_distance_reduction": int(g2_flag),
            "geometry_confidence": conf,
            "geometry_score": geo_score,
        }


CTX = GeometryContext()


def _combined_score(row: Dict, use_lookahead: bool, use_graph: bool, use_geometry: bool) -> float:
    current = f(row.get("current_gps_score", row.get("policy_score", 0.0)))
    look = f(row.get("lookahead_3_step_score", row.get("lookahead_3_score", row.get("no_lookahead_move_score", current))))
    graph = f(row.get("graph_context_score", look))
    geo = f(row.get("geometry_score", current))
    if use_lookahead and use_graph and use_geometry:
        return 0.20 * current + 0.35 * look + 0.25 * graph + 0.20 * geo
    if use_lookahead and use_geometry:
        return 0.35 * current + 0.35 * look + 0.30 * geo
    if use_graph and use_geometry:
        return 0.35 * current + 0.35 * graph + 0.30 * geo
    if use_geometry:
        return 0.50 * current + 0.50 * geo
    if use_lookahead and use_graph:
        return 0.40 * current + 0.35 * look + 0.25 * graph
    if use_lookahead:
        return 0.50 * current + 0.50 * look
    return current


def run_gps_geometry_analysis(
    expression: str = "",
    candidates: List[str] = None,
    chain_prefix: List[str] = None,
    risk_profile: str = "balanced",
    enable_lookahead: bool = False,
    ranking_mode: str = "combined",
    enable_geometry_layer: bool = True,
) -> Dict:
    if candidates is None:
        candidates = []
    if chain_prefix is None:
        chain_prefix = []

    if enable_lookahead:
        base = run_gps_lookahead_analysis(
            expression=expression,
            candidates=candidates,
            chain_prefix=chain_prefix,
            risk_profile=risk_profile,
            enable_lookahead=True,
            use_graph_context=True,
            ranking_mode="combined",
        )
    else:
        base = run_gps_analysis(
            expression=expression,
            candidates=candidates,
            chain_prefix=chain_prefix,
            risk_profile=risk_profile,
            enable_lookahead=False,
            ranking_mode="current",
            enable_geometry_layer=False,
        )

    ranking = list(base.get("candidate_next_move_ranking", []))
    if not enable_geometry_layer or not ranking:
        base["geometry_layer_enabled"] = False
        base["geometry_layer_note"] = "Geometry layer disabled."
        return base

    current_expr = str(base.get("input", {}).get("current_expression", expression))
    mode = str(ranking_mode or "combined").strip().lower()
    if mode not in {"current", "lookahead3", "graph", "geometry", "combined"}:
        mode = "combined"

    for r in ranking:
        cand_expr = str(r.get("candidate_expr", ""))
        geo = CTX.compute_features(
            current_expr=current_expr,
            candidate_expr=cand_expr,
            delta_true_h_like=f(r.get("delta_true_H_likelihood_vs_current", r.get("delta_true_H_likelihood", 0.0))),
            delta_failed_h_risk=f(r.get("delta_failed_H_risk_vs_current", r.get("delta_failed_H_risk", 0.0))),
        )
        r.update(geo)

        if int(geo["G2_monotonic_H_distance_reduction"]) == 1:
            geom_text = "This trajectory shows monotonic distance reduction toward the H-region in morphology space."
        else:
            geom_text = "This trajectory does not show a clean H-distance reduction pattern."
        r["geometry_explanation"] = geom_text
        traj_existing = str(r.get("short_horizon_trajectory_effect", "")).strip()
        r["short_horizon_trajectory_effect"] = f"{traj_existing} {geom_text}".strip()

        r["current_gps_score"] = f(r.get("current_gps_score", r.get("policy_score", 0.0)))
        if "lookahead_3_step_score" not in r:
            r["lookahead_3_step_score"] = f(r.get("lookahead_3_score", r.get("no_lookahead_move_score", r["current_gps_score"])))
        if "graph_context_score" not in r:
            r["graph_context_score"] = f(r.get("lookahead_3_step_score", 0.0))

        if mode == "current":
            final_score = f(r["current_gps_score"])
        elif mode == "lookahead3":
            final_score = f(r.get("lookahead_3_step_score", r["current_gps_score"]))
        elif mode == "graph":
            final_score = f(r.get("graph_context_score", r.get("lookahead_3_step_score", r["current_gps_score"])))
        elif mode == "geometry":
            final_score = f(r.get("geometry_score", r["current_gps_score"]))
        else:
            final_score = _combined_score(
                r,
                use_lookahead=enable_lookahead,
                use_graph=("graph_context_score" in r),
                use_geometry=True,
            )
        r["final_ranking_score"] = float(final_score)
        r["ranking_mode_used"] = mode

    ranking = sorted(ranking, key=lambda x: f(x.get("final_ranking_score", x.get("policy_score", 0.0))), reverse=True)
    for i, r in enumerate(ranking, start=1):
        r["rank"] = i
        r["recommended_next_move"] = int(i == 1)

    top = ranking[0]
    base["candidate_next_move_ranking"] = ranking
    base["geometry_layer_enabled"] = True
    base["geometry_layer_note"] = (
        "Geometry layer is experimental and based on provisional G2 law candidate, not theorem-level proof."
    )
    base["morphology_space_geometry"] = {
        "enabled": True,
        "distance_to_H_region": f(top.get("distance_to_H_region", 0.0)),
        "distance_to_failed_H_region": f(top.get("distance_to_failed_H_region", 0.0)),
        "distance_to_R_region": f(top.get("distance_to_R_region", 0.0)),
        "H_direction_projection": f(top.get("H_direction_projection", 0.0)),
        "failed_H_direction_projection": f(top.get("failed_H_direction_projection", 0.0)),
        "candidate_delta_distance_to_H": f(top.get("candidate_delta_distance_to_H", 0.0)),
        "candidate_delta_distance_to_failed_H": f(top.get("candidate_delta_distance_to_failed_H", 0.0)),
        "3_step_distance_to_H_trend": f(top.get("3_step_distance_to_H_trend", 0.0)),
        "G2_monotonic_H_distance_reduction": bool(int(f(top.get("G2_monotonic_H_distance_reduction", 0.0)))),
        "geometry_confidence": f(top.get("geometry_confidence", 0.0)),
        "top_candidate_expr": str(top.get("candidate_expr", "")),
        "ranking_mode_used": mode,
    }
    safe_note = str(base.get("safe_note", "")).strip()
    geom_note = "Geometry layer is experimental and based on provisional G2 law candidate, not theorem-level proof."
    if geom_note not in safe_note:
        base["safe_note"] = f"{safe_note} {geom_note}".strip()
    base["markdown_report"] = format_markdown_output(base)
    return base


def write_geometry_readme(path: Path) -> None:
    lines = [
        "# EML Rewrite GPS Geometry Layer",
        "",
        "Experimental morphology-space geometry extension for GPS ranking and explanations.",
        "",
        "## What it adds",
        "- distance_to_H_region",
        "- distance_to_failed_H_region",
        "- distance_to_R_region",
        "- H_direction_projection",
        "- failed_H_direction_projection",
        "- candidate_delta_distance_to_H",
        "- candidate_delta_distance_to_failed_H",
        "- 3_step_distance_to_H_trend",
        "- G2_monotonic_H_distance_reduction flag",
        "- geometry_confidence",
        "",
        "## Ranking modes",
        "- current",
        "- lookahead3",
        "- graph",
        "- geometry",
        "- combined",
        "",
        "## Caveat",
        "Geometry layer is experimental and based on provisional G2 law candidate, not theorem-level proof.",
    ]
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def save_geometry_outputs(result: Dict) -> Tuple[Path, Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(OUT_CSV, result.get("candidate_next_move_ranking", []))
    write_geometry_readme(OUT_README)
    return OUT_JSON, OUT_CSV, OUT_README


def main() -> None:
    parser = argparse.ArgumentParser(description="EML Rewrite GPS geometry extension")
    parser.add_argument("--expression", type=str, default="", help="Current expression/state")
    parser.add_argument("--chain-prefix-json", type=str, default="", help='Optional JSON array: ["parent_expr","current_expr"]')
    parser.add_argument("--candidates-json", type=str, default="", help="Optional JSON array of candidate expressions")
    parser.add_argument("--risk-profile", type=str, default="balanced")
    parser.add_argument("--enable-lookahead", action="store_true")
    parser.add_argument("--ranking-mode", type=str, default="combined", help="current|lookahead3|graph|geometry|combined")
    parser.add_argument("--disable-geometry-layer", action="store_true")
    args = parser.parse_args()

    chain_prefix = []
    if args.chain_prefix_json:
        arr = json.loads(args.chain_prefix_json)
        if isinstance(arr, list):
            chain_prefix = [str(x) for x in arr]
    candidates = []
    if args.candidates_json:
        arr = json.loads(args.candidates_json)
        if isinstance(arr, list):
            candidates = [str(x) for x in arr]

    result = run_gps_geometry_analysis(
        expression=args.expression,
        candidates=candidates,
        chain_prefix=chain_prefix,
        risk_profile=args.risk_profile,
        enable_lookahead=bool(args.enable_lookahead),
        ranking_mode=str(args.ranking_mode),
        enable_geometry_layer=not bool(args.disable_geometry_layer),
    )
    out_json, out_csv, out_readme = save_geometry_outputs(result)
    print(f"Wrote {out_json}")
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_readme}")


if __name__ == "__main__":
    main()

