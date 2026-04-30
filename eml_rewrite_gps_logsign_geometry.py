import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from eml_rewrite_gps import run_gps_analysis, write_csv
from eml_rewrite_gps_lookahead import run_gps_lookahead_analysis


LOGSIGN_FEATURES = [
    "SignedLogImbalance",
    "ExpNegativeLogMix",
    "TotalLogCount",
    "ExpCount",
    "RepeatedNegativeLog",
    "NegativeLogCount",
    "PositiveLogCount",
]
SECTORS = ["ExpMinusLog", "ExpPlusLog", "XMinusLog"]

IN_ORIGINAL = Path("phase3_outputs") / "original_logsign_geometry_validation" / "original_logsign_feature_table.csv"

OUT_DIR = Path("phase3_outputs") / "rewrite_gps_logsign_geometry_demo"
OUT_JSON = OUT_DIR / "gps_logsign_geometry_example.json"
OUT_CSV = OUT_DIR / "gps_logsign_geometry_candidate_rankings.csv"
OUT_README = OUT_DIR / "EML_REWRITE_GPS_LOGSIGN_GEOMETRY_README.md"

EXPLANATION_TEXT = "This diagnostic uses the original seven-feature Exp/Log/sign geometry that strongly separated operator sectors in PCA space."
CAVEAT_TEXT = "This is an empirical operator-sector geometry diagnostic, not theorem-level classification."


def f(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def sigmoid(x: float) -> float:
    if x >= 0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    z = np.exp(x)
    return float(z / (1.0 + z))


def extract_logsign_features(expr: str) -> Dict[str, float]:
    s = str(expr or "")
    exp_count = s.count("E^") + s.count("Exp[")
    neg_log = len(re.findall(r"-\s*Log\[", s))
    pos_log = len(re.findall(r"(?<!-)\bLog\[", s))
    all_log = len(re.findall(r"\bLog\[", s))
    total_log = max(all_log, neg_log + pos_log)
    signed = pos_log - neg_log
    exp_neg_mix = 1.0 if (exp_count > 0 and neg_log > 0) else 0.0
    rep_neg = 1.0 if neg_log >= 2 else 0.0
    return {
        "SignedLogImbalance": float(signed),
        "ExpNegativeLogMix": float(exp_neg_mix),
        "TotalLogCount": float(total_log),
        "ExpCount": float(exp_count),
        "RepeatedNegativeLog": float(rep_neg),
        "NegativeLogCount": float(neg_log),
        "PositiveLogCount": float(pos_log),
    }


class LogsignGeometryContext:
    def __init__(self) -> None:
        self.ready = False
        self.centroids: Dict[str, np.ndarray] = {}
        self.scales: np.ndarray = np.ones(len(LOGSIGN_FEATURES), dtype=float)

    def load(self) -> None:
        if self.ready:
            return
        d = read_csv(IN_ORIGINAL)
        if not d.empty and {"operator_label", *LOGSIGN_FEATURES}.issubset(set(d.columns)):
            ds = d[d["operator_label"].astype(str).isin(SECTORS)].copy()
            if not ds.empty:
                x = ds[LOGSIGN_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
                self.scales = np.std(x, axis=0)
                self.scales[self.scales < 1e-9] = 1.0
                for op in SECTORS:
                    g = ds[ds["operator_label"].astype(str) == op]
                    if not g.empty:
                        self.centroids[op] = g[LOGSIGN_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float).mean(axis=0)
        if len(self.centroids) < 3:
            # Fallback heuristic centroids if original validation table is unavailable.
            self.centroids = {
                "ExpMinusLog": np.array([-2.0, 1.0, 3.2, 2.6, 1.0, 2.5, 0.5], dtype=float),
                "ExpPlusLog": np.array([2.6, 0.0, 2.8, 2.8, 0.0, 0.3, 3.1], dtype=float),
                "XMinusLog": np.array([-1.8, 0.0, 2.2, 0.3, 1.0, 2.1, 0.4], dtype=float),
            }
            self.scales = np.array([2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0], dtype=float)
        self.ready = True

    def infer_geometry(self, feat: Dict[str, float]) -> Dict[str, float]:
        self.load()
        x = np.array([f(feat.get(k), 0.0) for k in LOGSIGN_FEATURES], dtype=float)
        dists = {}
        for op in SECTORS:
            c = self.centroids.get(op, np.zeros(len(LOGSIGN_FEATURES), dtype=float))
            z = (x - c) / np.maximum(self.scales, 1e-9)
            dists[op] = float(np.linalg.norm(z))
        nearest = sorted(dists.items(), key=lambda kv: kv[1])[0][0]
        # Soft confidence from inverse-distance softmax.
        arr = np.array([-dists[op] for op in SECTORS], dtype=float)
        arr = arr - np.max(arr)
        p = np.exp(arr)
        p = p / max(float(np.sum(p)), 1e-12)
        conf_map = {SECTORS[i]: float(p[i]) for i in range(len(SECTORS))}
        confidence = float(np.max(p))
        return {
            "predicted_operator_sector_geometry_tendency": nearest,
            "nearest_operator_sector_centroid": nearest,
            "distance_to_ExpMinusLog_sector": float(dists["ExpMinusLog"]),
            "distance_to_ExpPlusLog_sector": float(dists["ExpPlusLog"]),
            "distance_to_XMinusLog_sector": float(dists["XMinusLog"]),
            "logsign_geometry_confidence": confidence,
            "prob_ExpMinusLog_sector": conf_map["ExpMinusLog"],
            "prob_ExpPlusLog_sector": conf_map["ExpPlusLog"],
            "prob_XMinusLog_sector": conf_map["XMinusLog"],
        }


CTX = LogsignGeometryContext()


def run_gps_logsign_geometry_analysis(
    expression: str = "",
    candidates: List[str] = None,
    chain_prefix: List[str] = None,
    risk_profile: str = "balanced",
    enable_lookahead: bool = False,
    ranking_mode: str = "current",
    enable_logsign_geometry_layer: bool = True,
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
            ranking_mode=ranking_mode,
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
            enable_logsign_geometry_layer=False,
        )

    if not enable_logsign_geometry_layer:
        base["logsign_geometry_layer_enabled"] = False
        return base

    current_expr = str(base.get("input", {}).get("current_expression", expression))
    cur_feat = extract_logsign_features(current_expr)
    cur_geom = CTX.infer_geometry(cur_feat)

    rank_rows = list(base.get("candidate_next_move_ranking", []))
    for r in rank_rows:
        cand = str(r.get("candidate_expr", ""))
        feat = extract_logsign_features(cand)
        geom = CTX.infer_geometry(feat)
        for k in LOGSIGN_FEATURES:
            r[k] = f(feat.get(k), 0.0)
        r.update(geom)
        r["logsign_geometry_explanation"] = EXPLANATION_TEXT
        r["logsign_geometry_caveat"] = CAVEAT_TEXT

    base["candidate_next_move_ranking"] = rank_rows
    base["logsign_geometry_layer_enabled"] = True
    base["logsign_geometry"] = {
        **cur_feat,
        **cur_geom,
        "explanation": EXPLANATION_TEXT,
        "caveat": CAVEAT_TEXT,
    }
    # Keep safe framing explicit for downstream UI and markdown consumers.
    safe_note = str(base.get("safe_note", "")).strip()
    if CAVEAT_TEXT not in safe_note:
        base["safe_note"] = f"{safe_note} {CAVEAT_TEXT}".strip()
    base["logsign_geometry_explanation"] = EXPLANATION_TEXT
    base["logsign_geometry_caveat"] = CAVEAT_TEXT
    return base


def write_logsign_readme(path: Path) -> None:
    lines = [
        "# EML Rewrite GPS Log-Sign Geometry",
        "",
        "Lightweight experimental operator-sector diagnostic layer using original seven-feature Exp/Log/sign geometry.",
        "",
        "## Features",
        "- SignedLogImbalance",
        "- ExpNegativeLogMix",
        "- TotalLogCount",
        "- ExpCount",
        "- RepeatedNegativeLog",
        "- NegativeLogCount",
        "- PositiveLogCount",
        "",
        "## What it adds",
        "- predicted operator-sector geometry tendency",
        "- nearest operator-sector centroid",
        "- distance to ExpMinusLog sector",
        "- distance to ExpPlusLog sector",
        "- distance to XMinusLog sector",
        "- log-sign geometry confidence",
        "",
        "## Explanation",
        f"- {EXPLANATION_TEXT}",
        "",
        "## Caveat",
        f"- {CAVEAT_TEXT}",
    ]
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def save_logsign_outputs(result: Dict) -> Tuple[Path, Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(OUT_CSV, result.get("candidate_next_move_ranking", []))
    write_logsign_readme(OUT_README)
    return OUT_JSON, OUT_CSV, OUT_README


def main() -> None:
    parser = argparse.ArgumentParser(description="EML Rewrite GPS log-sign geometry layer")
    parser.add_argument("--expression", type=str, default="", help="Current expression/state")
    parser.add_argument("--chain-prefix-json", type=str, default="", help='Optional JSON array: ["parent_expr","current_expr"]')
    parser.add_argument("--candidates-json", type=str, default="", help="Optional JSON array of candidate expressions")
    parser.add_argument("--risk-profile", type=str, default="balanced")
    parser.add_argument("--enable-lookahead", action="store_true")
    parser.add_argument("--ranking-mode", type=str, default="current")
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

    result = run_gps_logsign_geometry_analysis(
        expression=args.expression,
        candidates=candidates,
        chain_prefix=chain_prefix,
        risk_profile=args.risk_profile,
        enable_lookahead=bool(args.enable_lookahead),
        ranking_mode=str(args.ranking_mode),
        enable_logsign_geometry_layer=True,
    )
    out_json, out_csv, out_readme = save_logsign_outputs(result)
    print(f"Wrote {out_json}")
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_readme}")


if __name__ == "__main__":
    main()

