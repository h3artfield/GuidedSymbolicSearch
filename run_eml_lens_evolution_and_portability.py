import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split


BASE_EXH = Path("phase3_outputs") / "exhaustive_focused_geometry_search"
BASE_H2H = Path("phase3_outputs") / "geometry_lens_head_to_head"
OUT_DIR = Path("phase3_outputs") / "lens_evolution_and_portability"

IN_SUMMARY = BASE_EXH / "searched_lens_summary.csv"
IN_MANIFEST = BASE_EXH / "feature_pool_manifest.csv"
IN_FREQ = BASE_EXH / "interim_feature_frequency_top_lenses.csv"
IN_STAB = BASE_EXH / "lens_external_stability.csv"
IN_CLUST = BASE_EXH / "lens_family_clusters.csv"
IN_PCA = BASE_EXH / "lens_pca_geometry_metrics.csv"
IN_SHUF = BASE_EXH / "lens_shuffled_controls.csv"
IN_CKPT = BASE_EXH / "search_checkpoint.json"
IN_H2H_SCORES = BASE_H2H / "geometry_lens_scores.csv"
IN_H2H_JSON = BASE_H2H / "geometry_lens_head_to_head_results.json"

# task tables
IN_LOGSIGN = Path("phase3_outputs") / "original_logsign_geometry_validation" / "original_logsign_feature_table.csv"
IN_A1A4 = Path("phase3_outputs") / "a1a4_delta_geometry_by_family" / "a1a4_delta_feature_table.csv"
IN_EXT_CANDS = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_candidates.csv"
IN_CAND_GEOM = Path("phase3_outputs") / "morphology_space_geometry" / "candidate_move_geometry_features.csv"
IN_TRAJ_GEOM = Path("phase3_outputs") / "morphology_space_geometry" / "trajectory_geometry_features.csv"
IN_FORK = Path("phase3_outputs") / "controlled_fork_dataset" / "fork_move_feature_table.csv"
IN_GATE = Path("phase3_outputs") / "terminal_explanation_precision_gate" / "terminal_explanation_gate_features.csv"

OUT_AVAIL = OUT_DIR / "lens_task_availability_matrix.csv"
OUT_PORT = OUT_DIR / "lens_portability_scores.csv"
OUT_EVOL = OUT_DIR / "lens_checkpoint_evolution.csv"
OUT_ENTRY_EXIT = OUT_DIR / "lens_feature_entry_exit_timeline.csv"
OUT_MUT = OUT_DIR / "lens_mutation_analysis.csv"
OUT_MIN_EQ = OUT_DIR / "lens_minimal_equivalent_forms.csv"
OUT_XFER = OUT_DIR / "lens_cross_task_transfer.csv"
OUT_FAIL = OUT_DIR / "lens_failure_modes.csv"
OUT_META_SCORES = OUT_DIR / "lens_meta_model_scores.csv"
OUT_META_IMP = OUT_DIR / "lens_meta_feature_importance.csv"
OUT_PRED_FAM = OUT_DIR / "predicted_high_value_lens_families.csv"
OUT_SCHEMA = OUT_DIR / "lens_schema_harmonization_recommendations.csv"
OUT_JSON = OUT_DIR / "lens_evolution_and_portability_results.json"
OUT_MD = OUT_DIR / "EML_LENS_EVOLUTION_AND_PORTABILITY_REPORT.md"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
    else:
        df.to_csv(path, index=False)


def infer_family(feature_name: str) -> str:
    n = str(feature_name).lower()
    if "signedlog" in n or "negativelog" in n or "positivelog" in n or "totallog" in n:
        return "log-sign"
    if "step1_" in n or "step2_" in n or "two_step_" in n or "a1_" in n or "a4_" in n:
        return "a1a4-delta"
    if "distance_to_h" in n or "distance_to_failed" in n or "projection_toward_h" in n:
        return "h-distance"
    if "visibility" in n or "basin" in n:
        return "visibility-basin"
    if "branch_" in n or "p_node" in n or "hist_p" in n:
        return "branch-p-structure"
    if "compress" in n:
        return "compression"
    if "lookahead" in n or "trajectory" in n:
        return "lookahead-trajectory"
    return "other"


def parse_features(s: str) -> List[str]:
    return [x for x in str(s).split("|") if x]


def split_name(v: str) -> str:
    s = str(v or "")
    if "external01" in s:
        return "external01"
    if "external02" in s:
        return "external02"
    return "internal"


def build_task_tables() -> Dict[str, pd.DataFrame]:
    logsign = read_csv(IN_LOGSIGN)
    a1a4 = read_csv(IN_A1A4)
    ext = read_csv(IN_EXT_CANDS)
    cand_geom = read_csv(IN_CAND_GEOM)
    traj = read_csv(IN_TRAJ_GEOM)
    fork = read_csv(IN_FORK)
    gate = read_csv(IN_GATE)

    operator_df = logsign.copy()
    if "operator_label" in operator_df.columns:
        operator_df = operator_df[operator_df["operator_label"].astype(str).isin(["ExpMinusLog", "ExpPlusLog", "XMinusLog"])].copy()

    family_df = a1a4.copy()
    if "family" in family_df.columns:
        family_df = family_df[family_df["family"].astype(str).isin(["A", "B", "C", "H"])].copy()

    h_failed_df = a1a4.copy()
    if not h_failed_df.empty and {"is_true_h", "is_failed_h_proxy"}.issubset(set(h_failed_df.columns)):
        h_failed_df = h_failed_df[(h_failed_df["is_true_h"] == 1) | (h_failed_df["is_failed_h_proxy"] == 1)].copy()
        h_failed_df["y_h_failed"] = h_failed_df["is_true_h"].astype(int)
    else:
        h_failed_df = pd.DataFrame()

    ranking_df = ext.copy()
    if not ranking_df.empty:
        ranking_df["row_uid"] = ranking_df["state_id"].astype(str) + "||" + ranking_df["candidate_next_expression"].astype(str)
        if not cand_geom.empty:
            cg = cand_geom.copy()
            if "row_uid" not in cg.columns:
                cg["row_uid"] = cg["state_id"].astype(str) + "||" + cg["candidate_next_expression"].astype(str)
            keep = [c for c in cg.columns if c in {"row_uid", "projection_toward_h", "projection_away_failed_h", "distance_to_h_candidate", "distance_to_failed_candidate", "move_vector_norm", "distance_improvement_toward_h"}]
            ranking_df = ranking_df.merge(cg[keep].drop_duplicates("row_uid"), on="row_uid", how="left")
        if not traj.empty:
            tg = traj.copy()
            if "row_uid" not in tg.columns:
                tg["row_uid"] = tg["state_id"].astype(str) + "||" + tg["candidate_next_expression"].astype(str)
            keep = [c for c in tg.columns if c in {"row_uid", "basin_margin_t3", "basin_margin_delta", "distance_to_h_delta", "distance_to_failed_delta", "h3_lookahead_gain", "h4_lookahead_gain"}]
            ranking_df = ranking_df.merge(tg[keep].drop_duplicates("row_uid"), on="row_uid", how="left")
        if not fork.empty:
            fk = fork.copy()
            fk["row_uid"] = fk["state_id"].astype(str) + "||" + fk["candidate_next_expression"].astype(str)
            keep = [c for c in fk.columns if c in {"row_uid", "gps_score", "h3_lookahead_gain", "h4_lookahead_gain", "current_visibility_rank", "delta_visibility_rank"}]
            ranking_df = ranking_df.merge(fk[keep].drop_duplicates("row_uid"), on="row_uid", how="left")

    gate_df = gate.copy()
    if not gate_df.empty:
        gate_df["row_uid"] = gate_df["state_id"].astype(str) + "||" + gate_df["candidate_next_expression"].astype(str)
        if not cand_geom.empty:
            cg = cand_geom.copy()
            if "row_uid" not in cg.columns:
                cg["row_uid"] = cg["state_id"].astype(str) + "||" + cg["candidate_next_expression"].astype(str)
            keep = [c for c in cg.columns if c in {"row_uid", "projection_toward_h", "projection_away_failed_h", "distance_to_h_candidate", "distance_to_failed_candidate"}]
            gate_df = gate_df.merge(cg[keep].drop_duplicates("row_uid"), on="row_uid", how="left")
        if not traj.empty:
            tg = traj.copy()
            if "row_uid" not in tg.columns:
                tg["row_uid"] = tg["state_id"].astype(str) + "||" + tg["candidate_next_expression"].astype(str)
            keep = [c for c in tg.columns if c in {"row_uid", "basin_margin_t3", "distance_to_h_delta", "distance_to_failed_delta", "h3_lookahead_gain", "h4_lookahead_gain"}]
            gate_df = gate_df.merge(tg[keep].drop_duplicates("row_uid"), on="row_uid", how="left")

    return {
        "operator_sector": operator_df,
        "shortcut_family": family_df,
        "candidate_move_ranking": ranking_df,
        "h_vs_failed": h_failed_df,
        "terminal_gate": gate_df,
    }


def lens_index(lens_id: str) -> int:
    try:
        return int(str(lens_id).split("_")[-1])
    except Exception:
        return -1


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = read_csv(IN_SUMMARY)
    manifest = read_csv(IN_MANIFEST)
    freq = read_csv(IN_FREQ)
    stability = read_csv(IN_STAB)
    clusters = read_csv(IN_CLUST)
    pca = read_csv(IN_PCA)
    shuf = read_csv(IN_SHUF)
    h2h_scores = read_csv(IN_H2H_SCORES)
    h2h_json = json.loads(IN_H2H_JSON.read_text(encoding="utf-8")) if IN_H2H_JSON.exists() else {}
    ckpt = json.loads(IN_CKPT.read_text(encoding="utf-8")) if IN_CKPT.exists() else {}
    if summary.empty:
        raise RuntimeError("Missing searched_lens_summary.csv")

    summary = summary.copy()
    summary["lens_index"] = summary["lens_id"].astype(str).map(lens_index)
    summary["feature_list"] = summary["features"].astype(str).map(parse_features)
    summary["feature_count"] = summary["feature_list"].map(len)

    fam_map = {}
    if not manifest.empty:
        fam_map = dict(zip(manifest["feature"].astype(str), manifest["feature_family"].astype(str)))

    task_tables = build_task_tables()
    task_feature_sets = {k: set(v.columns.astype(str).tolist()) for k, v in task_tables.items()}

    # 1) availability audit
    avail_rows = []
    for _, r in summary.iterrows():
        feats = r["feature_list"]
        req = len(feats)
        for task, cols in task_feature_sets.items():
            av = [f for f in feats if f in cols]
            miss = [f for f in feats if f not in cols]
            ratio = float(len(av) / max(1, req))
            runnable = int(len(av) >= 2)
            avail_rows.append(
                {
                    "lens_id": r["lens_id"],
                    "task": task,
                    "feature_list": "|".join(feats),
                    "required_feature_count": req,
                    "available_feature_count": len(av),
                    "availability_ratio": ratio,
                    "missing_features": "|".join(miss),
                    "runnable": runnable,
                }
            )
    availability = pd.DataFrame(avail_rows)
    write_csv(OUT_AVAIL, availability)

    port = (
        availability.groupby("lens_id", as_index=False)
        .agg(
            mean_availability_ratio=("availability_ratio", "mean"),
            runnable_task_count=("runnable", "sum"),
            total_tasks=("task", "nunique"),
        )
    )
    port["portability_score"] = 0.7 * port["mean_availability_ratio"] + 0.3 * (port["runnable_task_count"] / port["total_tasks"].clip(lower=1))
    write_csv(OUT_PORT, port)

    # task metrics for transfer typing
    task_metric_cols = {
        "operator_sector": "operator_macro_f1",
        "shortcut_family": "family_macro_f1",
        "h_vs_failed": "hfailed_macro_f1",
        "candidate_move_ranking": "rank_top1_true_H",
        "terminal_gate": "gate_top50_precision",
    }
    metric_matrix = summary[["lens_id", "overall_with_priors"] + list(task_metric_cols.values())].copy()
    metric_matrix = metric_matrix.merge(port[["lens_id", "portability_score", "runnable_task_count"]], on="lens_id", how="left")

    # failure / degenerate / redundant flags
    fail_rows = []
    for _, r in summary.iterrows():
        lid = r["lens_id"]
        rr = port[port["lens_id"] == lid]
        pr = float(rr["portability_score"].iloc[0]) if not rr.empty else np.nan
        run_ct = int(rr["runnable_task_count"].iloc[0]) if not rr.empty else 0
        p = pca[pca["lens_id"] == lid]
        degenerate = False
        if not p.empty:
            sil = pd.to_numeric(p["silhouette"], errors="coerce").dropna()
            csr = pd.to_numeric(p["centroid_distance_spread_ratio"], errors="coerce").dropna()
            if (not sil.empty and float(sil.mean()) < 0.02) or (not csr.empty and float(csr.mean()) < 1.15):
                degenerate = True
        mode = "ok"
        if run_ct <= 1 and (pd.notna(pr) and pr < 0.45):
            mode = "nonportable_missing_features"
        elif degenerate:
            mode = "degenerate"
        fail_rows.append({"lens_id": lid, "failure_mode": mode, "portability_score": pr, "runnable_task_count": run_ct})
    failures = pd.DataFrame(fail_rows)

    # crude redundancy: same rounded metric profile and high Jaccard with stronger lens
    top = summary.sort_values("overall_with_priors", ascending=False).copy()
    feat_map = {r["lens_id"]: set(r["feature_list"]) for _, r in summary.iterrows()}
    redundant = set()
    top_ids = top["lens_id"].astype(str).tolist()
    metric_cols = ["operator_macro_f1", "family_macro_f1", "hfailed_macro_f1", "rank_top1_true_H", "gate_top50_precision"]
    rounded = top[["lens_id"] + metric_cols].copy()
    for c in metric_cols:
        rounded[c] = pd.to_numeric(rounded[c], errors="coerce").round(3)
    for i in range(min(800, len(top_ids))):
        a = top_ids[i]
        fa = feat_map.get(a, set())
        if len(fa) == 0:
            continue
        ra = rounded[rounded["lens_id"] == a]
        for j in range(i + 1, min(i + 80, len(top_ids))):
            b = top_ids[j]
            fb = feat_map.get(b, set())
            if len(fb) == 0:
                continue
            jac = len(fa & fb) / max(1, len(fa | fb))
            if jac < 0.8:
                continue
            rb = rounded[rounded["lens_id"] == b]
            if ra[metric_cols].equals(rb[metric_cols]):
                redundant.add(b)
    if not failures.empty:
        failures.loc[failures["lens_id"].isin(redundant), "failure_mode"] = "redundant"
    write_csv(OUT_FAIL, failures)

    # 2) checkpoint evolution
    checkpoints = [10000, 25000, 50000, 100000, 250000]
    mx = int(summary["lens_index"].max()) + 1
    if mx not in checkpoints:
        checkpoints.append(mx)
    checkpoints = sorted(set([c for c in checkpoints if c > 0]))
    evol_rows = []
    timeline_rows = []
    prev_top_features_by_task = {}
    for cp in checkpoints:
        s = summary[summary["lens_index"] < cp].copy()
        if s.empty:
            continue
        for task, metric in task_metric_cols.items():
            ss = s.dropna(subset=[metric]).sort_values(metric, ascending=False)
            if ss.empty:
                continue
            best = ss.iloc[0]
            evol_rows.append({"checkpoint": cp, "task": task, "metric": metric, "top_lens_id": best["lens_id"], "top_metric_value": float(best[metric]), "top_features": best["features"]})
            top25 = ss.head(25)
            feat_counter = Counter()
            for fs in top25["feature_list"]:
                feat_counter.update(fs)
            cur = set(feat_counter.keys())
            prev = prev_top_features_by_task.get(task, set())
            entered = sorted(cur - prev)
            exited = sorted(prev - cur)
            timeline_rows.append(
                {
                    "checkpoint": cp,
                    "task": task,
                    "feature_count_top25": len(cur),
                    "entered_features": "|".join(entered),
                    "exited_features": "|".join(exited),
                    "top_features_by_frequency": "|".join([f"{k}:{v}" for k, v in feat_counter.most_common(20)]),
                }
            )
            prev_top_features_by_task[task] = cur
    evolution = pd.DataFrame(evol_rows)
    write_csv(OUT_EVOL, evolution)
    write_csv(OUT_ENTRY_EXIT, pd.DataFrame(timeline_rows))

    # 3) mutation analysis + minimal equivalents
    top_lenses = summary.sort_values("overall_with_priors", ascending=False).head(250).copy()
    top_set = top_lenses["lens_id"].astype(str).tolist()
    metric_lookup = dict(zip(summary["lens_id"], pd.to_numeric(summary["overall_with_priors"], errors="coerce")))
    feature_lookup = {r["lens_id"]: set(r["feature_list"]) for _, r in summary.iterrows()}
    mut_rows = []
    min_rows = []
    for lid in top_set:
        fs = feature_lookup.get(lid, set())
        if not fs:
            continue
        val = float(metric_lookup.get(lid, np.nan))
        smaller = []
        larger = []
        for oid, ofs in feature_lookup.items():
            if oid == lid:
                continue
            if ofs.issubset(fs) and len(ofs) < len(fs):
                smaller.append((oid, len(fs) - len(ofs), metric_lookup.get(oid, np.nan)))
            if fs.issubset(ofs) and len(ofs) > len(fs):
                larger.append((oid, len(ofs) - len(fs), metric_lookup.get(oid, np.nan)))
        smaller = sorted(smaller, key=lambda x: (x[1], -float(x[2]) if pd.notna(x[2]) else 1e9))
        larger = sorted(larger, key=lambda x: (x[1], -float(x[2]) if pd.notna(x[2]) else 1e9))
        ns = smaller[0] if smaller else (None, None, np.nan)
        nl = larger[0] if larger else (None, None, np.nan)
        mut_rows.append(
            {
                "lens_id": lid,
                "overall_with_priors": val,
                "nearest_smaller_lens": ns[0],
                "nearest_smaller_delta_k": ns[1],
                "nearest_smaller_score": ns[2],
                "nearest_larger_lens": nl[0],
                "nearest_larger_delta_k": nl[1],
                "nearest_larger_score": nl[2],
                "addition_improves": int(pd.notna(nl[2]) and pd.notna(val) and float(nl[2]) > val + 1e-6),
                "addition_hurts": int(pd.notna(nl[2]) and pd.notna(val) and float(nl[2]) < val - 1e-6),
                "redundant_features_hint": int(pd.notna(ns[2]) and pd.notna(val) and float(ns[2]) >= val - 0.005),
            }
        )
        # minimal equivalent
        eq_cands = [x for x in smaller if pd.notna(x[2]) and pd.notna(val) and float(x[2]) >= val - 0.01]
        if eq_cands:
            best_eq = sorted(eq_cands, key=lambda x: (len(feature_lookup.get(x[0], set())), -float(x[2])))[0]
            min_rows.append(
                {
                    "lens_id": lid,
                    "original_k": len(fs),
                    "original_score": val,
                    "minimal_equivalent_lens_id": best_eq[0],
                    "minimal_equivalent_k": len(feature_lookup.get(best_eq[0], set())),
                    "minimal_equivalent_score": best_eq[2],
                }
            )
    write_csv(OUT_MUT, pd.DataFrame(mut_rows))
    write_csv(OUT_MIN_EQ, pd.DataFrame(min_rows))

    # 4) cross-task transfer categories
    xfer_rows = []
    for _, r in summary.iterrows():
        lid = r["lens_id"]
        vals = {}
        for t, m in task_metric_cols.items():
            v = pd.to_numeric(r.get(m, np.nan), errors="coerce")
            vals[t] = float(v) if pd.notna(v) else np.nan
        primary_task = max(vals, key=lambda k: (-1 if pd.isna(vals[k]) else vals[k]))
        primary_val = vals[primary_task]
        others = [v for t, v in vals.items() if t != primary_task and pd.notna(v)]
        other_mean = float(np.mean(others)) if others else np.nan
        rr = port[port["lens_id"] == lid]
        pscore = float(rr["portability_score"].iloc[0]) if not rr.empty else np.nan
        mode = failures[failures["lens_id"] == lid]["failure_mode"]
        fail_mode = mode.iloc[0] if not mode.empty else "ok"
        if fail_mode == "degenerate":
            cat = "degenerate"
        elif fail_mode == "nonportable_missing_features":
            cat = "nonportable_missing_features"
        elif pd.notna(primary_val) and primary_val >= 0.70 and pd.notna(other_mean) and other_mean >= 0.58 and pd.notna(pscore) and pscore >= 0.75:
            cat = "cross_task_portable"
        elif pd.notna(primary_val) and primary_val >= 0.70 and (pd.isna(other_mean) or other_mean < 0.55):
            cat = "task_specific_strong"
        elif pd.notna(pscore) and pscore < 0.60:
            cat = "table_specific_only"
        else:
            cat = "task_specific_strong"
        xfer_rows.append(
            {
                "lens_id": lid,
                "primary_task": primary_task,
                "primary_task_metric_value": primary_val,
                "other_tasks_mean_metric_value": other_mean,
                "portability_score": pscore,
                "portability_category": cat,
            }
        )
    xfer = pd.DataFrame(xfer_rows)
    write_csv(OUT_XFER, xfer)

    # 5) Why-best summaries (computed for report/json)
    why_best = {}
    for task, metric in task_metric_cols.items():
        s = summary.dropna(subset=[metric]).sort_values(metric, ascending=False).head(25).copy()
        if s.empty:
            why_best[task] = {}
            continue
        feat_counts = Counter()
        fam_counts = Counter()
        for fs in s["feature_list"]:
            feat_counts.update(fs)
            for f in fs:
                fam_counts.update([fam_map.get(f, infer_family(f))])
        lset = set(s["lens_id"].astype(str))
        st = stability[stability["lens_id"].astype(str).isin(lset)]
        sh = shuf[(shuf["lens_id"].astype(str).isin(lset)) & (shuf["task"] == task)]
        cp = clusters[(clusters["lens_id"].astype(str).isin(lset)) & (clusters["task"] == task)]
        why_best[task] = {
            "top_feature_families": fam_counts.most_common(8),
            "top_features": feat_counts.most_common(12),
            "mean_external_drift": float(pd.to_numeric(st["external_drift"], errors="coerce").mean()) if not st.empty else np.nan,
            "mean_shuffled_macro_f1": float(pd.to_numeric(sh["shuffled_macro_f1"], errors="coerce").mean()) if not sh.empty else np.nan,
            "mean_silhouette": float(pd.to_numeric(cp["silhouette"], errors="coerce").mean()) if not cp.empty else np.nan,
            "mean_centroid_ratio": float(pd.to_numeric(cp["centroid_distance_spread_ratio"], errors="coerce").mean()) if not cp.empty else np.nan,
            "mean_simplicity": float(pd.to_numeric(s["simplicity_score"], errors="coerce").mean()),
            "mean_interpretability": float(pd.to_numeric(s["interpretability_score"], errors="coerce").mean()),
        }

    # 6) meta-model
    # feature frequency prior
    freq_score = defaultdict(float)
    if not freq.empty:
        ftmp = freq.copy()
        ftmp["avg_rank_score"] = (
            pd.to_numeric(ftmp["count_in_top_25"], errors="coerce").fillna(0)
            + 0.5 * pd.to_numeric(ftmp["count_in_top_50"], errors="coerce").fillna(0)
            + 0.25 * pd.to_numeric(ftmp["count_in_top_100"], errors="coerce").fillna(0)
        )
        for _, r in ftmp.groupby("feature_name", as_index=False)["avg_rank_score"].mean().iterrows():
            freq_score[str(r["feature_name"])] = float(r["avg_rank_score"])

    # co-occurrence table from top lenses
    pair_counts = Counter()
    for fs in summary.sort_values("overall_with_priors", ascending=False).head(2000)["feature_list"]:
        u = sorted(set(fs))
        for a, b in combinations(u, 2):
            pair_counts[(a, b)] += 1

    known_strong = {
        "step2_delta_expr_tree_depth",
        "SignedLogImbalance",
        "ExpNegativeLogMix",
        "distance_to_h_candidate",
        "projection_toward_h",
        "basin_margin_delta",
        "i2c_delta_product_head_compression_opportunity",
    }

    avail_pivot = availability.pivot(index="lens_id", columns="task", values="availability_ratio").fillna(0.0)
    runnable_pivot = availability.pivot(index="lens_id", columns="task", values="runnable").fillna(0.0)
    meta_rows = []
    for _, r in summary.iterrows():
        lid = r["lens_id"]
        fs = r["feature_list"]
        fams = [fam_map.get(f, infer_family(f)) for f in fs]
        counts = Counter(fams)
        cooc_vals = []
        uu = sorted(set(fs))
        for a, b in combinations(uu, 2):
            cooc_vals.append(pair_counts.get((a, b), pair_counts.get((b, a), 0)))
        mm = {
            "lens_id": lid,
            "lens_size": len(fs),
            "count_log_sign": counts.get("log-sign", 0),
            "count_a1a4_delta": counts.get("a1a4-delta", 0),
            "count_h_distance": counts.get("h-distance", 0),
            "count_visibility": counts.get("visibility-basin", 0),
            "count_branch_p_compression": counts.get("branch-p-structure", 0) + counts.get("compression", 0),
            "feature_frequency_prior_mean": float(np.mean([freq_score.get(f, 0.0) for f in fs])) if fs else 0.0,
            "pairwise_cooccurrence_mean": float(np.mean(cooc_vals)) if cooc_vals else 0.0,
            "has_known_strong_feature": int(any(f in known_strong for f in fs)),
        }
        for task in task_metric_cols.keys():
            mm[f"availability_ratio_{task}"] = float(avail_pivot.loc[lid, task]) if lid in avail_pivot.index and task in avail_pivot.columns else 0.0
        meta_rows.append(mm)
    meta_df = pd.DataFrame(meta_rows)

    # targets
    top25_ids = set(summary.sort_values("overall_with_priors", ascending=False).head(25)["lens_id"].astype(str))
    meta_df["y_top25"] = meta_df["lens_id"].astype(str).isin(top25_ids).astype(int)
    for task in task_metric_cols.keys():
        meta_df[f"y_runnable_{task}"] = (meta_df[f"availability_ratio_{task}"] >= 0.66).astype(int)
    portable_ids = set(xfer[xfer["portability_category"] == "cross_task_portable"]["lens_id"].astype(str))
    deg_ids = set(failures[failures["failure_mode"] == "degenerate"]["lens_id"].astype(str))
    meta_df["y_portable"] = meta_df["lens_id"].astype(str).isin(portable_ids).astype(int)
    meta_df["y_degenerate"] = meta_df["lens_id"].astype(str).isin(deg_ids).astype(int)

    # train meta-models
    feature_cols = [c for c in meta_df.columns if c.startswith(("lens_size", "count_", "feature_frequency_prior", "pairwise_cooccurrence", "has_known", "availability_ratio_"))]
    model_rows = []
    imp_rows = []
    targets = ["y_top25", "y_portable", "y_degenerate"] + [f"y_runnable_{t}" for t in task_metric_cols.keys()]
    for tgt in targets:
        y = meta_df[tgt].astype(int).to_numpy()
        if len(np.unique(y)) < 2:
            model_rows.append({"target": tgt, "accuracy": np.nan, "macro_f1": np.nan, "auc": np.nan, "note": "single_class"})
            continue
        x = meta_df[feature_cols].fillna(0.0).to_numpy(dtype=float)
        xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.30, random_state=3507, stratify=y)
        clf = RandomForestClassifier(n_estimators=300, random_state=3507, class_weight="balanced_subsample", n_jobs=-1)
        clf.fit(xtr, ytr)
        yp = clf.predict(xte)
        try:
            proba = clf.predict_proba(xte)[:, 1]
            auc = float(roc_auc_score(yte, proba))
        except Exception:
            auc = np.nan
        model_rows.append(
            {
                "target": tgt,
                "accuracy": float(accuracy_score(yte, yp)),
                "macro_f1": float(f1_score(yte, yp, average="macro")),
                "auc": auc,
                "positive_rate": float(np.mean(y)),
            }
        )
        for f, v in zip(feature_cols, clf.feature_importances_):
            imp_rows.append({"target": tgt, "feature": f, "importance": float(v)})
    meta_scores = pd.DataFrame(model_rows)
    meta_imp = pd.DataFrame(imp_rows).sort_values(["target", "importance"], ascending=[True, False])
    write_csv(OUT_META_SCORES, meta_scores)
    write_csv(OUT_META_IMP, meta_imp)

    # 7) predicted high-value lens families
    fam_rows = []
    top1 = meta_imp[meta_imp["target"] == "y_top25"].head(20)
    for _, r in top1.iterrows():
        fam_rows.append({"signal": r["feature"], "importance": r["importance"], "recommended_action": "prioritize_in_next_search"})
    high_family = pd.DataFrame(fam_rows)
    write_csv(OUT_PRED_FAM, high_family)

    # schema harmonization recommendations
    # top missing features by task among high-scoring lenses
    rec_rows = []
    high = summary.sort_values("overall_with_priors", ascending=False).head(500)
    high_ids = set(high["lens_id"].astype(str))
    miss = availability[availability["lens_id"].astype(str).isin(high_ids)].copy()
    miss = miss[miss["runnable"] == 0]
    for task, g in miss.groupby("task"):
        c = Counter()
        for s in g["missing_features"].astype(str):
            c.update([x for x in s.split("|") if x])
        for feat, cnt in c.most_common(30):
            rec_rows.append(
                {
                    "task": task,
                    "missing_feature": feat,
                    "missing_count_in_high_lenses": cnt,
                    "feature_family": fam_map.get(feat, infer_family(feat)),
                    "recommendation": "add_to_task_schema" if cnt >= 8 else "optional",
                }
            )
    schema_recs = pd.DataFrame(rec_rows)
    write_csv(OUT_SCHEMA, schema_recs)

    # cross-task transfer + portability scores already
    write_csv(OUT_XFER, xfer)
    write_csv(OUT_PORT, port)

    # required questions
    strong_cut = summary["overall_with_priors"].quantile(0.95)
    strong = summary[summary["overall_with_priors"] >= strong_cut]
    visually_interesting_only = failures[failures["failure_mode"].isin(["degenerate", "nonportable_missing_features", "redundant"])]
    q1 = {
        "strong_lens_count": int(len(strong)),
        "visually_interesting_only_count": int(len(visually_interesting_only)),
    }
    q2 = {
        "portable_count": int((xfer["portability_category"] == "cross_task_portable").sum()),
        "task_specific_count": int((xfer["portability_category"] == "task_specific_strong").sum()),
    }
    q3 = {
        "nonportable_missing_features_count": int((xfer["portability_category"] == "nonportable_missing_features").sum()),
        "top_missing_features": schema_recs.sort_values("missing_count_in_high_lenses", ascending=False).head(12)[["task", "missing_feature", "missing_count_in_high_lenses"]].to_dict(orient="records") if not schema_recs.empty else [],
    }
    lens7 = evolution[evolution["top_lens_id"].astype(str) == "lens_00000007"]
    q4 = {
        "lens_00000007_top_occurrences": int(len(lens7)),
        "lens_00000007_present_in_summary": bool((summary["lens_id"].astype(str) == "lens_00000007").any()),
    }
    freq_timeline = pd.DataFrame(timeline_rows)
    logsign_dominance = 0
    if not freq_timeline.empty:
        for s in freq_timeline["top_features_by_frequency"]:
            items = [x.split(":")[0] for x in str(s).split("|") if x]
            logsign_dominance += sum(1 for it in items[:8] if infer_family(it) == "log-sign")
    q5 = {"logsign_feature_dominance_signal": int(logsign_dominance)}
    q6 = meta_scores[meta_scores["target"] == "y_top25"][["accuracy", "macro_f1", "auc"]].to_dict(orient="records")
    q7 = {
        "should_move_to_schema_harmonized_portable_search": "yes" if q3["nonportable_missing_features_count"] > 0 else "unclear",
        "portable_count": q2["portable_count"],
    }
    q8 = schema_recs[schema_recs["recommendation"] == "add_to_task_schema"].sort_values("missing_count_in_high_lenses", ascending=False).head(20).to_dict(orient="records") if not schema_recs.empty else []

    results = {
        "safe_target_claim": "Lens evolution and portability analysis tests whether focused geometry discovery can be made systematic by tracking how small lenses change across tasks, checkpoints, and feature-table schemas.",
        "required_questions": {
            "q1_strong_vs_visual_only": q1,
            "q2_portable_lenses": q2,
            "q3_top_lenses_fail_missing_features": q3,
            "q4_lens_00000007_minimal_stable": q4,
            "q5_features_enter_top_over_time": q5,
            "q6_predict_high_value_before_eval": q6,
            "q7_move_to_schema_harmonized_search": q7,
            "q8_missing_features_to_add_candidate_ranking": q8,
        },
        "checkpoint_state": ckpt,
        "head_to_head_reference_keys": list(h2h_json.keys()) if isinstance(h2h_json, dict) else [],
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Report
    report_lines = [
        "# EML Lens Evolution And Portability",
        "",
        "## Goal",
        "Study how focused lenses evolve across tasks/checkpoints and how feature-table schemas affect portability.",
        "",
        "## Core findings",
        f"- Strong lenses (>=95th percentile overall): **{q1['strong_lens_count']}**",
        f"- Portable cross-task lenses: **{q2['portable_count']}**",
        f"- Nonportable missing-feature cases: **{q3['nonportable_missing_features_count']}**",
        f"- lens_00000007 top occurrences across checkpoints/tasks: **{q4['lens_00000007_top_occurrences']}**",
        "",
        "## Why-best by task",
    ]
    for task, info in why_best.items():
        report_lines.append(f"- {task}:")
        report_lines.append(f"  - top feature families: {info.get('top_feature_families', [])}")
        report_lines.append(f"  - mean silhouette: {info.get('mean_silhouette', np.nan)}")
        report_lines.append(f"  - mean centroid ratio: {info.get('mean_centroid_ratio', np.nan)}")
        report_lines.append(f"  - mean shuffled macro-F1: {info.get('mean_shuffled_macro_f1', np.nan)}")
        report_lines.append(f"  - mean external drift: {info.get('mean_external_drift', np.nan)}")
    report_lines += [
        "",
        "## Required questions",
        f"1) Which lenses are genuinely strong vs only visually interesting? {q1}",
        f"2) Which lenses are portable across task tables? {q2}",
        f"3) Which top lenses fail because features are missing? {q3}",
        f"4) Does lens_00000007 remain minimal and stable? {q4}",
        f"5) Which features repeatedly enter top lenses over time? {q5}",
        f"6) Can we predict high-value lenses before exhaustive evaluation? {q6}",
        f"7) Should search move toward schema-harmonized portable lenses? {q7}",
        f"8) Which missing features should be added to candidate-ranking tables? {q8[:10]}",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
    ]
    OUT_MD.write_text("\n".join(report_lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_AVAIL}")
    print(f"Wrote {OUT_PORT}")
    print(f"Wrote {OUT_EVOL}")
    print(f"Wrote {OUT_ENTRY_EXIT}")
    print(f"Wrote {OUT_MUT}")
    print(f"Wrote {OUT_MIN_EQ}")
    print(f"Wrote {OUT_XFER}")
    print(f"Wrote {OUT_FAIL}")
    print(f"Wrote {OUT_META_SCORES}")
    print(f"Wrote {OUT_META_IMP}")
    print(f"Wrote {OUT_PRED_FAM}")
    print(f"Wrote {OUT_SCHEMA}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()

