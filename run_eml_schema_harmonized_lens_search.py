import argparse
import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


BASE_EXH = Path("phase3_outputs") / "exhaustive_focused_geometry_search"
BASE_PORT = Path("phase3_outputs") / "lens_evolution_and_portability"
BASE_H2H = Path("phase3_outputs") / "geometry_lens_head_to_head"
OUT_DIR = Path("phase3_outputs") / "schema_harmonized_lens_search"

IN_MANIFEST = BASE_EXH / "feature_pool_manifest.csv"
IN_SCHEMA_REC = BASE_PORT / "lens_schema_harmonization_recommendations.csv"
IN_AVAIL = BASE_PORT / "lens_task_availability_matrix.csv"
IN_OLD_SUMMARY = BASE_EXH / "searched_lens_summary.csv"
IN_OLD_PORT_RESULTS = BASE_PORT / "lens_evolution_and_portability_results.json"
IN_H2H = BASE_H2H / "geometry_lens_scores.csv"

IN_LOGSIGN = Path("phase3_outputs") / "original_logsign_geometry_validation" / "original_logsign_feature_table.csv"
IN_A1A4 = Path("phase3_outputs") / "a1a4_delta_geometry_by_family" / "a1a4_delta_feature_table.csv"
IN_EXT_CANDS = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_candidates.csv"
IN_CAND_GEOM = Path("phase3_outputs") / "morphology_space_geometry" / "candidate_move_geometry_features.csv"
IN_TRAJ_GEOM = Path("phase3_outputs") / "morphology_space_geometry" / "trajectory_geometry_features.csv"
IN_FORK = Path("phase3_outputs") / "controlled_fork_dataset" / "fork_move_feature_table.csv"
IN_GATE = Path("phase3_outputs") / "terminal_explanation_precision_gate" / "terminal_explanation_gate_features.csv"

OUT_SCHEMA = OUT_DIR / "harmonized_feature_schema_manifest.csv"
OUT_COV = OUT_DIR / "harmonized_task_coverage.csv"
OUT_OP = OUT_DIR / "operator_sector_harmonized.csv"
OUT_FAM = OUT_DIR / "shortcut_family_harmonized.csv"
OUT_RANK = OUT_DIR / "candidate_move_ranking_harmonized.csv"
OUT_HVF = OUT_DIR / "h_vs_failed_harmonized.csv"
OUT_GATE = OUT_DIR / "terminal_gate_harmonized.csv"
OUT_SUMMARY = OUT_DIR / "portable_lens_search_summary.csv"
OUT_TASK = OUT_DIR / "portable_lens_scores_by_task.csv"
OUT_XFER = OUT_DIR / "portable_lens_cross_task_transfer.csv"
OUT_STAB = OUT_DIR / "portable_lens_external_stability.csv"
OUT_SHUF = OUT_DIR / "portable_lens_shuffled_controls.csv"
OUT_REC = OUT_DIR / "portable_lens_recommendations.csv"
OUT_JSON = OUT_DIR / "schema_harmonized_lens_search_results.json"
OUT_MD = OUT_DIR / "EML_SCHEMA_HARMONIZED_LENS_SEARCH_REPORT.md"

PRIORITY_FEATURES = [
    "basin_margin_delta",
    "SignedLogImbalance",
    "PositiveLogCount",
    "NegativeLogCount",
    "ExpNegativeLogMix",
    "TotalLogCount",
    "distance_to_h_candidate",
    "distance_to_failed_candidate",
    "distance_to_h_delta",
    "distance_to_failed_delta",
    "projection_toward_h",
    "basin_margin_t3",
    "candidate_visibility_rank",
    "step2_delta_expr_tree_depth",
    "i2c_delta_branch_size_imbalance",
]

TASKS = [
    "operator_sector",
    "shortcut_family",
    "candidate_move_ranking",
    "h_vs_failed",
    "terminal_gate",
]

DIAGNOSTIC_TASKS = {"shortcut_family", "h_vs_failed"}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
    else:
        df.to_csv(path, index=False)


def label_encode(y: pd.Series) -> np.ndarray:
    return LabelEncoder().fit_transform(y.astype(str).fillna("NA"))


def infer_family(name: str) -> str:
    n = str(name).lower()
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


def split_name(v: str) -> str:
    s = str(v or "")
    if "external01" in s:
        return "external01"
    if "external02" in s:
        return "external02"
    return "internal"


def is_label_proxy(feature: str) -> bool:
    n = str(feature).lower()
    bad = [
        "label_",
        "is_true_h",
        "is_failed_h",
        "terminal_expl_correct",
        "best_utility",
        "outcome_eval",
    ]
    return any(x in n for x in bad)


def is_child_derived(feature: str) -> bool:
    n = str(feature).lower()
    return ("step2_" in n) or n.startswith("i2c_") or ("second_step" in n) or ("child" in n)


def is_candidate_derived(feature: str) -> bool:
    n = str(feature).lower()
    return n.startswith("candidate_") or n.startswith("delta_") or ("_delta" in n)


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


def eval_classification(df: pd.DataFrame, features: Sequence[str], label_col: str, multi_class: bool) -> Dict[str, float]:
    if df.empty or label_col not in df.columns:
        return {}
    d = df.dropna(subset=[label_col]).copy()
    feats = [f for f in features if f in d.columns]
    if len(feats) < 2 or d.empty:
        return {}
    x = d[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = d[label_col]
    if multi_class:
        yv = label_encode(y)
    else:
        yv = pd.to_numeric(y, errors="coerce").fillna(0.0).astype(int).to_numpy()
    if len(np.unique(yv)) < 2:
        return {}
    x = StandardScaler().fit_transform(x)
    xtr, xte, ytr, yte = train_test_split(x, yv, test_size=0.30, random_state=3507, stratify=yv)
    clf = LogisticRegression(max_iter=2500, class_weight="balanced", random_state=3507)
    clf.fit(xtr, ytr)
    yhat = clf.predict(xte)
    out = {
        "accuracy": float(accuracy_score(yte, yhat)),
        "macro_f1": float(f1_score(yte, yhat, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(yte, yhat)),
    }
    try:
        if multi_class:
            p = clf.predict_proba(xte)
            out["auc"] = float(roc_auc_score(yte, p, multi_class="ovr", average="macro"))
        else:
            p = clf.predict_proba(xte)[:, 1]
            out["auc"] = float(roc_auc_score(yte, p))
    except Exception:
        out["auc"] = np.nan
    return out


def rank_metrics(df: pd.DataFrame, features: Sequence[str], label_col: str, group_col: str) -> Dict[str, float]:
    d = df.copy()
    feats = [f for f in features if f in d.columns]
    if len(feats) < 2 or label_col not in d.columns or group_col not in d.columns:
        return {}
    d[label_col] = pd.to_numeric(d[label_col], errors="coerce").fillna(0.0).astype(int)
    d = d[d.groupby(group_col)[group_col].transform("size") >= 2].copy()
    if d.empty:
        return {}

    if "corpus_split" in d.columns:
        d["_split"] = d["corpus_split"].astype(str).map(split_name)
        train = d[d["_split"] == "internal"].copy()
        test = d[d["_split"].isin(["external01", "external02"])].copy()
    else:
        train, test = train_test_split(d, test_size=0.35, random_state=3507, stratify=d[label_col])
    if train.empty or test.empty:
        train, test = train_test_split(d, test_size=0.35, random_state=3507, stratify=d[label_col])
    if train.empty or test.empty:
        return {}

    xtr = train[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ytr = train[label_col].to_numpy(dtype=int)
    xte = test[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    clf = RandomForestClassifier(n_estimators=260, random_state=3507, class_weight="balanced_subsample", n_jobs=-1)
    clf.fit(xtr, ytr)
    p = clf.predict_proba(xte)[:, 1]
    test = test.copy()
    test["_score"] = p
    top1_hits = []
    rr = []
    for _, g in test.groupby(group_col):
        gg = g.sort_values("_score", ascending=False)
        y = gg[label_col].to_numpy(dtype=int)
        if y.sum() == 0:
            continue
        top1_hits.append(int(y[0] == 1))
        pos = np.where(y == 1)[0]
        rr.append(float(1.0 / (1 + pos[0])))
    out = {
        "top1_true_H": float(np.mean(top1_hits)) if top1_hits else np.nan,
        "mrr": float(np.mean(rr)) if rr else np.nan,
    }
    try:
        out["auc"] = float(roc_auc_score(test[label_col].to_numpy(dtype=int), test["_score"].to_numpy(dtype=float)))
    except Exception:
        out["auc"] = np.nan
    return out


def terminal_gate_metrics(df: pd.DataFrame, features: Sequence[str], label_col: str = "terminal_expl_correct") -> Dict[str, float]:
    d = df.copy()
    feats = [f for f in features if f in d.columns]
    if len(feats) < 2 or label_col not in d.columns:
        return {}
    d[label_col] = pd.to_numeric(d[label_col], errors="coerce").fillna(0.0).astype(int)
    if len(d[label_col].unique()) < 2:
        return {}
    x = d[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = d[label_col].to_numpy(dtype=int)
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.35, random_state=3507, stratify=y)
    clf = RandomForestClassifier(n_estimators=260, random_state=3507, class_weight="balanced_subsample", n_jobs=-1)
    clf.fit(xtr, ytr)
    p = clf.predict_proba(xte)[:, 1]
    k = max(1, int(round(len(yte) * 0.5)))
    idx = np.argsort(-p)[:k]
    pred = (p >= 0.5).astype(int)
    return {
        "precision": float(precision_score(yte, pred, zero_division=0)),
        "coverage": float(k / len(yte)),
        "auc": float(roc_auc_score(yte, p)),
        "top50_precision": float(np.mean(yte[idx])),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Schema harmonized portable lens search")
    ap.add_argument("--max-combos", type=int, default=8000, help="Max candidate lens combos to evaluate.")
    ap.add_argument("--seed", type=int, default=3507)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    manifest = read_csv(IN_MANIFEST)
    schema_rec = read_csv(IN_SCHEMA_REC)
    old_avail = read_csv(IN_AVAIL)
    old_summary = read_csv(IN_OLD_SUMMARY)
    h2h = read_csv(IN_H2H)
    old_port_results = json.loads(IN_OLD_PORT_RESULTS.read_text(encoding="utf-8")) if IN_OLD_PORT_RESULTS.exists() else {}

    tasks = build_task_tables()
    feature_universe = set(manifest["feature"].astype(str).tolist()) if not manifest.empty else set()
    for df in tasks.values():
        feature_universe.update(df.columns.astype(str).tolist())
    feature_universe.update(PRIORITY_FEATURES)
    feature_universe = sorted(feature_universe)
    task_cols = {t: set(df.columns.astype(str).tolist()) for t, df in tasks.items()}

    # 1) schema manifest with safety tags
    rec_pairs = set()
    if not schema_rec.empty:
        rec_pairs = set(zip(schema_rec["task"].astype(str), schema_rec["missing_feature"].astype(str)))
    schema_rows = []
    for feat in feature_universe:
        fam = (
            manifest.loc[manifest["feature"].astype(str) == feat, "feature_family"].iloc[0]
            if not manifest.empty and (manifest["feature"].astype(str) == feat).any()
            else infer_family(feat)
        )
        avail_tasks = [t for t in TASKS if feat in task_cols.get(t, set())]
        child = is_child_derived(feat)
        cand = is_candidate_derived(feat)
        proxy = is_label_proxy(feat)
        for task in TASKS:
            available = feat in task_cols.get(task, set())
            if proxy:
                safety = "label_proxy_exclude"
                allowed = 0
                reason = "label-proxy risk"
            elif child and task not in DIAGNOSTIC_TASKS:
                safety = "post_child_diagnostic_only"
                allowed = 0
                reason = "child-derived excluded for non-diagnostic task"
            elif child and task in DIAGNOSTIC_TASKS:
                safety = "post_child_diagnostic_only"
                allowed = int(available)
                reason = "" if available else "not available in task table"
            elif cand and task == "candidate_move_ranking":
                safety = "candidate_safe"
                allowed = int(available)
                reason = "" if available else "not available in task table"
            elif len(avail_tasks) < 3:
                safety = "task_specific_only"
                allowed = 0
                reason = "available in fewer than 3 task tables"
            else:
                safety = "pre_child_safe"
                allowed = int(available)
                reason = "" if available else "not available in task table"
            if (task, feat) in rec_pairs and allowed == 0 and (not proxy):
                reason = (reason + "; harmonization candidate").strip("; ")
            schema_rows.append(
                {
                    "feature": feat,
                    "feature_family": fam,
                    "task": task,
                    "available_by_task": int(available),
                    "safety_by_task": safety,
                    "allowed_for_task": int(allowed),
                    "reason_if_excluded": reason,
                    "child_derived": int(child),
                    "candidate_derived": int(cand),
                    "label_proxy_risk": int(proxy),
                }
            )
    schema_df = pd.DataFrame(schema_rows)
    write_csv(OUT_SCHEMA, schema_df)

    coverage = (
        schema_df.groupby("feature", as_index=False)
        .agg(
            feature_family=("feature_family", "first"),
            task_count_available=("available_by_task", "sum"),
            task_count_allowed=("allowed_for_task", "sum"),
            any_label_proxy=("label_proxy_risk", "max"),
            any_child_derived=("child_derived", "max"),
            any_candidate_derived=("candidate_derived", "max"),
        )
        .sort_values(["task_count_allowed", "task_count_available"], ascending=False)
    )
    write_csv(OUT_COV, coverage)

    # 2) harmonized task tables (shared columns)
    harmonized_cols = sorted(
        set(schema_df[(schema_df["allowed_for_task"] == 1) & (schema_df["label_proxy_risk"] == 0)]["feature"].astype(str).tolist())
    )
    id_cols = [
        "state_id",
        "chain_id",
        "corpus_split",
        "current_expression",
        "candidate_next_expression",
        "operator_label",
        "family",
        "y_h_failed",
        "label_true_h_reachable_h3",
        "terminal_expl_correct",
    ]
    out_table_map = {
        "operator_sector": OUT_OP,
        "shortcut_family": OUT_FAM,
        "candidate_move_ranking": OUT_RANK,
        "h_vs_failed": OUT_HVF,
        "terminal_gate": OUT_GATE,
    }
    for task, df in tasks.items():
        h = df.copy()
        for c in harmonized_cols:
            if c not in h.columns:
                h[c] = np.nan
        keep = [c for c in id_cols if c in h.columns] + harmonized_cols
        h = h[keep].copy()
        write_csv(out_table_map[task], h)

    # 3) portable lens search
    pool_df_strict = coverage[
        (coverage["task_count_available"] >= 3)
        & (coverage["any_label_proxy"] == 0)
        & (coverage["task_count_allowed"] >= 3)
    ].copy()
    pool_df = pool_df_strict.copy()
    fallback_schema_relaxation_used = False
    # prioritize requested features when eligible
    base_pool = pool_df["feature"].astype(str).tolist()
    priority_eligible = [f for f in PRIORITY_FEATURES if f in set(base_pool)]
    others = [f for f in base_pool if f not in set(priority_eligible)]
    # use manifest std to rank
    std_map = {}
    if not manifest.empty:
        std_map = dict(zip(manifest["feature"].astype(str), pd.to_numeric(manifest["std"], errors="coerce").fillna(0.0)))
    others = sorted(others, key=lambda x: float(std_map.get(x, 0.0)), reverse=True)
    pool = priority_eligible + others
    pool = pool[:28] if len(pool) > 28 else pool
    if len(pool) < 2:
        # Fallback if strict 3-table intersection is too sparse in current artifacts.
        pool_df = coverage[
            (coverage["task_count_available"] >= 2)
            & (coverage["any_label_proxy"] == 0)
            & (coverage["task_count_allowed"] >= 2)
        ].copy()
        base_pool = pool_df["feature"].astype(str).tolist()
        priority_eligible = [f for f in PRIORITY_FEATURES if f in set(base_pool)]
        others = [f for f in base_pool if f not in set(priority_eligible)]
        others = sorted(others, key=lambda x: float(std_map.get(x, 0.0)), reverse=True)
        pool = priority_eligible + others
        pool = pool[:28] if len(pool) > 28 else pool
        fallback_schema_relaxation_used = True
    if len(pool) < 2:
        raise RuntimeError("Portable feature pool too small after safety filtering.")

    combos = []
    for k in [2, 3, 4]:
        combos.extend(list(combinations(pool, k)))
    if len(combos) > args.max_combos:
        combos = random.sample(combos, args.max_combos)

    lens_rows = []
    task_rows = []
    stab_rows = []
    shuf_rows = []
    for i, feats in enumerate(combos):
        lid = f"portable_lens_{i:06d}"
        feats = list(feats)
        row = {"lens_id": lid, "dimension": len(feats), "features": "|".join(feats)}
        runnable_count = 0
        metric_vals = []

        # operator
        op_feats = [f for f in feats if ((schema_df["feature"] == f) & (schema_df["task"] == "operator_sector") & (schema_df["allowed_for_task"] == 1)).any()]
        m = eval_classification(tasks["operator_sector"], op_feats, "operator_label", True)
        if m:
            row.update({f"operator_{k}": v for k, v in m.items()})
            runnable_count += 1
            metric_vals.append(m.get("macro_f1", np.nan))
            task_rows.append({"lens_id": lid, "task": "operator_sector", "features_used": "|".join(op_feats), **m})
            sm = eval_classification(tasks["operator_sector"].assign(_y_shuf=np.random.default_rng(args.seed).permutation(tasks["operator_sector"]["operator_label"].to_numpy())), op_feats, "_y_shuf", True)
            if sm:
                shuf_rows.append({"lens_id": lid, "task": "operator_sector", "shuffled_macro_f1": sm.get("macro_f1", np.nan)})

        # family
        fam_feats = [f for f in feats if ((schema_df["feature"] == f) & (schema_df["task"] == "shortcut_family") & (schema_df["allowed_for_task"] == 1)).any()]
        m = eval_classification(tasks["shortcut_family"], fam_feats, "family", True)
        if m:
            row.update({f"family_{k}": v for k, v in m.items()})
            runnable_count += 1
            metric_vals.append(m.get("macro_f1", np.nan))
            task_rows.append({"lens_id": lid, "task": "shortcut_family", "features_used": "|".join(fam_feats), **m})
            sm = eval_classification(tasks["shortcut_family"].assign(_y_shuf=np.random.default_rng(args.seed).permutation(tasks["shortcut_family"]["family"].to_numpy())), fam_feats, "_y_shuf", True)
            if sm:
                shuf_rows.append({"lens_id": lid, "task": "shortcut_family", "shuffled_macro_f1": sm.get("macro_f1", np.nan)})

        # h vs failed
        hvf_feats = [f for f in feats if ((schema_df["feature"] == f) & (schema_df["task"] == "h_vs_failed") & (schema_df["allowed_for_task"] == 1)).any()]
        m = eval_classification(tasks["h_vs_failed"], hvf_feats, "y_h_failed", False)
        if m:
            row.update({f"hfailed_{k}": v for k, v in m.items()})
            runnable_count += 1
            metric_vals.append(m.get("macro_f1", np.nan))
            task_rows.append({"lens_id": lid, "task": "h_vs_failed", "features_used": "|".join(hvf_feats), **m})
            sm = eval_classification(tasks["h_vs_failed"].assign(_y_shuf=np.random.default_rng(args.seed).permutation(tasks["h_vs_failed"]["y_h_failed"].to_numpy())), hvf_feats, "_y_shuf", False)
            if sm:
                shuf_rows.append({"lens_id": lid, "task": "h_vs_failed", "shuffled_macro_f1": sm.get("macro_f1", np.nan)})

        # ranking
        rank_feats = [f for f in feats if ((schema_df["feature"] == f) & (schema_df["task"] == "candidate_move_ranking") & (schema_df["allowed_for_task"] == 1)).any()]
        m = rank_metrics(tasks["candidate_move_ranking"], rank_feats, "label_true_h_reachable_h3", "state_id")
        if m:
            row.update({f"rank_{k}": v for k, v in m.items()})
            runnable_count += 1
            metric_vals.append(m.get("top1_true_H", np.nan))
            task_rows.append({"lens_id": lid, "task": "candidate_move_ranking", "features_used": "|".join(rank_feats), **m})
            # external stability for ranking
            rr = tasks["candidate_move_ranking"].copy()
            if "corpus_split" in rr.columns and not rr.empty and len(rank_feats) >= 2:
                by = {}
                for sp in ["external01", "external02"]:
                    g = rr[rr["corpus_split"].astype(str).map(split_name) == sp].copy()
                    if g.empty:
                        continue
                    gm = rank_metrics(g, rank_feats, "label_true_h_reachable_h3", "state_id")
                    by[sp] = gm.get("top1_true_H", np.nan)
                if "external01" in by and "external02" in by and pd.notna(by["external01"]) and pd.notna(by["external02"]):
                    stab_rows.append({"lens_id": lid, "task": "candidate_move_ranking", "external01": by["external01"], "external02": by["external02"], "external_drift": abs(by["external01"] - by["external02"])})

        # terminal gate
        gate_feats = [f for f in feats if ((schema_df["feature"] == f) & (schema_df["task"] == "terminal_gate") & (schema_df["allowed_for_task"] == 1)).any()]
        m = terminal_gate_metrics(tasks["terminal_gate"], gate_feats, "terminal_expl_correct")
        if m:
            row.update({f"gate_{k}": v for k, v in m.items()})
            runnable_count += 1
            metric_vals.append(m.get("top50_precision", np.nan))
            task_rows.append({"lens_id": lid, "task": "terminal_gate", "features_used": "|".join(gate_feats), **m})
            gg = tasks["terminal_gate"].copy()
            if "corpus_split" in gg.columns and not gg.empty and len(gate_feats) >= 2:
                by = {}
                for sp in ["external01", "external02"]:
                    g = gg[gg["corpus_split"].astype(str).map(split_name) == sp].copy()
                    if g.empty:
                        continue
                    gm = terminal_gate_metrics(g, gate_feats, "terminal_expl_correct")
                    by[sp] = gm.get("top50_precision", np.nan)
                if "external01" in by and "external02" in by and pd.notna(by["external01"]) and pd.notna(by["external02"]):
                    stab_rows.append({"lens_id": lid, "task": "terminal_gate", "external01": by["external01"], "external02": by["external02"], "external_drift": abs(by["external01"] - by["external02"])})

        row["runnable_task_count"] = runnable_count
        vals = [float(v) for v in metric_vals if pd.notna(v)]
        row["overall_portable_score"] = float(np.mean(vals)) if vals else np.nan
        row["portability_score"] = float(runnable_count / len(TASKS))
        lens_rows.append(row)

    portable_summary = pd.DataFrame(lens_rows).sort_values("overall_portable_score", ascending=False)
    task_scores = pd.DataFrame(task_rows)
    ext_stab = pd.DataFrame(stab_rows)
    shuf_df = pd.DataFrame(shuf_rows)
    write_csv(OUT_SUMMARY, portable_summary)
    write_csv(OUT_TASK, task_scores)
    write_csv(OUT_STAB, ext_stab)
    write_csv(OUT_SHUF, shuf_df)

    # 4) cross-task transfer + recommendations
    xfer_rows = []
    if not portable_summary.empty:
        for _, r in portable_summary.iterrows():
            vals = {
                "operator_sector": pd.to_numeric(r.get("operator_macro_f1", np.nan), errors="coerce"),
                "shortcut_family": pd.to_numeric(r.get("family_macro_f1", np.nan), errors="coerce"),
                "h_vs_failed": pd.to_numeric(r.get("hfailed_macro_f1", np.nan), errors="coerce"),
                "candidate_move_ranking": pd.to_numeric(r.get("rank_top1_true_H", np.nan), errors="coerce"),
                "terminal_gate": pd.to_numeric(r.get("gate_top50_precision", np.nan), errors="coerce"),
            }
            primary = max(vals, key=lambda k: (-1 if pd.isna(vals[k]) else vals[k]))
            primary_val = vals[primary]
            others = [v for k, v in vals.items() if k != primary and pd.notna(v)]
            other_mean = float(np.mean(others)) if others else np.nan
            if r["runnable_task_count"] >= 4 and pd.notna(primary_val) and primary_val >= 0.60 and pd.notna(other_mean) and other_mean >= 0.50:
                cat = "cross_task_portable"
            elif r["runnable_task_count"] >= 3 and pd.notna(primary_val) and primary_val >= 0.60:
                cat = "task_specific_strong"
            elif r["runnable_task_count"] < 3:
                cat = "nonportable_missing_features"
            else:
                cat = "table_specific_only"
            xfer_rows.append(
                {
                    "lens_id": r["lens_id"],
                    "primary_task": primary,
                    "primary_metric": primary_val,
                    "other_task_mean_metric": other_mean,
                    "runnable_task_count": int(r["runnable_task_count"]),
                    "portability_category": cat,
                }
            )
    xfer = pd.DataFrame(xfer_rows)
    write_csv(OUT_XFER, xfer)

    # baseline comparisons
    base = {}
    if not h2h.empty:
        def _v(task, lens, metric):
            q = h2h[(h2h["task"] == task) & (h2h["lens"] == lens) & (h2h["metric"] == metric)]
            return float(q["value"].iloc[0]) if not q.empty else np.nan

        base = {
            "operator_sector": {
                "broad_morphology": _v("operator_sector_classification", "broad_morphology_geometry", "macro_f1"),
                "current_gps": _v("operator_sector_classification", "current_gps_score", "macro_f1"),
            },
            "shortcut_family": {
                "broad_morphology": _v("shortcut_family_classification_A_B_C_H", "broad_morphology_geometry", "macro_f1"),
                "current_gps": _v("shortcut_family_classification_A_B_C_H", "current_gps_score", "macro_f1"),
            },
            "h_vs_failed": {
                "current_gps": _v("h_vs_failed_h_classification", "current_gps_score", "macro_f1"),
                "h_distance_basin_geometry": _v("h_vs_failed_h_classification", "h_distance_basin_geometry", "macro_f1"),
            },
            "candidate_move_ranking": {
                "lookahead3_score": _v("candidate_move_ranking_top1_true_H", "lookahead3_score", "top1_true_H"),
                "graph_context_score": _v("candidate_move_ranking_top1_true_H", "graph_context_score", "top1_true_H"),
                "current_gps": _v("candidate_move_ranking_top1_true_H", "current_gps_score", "top1_true_H"),
                "h_distance_basin_geometry": _v("candidate_move_ranking_top1_true_H", "h_distance_basin_geometry", "top1_true_H"),
                "broad_morphology": _v("candidate_move_ranking_top1_true_H", "broad_morphology_geometry", "top1_true_H"),
            },
            "terminal_gate": {
                "broad_morphology": _v("terminal_explanation_gate_precision_coverage", "broad_morphology_geometry", "precision"),
                "current_gps": _v("terminal_explanation_gate_precision_coverage", "current_gps_score", "precision"),
            },
        }

    rec_rows = []
    if not task_scores.empty:
        task_metric = {
            "operator_sector": "macro_f1",
            "shortcut_family": "macro_f1",
            "h_vs_failed": "macro_f1",
            "candidate_move_ranking": "top1_true_H",
            "terminal_gate": "top50_precision",
        }
        for t, m in task_metric.items():
            s = task_scores[task_scores["task"] == t].copy()
            if s.empty or m not in s.columns:
                continue
            s = s.dropna(subset=[m]).sort_values(m, ascending=False)
            if s.empty:
                continue
            best = s.iloc[0]
            rec_rows.append(
                {
                    "task": t,
                    "metric": m,
                    "best_lens_id": best["lens_id"],
                    "best_metric_value": float(best[m]),
                    "features_used": best.get("features_used", ""),
                    "beats_broad_morphology": int(pd.notna(base.get(t, {}).get("broad_morphology", np.nan)) and float(best[m]) > float(base[t]["broad_morphology"])),
                    "beats_current_gps": int(pd.notna(base.get(t, {}).get("current_gps", np.nan)) and float(best[m]) > float(base[t]["current_gps"])),
                    "approaches_lookahead3_graph_context": int(
                        t == "candidate_move_ranking"
                        and pd.notna(base[t].get("lookahead3_score", np.nan))
                        and float(best[m]) >= float(base[t]["lookahead3_score"]) - 0.03
                    ),
                }
            )
    recommendations = pd.DataFrame(rec_rows)
    write_csv(OUT_REC, recommendations)

    # before/after comparison
    old_portable = 0
    old_missing = 0
    try:
        old_portable = int(old_port_results["required_questions"]["q2_portable_lenses"]["portable_count"])
        old_missing = int(old_port_results["required_questions"]["q3_top_lenses_fail_missing_features"]["nonportable_missing_features_count"])
    except Exception:
        pass
    new_portable = int((xfer["portability_category"] == "cross_task_portable").sum()) if not xfer.empty else 0
    new_missing = int((xfer["portability_category"] == "nonportable_missing_features").sum()) if not xfer.empty else 0

    # required questions
    q1 = {"portable_lenses_created": new_portable, "answer": "yes" if new_portable > 0 else "partial_or_no"}
    q2 = {"missing_feature_failures_before": old_missing, "missing_feature_failures_after": new_missing, "eliminated": max(0, old_missing - new_missing)}
    q3 = (
        coverage[(coverage["task_count_allowed"] >= 3) & (coverage["any_label_proxy"] == 0)]
        .sort_values("task_count_allowed", ascending=False)
        .head(30)[["feature", "feature_family", "task_count_allowed"]]
        .to_dict(orient="records")
    )
    survivors = portable_summary.sort_values("overall_portable_score", ascending=False).head(50) if not portable_summary.empty else pd.DataFrame()
    q4 = {"survivor_count_top50": int(len(survivors)), "example_survivors": survivors.head(12)[["lens_id", "features", "overall_portable_score"]].to_dict(orient="records") if not survivors.empty else []}
    q5 = recommendations[["task", "best_metric_value", "beats_broad_morphology", "beats_current_gps"]].to_dict(orient="records") if not recommendations.empty else []
    q6 = (
        recommendations[recommendations["task"] == "candidate_move_ranking"][["best_metric_value", "approaches_lookahead3_graph_context"]].to_dict(orient="records")
        if not recommendations.empty
        else []
    )
    q7 = (
        schema_df[(schema_df["allowed_for_task"] == 1) & (schema_df["label_proxy_risk"] == 0)]
        .groupby("feature", as_index=False)["task"]
        .nunique()
        .rename(columns={"task": "task_coverage"})
        .sort_values("task_coverage", ascending=False)
        .head(30)
        .to_dict(orient="records")
    )
    q8 = {
        "fragmentation_explains_transfer_failure": "yes" if old_missing > new_missing else "partial",
        "evidence": {"old_missing_feature_failures": old_missing, "new_missing_feature_failures": new_missing},
    }

    results = {
        "safe_target_claim": "Schema-harmonized lens search tests whether focused-geometry discovery becomes more reliable when all tasks share a safety-tagged feature schema instead of fragmented task-specific tables.",
        "run_config": vars(args),
        "strict_3_task_pool_size": int(len(pool_df_strict)),
        "fallback_schema_relaxation_used": bool(fallback_schema_relaxation_used),
        "pool_size": len(pool),
        "combo_count": len(combos),
        "required_questions": {
            "q1_portable_lenses_created": q1,
            "q2_missing_feature_failures_eliminated": q2,
            "q3_safe_portable_features": q3,
            "q4_lenses_surviving_safety_filter": q4,
            "q5_portable_lenses_vs_broad_or_gps": q5,
            "q6_portable_lenses_vs_lookahead_graph_ranking": q6,
            "q7_standard_columns_future_tables": q7,
            "q8_schema_fragmentation_explains_failures": q8,
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report_lines = [
        "# EML Schema Harmonized Lens Search",
        "",
        "## Goal",
        "Build a safety-tagged harmonized feature schema and rerun portable-focused lens search across tasks.",
        "",
        "## Search summary",
        f"- Portable feature pool size: **{len(pool)}**",
        f"- Evaluated lens combos: **{len(combos)}**",
        f"- Portable cross-task lenses (new): **{new_portable}**",
        f"- Missing-feature failures before -> after: **{old_missing} -> {new_missing}**",
        "",
        "## Required questions",
        f"1) Does schema harmonization create portable lenses? {q1}",
        f"2) How many missing-feature failures are eliminated? {q2}",
        f"3) Which features are safe and portable across tasks? {q3[:10]}",
        f"4) Which focused lenses survive safety filtering? {q4}",
        f"5) Do portable lenses beat broad morphology or current GPS? {q5}",
        f"6) Do portable lenses approach lookahead3/graph-context for ranking? {q6}",
        f"7) Which features should become standard columns? {q7[:15]}",
        f"8) Does schema fragmentation explain transfer failures? {q8}",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
    ]
    OUT_MD.write_text("\n".join(report_lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_SCHEMA}")
    print(f"Wrote {OUT_COV}")
    print(f"Wrote {OUT_OP}")
    print(f"Wrote {OUT_FAM}")
    print(f"Wrote {OUT_RANK}")
    print(f"Wrote {OUT_HVF}")
    print(f"Wrote {OUT_GATE}")
    print(f"Wrote {OUT_SUMMARY}")
    print(f"Wrote {OUT_TASK}")
    print(f"Wrote {OUT_XFER}")
    print(f"Wrote {OUT_STAB}")
    print(f"Wrote {OUT_SHUF}")
    print(f"Wrote {OUT_REC}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()

