import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


LENS_ID = "lens_00017616"
LENS_FEATURES = [
    "SignedLogImbalance",
    "distance_to_h_candidate",
    "h3_lookahead_gain_y",
    "step2_delta_expr_tree_depth",
]

OUT_DIR = Path("phase3_outputs") / "move_ranking_lens_00017616_safety_validation"
OUT_FEATURE_SAFETY = OUT_DIR / "lens_00017616_feature_safety.csv"
OUT_ABL = OUT_DIR / "lens_00017616_ablation_scores.csv"
OUT_EXT = OUT_DIR / "lens_00017616_external_scores.csv"
OUT_VS = OUT_DIR / "lens_00017616_vs_baselines.csv"
OUT_SHUF = OUT_DIR / "lens_00017616_shuffled_controls.csv"
OUT_EX = OUT_DIR / "lens_00017616_decision_examples.csv"
OUT_JSON = OUT_DIR / "lens_00017616_safety_validation_results.json"
OUT_MD = OUT_DIR / "EML_MOVE_RANKING_LENS_00017616_SAFETY_VALIDATION_REPORT.md"

IN_EXT = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_candidates.csv"
IN_CAND_GEOM = Path("phase3_outputs") / "morphology_space_geometry" / "candidate_move_geometry_features.csv"
IN_TRAJ = Path("phase3_outputs") / "morphology_space_geometry" / "trajectory_geometry_features.csv"
IN_FORK = Path("phase3_outputs") / "controlled_fork_dataset" / "fork_move_feature_table.csv"
IN_H2H = Path("phase3_outputs") / "geometry_lens_head_to_head" / "geometry_lens_scores.csv"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def split_name(v: str) -> str:
    s = str(v or "")
    if "external01" in s:
        return "external01"
    if "external02" in s:
        return "external02"
    return "internal"


def feature_category(f: str) -> str:
    n = f.lower()
    if "label_" in n or "is_true_h" in n or "is_failed_h" in n:
        return "label_proxy_exclude"
    if "step2_" in n or n.startswith("i2c_") or "two_step_" in n or "second_step" in n:
        return "post_child_diagnostic_only"
    if "lookahead" in n or n.startswith("h3_") or n.startswith("h4_"):
        return "lookahead_safe"
    if "candidate_" in n or "distance_to_" in n or "delta_" in n:
        return "candidate_safe"
    return "pre_child_safe"


def build_ranking_df() -> pd.DataFrame:
    ext = read_csv(IN_EXT)
    cand_geom = read_csv(IN_CAND_GEOM)
    traj = read_csv(IN_TRAJ)
    fork = read_csv(IN_FORK)
    if ext.empty:
        return pd.DataFrame()
    d = ext.copy()
    d["row_uid"] = d["state_id"].astype(str) + "||" + d["candidate_next_expression"].astype(str)
    if not cand_geom.empty:
        cg = cand_geom.copy()
        if "row_uid" not in cg.columns:
            cg["row_uid"] = cg["state_id"].astype(str) + "||" + cg["candidate_next_expression"].astype(str)
        keep = [c for c in cg.columns if c in {"row_uid", "projection_toward_h", "projection_away_failed_h", "distance_to_h_candidate", "distance_to_failed_candidate", "move_vector_norm", "distance_improvement_toward_h"}]
        d = d.merge(cg[keep].drop_duplicates("row_uid"), on="row_uid", how="left")
    if not traj.empty:
        tg = traj.copy()
        if "row_uid" not in tg.columns:
            tg["row_uid"] = tg["state_id"].astype(str) + "||" + tg["candidate_next_expression"].astype(str)
        keep = [c for c in tg.columns if c in {"row_uid", "basin_margin_t3", "basin_margin_delta", "distance_to_h_delta", "distance_to_failed_delta", "h3_lookahead_gain", "h4_lookahead_gain"}]
        d = d.merge(tg[keep].drop_duplicates("row_uid"), on="row_uid", how="left")
    if not fork.empty:
        fk = fork.copy()
        fk["row_uid"] = fk["state_id"].astype(str) + "||" + fk["candidate_next_expression"].astype(str)
        keep = [c for c in fk.columns if c in {"row_uid", "gps_score", "h3_lookahead_gain", "h4_lookahead_gain", "current_visibility_rank", "delta_visibility_rank"}]
        d = d.merge(fk[keep].drop_duplicates("row_uid"), on="row_uid", how="left")
    return d


def grouped_train_test(d: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    x = d.copy()
    x["group_key"] = x.get("current_expression", "").astype(str)
    x.loc[x["group_key"].str.len() == 0, "group_key"] = x["state_id"].astype(str)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=3507)
    idx = np.arange(len(x))
    tr_idx, te_idx = next(gss.split(idx, groups=x["group_key"]))
    return x.iloc[tr_idx].copy(), x.iloc[te_idx].copy()


def rank_eval(train: pd.DataFrame, test: pd.DataFrame, features: List[str], label_col: str = "label_true_h_reachable_h3") -> Dict:
    feats = [f for f in features if f in train.columns and f in test.columns]
    if len(feats) < 1:
        return {"error": "no_features_available", "features_used": feats}
    tr = train.dropna(subset=[label_col, "state_id"] + feats).copy()
    te = test.dropna(subset=[label_col, "state_id"] + feats).copy()
    if tr.empty or te.empty:
        return {"error": "empty_after_dropna", "features_used": feats}
    tr[label_col] = pd.to_numeric(tr[label_col], errors="coerce").fillna(0).astype(int)
    te[label_col] = pd.to_numeric(te[label_col], errors="coerce").fillna(0).astype(int)
    if len(np.unique(tr[label_col])) < 2:
        return {"error": "single_class_train", "features_used": feats}

    xtr = tr[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    ytr = tr[label_col].to_numpy(int)
    xte = te[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)

    clf = RandomForestClassifier(n_estimators=300, random_state=3507, class_weight="balanced_subsample", n_jobs=-1)
    clf.fit(xtr, ytr)
    proba = clf.predict_proba(xte)[:, 1]
    te = te.copy()
    te["_score"] = proba
    pred = (proba >= 0.5).astype(int)
    yte = te[label_col].to_numpy(int)

    top_hits = []
    rr = []
    regrets = []
    for _, g in te.groupby("state_id"):
        gg = g.sort_values("_score", ascending=False)
        y = gg[label_col].to_numpy(int)
        if y.sum() == 0:
            continue
        hit = int(y[0] == 1)
        top_hits.append(hit)
        pos = np.where(y == 1)[0]
        rr.append(float(1.0 / (1 + pos[0])))
        regrets.append(float(1 - hit))

    out = {
        "features_used": feats,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "support_class_0": int((yte == 0).sum()),
        "support_class_1": int((yte == 1).sum()),
        "top1_true_H": float(np.mean(top_hits)) if top_hits else np.nan,
        "mrr": float(np.mean(rr)) if rr else np.nan,
        "pairwise_auc": float(roc_auc_score(yte, proba)) if len(np.unique(yte)) > 1 else np.nan,
        "regret_vs_oracle": float(np.mean(regrets)) if regrets else np.nan,
        "precision_class1": float(precision_score(yte, pred, zero_division=0)),
        "recall_class1": float(recall_score(yte, pred, zero_division=0)),
    }
    return out, te


def top1_from_score_col(df: pd.DataFrame, score_col: str, label_col: str = "label_true_h_reachable_h3") -> float:
    if score_col not in df.columns:
        return np.nan
    d = df.dropna(subset=[score_col, label_col, "state_id"]).copy()
    if d.empty:
        return np.nan
    d[label_col] = pd.to_numeric(d[label_col], errors="coerce").fillna(0).astype(int)
    hits = []
    for _, g in d.groupby("state_id"):
        y = g.sort_values(score_col, ascending=False)[label_col].to_numpy(int)
        if y.sum() == 0:
            continue
        hits.append(int(y[0] == 1))
    return float(np.mean(hits)) if hits else np.nan


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = build_ranking_df()
    if d.empty:
        raise RuntimeError("Ranking table unavailable.")

    # feature safety classification
    fs_rows = []
    for f in LENS_FEATURES:
        cat = feature_category(f)
        safe = int(cat in {"pre_child_safe", "candidate_safe", "lookahead_safe"})
        fs_rows.append(
            {
                "lens_id": LENS_ID,
                "feature": f,
                "safety_class": cat,
                "safe_for_move_ranking": safe,
                "reason": "post-child diagnostic only" if cat == "post_child_diagnostic_only" else ("label proxy risk" if cat == "label_proxy_exclude" else "allowed"),
            }
        )
    feature_safety = pd.DataFrame(fs_rows)
    feature_safety.to_csv(OUT_FEATURE_SAFETY, index=False)

    # train/test grouped split
    train, test = grouped_train_test(d)
    if "corpus_split" in d.columns:
        test_ext1 = d[d["corpus_split"].astype(str).map(split_name) == "external01"].copy()
        test_ext2 = d[d["corpus_split"].astype(str).map(split_name) == "external02"].copy()
    else:
        test_ext1, test_ext2 = pd.DataFrame(), pd.DataFrame()

    categories = {r["feature"]: r["safety_class"] for r in fs_rows}
    post_child_feats = [f for f, c in categories.items() if c == "post_child_diagnostic_only"]
    lookahead_feats = [f for f, c in categories.items() if c == "lookahead_safe"]
    candidate_safe_feats = [f for f, c in categories.items() if c == "candidate_safe"]
    pre_child_safe_feats = [f for f, c in categories.items() if c == "pre_child_safe"]

    ablations = [("full_lens", LENS_FEATURES)]
    if "step2_delta_expr_tree_depth" in LENS_FEATURES:
        ablations.append(("remove_step2_delta_expr_tree_depth", [f for f in LENS_FEATURES if f != "step2_delta_expr_tree_depth"]))
    for f in post_child_feats:
        ablations.append((f"remove_post_child_{f}", [x for x in LENS_FEATURES if x != f]))
    for f in lookahead_feats:
        ablations.append((f"remove_lookahead_{f}", [x for x in LENS_FEATURES if x != f]))
    ablations.append(("candidate_safe_only_subset", candidate_safe_feats))
    ablations.append(("pre_child_safe_only_subset", pre_child_safe_feats))
    # deduplicate
    seen = set()
    ablations_u = []
    for n, feats in ablations:
        key = tuple(feats)
        if key in seen:
            continue
        seen.add(key)
        ablations_u.append((n, feats))
    ablations = ablations_u

    ab_rows = []
    ext_rows = []
    shuf_rows = []
    example_rows = []

    full_eval = None
    full_test_scored = None
    safe_eval = None
    safe_test_scored = None

    for name, feats in ablations:
        ev = rank_eval(train, test, feats)
        if isinstance(ev, tuple):
            m, scored = ev
        else:
            m, scored = ev, pd.DataFrame()
        ab_rows.append({"ablation": name, "features": "|".join(feats), **{k: v for k, v in m.items() if k != "features_used"}})

        if name == "full_lens":
            full_eval = m
            full_test_scored = scored
        if name == "candidate_safe_only_subset":
            safe_eval = m
            safe_test_scored = scored

        # external split scores
        for sp_name, sp_df in [("external01", test_ext1), ("external02", test_ext2)]:
            sev = rank_eval(train, sp_df, feats)
            if isinstance(sev, tuple):
                sm = sev[0]
            else:
                sm = sev
            ext_rows.append({"ablation": name, "split": sp_name, "features": "|".join(feats), **{k: v for k, v in sm.items() if k != "features_used"}})

        # shuffled label control (permute label within state in test)
        t = test.copy()
        if not t.empty and "label_true_h_reachable_h3" in t.columns:
            rng = np.random.default_rng(3507)
            t["label_true_h_reachable_h3"] = t.groupby("state_id")["label_true_h_reachable_h3"].transform(lambda s: rng.permutation(pd.to_numeric(s, errors="coerce").fillna(0).astype(int).to_numpy()))
            sev = rank_eval(train, t, feats)
            if isinstance(sev, tuple):
                sm = sev[0]
            else:
                sm = sev
            shuf_rows.append({"ablation": name, "features": "|".join(feats), "shuffled_top1_true_H": sm.get("top1_true_H", np.nan), "shuffled_mrr": sm.get("mrr", np.nan), "shuffled_pairwise_auc": sm.get("pairwise_auc", np.nan)})

    ab_df = pd.DataFrame(ab_rows)
    ext_df = pd.DataFrame(ext_rows)
    shuf_df = pd.DataFrame(shuf_rows)
    ab_df.to_csv(OUT_ABL, index=False)
    ext_df.to_csv(OUT_EXT, index=False)
    shuf_df.to_csv(OUT_SHUF, index=False)

    # baseline comparisons
    h2h = read_csv(IN_H2H)
    def _h2h(lens):
        q = h2h[(h2h["task"] == "candidate_move_ranking_top1_true_H") & (h2h["lens"] == lens) & (h2h["metric"] == "top1_true_H")]
        return float(q["value"].iloc[0]) if not q.empty else np.nan
    baseline_rows = [
        {"baseline": "lookahead3_score", "top1_true_H": _h2h("lookahead3_score")},
        {"baseline": "graph_context_score", "top1_true_H": _h2h("graph_context_score")},
        {"baseline": "current_GPS", "top1_true_H": _h2h("current_gps_score")},
        {"baseline": "h_distance_basin_geometry", "top1_true_H": _h2h("h_distance_basin_geometry")},
    ]
    if full_eval is not None:
        baseline_rows.append({"baseline": "lens_00017616_full", "top1_true_H": full_eval.get("top1_true_H", np.nan)})
    if safe_eval is not None:
        baseline_rows.append({"baseline": "lens_00017616_candidate_safe_only", "top1_true_H": safe_eval.get("top1_true_H", np.nan)})
    vs_df = pd.DataFrame(baseline_rows)
    vs_df.to_csv(OUT_VS, index=False)

    # decision examples
    baseline_score_col = None
    for cand in ["score_lookahead_3_step_model", "h3_best_utility", "h3_lookahead_gain_y", "h3_lookahead_gain_x", "h3_lookahead_gain"]:
        if cand in test.columns:
            baseline_score_col = cand
            break
    if full_test_scored is not None and not full_test_scored.empty and baseline_score_col is not None:
        b = test.dropna(subset=["state_id", baseline_score_col, "label_true_h_reachable_h3"]).copy()
        b["label_true_h_reachable_h3"] = pd.to_numeric(b["label_true_h_reachable_h3"], errors="coerce").fillna(0).astype(int)
        # per-state top candidate under baseline and full lens
        full_top = full_test_scored.sort_values(["state_id", "_score"], ascending=[True, False]).groupby("state_id").head(1)
        base_top = b.sort_values(["state_id", baseline_score_col], ascending=[True, False]).groupby("state_id").head(1)
        full_map = dict(zip(full_top["state_id"].astype(str), full_top["label_true_h_reachable_h3"].astype(int)))
        base_map = dict(zip(base_top["state_id"].astype(str), base_top["label_true_h_reachable_h3"].astype(int)))
        common = sorted(set(full_map.keys()) & set(base_map.keys()))
        for sid in common[:2000]:
            f = full_map[sid]
            g = base_map[sid]
            if f == 1 and g == 0:
                example_rows.append({"example_type": "wins_over_lookahead3", "state_id": sid, "full_top_is_true_h": f, "baseline_top_is_true_h": g, "note": baseline_score_col})
            elif f == 0 and g == 1:
                example_rows.append({"example_type": "losses_vs_lookahead3", "state_id": sid, "full_top_is_true_h": f, "baseline_top_is_true_h": g, "note": baseline_score_col})
        # post-child changes
        no_post = [r for r in ablations if r[0].startswith("remove_post_child_")]
        if no_post:
            name, feats = no_post[0]
            pev = rank_eval(train, test, feats)
            psc = pev[1] if isinstance(pev, tuple) else pd.DataFrame()
            if not psc.empty:
                post_top = psc.sort_values(["state_id", "_score"], ascending=[True, False]).groupby("state_id").head(1)
                post_map = dict(zip(post_top["state_id"].astype(str), post_top["label_true_h_reachable_h3"].astype(int)))
                for sid in sorted(set(full_map.keys()) & set(post_map.keys()))[:2000]:
                    if full_map[sid] != post_map[sid]:
                        example_rows.append({"example_type": "post_child_feature_changes_decision", "state_id": sid, "full_top_is_true_h": full_map[sid], "ablation_top_is_true_h": post_map[sid], "note": name})
        # candidate-safe still wins
        if safe_test_scored is not None and not safe_test_scored.empty:
            safe_top = safe_test_scored.sort_values(["state_id", "_score"], ascending=[True, False]).groupby("state_id").head(1)
            safe_map = dict(zip(safe_top["state_id"].astype(str), safe_top["label_true_h_reachable_h3"].astype(int)))
            for sid in sorted(set(safe_map.keys()) & set(base_map.keys()))[:2000]:
                if safe_map[sid] == 1 and base_map[sid] == 0:
                    example_rows.append({"example_type": "candidate_safe_only_still_wins", "state_id": sid, "candidate_safe_top_is_true_h": safe_map[sid], "baseline_top_is_true_h": base_map[sid], "note": baseline_score_col})
    ex_df = pd.DataFrame(example_rows)
    ex_df.to_csv(OUT_EX, index=False)

    # temporal/split drift check
    split_drift = {}
    for ab in ext_df["ablation"].dropna().unique():
        e = ext_df[ext_df["ablation"] == ab]
        if e.empty:
            continue
        a = pd.to_numeric(e.loc[e["split"] == "external01", "top1_true_H"], errors="coerce")
        b = pd.to_numeric(e.loc[e["split"] == "external02", "top1_true_H"], errors="coerce")
        if not a.empty and not b.empty and pd.notna(a.iloc[0]) and pd.notna(b.iloc[0]):
            split_drift[ab] = float(abs(a.iloc[0] - b.iloc[0]))

    # conclusion logic
    full_top1 = float(full_eval.get("top1_true_H", np.nan)) if isinstance(full_eval, dict) else np.nan
    safe_top1 = float(safe_eval.get("top1_true_H", np.nan)) if isinstance(safe_eval, dict) else np.nan
    look3 = _h2h("lookahead3_score")
    graph = _h2h("graph_context_score")
    post_drop = np.nan
    if "remove_step2_delta_expr_tree_depth" in set(ab_df["ablation"]):
        x = pd.to_numeric(ab_df.loc[ab_df["ablation"] == "remove_step2_delta_expr_tree_depth", "top1_true_H"], errors="coerce")
        if not x.empty and pd.notna(x.iloc[0]) and pd.notna(full_top1):
            post_drop = full_top1 - float(x.iloc[0])

    if pd.notna(safe_top1) and safe_top1 >= max(look3, graph) - 0.01 and (pd.isna(post_drop) or post_drop <= 0.02):
        conclusion = "A. safe ranking upgrade over lookahead3/graph-context"
    elif pd.notna(full_top1) and pd.notna(safe_top1) and full_top1 >= max(look3, graph) and safe_top1 >= max(look3, graph) - 0.05:
        conclusion = "B. useful only with lookahead/candidate-derived features"
    elif pd.notna(post_drop) and post_drop > 0.08:
        conclusion = "C. performance depends on post-child/leaky features"
    elif pd.notna(safe_top1) and safe_top1 < max(look3, graph):
        conclusion = "D. no real improvement after safety filtering"
    else:
        conclusion = "E. inconclusive"

    results = {
        "lens_id": LENS_ID,
        "exact_feature_list": LENS_FEATURES,
        "feature_safety": feature_safety.to_dict(orient="records"),
        "full_lens_metrics": full_eval,
        "candidate_safe_only_metrics": safe_eval,
        "baselines_top1_true_H": {
            "lookahead3_score": look3,
            "graph_context_score": graph,
            "current_GPS": _h2h("current_gps_score"),
            "h_distance_basin_geometry": _h2h("h_distance_basin_geometry"),
        },
        "post_child_removal_drop_top1": post_drop,
        "split_drift_top1": split_drift,
        "required_conclusion": conclusion,
        "safe_target_claim": "Move-ranking lens_00017616 safety validation tests whether the apparent perfect ranking score is a legitimate candidate-safe GPS improvement or a post-child/diagnostic artifact.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report = [
        "# Move-Ranking Lens 00017616 Safety Validation",
        "",
        "## Goal",
        "Validate whether lens_00017616 ranking gains are safe or leakage-sensitive.",
        "",
        "## Lens feature list",
        f"- `{ '|'.join(LENS_FEATURES) }`",
        "",
        "## Key results",
        f"- Full lens top1/MRR/AUC: `{full_eval.get('top1_true_H', np.nan) if isinstance(full_eval, dict) else np.nan}` / `{full_eval.get('mrr', np.nan) if isinstance(full_eval, dict) else np.nan}` / `{full_eval.get('pairwise_auc', np.nan) if isinstance(full_eval, dict) else np.nan}`",
        f"- Candidate-safe-only top1/MRR/AUC: `{safe_eval.get('top1_true_H', np.nan) if isinstance(safe_eval, dict) else np.nan}` / `{safe_eval.get('mrr', np.nan) if isinstance(safe_eval, dict) else np.nan}` / `{safe_eval.get('pairwise_auc', np.nan) if isinstance(safe_eval, dict) else np.nan}`",
        f"- Baseline lookahead3/graph/currentGPS/h-distance top1: `{look3}` / `{graph}` / `{_h2h('current_gps_score')}` / `{_h2h('h_distance_basin_geometry')}`",
        f"- Post-child feature removal top1 drop: `{post_drop}`",
        "",
        "## Conclusion",
        f"- {conclusion}",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
    ]
    OUT_MD.write_text("\n".join(report).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_FEATURE_SAFETY}")
    print(f"Wrote {OUT_ABL}")
    print(f"Wrote {OUT_EXT}")
    print(f"Wrote {OUT_VS}")
    print(f"Wrote {OUT_SHUF}")
    print(f"Wrote {OUT_EX}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()

