import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


OUT_DIR = Path("phase3_outputs") / "move_ranking_lens_family_safety_validation"
OUT_FEATURE_SAFETY = OUT_DIR / "lens_family_feature_safety.csv"
OUT_ABL = OUT_DIR / "lens_family_ablation_scores.csv"
OUT_EXT = OUT_DIR / "lens_family_external_scores.csv"
OUT_SHUF = OUT_DIR / "lens_family_shuffled_controls.csv"
OUT_BAL = OUT_DIR / "lens_family_class_balanced_scores.csv"
OUT_VS = OUT_DIR / "lens_family_vs_baselines.csv"
OUT_SIMPLE = OUT_DIR / "lens_family_simplest_safe_lens.csv"
OUT_JSON = OUT_DIR / "lens_family_safety_validation_results.json"
OUT_MD = OUT_DIR / "EML_MOVE_RANKING_LENS_FAMILY_SAFETY_VALIDATION_REPORT.md"

IN_SUMMARY = Path("phase3_outputs") / "exhaustive_focused_geometry_search" / "searched_lens_summary.csv"
IN_EXT = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_candidates.csv"
IN_CAND_GEOM = Path("phase3_outputs") / "morphology_space_geometry" / "candidate_move_geometry_features.csv"
IN_TRAJ = Path("phase3_outputs") / "morphology_space_geometry" / "trajectory_geometry_features.csv"
IN_FORK = Path("phase3_outputs") / "controlled_fork_dataset" / "fork_move_feature_table.csv"
IN_H2H = Path("phase3_outputs") / "geometry_lens_head_to_head" / "geometry_lens_scores.csv"

LENS_IDS = [
    "lens_00017616",
    "lens_00014224",
    "lens_00014225",
    "lens_00014326",
    "lens_00025992",
    "lens_00010878",
    "lens_00011402",
    "lens_00011419",
    "lens_00011417",
    "lens_00011416",
]

MAX_ROWS_MAIN = 18000
MAX_ROWS_EXTERNAL = 12000

SPECIAL_FOCUS = {
    "pair_distance_h_plus_h3y": ["distance_to_h_candidate", "h3_lookahead_gain_y"],
    "pair_distance_h_plus_h3x": ["distance_to_h_candidate", "h3_lookahead_gain_x"],
    "triple_basin_t3_failed_delta_proj_h": ["basin_margin_t3", "distance_to_failed_delta", "projection_toward_h"],
    "triple_failed_h_h3y": ["distance_to_failed_candidate", "distance_to_h_candidate", "h3_lookahead_gain_y"],
}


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
    n = str(f).lower()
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


def grouped_split(d: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    x = d.copy()
    x["group_key"] = x.get("current_expression", "").astype(str)
    x.loc[x["group_key"].str.len() == 0, "group_key"] = x["state_id"].astype(str)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=3507)
    idx = np.arange(len(x))
    tr_idx, te_idx = next(gss.split(idx, groups=x["group_key"]))
    return x.iloc[tr_idx].copy(), x.iloc[te_idx].copy()


def rank_eval(train: pd.DataFrame, test: pd.DataFrame, features: List[str], label_col: str = "label_true_h_reachable_h3") -> Tuple[Dict, pd.DataFrame]:
    feats = [f for f in features if f in train.columns and f in test.columns]
    if len(feats) < 1:
        return {"error": "no_features_available", "features_used": feats}, pd.DataFrame()
    tr = train.dropna(subset=[label_col, "state_id"] + feats).copy()
    te = test.dropna(subset=[label_col, "state_id"] + feats).copy()
    if tr.empty or te.empty:
        return {"error": "empty_after_dropna", "features_used": feats}, pd.DataFrame()
    tr[label_col] = pd.to_numeric(tr[label_col], errors="coerce").fillna(0).astype(int)
    te[label_col] = pd.to_numeric(te[label_col], errors="coerce").fillna(0).astype(int)
    if len(np.unique(tr[label_col])) < 2:
        return {"error": "single_class_train", "features_used": feats}, pd.DataFrame()

    xtr = tr[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    ytr = tr[label_col].to_numpy(int)
    xte = te[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    yte = te[label_col].to_numpy(int)
    clf = LogisticRegression(max_iter=1200, class_weight="balanced", random_state=3507)
    clf.fit(xtr, ytr)
    proba = clf.predict_proba(xte)[:, 1]
    te = te.copy()
    te["_score"] = proba
    pred = (proba >= 0.5).astype(int)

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
        "features_used": "|".join(feats),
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


def balance_train(df: pd.DataFrame, label_col: str = "label_true_h_reachable_h3") -> pd.DataFrame:
    d = df.copy()
    d[label_col] = pd.to_numeric(d[label_col], errors="coerce").fillna(0).astype(int)
    vc = d[label_col].value_counts()
    if len(vc) < 2:
        return d
    m = int(vc.min())
    return d.groupby(label_col, group_keys=False).apply(lambda g: g.sample(m, random_state=3507)).reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = read_csv(IN_SUMMARY)
    d = build_ranking_df()
    if d.empty:
        raise RuntimeError("Ranking dataset unavailable.")
    if len(d) > MAX_ROWS_MAIN:
        d = d.sample(n=MAX_ROWS_MAIN, random_state=3507).copy()

    # map lens -> features
    lens_features = {}
    for lid in LENS_IDS:
        r = summary[summary["lens_id"] == lid]
        if not r.empty:
            lens_features[lid] = [x for x in str(r.iloc[0]["features"]).split("|") if x]
        else:
            lens_features[lid] = []
    for k, v in SPECIAL_FOCUS.items():
        lens_features[k] = v

    train, test = grouped_split(d)
    test_ext1 = d[d["corpus_split"].astype(str).map(split_name) == "external01"].copy() if "corpus_split" in d.columns else pd.DataFrame()
    test_ext2 = d[d["corpus_split"].astype(str).map(split_name) == "external02"].copy() if "corpus_split" in d.columns else pd.DataFrame()
    if len(test_ext1) > MAX_ROWS_EXTERNAL:
        test_ext1 = test_ext1.sample(n=MAX_ROWS_EXTERNAL, random_state=3507).copy()
    if len(test_ext2) > MAX_ROWS_EXTERNAL:
        test_ext2 = test_ext2.sample(n=MAX_ROWS_EXTERNAL, random_state=3507).copy()

    # feature safety table
    fs_rows = []
    for lid, feats in lens_features.items():
        for f in feats:
            cat = feature_category(f)
            fs_rows.append(
                {
                    "lens_id": lid,
                    "feature": f,
                    "safety_class": cat,
                    "is_post_child_or_diagnostic": int(cat == "post_child_diagnostic_only"),
                    "is_lookahead_derived": int(cat == "lookahead_safe"),
                    "is_candidate_safe": int(cat == "candidate_safe"),
                    "is_pre_child_safe": int(cat == "pre_child_safe"),
                }
            )
    feature_safety = pd.DataFrame(fs_rows)
    feature_safety.to_csv(OUT_FEATURE_SAFETY, index=False)

    ab_rows = []
    ext_rows = []
    shuf_rows = []
    bal_rows = []
    xfer_rows = []

    # baseline refs
    h2h = read_csv(IN_H2H)
    def _h2h(lens):
        q = h2h[(h2h["task"] == "candidate_move_ranking_top1_true_H") & (h2h["lens"] == lens) & (h2h["metric"] == "top1_true_H")]
        return float(q["value"].iloc[0]) if not q.empty else np.nan
    base_look3 = _h2h("lookahead3_score")
    base_graph = _h2h("graph_context_score")
    base_gps = _h2h("current_gps_score")
    base_hdist = _h2h("h_distance_basin_geometry")

    for lid, feats in lens_features.items():
        cats = {f: feature_category(f) for f in feats}
        post_feats = [f for f in feats if cats.get(f) == "post_child_diagnostic_only"]
        look_feats = [f for f in feats if cats.get(f) == "lookahead_safe"]
        cand_safe = [f for f in feats if cats.get(f) in {"candidate_safe", "pre_child_safe"}]

        ablations = {
            "full_lens": feats,
            "remove_post_child": [f for f in feats if f not in post_feats],
            "remove_lookahead": [f for f in feats if f not in look_feats],
            "candidate_safe_only": cand_safe,
        }

        scores = {}
        scored_cache = {}
        for ab_name, fset in ablations.items():
            m, scored = rank_eval(train, test, fset)
            scores[ab_name] = m
            scored_cache[ab_name] = scored
            ab_rows.append({"lens_id": lid, "ablation": ab_name, "feature_list": "|".join(fset), **{k: v for k, v in m.items() if k != "features_used"}})

            # external
            for sp_name, sp_df in [("external01", test_ext1), ("external02", test_ext2)]:
                sm, _ = rank_eval(train, sp_df, fset)
                ext_rows.append({"lens_id": lid, "ablation": ab_name, "split": sp_name, **{k: v for k, v in sm.items() if k != "features_used"}})

            # shuffled control
            t = test.copy()
            if not t.empty and "label_true_h_reachable_h3" in t.columns:
                rng = np.random.default_rng(3507)
                t["label_true_h_reachable_h3"] = t.groupby("state_id")["label_true_h_reachable_h3"].transform(lambda s: rng.permutation(pd.to_numeric(s, errors="coerce").fillna(0).astype(int).to_numpy()))
                sm, _ = rank_eval(train, t, fset)
                shuf_rows.append({"lens_id": lid, "ablation": ab_name, "shuffled_top1_true_H": sm.get("top1_true_H", np.nan), "shuffled_mrr": sm.get("mrr", np.nan), "shuffled_pairwise_auc": sm.get("pairwise_auc", np.nan)})

        # class-balanced result (balance train classes)
        btrain = balance_train(train.copy())
        bm, _ = rank_eval(btrain, test, feats)
        bal_rows.append({"lens_id": lid, **{k: v for k, v in bm.items() if k != "features_used"}})

        full = scores.get("full_lens", {})
        rm_post = scores.get("remove_post_child", {})
        rm_look = scores.get("remove_lookahead", {})
        cand = scores.get("candidate_safe_only", {})

        post_drop = (
            float(full.get("top1_true_H", np.nan)) - float(rm_post.get("top1_true_H", np.nan))
            if pd.notna(full.get("top1_true_H", np.nan)) and pd.notna(rm_post.get("top1_true_H", np.nan))
            else np.nan
        )
        look_drop = (
            float(full.get("top1_true_H", np.nan)) - float(rm_look.get("top1_true_H", np.nan))
            if pd.notna(full.get("top1_true_H", np.nan)) and pd.notna(rm_look.get("top1_true_H", np.nan))
            else np.nan
        )
        xfer_rows.append(
            {
                "lens_id": lid,
                "exact_effective_features_in_ranking_table": full.get("features_used", ""),
                "top1_true_H": full.get("top1_true_H", np.nan),
                "mrr": full.get("mrr", np.nan),
                "pairwise_auc": full.get("pairwise_auc", np.nan),
                "post_child_removal_drop": post_drop,
                "lookahead_removal_drop": look_drop,
                "candidate_safe_only_top1": cand.get("top1_true_H", np.nan),
                "candidate_safe_only_mrr": cand.get("mrr", np.nan),
                "candidate_safe_only_auc": cand.get("pairwise_auc", np.nan),
            }
        )

    ab_df = pd.DataFrame(ab_rows)
    ext_df = pd.DataFrame(ext_rows)
    shuf_df = pd.DataFrame(shuf_rows)
    bal_df = pd.DataFrame(bal_rows)
    xfer_df = pd.DataFrame(xfer_rows)
    ab_df.to_csv(OUT_ABL, index=False)
    ext_df.to_csv(OUT_EXT, index=False)
    shuf_df.to_csv(OUT_SHUF, index=False)
    bal_df.to_csv(OUT_BAL, index=False)
    xfer_df.to_csv(OUT_SIMPLE, index=False)

    # baseline comparison table
    vs_rows = []
    for _, r in xfer_df.iterrows():
        top1 = pd.to_numeric(r["top1_true_H"], errors="coerce")
        vs_rows.append(
            {
                "lens_id": r["lens_id"],
                "top1_true_H": top1,
                "beats_lookahead3": int(pd.notna(top1) and pd.notna(base_look3) and top1 > base_look3),
                "beats_graph_context": int(pd.notna(top1) and pd.notna(base_graph) and top1 > base_graph),
                "beats_current_GPS": int(pd.notna(top1) and pd.notna(base_gps) and top1 > base_gps),
                "beats_h_distance_basin": int(pd.notna(top1) and pd.notna(base_hdist) and top1 > base_hdist),
            }
        )
    vs_rows.extend(
        [
            {"lens_id": "baseline_lookahead3", "top1_true_H": base_look3},
            {"lens_id": "baseline_graph_context", "top1_true_H": base_graph},
            {"lens_id": "baseline_current_GPS", "top1_true_H": base_gps},
            {"lens_id": "baseline_h_distance_basin", "top1_true_H": base_hdist},
        ]
    )
    vs_df = pd.DataFrame(vs_rows)
    vs_df.to_csv(OUT_VS, index=False)

    # simplest lens that preserves performance
    best_top1 = pd.to_numeric(xfer_df["top1_true_H"], errors="coerce").max() if not xfer_df.empty else np.nan
    keep = xfer_df[pd.to_numeric(xfer_df["candidate_safe_only_top1"], errors="coerce") >= max(base_look3, base_graph)]
    if not keep.empty:
        keep = keep.copy()
        keep["effective_k"] = keep["exact_effective_features_in_ranking_table"].astype(str).apply(lambda s: len([x for x in s.split("|") if x]))
        simplest = keep.sort_values(["effective_k", "candidate_safe_only_top1", "candidate_safe_only_mrr"], ascending=[True, False, False]).head(1)
    else:
        simplest = pd.DataFrame()

    # conclusion
    safe_beaters = vs_df[(vs_df["lens_id"].astype(str).str.startswith("lens_") | vs_df["lens_id"].astype(str).str.startswith("pair_") | vs_df["lens_id"].astype(str).str.startswith("triple_"))]
    has_safe_beater = False
    if not simplest.empty:
        has_safe_beater = True

    post_sensitive = False
    if not xfer_df.empty:
        post_sensitive = bool((pd.to_numeric(xfer_df["post_child_removal_drop"], errors="coerce").fillna(0) > 0.08).any())

    look_required = False
    if not xfer_df.empty:
        full_top = pd.to_numeric(xfer_df["top1_true_H"], errors="coerce")
        safe_top = pd.to_numeric(xfer_df["candidate_safe_only_top1"], errors="coerce")
        look_required = bool(((full_top - safe_top).fillna(0) > 0.05).any())

    if has_safe_beater:
        conclusion = "A. safe compact move-ranking family beats lookahead3/graph-context"
    elif look_required and not post_sensitive:
        conclusion = "B. gains require lookahead-derived features but are valid for GPS ranking"
    elif post_sensitive:
        conclusion = "C. gains depend on post-child/diagnostic features"
    elif safe_beaters.empty:
        conclusion = "D. no family member survives safety filtering"
    else:
        conclusion = "E. inconclusive"

    results = {
        "lens_ids": LENS_IDS,
        "special_focus_sets": SPECIAL_FOCUS,
        "baseline_top1_true_H": {
            "lookahead3_score": base_look3,
            "graph_context_score": base_graph,
            "current_GPS": base_gps,
            "h_distance_basin_geometry": base_hdist,
        },
        "simplest_safe_lens_preserving_performance": simplest.to_dict(orient="records"),
        "required_conclusion": conclusion,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report = [
        "# Move-Ranking Lens Family Safety Validation",
        "",
        "## Goal",
        "Find simplest safe move-ranking lens that matches/beats lookahead3 and graph-context.",
        "",
        "## Candidate family members",
        "- " + ", ".join(LENS_IDS),
        "",
        "## Special focus sets",
    ]
    for k, v in SPECIAL_FOCUS.items():
        report.append(f"- {k}: `{ '|'.join(v) }`")
    report += [
        "",
        "## Baseline top1",
        f"- lookahead3: {base_look3}",
        f"- graph_context: {base_graph}",
        f"- current_GPS: {base_gps}",
        f"- h_distance_basin_geometry: {base_hdist}",
        "",
        "## Conclusion",
        f"- {conclusion}",
    ]
    if not simplest.empty:
        s = simplest.iloc[0]
        report += [
            "",
            "## Simplest safe lens preserving performance",
            f"- lens_id: {s['lens_id']}",
            f"- effective_features: `{s['exact_effective_features_in_ranking_table']}`",
            f"- candidate_safe_only_top1/mrr/auc: {s['candidate_safe_only_top1']} / {s['candidate_safe_only_mrr']} / {s['candidate_safe_only_auc']}",
        ]
    OUT_MD.write_text("\n".join(report).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_FEATURE_SAFETY}")
    print(f"Wrote {OUT_ABL}")
    print(f"Wrote {OUT_EXT}")
    print(f"Wrote {OUT_SHUF}")
    print(f"Wrote {OUT_BAL}")
    print(f"Wrote {OUT_VS}")
    print(f"Wrote {OUT_SIMPLE}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()

