import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


IN_LOGSIGN = Path("phase3_outputs") / "original_logsign_geometry_validation" / "original_logsign_feature_table.csv"
IN_A1A4 = Path("phase3_outputs") / "a1a4_delta_geometry_by_family" / "a1a4_delta_feature_table.csv"
IN_A1A4_TOL = (
    Path("phase3_outputs")
    / "a1a4_delta_geometry_by_family"
    / "tolerant_template_followup"
    / "a1a4_tolerant_template_support.csv"
)
IN_CAND_GEOM = Path("phase3_outputs") / "morphology_space_geometry" / "candidate_move_geometry_features.csv"
IN_TRAJ_GEOM = Path("phase3_outputs") / "morphology_space_geometry" / "trajectory_geometry_features.csv"
IN_TRAJ = Path("phase3_outputs") / "lookahead_trajectory_motif_mining" / "trajectory_motif_features.csv"
IN_GATE = Path("phase3_outputs") / "terminal_explanation_precision_gate" / "terminal_explanation_gate_features.csv"
IN_BROAD_OP = Path("phase3_outputs") / "operator_sector_geometry_validation" / "operator_sector_classifier_scores.csv"

OUT_DIR = Path("phase3_outputs") / "geometry_lens_head_to_head"
OUT_SCORES = OUT_DIR / "geometry_lens_scores.csv"
OUT_ABL = OUT_DIR / "geometry_lens_ablation.csv"
OUT_EXT = OUT_DIR / "geometry_lens_external_stability.csv"
OUT_WIN = OUT_DIR / "geometry_lens_task_winners.csv"
OUT_REC = OUT_DIR / "geometry_lens_gps_recommendation.csv"
OUT_JSON = OUT_DIR / "geometry_lens_head_to_head_results.json"
OUT_REPORT = OUT_DIR / "EML_GEOMETRY_LENS_HEAD_TO_HEAD_REPORT.md"


LOGSIGN_COLS = [
    "SignedLogImbalance",
    "ExpNegativeLogMix",
    "TotalLogCount",
    "ExpCount",
    "RepeatedNegativeLog",
    "NegativeLogCount",
    "PositiveLogCount",
]

A1A4_COLS = [
    "step1_delta_positive_log_count",
    "step1_delta_negative_log_count",
    "step1_delta_total_log_count",
    "step1_delta_exp_count",
    "step1_delta_p_node_count",
    "step1_delta_expr_tree_depth",
    "step2_delta_positive_log_count",
    "step2_delta_negative_log_count",
    "step2_delta_total_log_count",
    "step2_delta_exp_count",
    "step2_delta_p_node_count",
    "step2_delta_expr_tree_depth",
    "step1_signed_log_imbalance_delta",
    "step2_signed_log_imbalance_delta",
    "total_signed_log_imbalance_delta",
    "two_step_p_compression",
    "two_step_exp_growth",
    "is_common_first_step_log_lift",
]

H_DISTANCE_COLS = [
    "distance_to_h_candidate",
    "distance_to_failed_candidate",
    "projection_toward_h",
    "projection_away_failed_h",
    "basin_margin_t3",
    "g2_monotonic_h_distance_reduction_flag",
]


def f(v, default=0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
        return
    df.to_csv(path, index=False)


def infer_split(v: str) -> str:
    s = str(v or "")
    if s in {"original_base", "external01", "external02", "internal"}:
        return s
    if "external01" in s:
        return "external01"
    if "external02" in s:
        return "external02"
    return "internal"


def add_logsign_features(df: pd.DataFrame, expr_col: str, prefix: str = "") -> pd.DataFrame:
    d = df.copy()
    s = d[expr_col].astype(str)
    exp_count = s.str.count(r"E\^|Exp\[")
    neg_log = s.str.count(r"-\s*Log\[")
    pos_log = s.str.count(r"(?<!-)Log\[")
    total_log = s.str.count(r"Log\[")
    d[prefix + "SignedLogImbalance"] = pos_log - neg_log
    d[prefix + "ExpNegativeLogMix"] = ((exp_count > 0) & (neg_log > 0)).astype(int)
    d[prefix + "TotalLogCount"] = np.maximum(total_log, neg_log + pos_log)
    d[prefix + "ExpCount"] = exp_count
    d[prefix + "RepeatedNegativeLog"] = (neg_log >= 2).astype(int)
    d[prefix + "NegativeLogCount"] = neg_log
    d[prefix + "PositiveLogCount"] = pos_log
    return d


def fit_predict_scores(x_train, y_train, x_test, seed=3507):
    if len(np.unique(y_train)) < 2:
        return np.full(len(x_test), np.mean(y_train))
    clf = RandomForestClassifier(
        n_estimators=320,
        random_state=seed,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    clf.fit(x_train, y_train)
    p = clf.predict_proba(x_test)
    if p.ndim == 2 and p.shape[1] > 1:
        return p[:, 1]
    return p[:, 0] if p.ndim == 2 else p


def eval_classification(df: pd.DataFrame, feat_cols: List[str], label_col: str, task: str, lens: str, multi_class=False) -> List[Dict]:
    d = df.copy()
    d = d.dropna(subset=[label_col]).copy()
    if d.empty or len(d[label_col].unique()) < 2:
        return []
    x = d[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    x = StandardScaler(with_mean=True, with_std=True).fit_transform(x)
    y = d[label_col].to_numpy()
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.30, random_state=3507, stratify=y)

    if multi_class:
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=3507)
        clf.fit(xtr, ytr)
        yhat = clf.predict(xte)
        return [
            {"task": task, "lens": lens, "metric": "accuracy", "value": float(accuracy_score(yte, yhat))},
            {"task": task, "lens": lens, "metric": "macro_f1", "value": float(f1_score(yte, yhat, average="macro"))},
            {"task": task, "lens": lens, "metric": "balanced_accuracy", "value": float(balanced_accuracy_score(yte, yhat))},
        ]

    p = fit_predict_scores(xtr, ytr.astype(int), xte)
    yhat = (p >= 0.5).astype(int)
    rows = [
        {"task": task, "lens": lens, "metric": "accuracy", "value": float(accuracy_score(yte, yhat))},
        {"task": task, "lens": lens, "metric": "macro_f1", "value": float(f1_score(yte, yhat, average="macro"))},
        {"task": task, "lens": lens, "metric": "balanced_accuracy", "value": float(balanced_accuracy_score(yte, yhat))},
    ]
    if len(np.unique(yte)) >= 2:
        rows.append({"task": task, "lens": lens, "metric": "auc", "value": float(roc_auc_score(yte, p))})
    return rows


def rank_top1_true_h(df: pd.DataFrame, score_col: str, task: str, lens: str) -> List[Dict]:
    d = df.copy()
    d = d.dropna(subset=["state_id", "label_true_h_reachable_h3", score_col]).copy()
    if d.empty:
        return []
    hits = []
    for _, g in d.groupby("state_id"):
        if len(g) < 2:
            continue
        gg = g.sort_values(score_col, ascending=False)
        hits.append(int(f(gg.iloc[0]["label_true_h_reachable_h3"], 0.0) >= 1.0))
    if not hits:
        return []
    return [{"task": task, "lens": lens, "metric": "top1_true_H", "value": float(np.mean(hits))}]


def eval_gate_precision_coverage(df: pd.DataFrame, score_col: str, task: str, lens: str, coverage: float = 0.5) -> List[Dict]:
    d = df.copy()
    d = d.dropna(subset=["terminal_expl_correct", score_col]).copy()
    if d.empty:
        return []
    y = pd.to_numeric(d["terminal_expl_correct"], errors="coerce").fillna(0.0).astype(int).to_numpy()
    s = pd.to_numeric(d[score_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    order = np.argsort(-s)
    k = max(1, int(round(len(s) * coverage)))
    keep = order[:k]
    prec = float(np.mean(y[keep]))
    cov = float(k / len(s))
    rows = [
        {"task": task, "lens": lens, "metric": "precision", "value": prec},
        {"task": task, "lens": lens, "metric": "coverage", "value": cov},
    ]
    if len(np.unique(y)) >= 2:
        rows.append({"task": task, "lens": lens, "metric": "auc", "value": float(roc_auc_score(y, s))})
    return rows


def external_stability_ranking(df: pd.DataFrame, score_col: str, lens: str) -> List[Dict]:
    rows = []
    for split in ["external01", "external02"]:
        g = df[df["split"] == split].copy()
        if g.empty:
            continue
        rr = rank_top1_true_h(g, score_col=score_col, task="candidate_move_ranking_top1_true_H", lens=lens)
        for r in rr:
            rows.append({"task": r["task"], "lens": lens, "split": split, "metric": r["metric"], "value": r["value"]})
    return rows


def external_stability_gate(df: pd.DataFrame, score_col: str, lens: str) -> List[Dict]:
    rows = []
    for split in ["external01", "external02"]:
        g = df[df["split"] == split].copy()
        if g.empty:
            continue
        rr = eval_gate_precision_coverage(g, score_col=score_col, task="terminal_explanation_gate_precision_coverage", lens=lens)
        for r in rr:
            rows.append({"task": r["task"], "lens": lens, "split": split, "metric": r["metric"], "value": r["value"]})
    return rows


MAJOR_TASKS = [
    "operator_sector_classification",
    "shortcut_family_classification_A_B_C_H",
    "h_vs_failed_h_classification",
    "candidate_move_ranking_top1_true_H",
    "terminal_explanation_gate_precision_coverage",
]


def primary_metric_for_task(task: str) -> str:
    if task == "candidate_move_ranking_top1_true_H":
        return "top1_true_H"
    if task == "terminal_explanation_gate_precision_coverage":
        return "precision"
    return "macro_f1"


def get_task_value(scores_df: pd.DataFrame, task: str, lens: str) -> float:
    metric = primary_metric_for_task(task)
    s = scores_df[(scores_df["task"] == task) & (scores_df["lens"] == lens) & (scores_df["metric"] == metric)]["value"]
    if s.empty:
        return np.nan
    return float(s.mean())


def major_task_matrix(scores_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task in MAJOR_TASKS:
        metric = primary_metric_for_task(task)
        sub = scores_df[(scores_df["task"] == task) & (scores_df["metric"] == metric)]
        if sub.empty:
            continue
        for _, r in sub.iterrows():
            rows.append({"task": task, "lens": str(r["lens"]), "value": float(r["value"])})
    if not rows:
        return pd.DataFrame(columns=["task", "lens", "value"])
    return pd.DataFrame(rows)


def is_external_stable(ext_df: pd.DataFrame, lens: str) -> bool:
    if ext_df.empty:
        return False
    e = ext_df[ext_df["lens"] == lens].copy()
    if e.empty:
        return False
    piv = e.pivot_table(index=["task", "metric"], columns="split", values="value", aggfunc="mean")
    if not {"external01", "external02"}.issubset(set(piv.columns)):
        return False
    diff = np.abs(piv["external01"] - piv["external02"])
    # strict: all available external metrics are reasonably aligned
    return bool((diff <= 0.08).all())


def clearly_wins_task(task_df: pd.DataFrame, lens: str, margin: float = 0.01) -> bool:
    t = task_df.copy()
    if t.empty or lens not in set(t["lens"]):
        return False
    v = float(t[t["lens"] == lens]["value"].mean())
    others = t[t["lens"] != lens]["value"]
    if others.empty:
        return True
    return v >= float(others.max()) + margin


def ties_or_wins_task(task_df: pd.DataFrame, lens: str, tie_tol: float = 0.003) -> bool:
    t = task_df.copy()
    if t.empty or lens not in set(t["lens"]):
        return False
    v = float(t[t["lens"] == lens]["value"].mean())
    return v >= float(t["value"].max()) - tie_tol


def task_beats(lens_v: float, other_v: float, margin: float = 0.005) -> bool:
    if np.isnan(lens_v) or np.isnan(other_v):
        return False
    return float(lens_v) >= float(other_v) + margin


def lens_recommendations(scores_df: pd.DataFrame, ext_df: pd.DataFrame, winners_df: pd.DataFrame) -> pd.DataFrame:
    major = major_task_matrix(scores_df)
    if major.empty:
        return pd.DataFrame()

    focused = {"logsign_operator_geometry", "a1a4_two_step_delta_geometry", "h_distance_basin_geometry", "combined_focused_geometry"}
    ranking_baselines = {"lookahead3_score", "graph_context_score", "current_gps_score"}
    comparator_only = {"broad_morphology_geometry", "scalar_motif_baseline", "current_gps_score"}
    candidate_layers = {
        "lookahead3_score",
        "graph_context_score",
        "logsign_operator_geometry",
        "a1a4_two_step_delta_geometry",
        "h_distance_basin_geometry",
        "combined_focused_geometry",
    }
    lenses = sorted(major["lens"].unique().tolist())

    # ranking primacy rule
    rank_task = major[major["task"] == "candidate_move_ranking_top1_true_H"].copy()
    lookahead_rank = float(rank_task[rank_task["lens"] == "lookahead3_score"]["value"].mean()) if not rank_task[rank_task["lens"] == "lookahead3_score"].empty else np.nan
    graph_rank = float(rank_task[rank_task["lens"] == "graph_context_score"]["value"].mean()) if not rank_task[rank_task["lens"] == "graph_context_score"].empty else np.nan
    best_rank_baseline = np.nanmax([lookahead_rank, graph_rank]) if not (np.isnan(lookahead_rank) and np.isnan(graph_rank)) else np.nan

    rec_rows = []
    for lens in lenses:
        lens_major = major[major["lens"] == lens].copy()
        major_tasks_present = sorted(lens_major["task"].unique().tolist())
        wins = int((winners_df["winner_lens"] == lens).sum()) if not winners_df.empty else 0
        stable = is_external_stable(ext_df, lens)

        # wins or ties for best on at least one major task
        has_win_or_tie = any(ties_or_wins_task(major[major["task"] == t], lens) for t in major_tasks_present)

        # improves over broad or scalar baseline on at least one matched major task
        improves_baseline = False
        for t in major_tasks_present:
            lv = get_task_value(scores_df, t, lens)
            bv = get_task_value(scores_df, t, "broad_morphology_geometry")
            sv = get_task_value(scores_df, t, "scalar_motif_baseline")
            if task_beats(lv, bv) or task_beats(lv, sv):
                improves_baseline = True
                break

        # not materially hurting other tasks: not far below best on too many tasks
        hurts = 0
        for t in major_tasks_present:
            tv = major[major["task"] == t]
            if tv.empty:
                continue
            lv = float(tv[tv["lens"] == lens]["value"].mean())
            best = float(tv["value"].max())
            if lv < best - 0.10:
                hurts += 1
        no_material_hurt = hurts <= 1

        # interpretability
        interpretability = (
            "clear" if lens in {"logsign_operator_geometry", "a1a4_two_step_delta_geometry", "h_distance_basin_geometry"} else
            "moderate" if lens == "combined_focused_geometry" else
            "low"
        )
        clear_interpretability = interpretability in {"clear", "moderate"}

        # lens-specific default gates
        op_task = major[major["task"] == "operator_sector_classification"]
        fam_task = major[major["task"] == "shortcut_family_classification_A_B_C_H"]
        hvf_task = major[major["task"] == "h_vs_failed_h_classification"]
        rank_task = major[major["task"] == "candidate_move_ranking_top1_true_H"]

        logsign_gate = True
        if lens == "logsign_operator_geometry":
            unique_operator_value = task_beats(get_task_value(scores_df, "operator_sector_classification", lens), get_task_value(scores_df, "operator_sector_classification", "broad_morphology_geometry"))
            logsign_gate = clearly_wins_task(op_task, lens) or unique_operator_value

        a1a4_gate = True
        if lens == "a1a4_two_step_delta_geometry":
            a1a4_gate = clearly_wins_task(fam_task, lens)

        hdist_gate = True
        if lens == "h_distance_basin_geometry":
            helps_hvf = task_beats(get_task_value(scores_df, "h_vs_failed_h_classification", lens), get_task_value(scores_df, "h_vs_failed_h_classification", "broad_morphology_geometry"))
            helps_rank = task_beats(get_task_value(scores_df, "candidate_move_ranking_top1_true_H", lens), get_task_value(scores_df, "candidate_move_ranking_top1_true_H", "broad_morphology_geometry"))
            hdist_gate = clearly_wins_task(hvf_task, lens) or clearly_wins_task(rank_task, lens) or helps_hvf or helps_rank

        combined_gate = True
        if lens == "combined_focused_geometry":
            individual = ["logsign_operator_geometry", "a1a4_two_step_delta_geometry", "h_distance_basin_geometry"]
            beat_count = 0
            for t in MAJOR_TASKS:
                lv = get_task_value(scores_df, t, lens)
                if np.isnan(lv):
                    continue
                ok = True
                for il in individual:
                    iv = get_task_value(scores_df, t, il)
                    if not np.isnan(iv) and not task_beats(lv, iv):
                        ok = False
                        break
                if ok:
                    beat_count += 1
            # balanced profile proxy: at least 3 ties/wins with <=0.03 average gap to task best
            gaps = []
            ties = 0
            for t in major_tasks_present:
                tv = major[major["task"] == t]
                if tv.empty:
                    continue
                best = float(tv["value"].max())
                lv = float(tv[tv["lens"] == lens]["value"].mean())
                gaps.append(best - lv)
                if lv >= best - 0.003:
                    ties += 1
            balanced_profile = bool(gaps and (np.mean(gaps) <= 0.03) and (ties >= 3))
            combined_gate = beat_count >= 2 or balanced_profile

        # ranking precedence: geometry cannot default if not beating lookahead/graph on ranking
        ranking_precedence_gate = True
        if lens in focused:
            lv = get_task_value(scores_df, "candidate_move_ranking_top1_true_H", lens)
            if not np.isnan(best_rank_baseline):
                ranking_precedence_gate = task_beats(lv, best_rank_baseline, margin=0.0)

        qualifies_default = (
            has_win_or_tie
            and improves_baseline
            and stable
            and clear_interpretability
            and no_material_hurt
            and logsign_gate
            and a1a4_gate
            and hdist_gate
            and combined_gate
            and ranking_precedence_gate
        )

        # optional vs experimental vs do_not_include
        useful_specific_task = wins >= 1 or has_win_or_tie
        simpler_beats = False
        for t in major_tasks_present:
            lv = get_task_value(scores_df, t, lens)
            bv = get_task_value(scores_df, t, "broad_morphology_geometry")
            sv = get_task_value(scores_df, t, "scalar_motif_baseline")
            if (not np.isnan(bv) and lv < bv - 0.01) and (not np.isnan(sv) and lv < sv - 0.01):
                simpler_beats = True
                break
        redundant = lens == "combined_focused_geometry" and not combined_gate

        # candidate vs comparator split
        if lens in comparator_only:
            rec_category = "comparator_only"
            include = 0
            rationale = "retained as comparator/baseline only"
        elif lens not in candidate_layers:
            rec_category = "do_not_include"
            include = 0
            rationale = "not in candidate GPS layer set"
        else:
            # fixed ranking layer behavior
            if lens == "lookahead3_score":
                rec_category = "primary_ranking_layer"
                include = 1
                rationale = "kept as primary ranking layer"
            elif lens == "graph_context_score":
                graph_rank = get_task_value(scores_df, "candidate_move_ranking_top1_true_H", "graph_context_score")
                if np.isnan(graph_rank) or np.isnan(lookahead_rank):
                    near_lookahead = False
                else:
                    near_lookahead = graph_rank >= lookahead_rank - 0.01
                if near_lookahead and stable:
                    rec_category = "primary_ranking_layer"
                    include = 1
                    rationale = "strong ranking parity with lookahead3 and externally stable"
                else:
                    rec_category = "optional_diagnostic_layer"
                    include = 1
                    rationale = "useful as optional ranking alternative/context lens"
            else:
                if redundant:
                    rec_category = "do_not_include"
                    include = 0
                    rationale = "combined lens does not beat individual lenses enough"
                elif qualifies_default:
                    # strict policy passed; for focused geometry we expose as optional diagnostics
                    rec_category = "optional_diagnostic_layer"
                    include = 1
                    rationale = "meets strict policy; useful as optional diagnostic layer"
                elif useful_specific_task and (stable or lens in focused) and no_material_hurt:
                    rec_category = "optional_diagnostic_layer"
                    include = 1
                    rationale = "task-useful and safe to expose as optional diagnostic"
                elif (not stable and useful_specific_task) or (lens in focused and not simpler_beats):
                    rec_category = "experimental_diagnostic_layer"
                    include = 1
                    rationale = "promising but narrow/unstable or mainly explanatory"
                else:
                    rec_category = "do_not_include"
                    include = 0
                    rationale = "weak/redundant/unstable or beaten by simpler lenses"

        dict_rec = "baseline_only"
        if lens in focused:
            if rec_category in {"primary_ranking_layer", "optional_diagnostic_layer"}:
                dict_rec = "add_provisional"
            elif rec_category == "experimental_diagnostic_layer":
                dict_rec = "add_experimental"
            else:
                dict_rec = "do_not_add"

        rec_rows.append(
            {
                "lens": lens,
                "task_wins": wins,
                "major_tasks_with_data": len(major_tasks_present),
                "wins_or_ties_major_task": int(has_win_or_tie),
                "improves_over_broad_or_scalar": int(improves_baseline),
                "external_stability_ok": int(stable),
                "interpretability": interpretability,
                "no_material_hurt": int(no_material_hurt),
                "gps_recommendation": rec_category,
                "include_in_gps": include,
                "grammar_dictionary_recommendation": dict_rec,
                "policy_rationale": rationale,
            }
        )
    return pd.DataFrame(rec_rows).sort_values(["include_in_gps", "task_wins", "external_stability_ok"], ascending=[False, False, False])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    ab_rows = []
    ext_rows = []

    # ---- Task 1: Operator-sector classification ----
    log_df = read_csv(IN_LOGSIGN)
    if not log_df.empty:
        op = log_df[log_df["operator_label"].astype(str).isin(["ExpMinusLog", "ExpPlusLog", "XMinusLog"])].copy()
        if not op.empty:
            op["y"] = op["operator_label"].astype(str).map({"ExpMinusLog": 0, "ExpPlusLog": 1, "XMinusLog": 2}).astype(int)
            rows += eval_classification(op, LOGSIGN_COLS, "y", "operator_sector_classification", "logsign_operator_geometry", multi_class=True)
            rows += eval_classification(op, LOGSIGN_COLS, "y", "operator_sector_classification", "combined_focused_geometry", multi_class=True)
            rows += eval_classification(op, ["SignedLogImbalance", "TotalLogCount", "ExpCount"], "y", "operator_sector_classification", "scalar_motif_baseline", multi_class=True)
    broad_op = read_csv(IN_BROAD_OP)
    if not broad_op.empty:
        # use best broad score summary from prior dedicated run
        for metric in ["accuracy", "macro_f1"]:
            v = broad_op[metric].max() if metric in broad_op.columns else np.nan
            if pd.notna(v):
                rows.append({"task": "operator_sector_classification", "lens": "broad_morphology_geometry", "metric": metric, "value": float(v)})

    # ---- Task 2/3: Family and H-vs-failed from A1A4 dataset ----
    a1 = read_csv(IN_A1A4)
    if not a1.empty:
        # derive log-sign lens from intermediate-stage counts in native table
        if set(["intermediate_positive_log_count", "intermediate_negative_log_count", "intermediate_total_log_count", "intermediate_exp_count"]).issubset(set(a1.columns)):
            a1["SignedLogImbalance"] = pd.to_numeric(a1["intermediate_positive_log_count"], errors="coerce").fillna(0.0) - pd.to_numeric(a1["intermediate_negative_log_count"], errors="coerce").fillna(0.0)
            a1["ExpNegativeLogMix"] = ((pd.to_numeric(a1["intermediate_exp_count"], errors="coerce").fillna(0.0) > 0) & (pd.to_numeric(a1["intermediate_negative_log_count"], errors="coerce").fillna(0.0) > 0)).astype(int)
            a1["TotalLogCount"] = pd.to_numeric(a1["intermediate_total_log_count"], errors="coerce").fillna(0.0)
            a1["ExpCount"] = pd.to_numeric(a1["intermediate_exp_count"], errors="coerce").fillna(0.0)
            a1["RepeatedNegativeLog"] = (pd.to_numeric(a1["intermediate_negative_log_count"], errors="coerce").fillna(0.0) >= 2).astype(int)
            a1["NegativeLogCount"] = pd.to_numeric(a1["intermediate_negative_log_count"], errors="coerce").fillna(0.0)
            a1["PositiveLogCount"] = pd.to_numeric(a1["intermediate_positive_log_count"], errors="coerce").fillna(0.0)
        else:
            for c in LOGSIGN_COLS:
                a1[c] = 0.0

        # tolerant flag from follow-up support (if non-zero, keep from is_common_first_step_log_lift alias heuristic)
        a1["tolerant_log_lift_match_flag"] = a1["is_common_first_step_log_lift"].astype(int)
        if IN_A1A4_TOL.exists():
            sup = read_csv(IN_A1A4_TOL)
            if not sup.empty:
                # if tolerant family exists, use structural proxy as broader flag
                tol = sup[sup["template_mode"].astype(str) == "structural_pattern_only"]
                if not tol.empty and float(tol["support_rate"].mean()) > 0.05:
                    a1["tolerant_log_lift_match_flag"] = (
                        (pd.to_numeric(a1["step1_delta_positive_log_count"], errors="coerce").fillna(0.0) > 0)
                        & (pd.to_numeric(a1["step1_delta_total_log_count"], errors="coerce").fillna(0.0) >= 0)
                        & (pd.to_numeric(a1["step1_delta_exp_count"], errors="coerce").fillna(0.0) > 0)
                        & (pd.to_numeric(a1["step1_delta_p_node_count"], errors="coerce").fillna(0.0) < 0)
                    ).astype(int)

        # one-hot divergence class for a1a4 lens
        div = pd.get_dummies(a1["second_step_divergence_class"].astype(str), prefix="div")
        a1 = pd.concat([a1.reset_index(drop=True), div.reset_index(drop=True)], axis=1)
        a1a4_cols_ext = A1A4_COLS + ["tolerant_log_lift_match_flag"] + sorted(div.columns.tolist())

        # broad morphology baseline uses wide numeric pool excluding obvious ids
        broad_cols = []
        for c in a1.columns:
            if c in {"chain_id", "family", "label", "operator", "second_step_divergence_class", "depth_change_class"}:
                continue
            s = pd.to_numeric(a1[c], errors="coerce")
            if float(s.notna().mean()) > 0.9:
                broad_cols.append(c)

        scalar_cols = [c for c in ["A1_like_p_compress_step2", "A4_like_log_mass_cons_step2", "operator_plus_second_step_shape_delta"] if c in a1.columns]

        fam = a1[a1["family"].astype(str).isin(["A", "B", "C", "H"])].copy()
        if not fam.empty:
            fmap = {k: i for i, k in enumerate(sorted(fam["family"].astype(str).unique().tolist()))}
            fam["y"] = fam["family"].astype(str).map(fmap).astype(int)
            rows += eval_classification(fam, LOGSIGN_COLS, "y", "shortcut_family_classification_A_B_C_H", "logsign_operator_geometry", multi_class=True)
            rows += eval_classification(fam, a1a4_cols_ext, "y", "shortcut_family_classification_A_B_C_H", "a1a4_two_step_delta_geometry", multi_class=True)
            rows += eval_classification(fam, LOGSIGN_COLS + a1a4_cols_ext, "y", "shortcut_family_classification_A_B_C_H", "combined_focused_geometry", multi_class=True)
            if scalar_cols:
                rows += eval_classification(fam, scalar_cols, "y", "shortcut_family_classification_A_B_C_H", "scalar_motif_baseline", multi_class=True)
            rows += eval_classification(fam, broad_cols, "y", "shortcut_family_classification_A_B_C_H", "broad_morphology_geometry", multi_class=True)
            # ablation for combined focused
            rows_c = eval_classification(fam, LOGSIGN_COLS + a1a4_cols_ext, "y", "shortcut_family_classification_A_B_C_H", "combined_focused_geometry", multi_class=True)
            rows_a = eval_classification(fam, a1a4_cols_ext, "y", "shortcut_family_classification_A_B_C_H", "combined_minus_logsign", multi_class=True)
            rows_b = eval_classification(fam, LOGSIGN_COLS, "y", "shortcut_family_classification_A_B_C_H", "combined_minus_a1a4", multi_class=True)
            for rr in rows_c + rows_a + rows_b:
                if rr["metric"] == "macro_f1":
                    ab_rows.append(rr)

        tf = a1[(a1["is_true_h"] == 1) | (a1["is_failed_h_proxy"] == 1)].copy()
        if not tf.empty:
            tf["y"] = tf["is_true_h"].astype(int)
            rows += eval_classification(tf, LOGSIGN_COLS, "y", "h_vs_failed_h_classification", "logsign_operator_geometry", multi_class=False)
            rows += eval_classification(tf, a1a4_cols_ext, "y", "h_vs_failed_h_classification", "a1a4_two_step_delta_geometry", multi_class=False)
            rows += eval_classification(tf, LOGSIGN_COLS + a1a4_cols_ext, "y", "h_vs_failed_h_classification", "combined_focused_geometry", multi_class=False)
            if scalar_cols:
                rows += eval_classification(tf, scalar_cols, "y", "h_vs_failed_h_classification", "scalar_motif_baseline", multi_class=False)
            rows += eval_classification(tf, broad_cols, "y", "h_vs_failed_h_classification", "broad_morphology_geometry", multi_class=False)

    # ---- Task 4: Candidate move ranking top-1 true_H ----
    traj = read_csv(IN_TRAJ)
    cg = read_csv(IN_CAND_GEOM)
    tg = read_csv(IN_TRAJ_GEOM)
    if not traj.empty:
        d = traj.copy()
        d["split"] = d["corpus_split"].astype(str).map(infer_split)
        d["row_uid"] = d["state_id"].astype(str) + "||" + d["candidate_next_expression"].astype(str)
        if not cg.empty:
            cg2 = cg.copy()
            if "row_uid" not in cg2.columns:
                cg2["row_uid"] = cg2["state_id"].astype(str) + "||" + cg2["candidate_next_expression"].astype(str)
            keep_cg = ["row_uid", "projection_toward_h", "projection_away_failed_h", "distance_to_h_candidate", "distance_to_failed_candidate"]
            keep_cg = [c for c in keep_cg if c in cg2.columns]
            d = d.merge(cg2[keep_cg], on="row_uid", how="left")
        if not tg.empty:
            tg2 = tg.copy()
            if "row_uid" not in tg2.columns:
                tg2["row_uid"] = tg2["state_id"].astype(str) + "||" + tg2["candidate_next_expression"].astype(str)
            tg2["g2_monotonic_h_distance_reduction_flag"] = (
                (pd.to_numeric(tg2.get("monotonic_h_distance_reduction_ratio", 0.0), errors="coerce").fillna(0.0) >= 0.67)
                & (pd.to_numeric(tg2.get("distance_to_h_delta", 0.0), errors="coerce").fillna(0.0) <= 0.0)
            ).astype(int)
            keep_tg = ["row_uid", "basin_margin_t3", "g2_monotonic_h_distance_reduction_flag"]
            keep_tg = [c for c in keep_tg if c in tg2.columns]
            d = d.merge(tg2[keep_tg], on="row_uid", how="left")

        d = add_logsign_features(d, expr_col="candidate_next_expression", prefix="")
        for c in H_DISTANCE_COLS:
            if c not in d.columns:
                d[c] = 0.0
        d["label_true_h_reachable_h3"] = pd.to_numeric(d.get("label_true_h_reachable_h3", 0.0), errors="coerce").fillna(0.0)
        d = d[d.groupby("state_id")["state_id"].transform("size") >= 2].copy()

        # lens score models on train split only
        train = d[d["split"].isin(["internal", "original_base"])].copy()
        test = d[d["split"].isin(["external01", "external02"])].copy()
        if train.empty or test.empty:
            train, test = train_test_split(d, test_size=0.35, random_state=3507, stratify=(d["label_true_h_reachable_h3"] > 0).astype(int))
            train["split"] = "internal"
            test["split"] = "external02"

        lens_sets = {
            "logsign_operator_geometry": LOGSIGN_COLS,
            "h_distance_basin_geometry": H_DISTANCE_COLS,
            "combined_focused_geometry": LOGSIGN_COLS + H_DISTANCE_COLS,
            "scalar_motif_baseline": [
                c
                for c in [
                    "current_completion_score",
                    "current_failure_score",
                    "delta_completion_score",
                    "delta_failure_score",
                    "delta_visibility_rank",
                ]
                if c in d.columns
            ],
            "broad_morphology_geometry": [
                c
                for c in d.columns
                if c
                not in {
                    "state_id",
                    "chain_id",
                    "corpus_split",
                    "split",
                    "start_type",
                    "current_expression",
                    "candidate_next_expression",
                    "h3_best_outcome_eval_only",
                    "h3_best_expression_eval_only",
                    "row_uid",
                    "gps_top_expr",
                    "lookahead_top_expr",
                    "graph_top_expr",
                }
                and pd.to_numeric(d[c], errors="coerce").notna().mean() > 0.9
            ],
        }
        for lens, cols in lens_sets.items():
            cols_use = [c for c in cols if c in d.columns]
            if not cols_use:
                continue
            xtr = train[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            xte = test[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            ytr = (train["label_true_h_reachable_h3"] > 0).astype(int).to_numpy()
            scores = fit_predict_scores(xtr, ytr, xte)
            tmp = test.copy()
            tmp["lens_score"] = scores
            rows += rank_top1_true_h(tmp, "lens_score", "candidate_move_ranking_top1_true_H", lens)
            ext_rows += external_stability_ranking(tmp, "lens_score", lens)

        # direct baseline scores
        for lens, sc in {
            "current_gps_score": "score_current_gps",
            "lookahead3_score": "score_lookahead_3_step_model",
            "graph_context_score": "score_graph_context_model",
        }.items():
            if sc in d.columns:
                rows += rank_top1_true_h(d, sc, "candidate_move_ranking_top1_true_H", lens)
                ext_rows += external_stability_ranking(d, sc, lens)

        # ranking ablations for combined focused
        for lens, cols in {
            "combined_minus_logsign": H_DISTANCE_COLS,
            "combined_minus_hdistance": LOGSIGN_COLS,
        }.items():
            cols_use = [c for c in cols if c in d.columns]
            if not cols_use:
                continue
            xtr = train[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            xte = test[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            ytr = (train["label_true_h_reachable_h3"] > 0).astype(int).to_numpy()
            scores = fit_predict_scores(xtr, ytr, xte)
            tmp = test.copy()
            tmp["lens_score"] = scores
            rr = rank_top1_true_h(tmp, "lens_score", "candidate_move_ranking_top1_true_H", lens)
            for r in rr:
                ab_rows.append(r)

    # ---- Task 5: Terminal explanation gate precision/coverage ----
    gate = read_csv(IN_GATE)
    if not gate.empty:
        g = gate.copy()
        g["split"] = g["corpus_split"].astype(str).map(infer_split)
        g = add_logsign_features(g, expr_col="candidate_next_expression", prefix="")
        g["row_uid"] = g["state_id"].astype(str) + "||" + g["candidate_next_expression"].astype(str)
        if not cg.empty:
            cg2 = cg.copy()
            if "row_uid" not in cg2.columns:
                cg2["row_uid"] = cg2["state_id"].astype(str) + "||" + cg2["candidate_next_expression"].astype(str)
            keep = ["row_uid", "projection_toward_h", "projection_away_failed_h", "distance_to_h_candidate", "distance_to_failed_candidate"]
            g = g.merge(cg2[[c for c in keep if c in cg2.columns]], on="row_uid", how="left")
        if not tg.empty:
            tg2 = tg.copy()
            if "row_uid" not in tg2.columns:
                tg2["row_uid"] = tg2["state_id"].astype(str) + "||" + tg2["candidate_next_expression"].astype(str)
            tg2["g2_monotonic_h_distance_reduction_flag"] = (
                (pd.to_numeric(tg2.get("monotonic_h_distance_reduction_ratio", 0.0), errors="coerce").fillna(0.0) >= 0.67)
                & (pd.to_numeric(tg2.get("distance_to_h_delta", 0.0), errors="coerce").fillna(0.0) <= 0.0)
            ).astype(int)
            g = g.merge(tg2[[c for c in ["row_uid", "basin_margin_t3", "g2_monotonic_h_distance_reduction_flag"] if c in tg2.columns]], on="row_uid", how="left")
        for c in H_DISTANCE_COLS:
            if c not in g.columns:
                g[c] = 0.0
        g["terminal_expl_correct"] = pd.to_numeric(g.get("terminal_expl_correct", 0.0), errors="coerce").fillna(0.0).astype(int)

        train = g[g["split"].isin(["internal", "original_base", "external01"])].copy()
        test = g[g["split"].isin(["external02"])].copy()
        if train.empty or test.empty:
            train, test = train_test_split(g, test_size=0.35, random_state=3507, stratify=g["terminal_expl_correct"])
            train["split"] = "internal"
            test["split"] = "external02"

        lens_sets = {
            "logsign_operator_geometry": LOGSIGN_COLS,
            "h_distance_basin_geometry": H_DISTANCE_COLS,
            "combined_focused_geometry": LOGSIGN_COLS + H_DISTANCE_COLS,
            "scalar_motif_baseline": [
                c
                for c in [
                    "current_completion_score",
                    "current_failure_score",
                    "delta_completion_score",
                    "delta_failure_score",
                    "delta_visibility_rank",
                ]
                if c in g.columns
            ],
            "broad_morphology_geometry": [
                c
                for c in g.columns
                if c
                not in {
                    "state_id",
                    "chain_id",
                    "corpus_split",
                    "split",
                    "start_type",
                    "current_expression",
                    "candidate_next_expression",
                    "v6_explanation_labels",
                    "v6_top_explanation",
                    "v5_top_explanation",
                    "v61_explanation_labels",
                    "v61_top_explanation",
                    "row_uid",
                }
                and pd.to_numeric(g[c], errors="coerce").notna().mean() > 0.9
            ],
        }
        for lens, cols in lens_sets.items():
            cols_use = [c for c in cols if c in g.columns]
            if not cols_use:
                continue
            xtr = train[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            xte = test[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            ytr = train["terminal_expl_correct"].astype(int).to_numpy()
            scores = fit_predict_scores(xtr, ytr, xte)
            tmp = test.copy()
            tmp["lens_score"] = scores
            rows += eval_gate_precision_coverage(tmp, "lens_score", "terminal_explanation_gate_precision_coverage", lens)
            ext_rows += external_stability_gate(tmp, "lens_score", lens)

        for lens, sc in {
            "current_gps_score": "score_current_gps",
            "lookahead3_score": "score_lookahead_3_step_model",
            "graph_context_score": "score_graph_context_model",
        }.items():
            if sc in g.columns:
                rows += eval_gate_precision_coverage(g, sc, "terminal_explanation_gate_precision_coverage", lens)
                ext_rows += external_stability_gate(g, sc, lens)

        for lens, cols in {
            "combined_minus_logsign": H_DISTANCE_COLS,
            "combined_minus_hdistance": LOGSIGN_COLS,
        }.items():
            cols_use = [c for c in cols if c in g.columns]
            if not cols_use:
                continue
            xtr = train[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            xte = test[cols_use].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            ytr = train["terminal_expl_correct"].astype(int).to_numpy()
            scores = fit_predict_scores(xtr, ytr, xte)
            tmp = test.copy()
            tmp["lens_score"] = scores
            rr = eval_gate_precision_coverage(tmp, "lens_score", "terminal_explanation_gate_precision_coverage", lens)
            for r in rr:
                if r["metric"] == "precision":
                    ab_rows.append(r)

    scores_df = pd.DataFrame(rows)
    ab_df = pd.DataFrame(ab_rows)
    ext_df = pd.DataFrame(ext_rows)
    write_csv(OUT_SCORES, scores_df)
    write_csv(OUT_ABL, ab_df)
    write_csv(OUT_EXT, ext_df)

    # ---- Winners per task ----
    winner_rows = []
    for task in sorted(scores_df["task"].dropna().unique().tolist()) if not scores_df.empty else []:
        sub = scores_df[scores_df["task"] == task].copy()
        metric = "top1_true_H" if task == "candidate_move_ranking_top1_true_H" else ("precision" if task == "terminal_explanation_gate_precision_coverage" else "macro_f1")
        s2 = sub[sub["metric"] == metric].copy()
        if s2.empty:
            continue
        best = s2.sort_values("value", ascending=False).iloc[0]
        winner_rows.append({"task": task, "winner_lens": best["lens"], "winner_metric": metric, "winner_value": float(best["value"])})
    winners_df = pd.DataFrame(winner_rows)
    write_csv(OUT_WIN, winners_df)

    # ---- Recommendations ----
    rec_df = lens_recommendations(scores_df=scores_df, ext_df=ext_df, winners_df=winners_df)
    write_csv(OUT_REC, rec_df)

    # ---- Required questions ----
    req = {}
    if not winners_df.empty:
        q1 = winners_df[["task", "winner_lens", "winner_value"]].to_dict(orient="records")
    else:
        q1 = []
    req["q1_task_winners"] = q1

    # combined vs broad
    q2 = "unclear"
    if not scores_df.empty:
        cmp_rows = []
        for task in scores_df["task"].dropna().unique():
            if task == "candidate_move_ranking_top1_true_H":
                metric = "top1_true_H"
            elif task == "terminal_explanation_gate_precision_coverage":
                metric = "precision"
            else:
                metric = "macro_f1"
            c = scores_df[(scores_df["task"] == task) & (scores_df["lens"] == "combined_focused_geometry") & (scores_df["metric"] == metric)]
            b = scores_df[(scores_df["task"] == task) & (scores_df["lens"] == "broad_morphology_geometry") & (scores_df["metric"] == metric)]
            if not c.empty and not b.empty:
                cmp_rows.append(float(c["value"].mean() - b["value"].mean()))
        if cmp_rows:
            q2 = "yes" if float(np.mean(cmp_rows)) > 0.0 else "no"
    req["q2_combined_beats_broad"] = q2

    # A1A4 vs log-sign on family
    q3 = "unclear"
    fam_l2 = scores_df[(scores_df["task"] == "shortcut_family_classification_A_B_C_H") & (scores_df["lens"] == "a1a4_two_step_delta_geometry") & (scores_df["metric"] == "macro_f1")]
    fam_l1 = scores_df[(scores_df["task"] == "shortcut_family_classification_A_B_C_H") & (scores_df["lens"] == "logsign_operator_geometry") & (scores_df["metric"] == "macro_f1")]
    if not fam_l2.empty and not fam_l1.empty:
        q3 = "yes" if float(fam_l2["value"].mean()) > float(fam_l1["value"].mean()) else "no"
    req["q3_a1a4_better_for_family_than_logsign"] = q3

    # H-distance best for steering
    q4 = "unclear"
    rank = scores_df[(scores_df["task"] == "candidate_move_ranking_top1_true_H") & (scores_df["metric"] == "top1_true_H")]
    if not rank.empty:
        best = rank.sort_values("value", ascending=False).iloc[0]
        q4 = "yes" if str(best["lens"]) == "h_distance_basin_geometry" else "no"
    req["q4_hdistance_best_for_trueh_steering"] = q4

    # recommendations
    req["q5_gps_default_optional_experimental"] = rec_df[["lens", "gps_recommendation"]].to_dict(orient="records") if not rec_df.empty else []
    req["q6_grammar_dictionary_recommendations"] = rec_df[["lens", "grammar_dictionary_recommendation"]].to_dict(orient="records") if not rec_df.empty else []

    results = {
        "required_questions": req,
        "safe_target_claim": "Geometry lens comparison tests whether EML rewrite behavior is best captured by multiple small, interpretable geometry lenses rather than one broad feature space.",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report = [
        "# EML Geometry Lens Head-to-Head",
        "",
        "## Goal",
        "Compare focused geometry lenses head-to-head and determine which should be promoted to GPS and grammar dictionary.",
        "",
        "## Promotion policy",
        "- **Default**: wins/ties at least one major task, improves over broad/scalar baseline, externally stable, interpretable, and does not materially hurt other tasks.",
        "- **Optional**: useful for a specific task and stable enough to expose, but below strict default bar.",
        "- **Experimental**: promising but narrow/unstable or mostly explanatory.",
        "- **Do not include**: weak/redundant/unstable or beaten by simpler lenses.",
        "- **Lens-specific default gates**: log-sign must clearly win/add unique operator value; A1/A4 must clearly win family separation; H-distance must clearly help H-vs-failed or ranking; combined must beat each individual lens on >=2 tasks or show best balanced profile.",
        "- **Ranking precedence**: lookahead3/graph-context remain primary ranking unless a geometry lens beats them on move ranking.",
        '- Broad morphology, scalar motif, and current GPS score are retained as comparators, not recommended GPS lenses.',
        "",
        "## Required questions",
        f"1. Task winners: `{req['q1_task_winners']}`",
        f"2. Combined focused geometry beats broad morphology geometry: **{req['q2_combined_beats_broad']}**.",
        f"3. A1/A4 delta geometry beats log-sign geometry for family split: **{req['q3_a1a4_better_for_family_than_logsign']}**.",
        f"4. H-distance geometry best for true_H steering: **{req['q4_hdistance_best_for_trueh_steering']}**.",
        f"5. GPS recommendations: `{req['q5_gps_default_optional_experimental']}`",
        f"6. Grammar dictionary recommendations: `{req['q6_grammar_dictionary_recommendations']}`",
        "",
        "## Safe target claim",
        results["safe_target_claim"],
    ]
    OUT_REPORT.write_text("\n".join(report).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_SCORES}")
    print(f"Wrote {OUT_ABL}")
    print(f"Wrote {OUT_EXT}")
    print(f"Wrote {OUT_WIN}")
    print(f"Wrote {OUT_REC}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()

