import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split


IN_DIR = Path("phase3_outputs") / "rewrite_law_discovery"
IN_TOP = IN_DIR / "top_candidate_laws.csv"
IN_MONO = IN_DIR / "candidate_monotonic_laws.csv"
IN_CONS = IN_DIR / "candidate_conservation_laws.csv"
IN_COND = IN_DIR / "candidate_conditional_laws.csv"
IN_PHASE = IN_DIR / "candidate_phase_specific_laws.csv"
IN_BASIN = IN_DIR / "candidate_basin_conditioned_laws.csv"
IN_MOVE = IN_DIR / "candidate_move_level_laws.csv"
IN_REPL = IN_DIR / "law_replication_scores.csv"
IN_SHUF = IN_DIR / "law_shuffled_controls.csv"
IN_COMP = IN_DIR / "law_compression_controls.csv"
IN_CANDIDATE_MD = IN_DIR / "EML_CANDIDATE_REWRITE_LAWS.md"

IN_TRAJ = Path("phase3_outputs") / "lookahead_trajectory_motif_mining" / "trajectory_motif_features.csv"
IN_FORK = Path("phase3_outputs") / "controlled_fork_dataset" / "fork_move_feature_table.csv"
IN_GATE = Path("phase3_outputs") / "terminal_explanation_precision_gate" / "terminal_explanation_gate_features.csv"

OUT_DIR = Path("phase3_outputs") / "candidate_law_triage"
OUT_TRIAGE = OUT_DIR / "provisional_law_triage_table.csv"
OUT_CLUSTERS = OUT_DIR / "law_family_clusters.csv"
OUT_STRESS = OUT_DIR / "top_law_stress_tests.csv"
OUT_FORECAST = OUT_DIR / "law_forecasting_contribution.csv"
OUT_READINESS = OUT_DIR / "law_formalization_readiness.csv"
OUT_JSON = OUT_DIR / "candidate_law_triage_results.json"
OUT_REPORT = OUT_DIR / "EML_CANDIDATE_LAW_TRIAGE_REPORT.md"
OUT_SERIOUS = OUT_DIR / "EML_SERIOUS_CANDIDATE_REWRITE_LAWS.md"

RNG = np.random.default_rng(2407)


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


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y, score))
    except Exception:
        return float("nan")


def macro_f1(y: np.ndarray, yhat: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    try:
        return float(f1_score(y, yhat, average="macro"))
    except Exception:
        return float("nan")


def ece_binary(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    if len(y) == 0:
        return float("nan")
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if not np.any(m):
            continue
        total += abs(float(np.mean(y[m])) - float(np.mean(p[m]))) * float(np.mean(m))
    return float(total)


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    if math.isnan(float(c)):
        return 0.0
    return float(c)


def outcome_col(df: pd.DataFrame) -> pd.Series:
    if "h3_best_outcome_eval_only" in df.columns:
        return df["h3_best_outcome_eval_only"].astype(str)
    if "h4_best_outcome" in df.columns:
        return df["h4_best_outcome"].astype(str)
    if "terminal_bucket" in df.columns:
        return df["terminal_bucket"].astype(str)
    return pd.Series(["Other"] * len(df), index=df.index, dtype=str)


def resolve_col(df: pd.DataFrame, raw_name: str) -> str:
    if not raw_name:
        return ""
    if raw_name in df.columns:
        return raw_name
    lower_map = {str(c).lower(): c for c in df.columns}
    aliases = {
        "delta_true_h_likelihood_proxy": ["delta_true_H_likelihood_proxy"],
        "delta_failed_h_risk_proxy": ["delta_failed_H_risk_proxy"],
        "branch_symmetry_trajectory_proxy": ["branch_symmetry_trajectory_proxy"],
        "delta_denom_obs_h3": ["delta_denom_obs_h3", "denominator_log_obstruction_t3"],
        "delta_visibility_h3": ["delta_visibility_h3", "delta_visibility_rank"],
    }
    keys = [raw_name] + aliases.get(raw_name, [])
    for k in keys:
        lk = str(k).lower()
        if lk in lower_map:
            return str(lower_map[lk])
    return ""


def get_series(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    c = resolve_col(df, name)
    if c and c in df.columns:
        return pd.to_numeric(df[c], errors="coerce").fillna(default)
    return pd.Series([default] * len(df), index=df.index, dtype=float)


def cond_mask(df: pd.DataFrame, cond_name: str) -> pd.Series:
    cond = str(cond_name or "")
    out = pd.Series([True] * len(df), index=df.index, dtype=bool)
    if cond == "" or cond == "global":
        return out

    outc = outcome_col(df)
    if cond == "if_denominator_log_obstruction_present":
        return get_series(df, "denominator_log_obstruction_t1", 0.0) > 0
    if cond == "if_branch_symmetry_increasing":
        return get_series(df, "delta_branch_symmetry", 0.0) > 0
    if cond == "if_exp_log_tower_exists":
        return get_series(df, "exp_log_tower_t1", 0.0) > 0
    if cond == "if_p_head_compression_occurs":
        return get_series(df, "p_node_compression_t1", 0.0) > get_series(df, "p_node_compression_t0", 0.0)
    if cond == "if_state_h_like":
        if "label_true_h_reachable_h3" in df.columns:
            return get_series(df, "label_true_h_reachable_h3", 0.0) >= 0.5
        if "label_true_h_reachable_h4" in df.columns:
            return get_series(df, "label_true_h_reachable_h4", 0.0) >= 0.5
        return outc == "true_H"
    if cond == "if_state_other_failed_h_like":
        return outc == "Other_failed_H"
    if cond == "if_state_recoverable_bridge":
        return get_series(df, "obstruction_resolves_by_step_2", 0.0) >= 1.0
    if cond == "if_state_r_family":
        return outc == "R_family"
    if cond == "if_visibility_emerging_likely_hard":
        return get_series(df, "visibility_t3", 0.0) >= 0.35
    return out


def move_bucket(df: pd.DataFrame) -> pd.Series:
    if "move_bucket" in df.columns:
        return df["move_bucket"].astype(str)
    if "label_true_h_reachable_h4" in df.columns and "label_failed_h_avoid_h4" in df.columns:
        t = get_series(df, "label_true_h_reachable_h4", 0.0)
        a = get_series(df, "label_failed_h_avoid_h4", 0.0)
        return np.where(t >= 0.5, "true_H_winning_move", np.where(a >= 0.5, "failed_H_avoiding_move", "other_move"))
    return pd.Series(["other_move"] * len(df), index=df.index, dtype=str)


def law_quantity(row: pd.Series) -> str:
    q = str(row.get("quantity", ""))
    if q and q != "nan":
        return q
    law_id = str(row.get("law_id", ""))
    parts = law_id.split("::")
    if len(parts) >= 2:
        return parts[-1]
    return ""


def law_direction(row: pd.Series) -> str:
    d = str(row.get("direction", ""))
    if d and d != "nan":
        return d
    eff = f(row.get("effect_size", 0.0))
    return "increasing" if eff >= 0 else "decreasing"


def law_holds_mask(df: pd.DataFrame, row: pd.Series, threshold_shift: float = 0.0, epsilon_scale: float = 1.0) -> pd.Series:
    family = str(row.get("law_family", ""))
    q = law_quantity(row)
    d = law_direction(row)
    cond = str(row.get("condition", "global"))
    phase = str(row.get("phase", ""))
    basin = str(row.get("basin", ""))
    m_bucket = str(row.get("move_bucket", ""))

    base_mask = cond_mask(df, cond)
    q_col = resolve_col(df, q)
    vals = get_series(df, q if q_col else "", 0.0)
    thr = float(threshold_shift)

    if family in {"conservation"}:
        eps = max(1e-9, f(row.get("epsilon", 0.05), 0.05) * epsilon_scale)
        h = vals.abs() <= eps
    elif family in {"invariant_search", "invariant-combination"}:
        qv = float(vals.abs().quantile(0.25))
        h = vals.abs() <= (qv * epsilon_scale + 1e-9)
    else:
        if d == "decreasing":
            h = vals < -thr
        else:
            h = vals > thr

    if family == "phase_specific" and phase:
        if "phase_label" in df.columns:
            h = h & (df["phase_label"].astype(str) == phase)
    if family == "basin_conditioned" and basin:
        h = h & (outcome_col(df) == basin)
    if family == "move_level" and m_bucket:
        h = h & (move_bucket(df).astype(str) == m_bucket)

    return (h & base_mask).fillna(False)


def law_effect_metrics(df: pd.DataFrame, row: pd.Series, mask: pd.Series) -> Dict[str, float]:
    support = int(mask.sum())
    if support == 0:
        return {"support": 0, "precision": float("nan"), "effect_size": float("nan")}
    y_true_h = (outcome_col(df) == "true_H").astype(int)
    p_hold = float(np.mean(y_true_h[mask])) if support else float("nan")
    p_all = float(np.mean(y_true_h)) if len(y_true_h) else float("nan")
    eff = p_hold - p_all if not math.isnan(p_hold) and not math.isnan(p_all) else float("nan")
    return {"support": support, "precision": p_hold, "effect_size": float(eff)}


def split_table(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    if "corpus_split" not in df.columns:
        return {"all": df.copy()}
    out = {
        "original_base": df[df["corpus_split"].astype(str) == "original_base"].copy(),
        "external01": df[df["corpus_split"].astype(str) == "external01"].copy(),
        "external02": df[df["corpus_split"].astype(str) == "external02"].copy(),
        "all": df.copy(),
    }
    return out


def standardize_family(raw: str) -> str:
    fam = str(raw or "")
    mapping = {
        "monotonic": "monotonic quantity laws",
        "conservation": "conservation / near-conservation laws",
        "conditional": "conditional morphology laws",
        "phase_specific": "phase-specific laws",
        "basin_conditioned": "basin-conditioned laws",
        "move_level": "move-level laws",
        "invariant_search": "invariant-combination laws",
    }
    return mapping.get(fam, "invariant-combination laws")


def feature_token_signature(row: pd.Series) -> str:
    fam = standardize_family(row.get("law_family", ""))
    q = law_quantity(row)
    d = law_direction(row)
    cond = str(row.get("condition", "global"))
    ph = str(row.get("phase", ""))
    bs = str(row.get("basin", ""))
    mb = str(row.get("move_bucket", ""))
    q_base = re.sub(r"_h[0-9]+$", "", q)
    q_base = re.sub(r"^delta_", "", q_base)
    q_base = re.sub(r"_proxy$", "", q_base)
    return "|".join([fam, q_base, d, cond, ph, bs, mb])


def jaccard_tokens(a: str, b: str) -> float:
    sa = {x for x in re.split(r"[^A-Za-z0-9_]+", a.lower()) if x}
    sb = {x for x in re.split(r"[^A-Za-z0-9_]+", b.lower()) if x}
    if not sa and not sb:
        return 1.0
    den = len(sa | sb)
    if den == 0:
        return 0.0
    return float(len(sa & sb) / den)


def build_redundancy_clusters(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    tmp = df.copy().reset_index(drop=True)
    tmp["signature"] = tmp.apply(feature_token_signature, axis=1)
    n = len(tmp)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            same_family = standardize_family(tmp.iloc[i]["law_family"]) == standardize_family(tmp.iloc[j]["law_family"])
            sig_same = tmp.iloc[i]["signature"] == tmp.iloc[j]["signature"]
            sim = jaccard_tokens(str(tmp.iloc[i]["law_id"]), str(tmp.iloc[j]["law_id"]))
            if (same_family and sig_same) or (same_family and sim >= 0.80):
                union(i, j)

    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        r = find(i)
        clusters.setdefault(r, []).append(i)

    rows = []
    reps = []
    cid = 0
    for _, idxs in sorted(clusters.items(), key=lambda kv: -len(kv[1])):
        cid += 1
        g = tmp.iloc[idxs].copy().sort_values(["triage_score", "support"], ascending=[False, False])
        rep_law = str(g.iloc[0]["law_id"])
        reps.append(g.iloc[0].to_dict())
        for _, r in g.iterrows():
            rows.append(
                {
                    "cluster_id": cid,
                    "law_family_group": standardize_family(r.get("law_family", "")),
                    "member_law_id": r.get("law_id", ""),
                    "member_signature": r.get("signature", ""),
                    "cluster_size": int(len(g)),
                    "representative_law_id": rep_law,
                    "is_representative": int(str(r.get("law_id", "")) == rep_law),
                    "member_triage_score": f(r.get("triage_score", 0.0)),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(reps)


def build_law_signal(df: pd.DataFrame, row: pd.Series) -> np.ndarray:
    m = law_holds_mask(df, row)
    return m.astype(float).to_numpy(dtype=float)


def top1_true_h_accuracy(df: pd.DataFrame, score_col: str, state_col: str, y_col: str) -> float:
    vals = []
    for _, g in df.groupby(state_col):
        if len(g) < 2:
            continue
        top = g.sort_values(score_col, ascending=False).iloc[0]
        vals.append(int(f(top.get(y_col, 0.0)) >= 0.5))
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def fit_prob_rf(train_x: pd.DataFrame, train_y: np.ndarray, test_x: pd.DataFrame) -> np.ndarray:
    if len(train_x) == 0 or len(test_x) == 0:
        return np.zeros(len(test_x), dtype=float)
    if len(np.unique(train_y)) < 2:
        return np.full(len(test_x), float(np.mean(train_y) if len(train_y) else 0.0), dtype=float)
    clf = RandomForestClassifier(
        n_estimators=280,
        random_state=2468,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
    )
    clf.fit(train_x, train_y)
    return clf.predict_proba(test_x)[:, 1]


def eval_basin_contribution(traj: pd.DataFrame, law_row: pd.Series) -> Dict[str, float]:
    d = traj.copy()
    y = outcome_col(d).astype(str)
    keep = y.isin(["true_H", "Other_failed_H", "R_family", "Other"])
    d = d[keep].copy()
    y = y[keep].copy()
    if d.empty:
        return {"macro_f1_delta": float("nan"), "calibration_delta": float("nan")}

    y_map = {"true_H": 0, "Other_failed_H": 1, "R_family": 2, "Other": 3}
    y_num = y.map(y_map).fillna(3).astype(int).to_numpy()
    split = d["corpus_split"].astype(str) if "corpus_split" in d.columns else pd.Series(["all"] * len(d))
    train_idx = split == "original_base"
    test_idx = split.isin(["external01", "external02"])
    if int(test_idx.sum()) < 50 or int(train_idx.sum()) < 50:
        idx = np.arange(len(d))
        tr, te = train_test_split(idx, test_size=0.35, random_state=2471, stratify=y_num if len(np.unique(y_num)) > 1 else None)
        train_idx = pd.Series(False, index=d.index)
        test_idx = pd.Series(False, index=d.index)
        train_idx.iloc[tr] = True
        test_idx.iloc[te] = True

    base_cols = [
        "score_current_gps",
        "score_lookahead_3_step_model",
        "score_graph_context_model",
        "delta_visibility_rank",
        "delta_branch_symmetry",
        "delta_completion_score",
        "delta_failure_score",
        "delta_true_H_likelihood_proxy",
        "delta_failed_H_risk_proxy",
    ]
    x_base = pd.DataFrame({c: get_series(d, c, 0.0) for c in base_cols})
    law_signal = build_law_signal(d, law_row)
    x_plus = x_base.copy()
    x_plus["law_signal"] = law_signal

    def fit_predict_mc(x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame) -> np.ndarray:
        if len(np.unique(y_train)) < 2:
            out = np.zeros((len(x_test), 4), dtype=float)
            out[:, 0] = 1.0
            return out
        clf = RandomForestClassifier(n_estimators=300, random_state=2472, min_samples_leaf=2, class_weight="balanced_subsample")
        clf.fit(x_train, y_train)
        p = clf.predict_proba(x_test)
        out = np.zeros((len(x_test), 4), dtype=float)
        for i, cls in enumerate(clf.classes_):
            if int(cls) < 4:
                out[:, int(cls)] = p[:, i]
        s = out.sum(axis=1, keepdims=True)
        return np.divide(out, np.where(s > 0, s, 1.0))

    xtr = x_base[train_idx].copy()
    xte = x_base[test_idx].copy()
    ytr = y_num[train_idx.to_numpy()]
    yte = y_num[test_idx.to_numpy()]
    p_base = fit_predict_mc(xtr, ytr, xte)
    yhat_base = np.argmax(p_base, axis=1)
    f1_b = macro_f1(yte, yhat_base)
    conf_b = np.max(p_base, axis=1)
    corr_b = (yhat_base == yte).astype(float)
    ece_b = ece_binary(corr_b, conf_b)

    xtrp = x_plus[train_idx].copy()
    xtep = x_plus[test_idx].copy()
    p_plus = fit_predict_mc(xtrp, ytr, xtep)
    yhat_plus = np.argmax(p_plus, axis=1)
    f1_p = macro_f1(yte, yhat_plus)
    conf_p = np.max(p_plus, axis=1)
    corr_p = (yhat_plus == yte).astype(float)
    ece_p = ece_binary(corr_p, conf_p)

    return {"macro_f1_delta": f1_p - f1_b, "calibration_delta": ece_b - ece_p}


def eval_true_vs_failed_contribution(traj: pd.DataFrame, law_row: pd.Series) -> Dict[str, float]:
    d = traj.copy()
    outc = outcome_col(d)
    d = d[outc.isin(["true_H", "Other_failed_H"])].copy()
    if d.empty:
        return {"auc_delta": float("nan"), "macro_f1_delta": float("nan"), "calibration_delta": float("nan")}
    y = (outcome_col(d) == "true_H").astype(int).to_numpy()
    split = d["corpus_split"].astype(str) if "corpus_split" in d.columns else pd.Series(["all"] * len(d))
    train_idx = split == "original_base"
    test_idx = split.isin(["external01", "external02"])
    if int(test_idx.sum()) < 50 or int(train_idx.sum()) < 50:
        idx = np.arange(len(d))
        tr, te = train_test_split(idx, test_size=0.35, random_state=2473, stratify=y if len(np.unique(y)) > 1 else None)
        train_idx = pd.Series(False, index=d.index)
        test_idx = pd.Series(False, index=d.index)
        train_idx.iloc[tr] = True
        test_idx.iloc[te] = True

    base_cols = [
        "score_lookahead_3_step_model",
        "score_graph_context_model",
        "delta_visibility_rank",
        "delta_completion_score",
        "delta_failure_score",
        "delta_true_H_likelihood_proxy",
        "delta_failed_H_risk_proxy",
        "h3_lookahead_gain",
    ]
    x_base = pd.DataFrame({c: get_series(d, c, 0.0) for c in base_cols})
    x_plus = x_base.copy()
    x_plus["law_signal"] = build_law_signal(d, law_row)

    ytr = y[train_idx.to_numpy()]
    yte = y[test_idx.to_numpy()]
    pb = fit_prob_rf(x_base[train_idx], ytr, x_base[test_idx])
    pp = fit_prob_rf(x_plus[train_idx], ytr, x_plus[test_idx])
    auc_b = safe_auc(yte, pb)
    auc_p = safe_auc(yte, pp)
    yhb = (pb >= 0.5).astype(int)
    yhp = (pp >= 0.5).astype(int)
    f1_b = macro_f1(yte, yhb)
    f1_p = macro_f1(yte, yhp)
    ece_b = ece_binary(yte, pb)
    ece_p = ece_binary(yte, pp)
    return {"auc_delta": auc_p - auc_b, "macro_f1_delta": f1_p - f1_b, "calibration_delta": ece_b - ece_p}


def eval_move_ranking_contribution(fork: pd.DataFrame, law_row: pd.Series) -> Dict[str, float]:
    d = fork.copy()
    if d.empty or "state_id" not in d.columns:
        return {"top1_true_h_delta": float("nan"), "calibration_delta": float("nan")}
    d = d.groupby("state_id").filter(lambda g: len(g) >= 2).copy()
    if d.empty:
        return {"top1_true_h_delta": float("nan"), "calibration_delta": float("nan")}
    y = get_series(d, "label_true_h_reachable_h4", 0.0).astype(int).to_numpy()

    s_df = d.groupby("state_id").agg(any_true=("label_true_h_reachable_h4", "max")).reset_index()
    tr_states, te_states = train_test_split(
        s_df["state_id"].astype(str).tolist(),
        test_size=0.30 if len(s_df) >= 10 else 0.50,
        random_state=2474,
        stratify=s_df["any_true"].astype(int).tolist() if s_df["any_true"].nunique() > 1 else None,
    )
    tr_mask = d["state_id"].astype(str).isin(set(tr_states))
    te_mask = d["state_id"].astype(str).isin(set(te_states))

    base_cols = [
        "delta_completion_score",
        "delta_failure_score",
        "delta_visibility_rank",
        "delta_branch_symmetry",
        "delta_true_H_likelihood_proxy",
        "delta_failed_H_risk_proxy",
        "h3_lookahead_gain",
        "h4_lookahead_gain",
        "branch_symmetry_trajectory_proxy",
        "obstruction_trajectory_proxy",
        "completion_trajectory_proxy",
    ]
    x_base = pd.DataFrame({c: get_series(d, c, 0.0) for c in base_cols})
    x_plus = x_base.copy()
    x_plus["law_signal"] = build_law_signal(d, law_row)
    ytr = y[tr_mask.to_numpy()]
    pb = fit_prob_rf(x_base[tr_mask], ytr, x_base[te_mask])
    pp = fit_prob_rf(x_plus[tr_mask], ytr, x_plus[te_mask])

    test_b = d[te_mask].copy()
    test_p = d[te_mask].copy()
    test_b["score"] = pb
    test_p["score"] = pp
    top1_b = top1_true_h_accuracy(test_b, "score", "state_id", "label_true_h_reachable_h4")
    top1_p = top1_true_h_accuracy(test_p, "score", "state_id", "label_true_h_reachable_h4")
    yte = y[te_mask.to_numpy()]
    ece_b = ece_binary(yte, pb)
    ece_p = ece_binary(yte, pp)
    return {"top1_true_h_delta": top1_p - top1_b, "calibration_delta": ece_b - ece_p}


def eval_terminal_gate_contribution(gate: pd.DataFrame, law_row: pd.Series) -> Dict[str, float]:
    d = gate.copy()
    if d.empty or "terminal_expl_correct" not in d.columns:
        return {"terminal_precision_delta": float("nan"), "calibration_delta": float("nan"), "auc_delta": float("nan")}
    d = d[get_series(d, "v61_pred_has_terminal", 0.0) >= 0.5].copy()
    if d.empty:
        return {"terminal_precision_delta": float("nan"), "calibration_delta": float("nan"), "auc_delta": float("nan")}
    y = get_series(d, "terminal_expl_correct", 0.0).astype(int).to_numpy()
    split = d["corpus_split"].astype(str) if "corpus_split" in d.columns else pd.Series(["all"] * len(d))
    tr_mask = split == "external01"
    te_mask = split == "external02"
    if int(tr_mask.sum()) < 30 or int(te_mask.sum()) < 30:
        idx = np.arange(len(d))
        tr, te = train_test_split(idx, test_size=0.40, random_state=2475, stratify=y if len(np.unique(y)) > 1 else None)
        tr_mask = pd.Series(False, index=d.index)
        te_mask = pd.Series(False, index=d.index)
        tr_mask.iloc[tr] = True
        te_mask.iloc[te] = True

    base_cols = [
        "v61_top_confidence",
        "true_h_t3",
        "failed_h_t3",
        "visibility_trajectory_strength",
        "failed_h_risk_trajectory_strength",
        "obstruction_persistence",
        "branch_imbalance_persistence",
        "signal_agreement",
        "lookahead_model_margin",
        "graph_context_margin",
        "external_calibration_confidence",
    ]
    x_base = pd.DataFrame({c: get_series(d, c, 0.0) for c in base_cols})
    x_plus = x_base.copy()
    x_plus["law_signal"] = build_law_signal(d, law_row)
    ytr = y[tr_mask.to_numpy()]
    yte = y[te_mask.to_numpy()]
    pb = fit_prob_rf(x_base[tr_mask], ytr, x_base[te_mask])
    pp = fit_prob_rf(x_plus[tr_mask], ytr, x_plus[te_mask])

    def precision_at_half(p: np.ndarray, y_true: np.ndarray) -> float:
        if len(p) == 0:
            return float("nan")
        order = np.argsort(-p)
        k = max(1, int(0.5 * len(p)))
        return float(np.mean(y_true[order[:k]]))

    prec_b = precision_at_half(pb, yte)
    prec_p = precision_at_half(pp, yte)
    ece_b = ece_binary(yte, pb)
    ece_p = ece_binary(yte, pp)
    auc_b = safe_auc(yte, pb)
    auc_p = safe_auc(yte, pp)
    return {
        "terminal_precision_delta": prec_p - prec_b,
        "calibration_delta": ece_b - ece_p,
        "auc_delta": auc_p - auc_b,
    }


def forecasting_relevance_score(metrics: Dict[str, float]) -> float:
    vals = [
        f(metrics.get("basin_macro_f1_delta", 0.0), 0.0),
        f(metrics.get("true_vs_failed_auc_delta", 0.0), 0.0),
        f(metrics.get("lookahead_top1_true_h_delta", 0.0), 0.0),
        f(metrics.get("terminal_precision_delta", 0.0), 0.0),
        f(metrics.get("calibration_gain_sum", 0.0), 0.0),
    ]
    return float(np.mean(vals))


def triage_rank_table(
    provisional: pd.DataFrame, repl: pd.DataFrame, shuf: pd.DataFrame, comp: pd.DataFrame, candidate_md_text: str, traj: pd.DataFrame
) -> pd.DataFrame:
    d = provisional.copy()
    if d.empty:
        return d
    d = d.merge(repl[["law_id", "replication_min"]] if "replication_min" in repl.columns else repl, on="law_id", how="left", suffixes=("", "_repl"))
    d = d.merge(shuf[["law_id", "shuffle_zscore"]] if "shuffle_zscore" in shuf.columns else shuf, on="law_id", how="left", suffixes=("", "_shuf"))
    d = d.merge(
        comp[["law_id", "compression_control_survival"]] if "compression_control_survival" in comp.columns else comp,
        on="law_id",
        how="left",
        suffixes=("", "_comp"),
    )

    for c in ["support", "effect_size", "replication_min", "shuffle_zscore", "compression_control_survival", "simplicity_score", "interpretability_score"]:
        if c not in d.columns:
            d[c] = 0.0
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)

    # Precompute forecasting relevance proxy from trajectory data only (fast pass).
    fast_rel = []
    y_true = (outcome_col(traj) == "true_H").astype(int) if not traj.empty else pd.Series(dtype=int)
    y_fail = (outcome_col(traj) == "Other_failed_H").astype(int) if not traj.empty else pd.Series(dtype=int)
    for _, r in d.iterrows():
        if traj.empty:
            fast_rel.append(0.0)
            continue
        sig = law_holds_mask(traj, r).astype(int)
        c1 = safe_corr(sig.to_numpy(dtype=float), y_true.to_numpy(dtype=float))
        c2 = safe_corr(sig.to_numpy(dtype=float), y_fail.to_numpy(dtype=float))
        fast_rel.append(float(max(abs(c1), abs(c2))))
    d["forecasting_relevance_proxy"] = fast_rel

    d["md_mentioned"] = d["law_id"].astype(str).map(lambda x: int(x in candidate_md_text))
    d["law_family_group"] = d["law_family"].astype(str).map(standardize_family)

    # Scaled robust ranking.
    def norm_col(s: pd.Series) -> pd.Series:
        s = pd.to_numeric(s, errors="coerce").fillna(0.0)
        if float(s.max() - s.min()) < 1e-12:
            return pd.Series([0.0] * len(s), index=s.index, dtype=float)
        return (s - s.min()) / (s.max() - s.min())

    d["support_n"] = norm_col(np.log1p(d["support"]))
    d["effect_n"] = norm_col(d["effect_size"].abs())
    d["replication_n"] = norm_col(d["replication_min"])
    d["shuffle_n"] = norm_col(d["shuffle_zscore"])
    d["compression_n"] = norm_col(d["compression_control_survival"])
    d["simplicity_n"] = norm_col(d["simplicity_score"])
    d["interpretability_n"] = norm_col(d["interpretability_score"])
    d["forecasting_rel_n"] = norm_col(d["forecasting_relevance_proxy"])
    d["mention_n"] = d["md_mentioned"].astype(float)

    d["triage_score"] = (
        0.18 * d["support_n"]
        + 0.16 * d["effect_n"]
        + 0.15 * d["replication_n"]
        + 0.10 * d["shuffle_n"]
        + 0.11 * d["compression_n"]
        + 0.10 * d["simplicity_n"]
        + 0.08 * d["interpretability_n"]
        + 0.10 * d["forecasting_rel_n"]
        + 0.02 * d["mention_n"]
    )
    return d.sort_values(["triage_score", "support"], ascending=[False, False]).reset_index(drop=True)


def stress_test_candidate(row: pd.Series, traj: pd.DataFrame, fork: pd.DataFrame) -> pd.DataFrame:
    rows = []
    split_map = split_table(traj)
    split_map["controlled_fork"] = fork.copy()
    for split_name, d in split_map.items():
        if d is None or d.empty:
            rows.append(
                {
                    "law_id": row.get("law_id", ""),
                    "law_family": row.get("law_family", ""),
                    "dataset_split": split_name,
                    "support": 0,
                    "precision": float("nan"),
                    "effect_size": float("nan"),
                    "shuffle_zscore_recomputed": float("nan"),
                    "compression_control_survival_recomputed": float("nan"),
                    "support_sensitivity_range": float("nan"),
                    "threshold_sensitivity_std": float("nan"),
                }
            )
            continue

        m0 = law_holds_mask(d, row)
        base = law_effect_metrics(d, row, m0)

        # shuffled control z-score recompute (true_H prevalence under hold)
        y = (outcome_col(d) == "true_H").astype(int).to_numpy()
        observed = f(base["precision"], 0.0)
        sh_vals = []
        for _ in range(40):
            yp = RNG.permutation(y)
            if int(m0.sum()) > 0:
                sh_vals.append(float(np.mean(yp[m0.to_numpy()])))
            else:
                sh_vals.append(float(np.mean(yp)))
        mu = float(np.mean(sh_vals))
        sd = float(np.std(sh_vals) + 1e-9)
        z = float((observed - mu) / sd)

        # compression-control survival proxy.
        comp_base = get_series(d, "p_node_compression_t1", 0.0)
        if np.allclose(comp_base.to_numpy(), 0.0):
            comp_base = get_series(d, "current_completion_score", 0.0)
        thr = float(comp_base.quantile(0.75)) if len(comp_base) else 0.0
        comp_high = comp_base >= thr
        y_true = (outcome_col(d) == "true_H").astype(int)
        p_hold = float(np.mean(y_true[m0])) if int(m0.sum()) > 0 else float(np.mean(y_true))
        p_comp = float(np.mean(y_true[comp_high])) if int(comp_high.sum()) > 0 else float(np.mean(y_true))
        surv = float((p_hold - p_comp) / max(1e-6, abs(p_hold)))

        # support sensitivity by stronger magnitude thresholds
        q = law_quantity(row)
        v = get_series(d, q, 0.0)
        abs_v = v.abs()
        s_levels = []
        for qn in [0.50, 0.60, 0.70]:
            mag = abs_v >= float(abs_v.quantile(qn))
            s_levels.append(float((m0 & mag).mean()))
        support_range = float(max(s_levels) - min(s_levels)) if s_levels else float("nan")

        # threshold sensitivity for sign rules / epsilon for conservation.
        prec_levels = []
        fam = str(row.get("law_family", ""))
        if fam == "conservation":
            for scale in [0.8, 1.0, 1.2]:
                mt = law_holds_mask(d, row, threshold_shift=0.0, epsilon_scale=scale)
                prec_levels.append(f(law_effect_metrics(d, row, mt)["precision"], float("nan")))
        else:
            for shift in [0.00, 0.01, 0.03]:
                mt = law_holds_mask(d, row, threshold_shift=shift, epsilon_scale=1.0)
                prec_levels.append(f(law_effect_metrics(d, row, mt)["precision"], float("nan")))
        pv = [x for x in prec_levels if not math.isnan(x)]
        thr_std = float(np.std(pv)) if pv else float("nan")

        rows.append(
            {
                "law_id": row.get("law_id", ""),
                "law_family": row.get("law_family", ""),
                "dataset_split": split_name,
                "support": int(base["support"]),
                "precision": base["precision"],
                "effect_size": base["effect_size"],
                "shuffle_zscore_recomputed": z,
                "compression_control_survival_recomputed": surv,
                "support_sensitivity_range": support_range,
                "threshold_sensitivity_std": thr_std,
            }
        )
    return pd.DataFrame(rows)


def readiness_label(row: pd.Series) -> str:
    if (
        f(row.get("support", 0.0), 0.0) >= 800
        and f(row.get("replication_min", 0.0), 0.0) >= 0.50
        and f(row.get("compression_control_survival", 0.0), 0.0) >= 0.15
        and f(row.get("simplicity_score", 0.0), 0.0) >= 0.75
        and f(row.get("interpretability_score", 0.0), 0.0) >= 0.75
        and f(row.get("forecasting_relevance_score", 0.0), 0.0) >= 0.02
    ):
        return "ready_for_formalization_attempt"
    if (
        f(row.get("shuffle_zscore", 0.0), 0.0) <= 0.5
        or f(row.get("compression_control_survival", 0.0), 0.0) < 0.0
        or f(row.get("forecasting_relevance_score", 0.0), 0.0) < -0.01
    ):
        return "likely_artifact"
    if (
        f(row.get("forecasting_relevance_score", 0.0), 0.0) >= 0.01
        and f(row.get("replication_min", 0.0), 0.0) < 0.50
    ):
        return "useful_forecasting_feature_only"
    if (
        f(row.get("support", 0.0), 0.0) < 250
        or f(row.get("replication_min", 0.0), 0.0) < 0.35
        or f(row.get("compression_control_survival", 0.0), 0.0) < 0.10
    ):
        return "needs_more_empirical_support"
    return "reject"


def write_report(
    triage: pd.DataFrame,
    clusters: pd.DataFrame,
    stress: pd.DataFrame,
    forecast: pd.DataFrame,
    readiness: pd.DataFrame,
    decision: str,
) -> None:
    def count(lbl: str) -> int:
        if readiness.empty:
            return 0
        return int((readiness["formalization_readiness"].astype(str) == lbl).sum())

    lines = [
        "# EML Candidate Law Triage Report",
        "",
        "## Goal",
        "Take provisional rewrite-law candidates and identify which survive enough replication, controls, stress tests, and forecasting contribution checks to justify deeper validation or formalization attempts.",
        "",
        "## Triage summary",
        f"- provisional candidates considered: {len(triage)}",
        f"- redundancy clusters: {int(clusters['cluster_id'].nunique()) if not clusters.empty else 0}",
        f"- representatives stress-tested: {int(stress['law_id'].nunique()) if not stress.empty else 0}",
        "",
        "## Formalization readiness counts",
        f"- ready_for_formalization_attempt: {count('ready_for_formalization_attempt')}",
        f"- needs_more_empirical_support: {count('needs_more_empirical_support')}",
        f"- useful_forecasting_feature_only: {count('useful_forecasting_feature_only')}",
        f"- likely_artifact: {count('likely_artifact')}",
        f"- reject: {count('reject')}",
        "",
        "## Top serious candidates",
    ]
    serious = readiness[readiness["formalization_readiness"] == "ready_for_formalization_attempt"].copy()
    if serious.empty:
        lines.append("- None passed the current formalization gate.")
    else:
        for _, r in serious.sort_values("serious_score", ascending=False).head(10).iterrows():
            lines.append(
                f"- `{r.get('law_id','')}`: serious_score={f(r.get('serious_score',0.0)):.3f}, support={int(f(r.get('support',0),0))}, replication_min={f(r.get('replication_min',0.0)):.3f}, control_survival={f(r.get('compression_control_survival',0.0)):.3f}"
            )
    lines.extend(
        [
            "",
            "## Forecasting contribution notes",
            "- Contributions are measured as delta over baseline for basin macro-F1, true_H-vs-failed_H AUC, lookahead top-1 true_H ranking, terminal explanation precision, and calibration.",
            f"- candidates with positive aggregate forecasting relevance: {int((forecast['forecasting_relevance_score'] > 0).sum()) if not forecast.empty else 0}",
            "",
            "## Required conclusion",
            f"- {decision}",
            "",
            "## Safe target claim",
            "Candidate law triage tests whether provisional rewrite regularities survive enough replication, controls, and forecasting contribution checks to justify formalization attempts.",
            "",
            "## Caveat",
            "- These are empirical candidates, not proven laws.",
            "- No Lean core or theorem-stack changes were made.",
        ]
    )
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def write_serious_md(readiness: pd.DataFrame) -> None:
    lines = [
        "# EML Serious Candidate Rewrite Laws",
        "",
        "Serious candidates are empirical regularities that currently pass a stricter triage gate for deeper validation or formalization attempts.",
        "",
    ]
    serious = readiness[readiness["formalization_readiness"] == "ready_for_formalization_attempt"].copy()
    if serious.empty:
        lines.extend(
            [
                "- No candidate currently meets the formalization-ready gate.",
                "- Keep the current shortlist as empirical law features requiring more validation.",
            ]
        )
    else:
        for _, r in serious.sort_values("serious_score", ascending=False).iterrows():
            lines.append(f"## {r.get('law_id','')}")
            lines.append(f"- family: {r.get('law_family','')}")
            lines.append(f"- quantity: {r.get('quantity','')}")
            lines.append(f"- direction: {r.get('direction','')}")
            lines.append(f"- support: {int(f(r.get('support',0),0))}")
            lines.append(f"- replication_min: {f(r.get('replication_min',0.0)):.3f}")
            lines.append(f"- shuffle_zscore: {f(r.get('shuffle_zscore',0.0)):.3f}")
            lines.append(f"- compression_control_survival: {f(r.get('compression_control_survival',0.0)):.3f}")
            lines.append(f"- forecasting_relevance_score: {f(r.get('forecasting_relevance_score',0.0)):.3f}")
            lines.append("")
    lines.extend(
        [
            "## Caveat",
            "- Do not call these proven rewrite laws.",
            "- Treat them as serious candidates for deeper empirical/formal follow-up.",
        ]
    )
    OUT_SERIOUS.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        IN_TOP,
        IN_MONO,
        IN_CONS,
        IN_COND,
        IN_PHASE,
        IN_BASIN,
        IN_MOVE,
        IN_REPL,
        IN_SHUF,
        IN_COMP,
        IN_CANDIDATE_MD,
        IN_TRAJ,
        IN_FORK,
        IN_GATE,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    top = read_csv(IN_TOP)
    repl = read_csv(IN_REPL)
    shuf = read_csv(IN_SHUF)
    comp = read_csv(IN_COMP)
    traj = read_csv(IN_TRAJ)
    fork = read_csv(IN_FORK)
    gate = read_csv(IN_GATE)
    candidate_md_text = IN_CANDIDATE_MD.read_text(encoding="utf-8")

    provisional = top[top["classification"].astype(str) == "provisional_candidate_law"].copy()
    triage = triage_rank_table(provisional, repl, shuf, comp, candidate_md_text, traj)
    write_csv(OUT_TRIAGE, triage)

    clusters, reps = build_redundancy_clusters(triage)
    write_csv(OUT_CLUSTERS, clusters)

    top_k = min(15, len(reps))
    top_reps = reps.sort_values(["triage_score", "support"], ascending=[False, False]).head(top_k).copy()

    # Stress tests for top representatives.
    stress_rows = []
    for _, r in top_reps.iterrows():
        stress_rows.append(stress_test_candidate(r, traj, fork))
    stress = pd.concat(stress_rows, ignore_index=True) if stress_rows else pd.DataFrame()
    write_csv(OUT_STRESS, stress)

    # Forecasting contribution test.
    forecast_rows = []
    for _, r in top_reps.iterrows():
        basin = eval_basin_contribution(traj, r)
        hvf = eval_true_vs_failed_contribution(traj, r)
        rank = eval_move_ranking_contribution(fork, r)
        term = eval_terminal_gate_contribution(gate, r)
        cal_gain_sum = (
            f(basin.get("calibration_delta", 0.0), 0.0)
            + f(hvf.get("calibration_delta", 0.0), 0.0)
            + f(rank.get("calibration_delta", 0.0), 0.0)
            + f(term.get("calibration_delta", 0.0), 0.0)
        )
        m = {
            "law_id": r.get("law_id", ""),
            "law_family": r.get("law_family", ""),
            "basin_macro_f1_delta": basin.get("macro_f1_delta", float("nan")),
            "basin_calibration_delta": basin.get("calibration_delta", float("nan")),
            "true_vs_failed_auc_delta": hvf.get("auc_delta", float("nan")),
            "true_vs_failed_macro_f1_delta": hvf.get("macro_f1_delta", float("nan")),
            "true_vs_failed_calibration_delta": hvf.get("calibration_delta", float("nan")),
            "lookahead_top1_true_h_delta": rank.get("top1_true_h_delta", float("nan")),
            "lookahead_calibration_delta": rank.get("calibration_delta", float("nan")),
            "terminal_precision_delta": term.get("terminal_precision_delta", float("nan")),
            "terminal_auc_delta": term.get("auc_delta", float("nan")),
            "terminal_calibration_delta": term.get("calibration_delta", float("nan")),
            "calibration_gain_sum": cal_gain_sum,
        }
        m["forecasting_relevance_score"] = forecasting_relevance_score(m)
        forecast_rows.append(m)
    forecast = pd.DataFrame(forecast_rows).sort_values("forecasting_relevance_score", ascending=False) if forecast_rows else pd.DataFrame()
    write_csv(OUT_FORECAST, forecast)

    # Formalization readiness.
    readiness = top_reps.merge(forecast[["law_id", "forecasting_relevance_score"]] if not forecast.empty else pd.DataFrame(columns=["law_id", "forecasting_relevance_score"]), on="law_id", how="left")
    readiness["forecasting_relevance_score"] = pd.to_numeric(readiness.get("forecasting_relevance_score", 0.0), errors="coerce").fillna(0.0)
    readiness["law_family_group"] = readiness["law_family"].astype(str).map(standardize_family)
    readiness["formalization_readiness"] = readiness.apply(readiness_label, axis=1)
    readiness["serious_score"] = (
        0.35 * pd.to_numeric(readiness["triage_score"], errors="coerce").fillna(0.0)
        + 0.25 * pd.to_numeric(readiness["forecasting_relevance_score"], errors="coerce").fillna(0.0)
        + 0.15 * pd.to_numeric(readiness.get("replication_min", 0.0), errors="coerce").fillna(0.0)
        + 0.15 * pd.to_numeric(readiness.get("compression_control_survival", 0.0), errors="coerce").fillna(0.0)
        + 0.10 * pd.to_numeric(readiness.get("simplicity_score", 0.0), errors="coerce").fillna(0.0)
    )
    readiness = readiness.sort_values(["serious_score", "triage_score"], ascending=[False, False]).reset_index(drop=True)
    write_csv(OUT_READINESS, readiness)

    ready_n = int((readiness["formalization_readiness"].astype(str) == "ready_for_formalization_attempt").sum()) if not readiness.empty else 0
    useful_n = int((readiness["formalization_readiness"].astype(str) == "useful_forecasting_feature_only").sum()) if not readiness.empty else 0
    support_n = int((readiness["formalization_readiness"].astype(str) == "needs_more_empirical_support").sum()) if not readiness.empty else 0
    artifact_n = int((readiness["formalization_readiness"].astype(str) == "likely_artifact").sum()) if not readiness.empty else 0

    if ready_n >= 1:
        decision = "A. at least one serious candidate law ready for formalization attempt"
    elif useful_n >= 2:
        decision = "B. several useful empirical law features, but none ready for formalization"
    elif artifact_n >= max(1, int(0.5 * len(readiness))):
        decision = "C. mostly artifacts / weak patterns"
    else:
        decision = "D. inconclusive"

    write_report(triage, clusters, stress, forecast, readiness, decision)
    write_serious_md(readiness)

    results = {
        "counts": {
            "provisional_candidates_input": int(len(provisional)),
            "provisional_after_triage_table": int(len(triage)),
            "redundancy_clusters": int(clusters["cluster_id"].nunique()) if not clusters.empty else 0,
            "top_representatives_stress_tested": int(top_k),
            "forecast_contribution_tested": int(len(forecast)),
        },
        "formalization_readiness_counts": {
            "ready_for_formalization_attempt": ready_n,
            "needs_more_empirical_support": support_n,
            "useful_forecasting_feature_only": useful_n,
            "likely_artifact": artifact_n,
            "reject": int((readiness["formalization_readiness"].astype(str) == "reject").sum()) if not readiness.empty else 0,
        },
        "required_conclusion": decision,
        "safe_target_claim": "Candidate law triage tests whether provisional rewrite regularities survive enough replication, controls, and forecasting contribution checks to justify formalization attempts.",
        "top_serious_preview": readiness.head(10).to_dict(orient="records") if not readiness.empty else [],
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Wrote {OUT_TRIAGE}")
    print(f"Wrote {OUT_CLUSTERS}")
    print(f"Wrote {OUT_STRESS}")
    print(f"Wrote {OUT_FORECAST}")
    print(f"Wrote {OUT_READINESS}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Wrote {OUT_SERIOUS}")
    print(f"Required conclusion: {decision}")


if __name__ == "__main__":
    main()

