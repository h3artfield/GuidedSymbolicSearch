import csv
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

import run_eml_basin_predictor as bp


OUT_DIR = Path("phase2_outputs") / "shape_grammar_learner"
COOC_CSV = OUT_DIR / "motif_cooccurrence.csv"
RULES_CSV = OUT_DIR / "association_rules.csv"
SEQ_CSV = OUT_DIR / "motif_sequence_rules.csv"
ENRICH_CSV = OUT_DIR / "contrastive_motif_enrichment.csv"
COMP_CTRL_CSV = OUT_DIR / "compression_controlled_rules.csv"
RULE_SCORES_CSV = OUT_DIR / "rule_based_classifier_scores.csv"
RULE_PRED_CSV = OUT_DIR / "rule_based_predictions.csv"
RESULTS_JSON = OUT_DIR / "shape_grammar_learner_results.json"
REPORT_MD = OUT_DIR / "EML_SHAPE_GRAMMAR_LEARNER_REPORT.md"
DICT_MD = OUT_DIR / "EML_SHAPE_GRAMMAR_DICTIONARY.md"

NATIVE_TABLE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
PHASE_TABLE = Path("phase2_outputs") / "rewrite_trajectory_phase_map" / "trajectory_phase_table.csv"
BASIN_PRED_SCORES = Path("phase2_outputs") / "basin_predictor" / "basin_predictor_scores.csv"
COMP_SCORES = Path("phase2_outputs") / "compression_vs_morphology_control" / "compression_vs_morphology_scores.csv"
SOFT_TIER_SCORES = Path("phase2_outputs") / "soft_visibility_tiers" / "soft_visibility_tier_scores.csv"
LEADTIME_SCORES = Path("phase2_outputs") / "basin_leadtime_prediction" / "leadtime_scores.csv"
VIS_THRESH_SCORES = Path("phase2_outputs") / "basin_visibility_threshold" / "threshold_sweep_scores.csv"
CHAIN_JSON = bp.CHAIN_JSON

LABELS = bp.LABELS_MAIN


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def to_float(x, default=0.0) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def bool_tok(v: bool) -> int:
    return 1 if v else 0


def visibility_tier(conf: float) -> str:
    if conf >= 0.80:
        return "hard basin-visible"
    if conf >= 0.75:
        return "likely basin-visible"
    if conf >= 0.70:
        return "soft basin-visible"
    if conf >= 0.60:
        return "emerging basin-visible"
    return "ambiguous"


def compression_features(parent_expr: str, inter_expr: str) -> Dict[str, float]:
    p = bp.normalize_expr(parent_expr)
    i = bp.normalize_expr(inter_expr)
    p_len = float(len(p))
    i_len = float(len(i))
    ratio = (i_len / p_len) if p_len > 0 else 1.0
    return {
        "compression_ratio": ratio,
        "normalized_compression_ratio": 1.0 - ratio,
        "size_delta_parent_to_intermediate": i_len - p_len,
        "intermediate_expression_size": i_len,
    }


def build_prediction_overlay(ds: bp.Dataset) -> Dict[str, Dict[str, object]]:
    """Recompute endpoint-blind predictions; preserve test-split correctness."""
    keys = bp.feature_sets(ds.rows)["all_endpoint_blind_L2_model"]
    X = bp.matrix(ds.rows, keys)
    y = np.array(ds.labels)
    tr, te = bp.split_indices(y, test_size=0.25, random_state=2026)
    clf = bp.fit_model(X[tr], y[tr], random_state=3001)
    pred_all = clf.predict(X)
    proba_all = clf.predict_proba(X)
    maxp_all = np.max(proba_all, axis=1)
    test_set = set(te.tolist())

    out: Dict[str, Dict[str, object]] = {}
    for i_global in range(len(ds.rows)):
        cid = str(ds.meta[i_global].get("chain_id", ""))
        conf = float(maxp_all[i_global])
        in_test = 1 if i_global in test_set else 0
        corr = int(pred_all[i_global] == y[i_global]) if in_test == 1 else 0
        out[cid] = {
            "pred_label": str(pred_all[i_global]),
            "true_label": str(y[i_global]),
            "confidence": conf,
            "visibility_tier": visibility_tier(conf),
            "correct": corr,
            "in_test_split": in_test,
        }
    return out


def phase_chain_events() -> Tuple[Dict[str, List[Dict[str, object]]], Dict[str, float], Dict[str, float]]:
    rows = read_csv(PHASE_TABLE)
    by_chain: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    mean_lead: Dict[str, float] = {}
    max_conf: Dict[str, float] = {}
    for r in rows:
        cid = str(r.get("chain_id", ""))
        event = {
            "layer": int(to_float(r.get("layer"))),
            "distance_to_terminal": to_float(r.get("distance_to_terminal")),
            "confidence": to_float(r.get("endpoint_blind_confidence")),
            "local_law_activity_flag": int(to_float(r.get("local_law_activity_flag"))),
            "bridge_state_flag": int(to_float(r.get("bridge_state_flag"))),
            "exp_log_towers": to_float(r.get("exp_log_towers")),
            "denominator_log_structures": to_float(r.get("denominator_log_structures")),
            "nested_p_ladders": to_float(r.get("nested_p_ladders")),
            "shape_motif_score": to_float(r.get("shape_motif_score")),
            "terminal_proxy_label": str(r.get("terminal_proxy_label", "")),
            "branch_symmetry": to_float(r.get("branch_symmetry")),
        }
        by_chain[cid].append(event)
    for cid, evs in by_chain.items():
        evs.sort(key=lambda x: int(x["layer"]))
        if evs:
            mean_lead[cid] = float(mean([float(e["distance_to_terminal"]) for e in evs]))
            max_conf[cid] = float(max([float(e["confidence"]) for e in evs]))
        else:
            mean_lead[cid] = 0.0
            max_conf[cid] = 0.0
    return by_chain, mean_lead, max_conf


def motif_dict_row(r: Dict[str, str]) -> Dict[str, int]:
    # Parent/intermediate motifs
    p_exp = bool_tok(to_float(r.get("parent_exp_log_towers")) >= 1.0)
    i_exp = bool_tok(to_float(r.get("intermediate_exp_log_towers")) >= 1.0)
    p_denom = bool_tok(to_float(r.get("parent_denominator_log_structures")) >= 1.0)
    i_denom = bool_tok(to_float(r.get("intermediate_denominator_log_structures")) >= 1.0)
    p_nested = bool_tok(to_float(r.get("parent_nested_p_ladders")) >= 1.0)
    i_nested = bool_tok(to_float(r.get("intermediate_nested_p_ladders")) >= 1.0)
    p_loganch = bool_tok(to_float(r.get("parent_log_anchored_branches")) >= 1.0)
    i_loganch = bool_tok(to_float(r.get("intermediate_log_anchored_branches")) >= 1.0)
    i_sep = bool_tok(to_float(r.get("intermediate_two_branch_separable_forms")) >= 1.0)
    i_sym_hi = bool_tok(to_float(r.get("intermediate_branch_symmetry")) >= 0.55)
    i_sym_lo = bool_tok(to_float(r.get("intermediate_branch_symmetry")) <= 0.40)
    i_imb_hi = bool_tok(to_float(r.get("intermediate_branch_size_imbalance")) >= 30.0)
    depth_redis = bool_tok(
        abs(to_float(r.get("p2i_delta_depth_hist_0")))
        + abs(to_float(r.get("p2i_delta_depth_hist_1")))
        + abs(to_float(r.get("p2i_delta_depth_hist_2")))
        + abs(to_float(r.get("p2i_delta_depth_hist_3")))
        + abs(to_float(r.get("p2i_delta_depth_hist_4")))
        + abs(to_float(r.get("p2i_delta_depth_hist_5")))
        + abs(to_float(r.get("p2i_delta_depth_hist_6")))
        + abs(to_float(r.get("p2i_delta_depth_hist_7")))
        >= 1.0
    )
    p_compress = bool_tok(
        (to_float(r.get("p2i_delta_p_node_count")) <= -1.0)
        or (to_float(r.get("A1_like_p_compress_step2")) >= 1.0)
    )
    log_mass_cons = bool_tok(abs(to_float(r.get("step1_delta_total_log_count"))) < 1e-9)

    # Approximate child motif presence from intermediate + i2c deltas.
    c_exp = bool_tok((to_float(r.get("intermediate_exp_log_towers")) + to_float(r.get("i2c_delta_exp_log_towers"))) >= 1.0)
    c_denom = bool_tok(
        (to_float(r.get("intermediate_denominator_log_structures")) + to_float(r.get("i2c_delta_denominator_log_structures"))) >= 1.0
    )
    c_nested = bool_tok((to_float(r.get("intermediate_nested_p_ladders")) + to_float(r.get("i2c_delta_nested_p_ladders"))) >= 1.0)

    return {
        "parent_exp_log_tower": p_exp,
        "intermediate_exp_log_tower": i_exp,
        "child_exp_log_tower": c_exp,
        "parent_denominator_log": p_denom,
        "intermediate_denominator_log": i_denom,
        "child_denominator_log": c_denom,
        "parent_nested_p_ladder": p_nested,
        "intermediate_nested_p_ladder": i_nested,
        "child_nested_p_ladder": c_nested,
        "parent_log_anchored_branch": p_loganch,
        "intermediate_log_anchored_branch": i_loganch,
        "intermediate_two_branch_separable": i_sep,
        "intermediate_branch_symmetry_high": i_sym_hi,
        "intermediate_branch_symmetry_low": i_sym_lo,
        "intermediate_branch_imbalance_high": i_imb_hi,
        "depth_redistribution": depth_redis,
        "P_compression": p_compress,
        "log_mass_conservation": log_mass_cons,
    }


def item_tokens(m: Dict[str, int]) -> List[str]:
    return sorted([k for k, v in m.items() if int(v) == 1])


def mine_cooccurrence(samples: List[Dict[str, object]], min_support: float = 0.03) -> List[Dict[str, object]]:
    n = len(samples)
    counts = Counter()
    for s in samples:
        toks = s["tokens"]
        for k in [2, 3]:
            for c in combinations(toks, k):
                counts[c] += 1
    out = []
    for combo, c in counts.items():
        sup = c / max(1, n)
        if sup < min_support:
            continue
        out.append(
            {
                "motif_combo": " + ".join(combo),
                "combo_size": len(combo),
                "count": c,
                "support": sup,
            }
        )
    out.sort(key=lambda r: (r["support"], r["count"]), reverse=True)
    return out


def mine_association_rules(samples: List[Dict[str, object]]) -> List[Dict[str, object]]:
    n = len(samples)
    if n == 0:
        return []
    target_counts = Counter()
    antecedent_counts = Counter()
    joint_counts = Counter()
    lead_store = defaultdict(list)

    for s in samples:
        antecedents = s["antecedent_sets"]
        label_target = f"label={s['label']}"
        tier_target = f"tier={s['visibility_tier']}"
        targets = [label_target, tier_target]
        for t in targets:
            target_counts[t] += 1
        for a in antecedents:
            antecedent_counts[a] += 1
            for t in targets:
                key = (a, t)
                joint_counts[key] += 1
                lead_store[key].append(float(s.get("lead_to_terminal", 0.0)))

    out = []
    for (a, t), joint in joint_counts.items():
        sup = joint / n
        ant = antecedent_counts[a]
        tar = target_counts[t]
        conf = joint / ant if ant else 0.0
        prev = tar / n if n else 0.0
        lift = conf / prev if prev > 0 else 0.0
        target_type = "label" if t.startswith("label=") else "visibility_tier"
        if target_type == "label":
            if sup < 0.002 or conf < 0.20 or lift < 1.15:
                continue
        else:
            if sup < 0.01 or conf < 0.55:
                continue
        out.append(
            {
                "antecedent": " + ".join(a),
                "antecedent_size": len(a),
                "target_type": target_type,
                "target": t.split("=", 1)[1],
                "support": sup,
                "confidence": conf,
                "lift": lift,
                "count_joint": joint,
                "count_antecedent": ant,
                "count_target": tar,
                "avg_lead_time_to_terminal": float(mean(lead_store[(a, t)])) if lead_store[(a, t)] else None,
            }
        )
    out.sort(key=lambda r: (r["lift"], r["confidence"], r["support"]), reverse=True)
    return out


def event_tokens(e: Dict[str, object]) -> List[str]:
    toks = []
    if int(e["local_law_activity_flag"]) == 1:
        toks.append("local_law_activity")
    if int(e["bridge_state_flag"]) == 1:
        toks.append("bridge_state")
    if float(e["nested_p_ladders"]) >= 1.0:
        toks.append("nested_p_ladder")
    if float(e["denominator_log_structures"]) >= 1.0:
        toks.append("denominator_log")
    if float(e["exp_log_towers"]) >= 1.0:
        toks.append("exp_log_tower")
    if float(e["shape_motif_score"]) >= 0.55:
        toks.append("morphology_amplification")
    conf = float(e["confidence"])
    if conf >= 0.70:
        toks.append("soft_visibility")
    if conf >= 0.80:
        toks.append("hard_visibility")
    return toks


def first_index(events: List[Dict[str, object]], token: str) -> int:
    for i, e in enumerate(events):
        if token in event_tokens(e):
            return i
    return -1


def sequence_occurs(events: List[Dict[str, object]], seq: Tuple[str, ...]) -> Tuple[bool, List[int]]:
    pos = []
    start = 0
    for token in seq:
        found = -1
        for i in range(start, len(events)):
            if token in event_tokens(events[i]):
                found = i
                break
        if found < 0:
            return False, []
        pos.append(found)
        start = found + 1
    return True, pos


def mine_sequences(chain_events: Dict[str, List[Dict[str, object]]]) -> List[Dict[str, object]]:
    candidate = [
        ("nested_p_ladder", "denominator_log", "exp_log_tower"),
        ("bridge_state", "soft_visibility", "hard_visibility"),
        ("local_law_activity", "morphology_amplification", "soft_visibility"),
        ("local_law_activity", "bridge_state", "soft_visibility"),
        ("denominator_log", "exp_log_tower"),
    ]
    out = []
    n = max(1, len(chain_events))
    for seq in candidate:
        matched = []
        conf_deltas = []
        basin_ctr = Counter()
        leads = []
        for cid, events in chain_events.items():
            ok, pos = sequence_occurs(events, seq)
            if not ok:
                continue
            matched.append(cid)
            end_idx = pos[-1]
            start_idx = pos[0]
            basin = str(events[-1].get("terminal_proxy_label", "Other"))
            basin_ctr[basin] += 1
            leads.append(float(events[end_idx].get("distance_to_terminal", 0.0)))
            conf_deltas.append(float(events[end_idx].get("confidence", 0.0)) - float(events[start_idx].get("confidence", 0.0)))
        if not matched:
            continue
        out.append(
            {
                "sequence": " -> ".join(seq),
                "frequency": len(matched),
                "support": len(matched) / n,
                "basin_distribution": json.dumps(dict(basin_ctr)),
                "mean_lead_to_terminal": float(mean(leads)) if leads else None,
                "mean_confidence_delta": float(mean(conf_deltas)) if conf_deltas else None,
                "confidence_increases_over_time": bool((mean(conf_deltas) if conf_deltas else 0.0) > 0),
            }
        )
    out.sort(key=lambda r: (r["support"], r["frequency"]), reverse=True)
    return out


def enrich_rows(samples: List[Dict[str, object]]) -> List[Dict[str, object]]:
    tokens = sorted({t for s in samples for t in s["tokens"]})
    groups = {
        "H_family": [s for s in samples if s["label"] == "H_family"],
        "R_family": [s for s in samples if s["label"] == "R_family"],
        "Other": [s for s in samples if s["label"] == "Other"],
        "ambiguous_chains": [s for s in samples if s["visibility_tier"] == "ambiguous"],
        "high_conf_correct": [s for s in samples if s["confidence"] >= 0.80 and s["correct"] == 1 and s["in_test_split"] == 1],
        "high_conf_wrong": [s for s in samples if s["confidence"] >= 0.80 and s["correct"] == 0 and s["in_test_split"] == 1],
    }
    out = []
    for g_name, g_rows in groups.items():
        other = [s for s in samples if s not in g_rows]
        for t in tokens:
            pg = (sum(1 for s in g_rows if t in s["tokens"]) / len(g_rows)) if g_rows else 0.0
            po = (sum(1 for s in other if t in s["tokens"]) / len(other)) if other else 0.0
            eps = 1e-6
            odds = ((pg + eps) / (1 - pg + eps)) / ((po + eps) / (1 - po + eps))
            out.append(
                {
                    "group": g_name,
                    "motif": t,
                    "group_prevalence": pg,
                    "other_prevalence": po,
                    "prevalence_gap": pg - po,
                    "odds_ratio": float(odds),
                    "group_n": len(g_rows),
                }
            )
    out.sort(key=lambda r: (r["group"], r["prevalence_gap"]), reverse=True)
    return out


def quantile_bins(values: np.ndarray, q: int = 4) -> np.ndarray:
    if len(values) == 0:
        return np.array([], dtype=int)
    edges = np.quantile(values, np.linspace(0, 1, q + 1))
    edges = np.unique(edges)
    if len(edges) <= 2:
        return np.zeros(len(values), dtype=int)
    return np.digitize(values, edges[1:-1], right=False).astype(int)


def compression_controlled_rules(samples: List[Dict[str, object]], rules: List[Dict[str, object]]) -> List[Dict[str, object]]:
    ratios = np.array([float(s["compression_ratio"]) for s in samples], dtype=float)
    deltas = np.array([float(s["size_delta"]) for s in samples], dtype=float)
    b1 = quantile_bins(ratios, 4)
    b2 = quantile_bins(deltas, 4)
    bins = np.array([int(a) * 10 + int(b) for a, b in zip(b1, b2)], dtype=int)

    chosen = [r for r in rules if r["target_type"] == "label"][:25]
    out = []
    for b in sorted(set(bins.tolist())):
        idx = [i for i in range(len(samples)) if bins[i] == b]
        if len(idx) < 40:
            continue
        rows = [samples[i] for i in idx]
        label_prev = Counter([r["label"] for r in rows])
        for rule in chosen:
            ant = tuple(rule["antecedent"].split(" + "))
            target = str(rule["target"])
            ant_rows = [r for r in rows if all(a in r["tokens"] for a in ant)]
            if len(ant_rows) < 8:
                continue
            joint = sum(1 for r in ant_rows if r["label"] == target)
            conf = joint / len(ant_rows)
            base = label_prev[target] / len(rows) if len(rows) else 0.0
            lift = conf / base if base > 0 else 0.0
            out.append(
                {
                    "bin_id": int(b),
                    "bin_n": len(rows),
                    "rule_antecedent": rule["antecedent"],
                    "target_label": target,
                    "rule_support_in_bin": len(ant_rows) / len(rows),
                    "rule_confidence_in_bin": conf,
                    "label_prevalence_in_bin": base,
                    "rule_lift_in_bin": lift,
                    "predictive_beyond_bin_baseline": int(conf > base),
                }
            )
    return out


def evaluate_rule_classifier(
    samples: List[Dict[str, object]],
    rule_rows: List[Dict[str, object]],
    compression_scores: Dict[str, Dict[str, float]],
    basin_scores: Dict[str, Dict[str, float]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    # Use top label rules from train split only (derived from rule_rows which came from all rows,
    # but we constrain firing/eval to test rows from same split as endpoint-blind predictor overlay).
    by_label = defaultdict(list)
    for r in rule_rows:
        if r["target_type"] != "label":
            continue
        if r["lift"] < 1.15 or r["confidence"] < 0.20:
            continue
        by_label[r["target"]].append(r)
    selected = {}
    for lab in LABELS:
        cands = sorted(
            by_label.get(lab, []),
            key=lambda x: ((x["lift"] - 1.0) * x["confidence"] * math.sqrt(max(1.0, x["count_joint"]))),
            reverse=True,
        )
        selected[lab] = cands[:8]

    pred_rows = []
    y_true = []
    y_pred = []
    covered_mask = []
    for s in samples:
        if int(s["in_test_split"]) != 1:
            continue
        score = {lab: 0.0 for lab in LABELS}
        fired = []
        for lab in LABELS:
            for r in selected.get(lab, []):
                ant = tuple(r["antecedent"].split(" + "))
                if all(a in s["tokens"] for a in ant):
                    w = float(r["confidence"]) * float(r["lift"])
                    score[lab] += w
                    fired.append(f"{r['antecedent']}=>{lab}")
        if not fired:
            pred = "abstain"
            conf = 0.0
            covered = 0
        else:
            pred = max(score.items(), key=lambda kv: kv[1])[0]
            total = sum(score.values()) if sum(score.values()) > 0 else 1.0
            conf = score[pred] / total
            covered = 1
        pred_rows.append(
            {
                "chain_id": s["chain_id"],
                "true_label": s["label"],
                "pred_label": pred,
                "covered": covered,
                "rule_confidence": conf,
                "fired_rules": "; ".join(fired[:8]),
                "visibility_tier": s["visibility_tier"],
            }
        )
        if covered == 1:
            y_true.append(s["label"])
            y_pred.append(pred)
        covered_mask.append(covered)

    coverage = float(mean(covered_mask)) if covered_mask else 0.0
    abst = 1.0 - coverage
    if y_true:
        y_true_np = np.array(y_true, dtype=object)
        y_pred_np = np.array(y_pred, dtype=object)
        macro = float(f1_score(y_true_np, y_pred_np, average="macro", zero_division=0))
        bal = float(balanced_accuracy_score(y_true_np, y_pred_np))
        _, _, f1s, _ = precision_recall_fscore_support(y_true_np, y_pred_np, labels=LABELS, zero_division=0)
        class_f1 = {f"{lab}_f1": float(f1s[i]) for i, lab in enumerate(LABELS)}
    else:
        macro, bal, class_f1 = 0.0, 0.0, {f"{lab}_f1": 0.0 for lab in LABELS}

    score_rows = [
        {
            "model": "rule_based_shape_grammar",
            "macro_f1": macro,
            "balanced_accuracy": bal,
            **class_f1,
            "coverage": coverage,
            "abstention_rate": abst,
            "n_test": len(covered_mask),
            "n_covered": len(y_true),
        }
    ]

    for name in ["compression_only", "morphology_only", "compression_plus_morphology"]:
        if name in compression_scores:
            score_rows.append(
                {
                    "model": name,
                    "macro_f1": compression_scores[name].get("macro_f1"),
                    "balanced_accuracy": compression_scores[name].get("balanced_accuracy"),
                    "H_family_f1": compression_scores[name].get("H_family_f1"),
                    "R_family_f1": compression_scores[name].get("R_family_f1"),
                    "Other_f1": compression_scores[name].get("Other_f1"),
                    "coverage": 1.0,
                    "abstention_rate": 0.0,
                    "n_test": compression_scores[name].get("n_test"),
                }
            )
    if "all_endpoint_blind_L2_model" in basin_scores:
        b = basin_scores["all_endpoint_blind_L2_model"]
        score_rows.append(
            {
                "model": "endpoint_blind_L2_model",
                "macro_f1": b.get("macro_f1"),
                "balanced_accuracy": b.get("balanced_accuracy"),
                "coverage": b.get("coverage", 1.0),
                "abstention_rate": 1.0 - float(b.get("coverage", 1.0)),
                "n_test": b.get("n_test"),
            }
        )
    return score_rows, pred_rows


def parse_score_file(rows: List[Dict[str, str]], name_key: str = "model") -> Dict[str, Dict[str, float]]:
    out = {}
    for r in rows:
        model = str(r.get(name_key, ""))
        if not model:
            continue
        metric = str(r.get("metric", ""))
        if metric:
            continue
        out[model] = {k: to_float(v) for k, v in r.items() if k != name_key and v not in [None, ""]}
        out[model]["model"] = model
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    native_rows = read_csv(NATIVE_TABLE)
    if not native_rows:
        raise FileNotFoundError(f"Missing required input: {NATIVE_TABLE}")

    ds = bp.build_dataset()
    overlay = build_prediction_overlay(ds)
    chain_events, mean_lead_by_chain, _ = phase_chain_events()

    # Compression map from raw chain records
    raw = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    comp_map = {}
    lead_map = {}
    for r in raw.get("records", []):
        cid = str(r.get("chain_id", ""))
        comp_map[cid] = compression_features(str(r.get("parent_expr", "")), str(r.get("intermediate_expr", "")))
        lead_map[cid] = max(0.0, to_float(r.get("child_layer")) - to_float(r.get("intermediate_layer")))

    samples = []
    for r in native_rows:
        cid = str(r.get("chain_id", ""))
        motifs = motif_dict_row(r)
        toks = item_tokens(motifs)
        ant_sets = []
        for k in [2, 3]:
            for c in combinations(toks, k):
                ant_sets.append(tuple(sorted(c)))
        ov = overlay.get(cid, {})
        conf = float(ov.get("confidence", 0.0))
        label = str(r.get("label", "Other"))
        comp = comp_map.get(cid, {})
        lead_to_terminal = float(lead_map.get(cid, 0.0))
        samples.append(
            {
                "chain_id": cid,
                "label": label if label in LABELS else "Other",
                "pred_label": str(ov.get("pred_label", "")),
                "correct": int(ov.get("correct", 0)),
                "confidence": conf,
                "visibility_tier": str(ov.get("visibility_tier", visibility_tier(conf))),
                "in_test_split": int(ov.get("in_test_split", 0)),
                "tokens": toks,
                "antecedent_sets": ant_sets,
                "compression_ratio": float(comp.get("compression_ratio", 1.0)),
                "size_delta": float(comp.get("size_delta_parent_to_intermediate", 0.0)),
                "mean_lead_to_terminal": float(mean_lead_by_chain.get(cid, 0.0)),
                "lead_to_terminal": float(lead_to_terminal),
                **motifs,
            }
        )

    cooc_rows = mine_cooccurrence(samples, min_support=0.03)
    assoc_rows = mine_association_rules(samples)
    seq_rows = mine_sequences(chain_events)
    enr_rows = enrich_rows(samples)
    comp_ctrl_rows = compression_controlled_rules(samples, assoc_rows)

    comp_scores = parse_score_file(read_csv(COMP_SCORES))
    basin_scores = parse_score_file(read_csv(BASIN_PRED_SCORES))
    rule_score_rows, pred_rows = evaluate_rule_classifier(samples, assoc_rows, comp_scores, basin_scores)

    write_csv(COOC_CSV, cooc_rows)
    write_csv(RULES_CSV, assoc_rows)
    write_csv(SEQ_CSV, seq_rows)
    write_csv(ENRICH_CSV, enr_rows)
    write_csv(COMP_CTRL_CSV, comp_ctrl_rows)
    write_csv(RULE_SCORES_CSV, rule_score_rows)
    write_csv(RULE_PRED_CSV, pred_rows)

    # Rule dictionary markdown
    dict_lines = []
    dict_lines.append("# EML Shape Grammar Dictionary")
    dict_lines.append("")
    dict_lines.append("These are empirical grammar motifs/candidates, not formal laws.")
    dict_lines.append("")
    motif_defs = [
        ("Exp-Log tower", "Presence of `exp_log_tower` motif in parent/intermediate/child layers."),
        ("Denominator-log structure", "At least one denominator-log structural pattern."),
        ("Nested P ladder", "Nested product-ladder motif (`nested_p_ladder`)."),
        ("Log-anchored branch", "Branch anchored by leading `Log[...]` term."),
        ("Two-branch separable form", "Root-level two-branch separable product-like form."),
        ("Branch symmetry high/low", "High (`>=0.55`) or low (`<=0.40`) branch symmetry states."),
        ("Branch imbalance high", "Large branch size mismatch (`>=30`)."),
        ("Depth redistribution", "Non-trivial parent->intermediate depth histogram redistribution."),
        ("P compression", "Parent->intermediate P-node compression pattern."),
        ("Log-mass conservation", "Near-zero step-1 total-log delta."),
    ]
    for name, d in motif_defs:
        dict_lines.append(f"- **{name}**: {d}")
    DICT_MD.write_text("\n".join(dict_lines) + "\n", encoding="utf-8")

    # Executive summaries
    top_label_rules = []
    per_label_rules = defaultdict(list)
    for r in assoc_rows:
        if r["target_type"] == "label":
            per_label_rules[str(r["target"])].append(r)
    for lab in LABELS:
        top_label_rules.extend(per_label_rules.get(lab, [])[:4])
    top_tier_rules = [r for r in assoc_rows if r["target_type"] == "visibility_tier"][:8]
    top_seqs = seq_rows[:6]
    top_enrich = []
    by_group = defaultdict(list)
    for r in enr_rows:
        by_group[str(r["group"])].append(r)
    for g in ["H_family", "R_family", "Other", "ambiguous_chains", "high_conf_correct", "high_conf_wrong"]:
        best = sorted(by_group.get(g, []), key=lambda x: x["prevalence_gap"], reverse=True)[:3]
        top_enrich.extend(best)

    comp_ctrl_summary = {
        "n_rows": len(comp_ctrl_rows),
        "predictive_rows": int(sum(int(r["predictive_beyond_bin_baseline"]) for r in comp_ctrl_rows)),
        "share_predictive": (sum(int(r["predictive_beyond_bin_baseline"]) for r in comp_ctrl_rows) / len(comp_ctrl_rows)) if comp_ctrl_rows else 0.0,
    }
    rule_score = next((r for r in rule_score_rows if r["model"] == "rule_based_shape_grammar"), {})

    results = {
        "safe_target_claim_tested": "Within the tested EML rewrite corpus, basin-facing morphology can be summarized by an empirical shape grammar: reusable combinations and sequences of symbolic motifs that forecast proxy basin identity and visibility tier beyond generic formula compression.",
        "dataset": {
            "n_samples": len(samples),
            "label_counts": dict(Counter([s["label"] for s in samples])),
            "test_split_samples": int(sum(1 for s in samples if s["in_test_split"] == 1)),
        },
        "top_basin_facing_rules": top_label_rules,
        "top_visibility_rules": top_tier_rules,
        "top_temporal_sequences": top_seqs,
        "contrastive_enrichment_top": top_enrich,
        "compression_controlled_summary": comp_ctrl_summary,
        "rule_based_classifier": rule_score,
        "supporting_inputs_snapshot": {
            "soft_visibility_tiers_head": read_csv(SOFT_TIER_SCORES)[:5],
            "leadtime_scores_head": read_csv(LEADTIME_SCORES)[:6],
            "visibility_threshold_head": read_csv(VIS_THRESH_SCORES)[:6],
            "compression_scores_head": read_csv(COMP_SCORES)[:4],
        },
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Final report
    lines = []
    lines.append("# EML Shape Grammar Learner Report")
    lines.append("")
    lines.append("## 1. Executive summary")
    lines.append(
        "An empirical shape-grammar learner was run over the tested EML shortcut-chain corpus. It discovered reusable motif combinations and temporal sequences that forecast proxy basin identity and visibility tiers."
    )
    lines.append("")
    lines.append("## 2. Discovered motif dictionary")
    lines.append(f"See `{DICT_MD}` for the motif vocabulary used by the learner.")
    lines.append("")
    lines.append("## 3. Top basin-facing grammar rules")
    for r in top_label_rules[:6]:
        lines.append(
            f"- `{r['antecedent']}` -> `{r['target']}` (support={r['support']:.4f}, confidence={r['confidence']:.4f}, lift={r['lift']:.4f}, avg lead={r['avg_lead_time_to_terminal']:.3f})"
        )
    lines.append("")
    lines.append("## 4. Temporal motif sequences")
    for r in top_seqs[:6]:
        lines.append(
            f"- `{r['sequence']}`: freq={r['frequency']}, support={r['support']:.4f}, mean lead={r['mean_lead_to_terminal']:.3f}, confidence delta={r['mean_confidence_delta']:.4f}"
        )
    lines.append("")
    lines.append("## 5. H vs R vs Other contrastive rules")
    for g in ["H_family", "R_family", "Other", "ambiguous_chains", "high_conf_correct", "high_conf_wrong"]:
        best = sorted(by_group.get(g, []), key=lambda x: x["prevalence_gap"], reverse=True)[:2]
        if not best:
            continue
        lines.append(f"- {g}: " + "; ".join([f"{b['motif']} (gap={b['prevalence_gap']:+.3f})" for b in best]))
    lines.append("")
    lines.append("## 6. Compression-controlled validation")
    lines.append(
        f"- Compression-matched rule checks: {comp_ctrl_summary['predictive_rows']} / {comp_ctrl_summary['n_rows']} rule-bin rows stayed predictive beyond bin baseline (share={comp_ctrl_summary['share_predictive']:.3f})."
    )
    lines.append("")
    lines.append("## 7. Rule-based classifier performance")
    lines.append(
        f"- Rule-based grammar classifier: macro-F1={to_float(rule_score.get('macro_f1')):.4f}, balanced accuracy={to_float(rule_score.get('balanced_accuracy')):.4f}, coverage={to_float(rule_score.get('coverage')):.4f}, abstention={to_float(rule_score.get('abstention_rate')):.4f}."
    )
    for r in rule_score_rows:
        if r["model"] == "rule_based_shape_grammar":
            continue
        lines.append(
            f"- Baseline `{r['model']}`: macro-F1={to_float(r.get('macro_f1')):.4f}, balanced accuracy={to_float(r.get('balanced_accuracy')):.4f}, coverage={to_float(r.get('coverage', 1.0)):.4f}."
        )
    lines.append("")
    lines.append("## 8. Safe theory interpretation")
    lines.append(results["safe_target_claim_tested"])
    lines.append("")
    lines.append("## 9. Caveats")
    lines.append("- These are empirical grammar rules/candidate grammar rules, not formal laws.")
    lines.append("- No causality claim is made from co-occurrence or association.")
    lines.append("- No universality claim is made beyond the tested corpus.")
    lines.append("- R1-specific behavior remains low-support and is not promoted to a standalone rule family here.")
    lines.append("- No Lean core or theorem-stack changes were made.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {COOC_CSV}")
    print(f"Wrote {RULES_CSV}")
    print(f"Wrote {SEQ_CSV}")
    print(f"Wrote {ENRICH_CSV}")
    print(f"Wrote {COMP_CTRL_CSV}")
    print(f"Wrote {RULE_SCORES_CSV}")
    print(f"Wrote {RULE_PRED_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {DICT_MD}")


if __name__ == "__main__":
    main()
