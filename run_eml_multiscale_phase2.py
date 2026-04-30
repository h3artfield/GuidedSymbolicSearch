import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import ttest_1samp, ttest_rel
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.random_projection import GaussianRandomProjection


OUT_DIR = Path("phase2_outputs") / "multiscale_phase2"


# ----------------------------- expression engine -----------------------------
Expr = Tuple


def expr_to_str(expr: Expr) -> str:
    op = expr[0]
    if op == "Leaf":
        return expr[1]
    if op in {"E", "Log", "Sin"}:
        return f"{op}[{expr_to_str(expr[1])}]"
    if op in {"P", "Add", "Sub"}:
        return f"{op}[{expr_to_str(expr[1])},{expr_to_str(expr[2])}]"
    raise ValueError(f"Unknown op: {op}")


def random_plus_tree(rng: random.Random, leaves: List[str], max_depth: int = 4, stop_p: float = 0.35, d: int = 0) -> Expr:
    if d >= max_depth or rng.random() < stop_p:
        return ("Leaf", rng.choice(leaves))
    return ("P", random_plus_tree(rng, leaves, max_depth, stop_p, d + 1), random_plus_tree(rng, leaves, max_depth, stop_p, d + 1))


def get_subexpr(expr: Expr, path: Tuple[int, ...]) -> Expr:
    cur = expr
    for idx in path:
        cur = cur[idx]
    return cur


def replace_subexpr(expr: Expr, path: Tuple[int, ...], replacement: Expr) -> Expr:
    if not path:
        return replacement
    idx = path[0]
    if expr[0] in {"E", "Log", "Sin"}:
        child = replace_subexpr(expr[1], path[1:], replacement)
        return (expr[0], child)
    left = expr[1]
    right = expr[2]
    if idx == 1:
        left = replace_subexpr(left, path[1:], replacement)
    else:
        right = replace_subexpr(right, path[1:], replacement)
    return (expr[0], left, right)


def p_node_paths(expr: Expr, path: Tuple[int, ...] = ()) -> List[Tuple[int, ...]]:
    out = []
    op = expr[0]
    if op == "P":
        out.append(path)
    if op in {"E", "Log", "Sin"}:
        out.extend(p_node_paths(expr[1], path + (1,)))
    elif op in {"P", "Add", "Sub"}:
        out.extend(p_node_paths(expr[1], path + (1,)))
        out.extend(p_node_paths(expr[2], path + (2,)))
    return out


def apply_operator(op_name: str, x: Expr, y: Expr) -> Expr:
    if op_name == "ExpMinusLog":
        return ("Sub", ("E", x), ("Log", y))
    if op_name == "ExpPlusLog":
        return ("Add", ("E", x), ("Log", y))
    if op_name == "XMinusLog":
        return ("Sub", x, ("Log", y))
    if op_name == "SinMinusLog":
        return ("Sub", ("Sin", x), ("Log", y))
    if op_name == "ExpMinusY":
        return ("Sub", ("E", x), y)
    if op_name == "ExpMinusSin":
        return ("Sub", ("E", x), ("Sin", y))
    raise ValueError(f"Unknown operator {op_name}")


def rewrite_anywhere(expr: Expr, op_name: str) -> List[Expr]:
    rewritten = []
    for p in p_node_paths(expr):
        node = get_subexpr(expr, p)
        x, y = node[1], node[2]
        rep = apply_operator(op_name, x, y)
        rewritten.append(replace_subexpr(expr, p, rep))
    return rewritten


def gen_layers(seed: Expr, op_name: str, depth: int, max_states_per_layer: int, rng: random.Random) -> List[List[Expr]]:
    layers: List[List[Expr]] = [[seed]]
    for _ in range(depth):
        nxt = {}
        for s in layers[-1]:
            for r in rewrite_anywhere(s, op_name):
                nxt[expr_to_str(r)] = r
        states = list(nxt.values())
        if len(states) > max_states_per_layer:
            states = rng.sample(states, max_states_per_layer)
        layers.append(states)
    return layers


# ----------------------------- feature extraction ----------------------------
HEADS = ["P", "Add", "Sub", "E", "Log", "Sin", "Leaf"]


def walk(expr: Expr, depth: int = 0, sign: int = 1, parent: str = "ROOT", out=None):
    if out is None:
        out = {
            "node_count": 0,
            "leaf_count": 0,
            "internal_count": 0,
            "exp_count": 0,
            "log_pos": 0,
            "log_neg": 0,
            "sin_count": 0,
            "p_count": 0,
            "max_depth": 0,
            "depth_hist": Counter(),
            "head_hist": Counter(),
            "pair_hist": Counter(),
            "p_depth_hist": Counter(),
        }
    op = expr[0]
    out["node_count"] += 1
    out["max_depth"] = max(out["max_depth"], depth)
    out["depth_hist"][min(depth, 6)] += 1
    out["head_hist"][op] += 1
    out["pair_hist"][(parent, op)] += 1
    if op == "Leaf":
        out["leaf_count"] += 1
        return out
    out["internal_count"] += 1
    if op == "E":
        out["exp_count"] += 1
        walk(expr[1], depth + 1, sign, op, out)
        return out
    if op == "Log":
        if sign >= 0:
            out["log_pos"] += 1
        else:
            out["log_neg"] += 1
        walk(expr[1], depth + 1, sign, op, out)
        return out
    if op == "Sin":
        out["sin_count"] += 1
        walk(expr[1], depth + 1, sign, op, out)
        return out
    if op == "P":
        out["p_count"] += 1
        out["p_depth_hist"][min(depth, 6)] += 1
        walk(expr[1], depth + 1, sign, op, out)
        walk(expr[2], depth + 1, sign, op, out)
        return out
    if op == "Add":
        walk(expr[1], depth + 1, sign, op, out)
        walk(expr[2], depth + 1, sign, op, out)
        return out
    if op == "Sub":
        walk(expr[1], depth + 1, sign, op, out)
        walk(expr[2], depth + 1, -sign, op, out)
        return out
    return out


def expr_feature_dict(expr: Expr) -> Dict[str, float]:
    a = walk(expr)
    total_log = a["log_pos"] + a["log_neg"]
    d: Dict[str, float] = {
        "signed_log_imbalance": float(a["log_pos"] - a["log_neg"]),
        "exp_neg_log_mix": float(a["exp_count"] * a["log_neg"]) / max(1.0, float(a["node_count"])),
        "total_log_count": float(total_log),
        "neg_log_count": float(a["log_neg"]),
        "pos_log_count": float(a["log_pos"]),
        "exp_count": float(a["exp_count"]),
        "repeat_neg_log": float(1 if a["log_neg"] >= 2 else 0),
        "p_count": float(a["p_count"]),
        "tree_depth": float(a["max_depth"]),
        "leaf_count": float(a["leaf_count"]),
        "internal_count": float(a["internal_count"]),
        "sin_count": float(a["sin_count"]),
    }
    for i in range(7):
        d[f"depth_hist_{i}"] = float(a["depth_hist"].get(i, 0))
    for h in HEADS:
        d[f"head_hist_{h}"] = float(a["head_hist"].get(h, 0))
    for i in range(7):
        d[f"p_depth_hist_{i}"] = float(a["p_depth_hist"].get(i, 0))
    for p in ["ROOT", "P", "Add", "Sub", "E", "Log", "Sin"]:
        for c in ["P", "Add", "Sub", "E", "Log", "Sin"]:
            d[f"pair_{p}_{c}"] = float(a["pair_hist"].get((p, c), 0))
    return d


L0_KEYS = [
    "signed_log_imbalance",
    "exp_neg_log_mix",
    "total_log_count",
    "neg_log_count",
    "pos_log_count",
    "exp_count",
    "repeat_neg_log",
    "p_count",
    "tree_depth",
]
L1_KEYS = L0_KEYS + ["leaf_count", "internal_count", "sin_count"]
L2_KEYS = L1_KEYS + [f"depth_hist_{i}" for i in range(7)] + [f"head_hist_{h}" for h in HEADS]
L3_KEYS = L2_KEYS + [f"p_depth_hist_{i}" for i in range(7)] + [
    f"pair_{p}_{c}"
    for p in ["ROOT", "P", "Add", "Sub", "E", "Log", "Sin"]
    for c in ["P", "Add", "Sub", "E", "Log", "Sin"]
]


def aggregate_layer_features(states: List[Expr]) -> Dict[str, float]:
    if not states:
        states = [("Leaf", "x0")]
    sums = defaultdict(float)
    for s in states:
        fd = expr_feature_dict(s)
        for k, v in fd.items():
            sums[k] += float(v)
    n = float(len(states))
    return {k: v / n for k, v in sums.items()}


def vectorize(rows: List[Dict[str, float]], keys: List[str]) -> np.ndarray:
    return np.array([[r.get(k, 0.0) for k in keys] for r in rows], dtype=float)


def build_seed_records(op_name: str, depth: int, mid_layer: int, n_seeds: int, rng_seed: int, max_states_per_layer: int = 120):
    rng = random.Random(rng_seed)
    leaves = [f"x{i}" for i in range(1, 11)]
    records = []
    for sid in range(n_seeds):
        seed = random_plus_tree(rng, leaves, max_depth=4, stop_p=0.32, d=0)
        layers = gen_layers(seed, op_name, depth, max_states_per_layer, rng)
        m = min(mid_layer, depth - 1)
        rec = {
            "seed_id": sid,
            "seed_expr": expr_to_str(seed),
            "mid_layer": m,
            "mid_feats": aggregate_layer_features(layers[m]),
            "terminal_feats_l3": aggregate_layer_features(layers[depth]),
        }
        records.append(rec)
    return records


def make_labels_from_terminal(train_terminal: np.ndarray, test_terminal: np.ndarray, n_clusters: int = 6):
    n_clusters = max(2, min(n_clusters, len(train_terminal)))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km.fit(train_terminal)
    y_train = km.predict(train_terminal)
    y_test = km.predict(test_terminal)
    return y_train, y_test


def shuffle_columns(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    xs = x.copy()
    for j in range(xs.shape[1]):
        rng.shuffle(xs[:, j])
    return xs


def run_prediction_compare(
    records: List[Dict],
    feature_keys: Dict[str, List[str]],
    test_size: float,
    shuffle_seed: int,
    random_projection_from: np.ndarray = None,
    random_projection_dim: int = None,
):
    mid_rows = [r["mid_feats"] for r in records]
    term_rows = [r["terminal_feats_l3"] for r in records]
    term_l3 = vectorize(term_rows, L3_KEYS)
    idx = np.arange(len(records))
    tr_idx, te_idx = train_test_split(idx, test_size=test_size, random_state=shuffle_seed)
    train_term = term_l3[tr_idx]
    test_term = term_l3[te_idx]
    y_train, y_test = make_labels_from_terminal(train_term, test_term, n_clusters=6)

    out = {}
    for name, keys in feature_keys.items():
        x_all = vectorize(mid_rows, keys)
        x_train = x_all[tr_idx]
        x_test = x_all[te_idx]
        clf = KNeighborsClassifier(n_neighbors=1)
        clf.fit(x_train, y_train)
        y_pred = clf.predict(x_test)
        out[name] = accuracy_score(y_test, y_pred)

    # Shuffled control for L2
    x_l2 = vectorize(mid_rows, L2_KEYS)
    x_l2_train = x_l2[tr_idx]
    x_l2_test = x_l2[te_idx]
    rng = np.random.default_rng(shuffle_seed + 1007)
    x_l2_train_shuf = shuffle_columns(x_l2_train, rng)
    x_l2_test_shuf = shuffle_columns(x_l2_test, rng)
    clf_shuf = KNeighborsClassifier(n_neighbors=1)
    clf_shuf.fit(x_l2_train_shuf, y_train)
    out["L2_Shuffled"] = accuracy_score(y_test, clf_shuf.predict(x_l2_test_shuf))

    # Random projection controls
    l2_dim = len(L2_KEYS)
    x_l3 = vectorize(mid_rows, L3_KEYS)
    x_l3_train = x_l3[tr_idx]
    x_l3_test = x_l3[te_idx]
    rp_l3 = GaussianRandomProjection(n_components=l2_dim, random_state=shuffle_seed + 33)
    x_l3_train_rp = rp_l3.fit_transform(x_l3_train)
    x_l3_test_rp = rp_l3.transform(x_l3_test)
    clf_l3rp = KNeighborsClassifier(n_neighbors=1)
    clf_l3rp.fit(x_l3_train_rp, y_train)
    out["L3_RandomProjection_to_L2Dim"] = accuracy_score(y_test, clf_l3rp.predict(x_l3_test_rp))

    rp_l2 = GaussianRandomProjection(n_components=l2_dim, random_state=shuffle_seed + 44)
    x_l2_train_rp = rp_l2.fit_transform(x_l2_train)
    x_l2_test_rp = rp_l2.transform(x_l2_test)
    clf_l2rp = KNeighborsClassifier(n_neighbors=1)
    clf_l2rp.fit(x_l2_train_rp, y_train)
    out["L2_RandomProjection_to_L2Dim"] = accuracy_score(y_test, clf_l2rp.predict(x_l2_test_rp))
    return out


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(vals: List[float]):
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    if len(vals) == 1:
        return {"mean": vals[0], "std": 0.0}
    return {"mean": mean(vals), "std": stdev(vals)}


def experiment_cross_operator(base_reps: int = 10):
    operators = ["ExpMinusLog", "ExpPlusLog", "XMinusLog", "SinMinusLog", "ExpMinusY", "ExpMinusSin"]
    rows = []
    summary = {}
    for op in operators:
        per_rep = []
        for rep in range(base_reps):
            recs = build_seed_records(op, depth=8, mid_layer=4, n_seeds=80, rng_seed=1100 + rep * 11 + hash(op) % 100)
            res = run_prediction_compare(
                recs,
                feature_keys={"L0_Coarse": L0_KEYS, "L2_Hist": L2_KEYS, "L3_FullRich": L3_KEYS},
                test_size=0.35,
                shuffle_seed=2200 + rep,
            )
            res["operator"] = op
            res["replicate"] = rep
            res["L2_minus_Shuffled"] = res["L2_Hist"] - res["L2_Shuffled"]
            per_rep.append(res)
            rows.append(res)
        diffs = [r["L2_minus_Shuffled"] for r in per_rep]
        tt = ttest_1samp(diffs, 0.0, alternative="greater")
        summary[op] = {
            "n_reps": base_reps,
            "L0": summarize([r["L0_Coarse"] for r in per_rep]),
            "L2": summarize([r["L2_Hist"] for r in per_rep]),
            "L3": summarize([r["L3_FullRich"] for r in per_rep]),
            "L2_Shuffled": summarize([r["L2_Shuffled"] for r in per_rep]),
            "L2_minus_Shuffled_mean": mean(diffs),
            "L2_minus_Shuffled_p_one_sided": float(tt.pvalue),
        }
    return rows, summary


def experiment_depth_scaling(depths=(8, 12, 16, 20), reps: int = 8):
    rows = []
    summary = {}
    for d in depths:
        per = []
        mid = max(1, d // 2)
        for rep in range(reps):
            recs = build_seed_records("ExpMinusLog", depth=d, mid_layer=mid, n_seeds=70, rng_seed=3100 + d * 17 + rep)
            res = run_prediction_compare(
                recs,
                feature_keys={"L0_Coarse": L0_KEYS, "L2_Hist": L2_KEYS, "L3_FullRich": L3_KEYS},
                test_size=0.35,
                shuffle_seed=3200 + rep + d * 3,
            )
            res["depth"] = d
            res["mid_layer"] = mid
            res["replicate"] = rep
            per.append(res)
            rows.append(res)
        means = {k: mean([r[k] for r in per]) for k in ["L0_Coarse", "L2_Hist", "L3_FullRich", "L2_Shuffled"]}
        best_scale = max(["L0_Coarse", "L2_Hist", "L3_FullRich"], key=lambda k: means[k])
        summary[str(d)] = {"means": means, "best_scale": best_scale}
    return rows, summary


def experiment_mid_layer_sweep(depth: int = 12, reps: int = 8):
    rows = []
    layer_summary = {}
    for layer in range(1, depth):
        diffs = []
        layer_rows = []
        for rep in range(reps):
            recs = build_seed_records("ExpMinusLog", depth=depth, mid_layer=layer, n_seeds=70, rng_seed=4100 + layer * 29 + rep)
            res = run_prediction_compare(
                recs,
                feature_keys={"L2_Hist": L2_KEYS},
                test_size=0.35,
                shuffle_seed=4300 + rep + layer * 5,
            )
            diff = res["L2_Hist"] - res["L2_Shuffled"]
            diffs.append(diff)
            row = {
                "layer": layer,
                "replicate": rep,
                "L2_Hist": res["L2_Hist"],
                "L2_Shuffled": res["L2_Shuffled"],
                "diff": diff,
            }
            rows.append(row)
            layer_rows.append(row)
        t = ttest_1samp(diffs, 0.0, alternative="greater")
        layer_summary[str(layer)] = {
            "L2_mean": mean([r["L2_Hist"] for r in layer_rows]),
            "Shuffled_mean": mean([r["L2_Shuffled"] for r in layer_rows]),
            "diff_mean": mean(diffs),
            "diff_p_one_sided": float(t.pvalue),
        }
    first_predictive = None
    for layer in range(1, depth):
        s = layer_summary[str(layer)]
        if s["diff_mean"] > 0 and s["diff_p_one_sided"] < 0.05:
            first_predictive = layer
            break
    return rows, layer_summary, first_predictive


def experiment_feature_ablation(reps: int = 10):
    groups = {
        "drop_depth_histograms": [f"depth_hist_{i}" for i in range(7)],
        "drop_head_histograms": [f"head_hist_{h}" for h in HEADS],
        "drop_log_count_features": ["total_log_count", "neg_log_count", "pos_log_count", "signed_log_imbalance"],
        "drop_p_tree_depth_features": ["p_count", "tree_depth"] + [f"p_depth_hist_{i}" for i in range(7)],
    }
    rows = []
    summary = {}
    for rep in range(reps):
        recs = build_seed_records("ExpMinusLog", depth=8, mid_layer=4, n_seeds=85, rng_seed=5100 + rep)
        baseline = run_prediction_compare(
            recs,
            feature_keys={"L2_Hist": L2_KEYS},
            test_size=0.35,
            shuffle_seed=5200 + rep,
        )["L2_Hist"]
        for gname, dropped in groups.items():
            keys = [k for k in L2_KEYS if k not in dropped]
            score = run_prediction_compare(
                recs,
                feature_keys={"Ablated": keys},
                test_size=0.35,
                shuffle_seed=5200 + rep,
            )["Ablated"]
            row = {
                "replicate": rep,
                "group": gname,
                "baseline_L2": baseline,
                "ablated_score": score,
                "drop": baseline - score,
            }
            rows.append(row)
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r["drop"])
    for g, vals in by_group.items():
        summary[g] = {"mean_drop": mean(vals), "std_drop": stdev(vals) if len(vals) > 1 else 0.0}
    return rows, summary


def experiment_random_projection_control(reps: int = 10):
    rows = []
    for rep in range(reps):
        recs = build_seed_records("ExpMinusLog", depth=8, mid_layer=4, n_seeds=80, rng_seed=6100 + rep)
        res = run_prediction_compare(
            recs,
            feature_keys={"L2_Hist": L2_KEYS, "L3_FullRich": L3_KEYS},
            test_size=0.35,
            shuffle_seed=6200 + rep,
        )
        rows.append(
            {
                "replicate": rep,
                "L2_Hist": res["L2_Hist"],
                "L3_FullRich": res["L3_FullRich"],
                "L3_RP_to_L2Dim": res["L3_RandomProjection_to_L2Dim"],
                "L2_RP_to_L2Dim": res["L2_RandomProjection_to_L2Dim"],
            }
        )
    summary = {
        "L2_Hist_mean": mean([r["L2_Hist"] for r in rows]),
        "L3_FullRich_mean": mean([r["L3_FullRich"] for r in rows]),
        "L3_RP_to_L2Dim_mean": mean([r["L3_RP_to_L2Dim"] for r in rows]),
        "L2_RP_to_L2Dim_mean": mean([r["L2_RP_to_L2Dim"] for r in rows]),
    }
    return rows, summary


def perturb_seed(seed: Expr, rng: random.Random) -> Expr:
    # mutate one leaf symbol while preserving tree shape
    leaves = [f"x{i}" for i in range(1, 11)]
    if seed[0] == "Leaf":
        return ("Leaf", rng.choice(leaves))
    op = seed[0]
    if op in {"E", "Log", "Sin"}:
        return (op, perturb_seed(seed[1], rng))
    left, right = seed[1], seed[2]
    if rng.random() < 0.5:
        left = perturb_seed(left, rng)
    else:
        right = perturb_seed(right, rng)
    return (op, left, right)


def experiment_perturbation_stability(n_pairs: int = 90, depth: int = 8):
    rng = random.Random(7100)
    leaves = [f"x{i}" for i in range(1, 11)]
    seeds = [random_plus_tree(rng, leaves, max_depth=4, stop_p=0.32, d=0) for _ in range(n_pairs)]
    perturbed = [perturb_seed(s, rng) for s in seeds]
    all_seeds = seeds + perturbed

    records = []
    for i, s in enumerate(all_seeds):
        layers = gen_layers(s, "ExpMinusLog", depth, 120, rng)
        records.append(
            {
                "id": i,
                "mid": aggregate_layer_features(layers[4]),
                "term": aggregate_layer_features(layers[depth]),
            }
        )
    term = vectorize([r["term"] for r in records], L3_KEYS)
    km = KMeans(n_clusters=6, random_state=42, n_init=10)
    km.fit(term)
    true_labels = km.predict(term)

    x = vectorize([r["mid"] for r in records], L2_KEYS)
    idx = np.arange(len(records))
    tr, te = train_test_split(idx, test_size=0.30, random_state=42)
    clf = KNeighborsClassifier(n_neighbors=1)
    clf.fit(x[tr], true_labels[tr])
    pred = clf.predict(x)

    stable_pred = 0
    stable_true = 0
    for i in range(n_pairs):
        j = i + n_pairs
        if pred[i] == pred[j]:
            stable_pred += 1
        if true_labels[i] == true_labels[j]:
            stable_true += 1
    summary = {
        "pair_count": n_pairs,
        "predicted_basin_stability_rate": stable_pred / n_pairs,
        "terminal_basin_stability_rate": stable_true / n_pairs,
    }
    rows = [
        {
            "pair_id": i,
            "pred_seed_label": int(pred[i]),
            "pred_perturbed_label": int(pred[i + n_pairs]),
            "true_seed_label": int(true_labels[i]),
            "true_perturbed_label": int(true_labels[i + n_pairs]),
            "pred_stable": int(pred[i] == pred[i + n_pairs]),
            "true_stable": int(true_labels[i] == true_labels[i + n_pairs]),
        }
        for i in range(n_pairs)
    ]
    return rows, summary


def render_report(results: Dict, out_md: Path):
    op_summary = results["experiment1"]["summary"]
    depth_summary = results["experiment2"]["summary"]
    mid_first = results["experiment3"]["first_predictive_layer"]
    abl = results["experiment4"]["summary"]
    rp = results["experiment5"]["summary"]
    pert = results["experiment6"]["summary"]

    cross_general = [op for op, s in op_summary.items() if s["L2_minus_Shuffled_mean"] > 0 and s["L2_minus_Shuffled_p_one_sided"] < 0.05]
    supports_strong = "ExpMinusLog" in cross_general and len(cross_general) >= 3

    lines = []
    lines.append("# EML Multiscale Experiments Phase 2")
    lines.append("")
    lines.append("## Experiment 1 - Cross-operator replication")
    lines.append("- Operators tested: ExpPlusLog, XMinusLog, SinMinusLog, ExpMinusY, ExpMinusSin, plus ExpMinusLog baseline.")
    for op, s in op_summary.items():
        lines.append(
            f"- {op}: L2={s['L2']['mean']:.3f}, L0={s['L0']['mean']:.3f}, L3={s['L3']['mean']:.3f}, "
            f"L2-Shuffled={s['L2_minus_Shuffled_mean']:.3f}, p={s['L2_minus_Shuffled_p_one_sided']:.4f}"
        )
    lines.append(f"- Operators with significant L2 > shuffled: {', '.join(cross_general) if cross_general else 'none'}")
    lines.append("")
    lines.append("## Experiment 2 - Depth scaling")
    for d, s in depth_summary.items():
        m = s["means"]
        lines.append(
            f"- depth {d}: L0={m['L0_Coarse']:.3f}, L2={m['L2_Hist']:.3f}, L3={m['L3_FullRich']:.3f}, "
            f"Shuf={m['L2_Shuffled']:.3f}, best={s['best_scale']}"
        )
    lines.append("")
    lines.append("## Experiment 3 - Mid-layer sweep")
    lines.append(f"- First layer with significant L2 > shuffled (p<0.05): {mid_first}")
    lines.append("")
    lines.append("## Experiment 4 - L2 feature ablation")
    for g, s in sorted(abl.items(), key=lambda x: x[1]["mean_drop"], reverse=True):
        lines.append(f"- {g}: mean drop={s['mean_drop']:.3f} (std={s['std_drop']:.3f})")
    lines.append("")
    lines.append("## Experiment 5 - Random projection control")
    lines.append(
        f"- Means: L2={rp['L2_Hist_mean']:.3f}, L3={rp['L3_FullRich_mean']:.3f}, "
        f"L3-RP->L2dim={rp['L3_RP_to_L2Dim_mean']:.3f}, L2-RP->L2dim={rp['L2_RP_to_L2Dim_mean']:.3f}"
    )
    lines.append("")
    lines.append("## Experiment 6 - Perturbation stability")
    lines.append(
        f"- Predicted basin stability under seed perturbation: {pert['predicted_basin_stability_rate']:.3f}"
    )
    lines.append(
        f"- Terminal basin stability under seed perturbation: {pert['terminal_basin_stability_rate']:.3f}"
    )
    lines.append("")
    lines.append("## Strongest-claim update recommendation")
    if supports_strong:
        lines.append(
            "- Supported: intermediate-scale predictability is not only ExpMinusLog-specific in this testbed and remains competitive across depth scaling; recommend upgrading strongest claim wording to 'general across tested EML-like operators'."
        )
    else:
        lines.append(
            "- Partial support: retain strongest claim as ExpMinusLog-centered, with cautious extension language for other operators."
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"cross_operator_significant": cross_general, "supports_strong_claim_upgrade": supports_strong}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    e1_rows, e1_summary = experiment_cross_operator(base_reps=10)
    e2_rows, e2_summary = experiment_depth_scaling(depths=(8, 12, 16, 20), reps=8)
    e3_rows, e3_summary, first_layer = experiment_mid_layer_sweep(depth=12, reps=8)
    e4_rows, e4_summary = experiment_feature_ablation(reps=10)
    e5_rows, e5_summary = experiment_random_projection_control(reps=10)
    e6_rows, e6_summary = experiment_perturbation_stability(n_pairs=90, depth=8)

    write_csv(OUT_DIR / "experiment1_cross_operator.csv", e1_rows)
    write_csv(OUT_DIR / "experiment2_depth_scaling.csv", e2_rows)
    write_csv(OUT_DIR / "experiment3_mid_layer_sweep.csv", e3_rows)
    write_csv(OUT_DIR / "experiment4_feature_ablation.csv", e4_rows)
    write_csv(OUT_DIR / "experiment5_random_projection_control.csv", e5_rows)
    write_csv(OUT_DIR / "experiment6_perturbation_stability.csv", e6_rows)

    results = {
        "experiment1": {"rows_n": len(e1_rows), "summary": e1_summary},
        "experiment2": {"rows_n": len(e2_rows), "summary": e2_summary},
        "experiment3": {"rows_n": len(e3_rows), "summary": e3_summary, "first_predictive_layer": first_layer},
        "experiment4": {"rows_n": len(e4_rows), "summary": e4_summary},
        "experiment5": {"rows_n": len(e5_rows), "summary": e5_summary},
        "experiment6": {"rows_n": len(e6_rows), "summary": e6_summary},
    }
    claim = render_report(results, Path("EML_MULTISCALE_EXPERIMENTS_PHASE2.md"))
    results["strongest_claim_update"] = claim
    (OUT_DIR / "eml_multiscale_phase2_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Wrote EML_MULTISCALE_EXPERIMENTS_PHASE2.md")
    print(f"Wrote result tables under {OUT_DIR}")
    print(f"Strongest-claim upgrade support: {claim['supports_strong_claim_upgrade']}")


if __name__ == "__main__":
    main()
