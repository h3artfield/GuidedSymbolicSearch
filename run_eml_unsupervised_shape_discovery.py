import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import run_eml_basin_predictor as bp


OUT_DIR = Path("phase2_outputs") / "unsupervised_shape_discovery"
EXPR_CLUSTER_CSV = OUT_DIR / "expression_shape_clusters.csv"
TRANS_CLUSTER_CSV = OUT_DIR / "transition_shape_clusters.csv"
SUBTREE_CSV = OUT_DIR / "frequent_subtree_motifs.csv"
PATH_CSV = OUT_DIR / "frequent_path_motifs.csv"
CLUSTER_ENRICH_CSV = OUT_DIR / "cluster_basin_enrichment.csv"
UNKNOWN_ENRICH_CSV = OUT_DIR / "unknown_motif_enrichment.csv"
COMP_CTRL_CSV = OUT_DIR / "compression_controlled_cluster_validation.csv"
EXAMPLES_CSV = OUT_DIR / "discovered_shape_examples.csv"
RESULTS_JSON = OUT_DIR / "unsupervised_shape_discovery_results.json"
REPORT_MD = OUT_DIR / "EML_UNSUPERVISED_SHAPE_DISCOVERY_REPORT.md"
CATALOG_MD = OUT_DIR / "EML_DISCOVERED_SHAPE_CATALOG.md"

CHAIN_JSON = bp.CHAIN_JSON
NATIVE_TABLE = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
PHASE_TABLE = Path("phase2_outputs") / "rewrite_trajectory_phase_map" / "trajectory_phase_table.csv"
BASIN_PRED_SCORES = Path("phase2_outputs") / "basin_predictor" / "basin_predictor_scores.csv"
SOFT_TIER_SCORES = Path("phase2_outputs") / "soft_visibility_tiers" / "soft_visibility_tier_scores.csv"
COMP_CTRL_SCORES = Path("phase2_outputs") / "compression_vs_morphology_control" / "compression_vs_morphology_scores.csv"
SHAPE_GRAMMAR_RESULTS = Path("phase2_outputs") / "shape_grammar_learner" / "shape_grammar_learner_results.json"

LABELS = bp.LABELS_MAIN
KNOWN_MOTIF_NAMES = [
    "exp_log_towers",
    "denominator_log_structures",
    "nested_p_ladders",
    "log_anchored_branches",
    "two_branch_separable_forms",
    "branch_symmetry",
    "branch_size_imbalance",
]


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


def f(x, default=0.0) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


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


@dataclass
class Node:
    op: str
    children: List["Node"]
    text: str = ""


class Parser:
    def __init__(self, expr: str):
        self.s = bp.normalize_expr(expr)
        self.tokens = self._tokenize(self.s)
        self.i = 0

    def _tokenize(self, s: str) -> List[str]:
        toks: List[str] = []
        i = 0
        while i < len(s):
            if s.startswith("E^", i):
                toks.append("EXP")
                i += 2
                continue
            if s.startswith("Log[", i):
                toks.extend(["Log", "["])
                i += 4
                continue
            if s.startswith("Sin[", i):
                toks.extend(["Sin", "["])
                i += 4
                continue
            if s.startswith("P[", i):
                toks.extend(["P", "["])
                i += 2
                continue
            ch = s[i]
            if ch in "[](),+-*/":
                toks.append(ch)
                i += 1
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < len(s) and (s[j].isalnum() or s[j] == "_"):
                    j += 1
                toks.append(s[i:j])
                i = j
                continue
            if ch.isdigit() or ch == ".":
                j = i + 1
                while j < len(s) and (s[j].isdigit() or s[j] == "."):
                    j += 1
                toks.append(s[i:j])
                i = j
                continue
            i += 1
        return toks

    def peek(self) -> str:
        return self.tokens[self.i] if self.i < len(self.tokens) else ""

    def pop(self) -> str:
        t = self.peek()
        if self.i < len(self.tokens):
            self.i += 1
        return t

    def parse(self) -> Node:
        try:
            node = self.parse_expr()
            return node
        except Exception:
            return Node("UNK", [], self.s)

    def parse_expr(self) -> Node:
        node = self.parse_term()
        while self.peek() in {"+", "-"}:
            op = self.pop()
            rhs = self.parse_term()
            node = Node("Add" if op == "+" else "Sub", [node, rhs])
        return node

    def parse_term(self) -> Node:
        node = self.parse_factor()
        while self.peek() in {"*", "/"}:
            op = self.pop()
            rhs = self.parse_factor()
            node = Node("Mul" if op == "*" else "Div", [node, rhs])
        return node

    def parse_factor(self) -> Node:
        t = self.peek()
        if t == "-":
            self.pop()
            return Node("Neg", [self.parse_factor()])
        if t == "EXP":
            self.pop()
            return Node("Exp", [self.parse_factor()])
        if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", t or "") and self.i + 1 < len(self.tokens) and self.tokens[self.i + 1] == "[":
            name = self.pop()
            self.pop()  # [
            args: List[Node] = []
            if self.peek() != "]":
                while True:
                    args.append(self.parse_expr())
                    if self.peek() == ",":
                        self.pop()
                        continue
                    break
            if self.peek() == "]":
                self.pop()
            return Node(name, args)
        if t == "(":
            self.pop()
            n = self.parse_expr()
            if self.peek() == ")":
                self.pop()
            return n
        if t == "[":
            self.pop()
            n = self.parse_expr()
            if self.peek() == "]":
                self.pop()
            return n
        tok = self.pop()
        if re.fullmatch(r"\d+(\.\d+)?", tok or ""):
            return Node("Num", [], tok)
        if tok:
            return Node("Var", [], tok)
        return Node("UNK", [], "")


def tree_stats(node: Node) -> Tuple[int, int, int]:
    # node_count, leaf_count, max_depth
    def rec(n: Node, d: int) -> Tuple[int, int, int]:
        if not n.children:
            return 1, 1, d
        nc = 1
        lc = 0
        md = d
        for c in n.children:
            a, b, c_md = rec(c, d + 1)
            nc += a
            lc += b
            md = max(md, c_md)
        return nc, lc, md

    return rec(node, 0)


def canonical_leaf(n: Node) -> str:
    if n.op == "Num":
        return "n"
    if n.op == "Var":
        return "v"
    return n.op


def canonical_subtree(n: Node, depth: int) -> str:
    if depth <= 0 or not n.children:
        if n.op in {"Var", "Num"}:
            return canonical_leaf(n)
        return n.op
    return f"{n.op}(" + ",".join(canonical_subtree(c, depth - 1) for c in n.children) + ")"


def subtree_hash(shape: str) -> str:
    return hashlib.sha1(shape.encode("utf-8")).hexdigest()[:16]


def collect_subtrees(node: Node, max_depths=(2, 3, 4)) -> Dict[str, int]:
    counts = Counter()

    def rec(n: Node):
        for d in max_depths:
            shp = canonical_subtree(n, d)
            hid = subtree_hash(f"d{d}:{shp}")
            counts[f"d{d}:{hid}"] += 1
        for c in n.children:
            rec(c)

    rec(node)
    return dict(counts)


def collect_paths(node: Node) -> List[List[str]]:
    paths: List[List[str]] = []

    def rec(n: Node, cur: List[str]):
        token = "Var" if n.op in {"Var", "Num"} else n.op
        nxt = cur + [token]
        if not n.children:
            paths.append(nxt)
            return
        for c in n.children:
            rec(c, nxt)

    rec(node, [])
    return paths


def path_ngrams(paths: List[List[str]], n_vals=(2, 3)) -> Dict[str, int]:
    counts = Counter()
    for p in paths:
        ops = [x for x in p if x not in {"Var", "Num"}]
        for n in n_vals:
            for i in range(len(ops) - n + 1):
                gram = "->".join(ops[i : i + n])
                counts[f"n{n}:{gram}"] += 1
    return dict(counts)


def depth_hist(node: Node, max_bin: int = 7) -> List[int]:
    hist = [0] * (max_bin + 1)

    def rec(n: Node, d: int):
        b = min(d, max_bin)
        hist[b] += 1
        for c in n.children:
            rec(c, d + 1)

    rec(node, 0)
    return hist


def head_hist(node: Node) -> Dict[str, int]:
    counts = Counter()

    def rec(n: Node):
        key = n.op if n.op in {"P", "Log", "Exp", "Sin", "Add", "Sub", "Mul", "Div", "Neg"} else "Other"
        if n.op not in {"Var", "Num"}:
            counts[key] += 1
        for c in n.children:
            rec(c)

    rec(node)
    return dict(counts)


def head_by_depth_hist(node: Node, max_depth=4) -> Dict[str, int]:
    counts = Counter()

    def rec(n: Node, d: int):
        if n.op not in {"Var", "Num"}:
            key = n.op if n.op in {"P", "Log", "Exp", "Sin", "Add", "Sub", "Mul", "Div", "Neg"} else "Other"
            counts[f"d{min(d, max_depth)}_{key}"] += 1
        for c in n.children:
            rec(c, d + 1)

    rec(node, 0)
    return dict(counts)


def branch_head_hist(node: Node) -> Dict[str, int]:
    counts = Counter()
    if node.op == "P":
        for c in node.children:
            k = c.op if c.op not in {"Var", "Num"} else "Leaf"
            counts[k] += 1
    return dict(counts)


def branch_vectors(expr: str) -> Tuple[int, float, float, float, float, float]:
    args = bp.split_root_p_args(expr)
    if not args:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0
    depths = []
    sizes = []
    for a in args:
        d, _ = bp.token_depth_hist(a)
        depths.append(float(d))
        sizes.append(float(len(a)))
    return (
        len(args),
        float(mean(depths)),
        float(max(depths)),
        float(mean(sizes)),
        float(max(sizes)),
        float(np.std(sizes)),
    )


def state_fingerprint(expr: str) -> Dict[str, float]:
    s = bp.normalize_expr(expr)
    node = Parser(s).parse()
    ef = bp.expr_features(s)
    n_nodes, n_leaves, md = tree_stats(node)
    b_cnt, b_d_mean, b_d_max, b_s_mean, b_s_max, b_s_std = branch_vectors(s)
    hh = head_hist(node)
    dh = depth_hist(node, 7)
    hdh = head_by_depth_hist(node, 4)
    bhh = branch_head_hist(node)
    sub = collect_subtrees(node, (2, 3, 4))
    paths = path_ngrams(collect_paths(node), (2, 3))

    out: Dict[str, float] = {
        "tree_node_count": float(n_nodes),
        "max_depth": float(md),
        "branch_count": float(b_cnt),
        "branch_depth_mean": b_d_mean,
        "branch_depth_max": b_d_max,
        "branch_size_mean": b_s_mean,
        "branch_size_max": b_s_max,
        "branch_size_std": b_s_std,
        "P_node_count": float(ef.get("p_node_count", 0.0)),
        "Exp_count": float(ef.get("exp_count", 0.0)),
        "Log_count": float(ef.get("total_log_count", 0.0)),
        "leaf_count": float(n_leaves),
        "exp_log_towers": float(ef.get("exp_log_towers", 0.0)),
        "denominator_log_structures": float(ef.get("denominator_log_structures", 0.0)),
        "nested_p_ladders": float(ef.get("nested_p_ladders", 0.0)),
        "log_anchored_branches": float(ef.get("log_anchored_branches", 0.0)),
        "two_branch_separable_forms": float(ef.get("two_branch_separable_forms", 0.0)),
        "branch_symmetry": float(ef.get("branch_symmetry", 0.0)),
        "branch_size_imbalance": float(ef.get("branch_size_imbalance", 0.0)),
    }
    for k in ["P", "Log", "Exp", "Sin", "Add", "Sub", "Mul", "Div", "Neg", "Other"]:
        out[f"head_hist_{k}"] = float(hh.get(k, 0))
    for i, v in enumerate(dh):
        out[f"depth_hist_{i}"] = float(v)
    for k, v in hdh.items():
        out[f"head_by_depth_{k}"] = float(v)
    for k, v in bhh.items():
        out[f"branch_head_{k}"] = float(v)
    out["_subtree_counts"] = sub
    out["_path_counts"] = paths
    out["_expr"] = s
    return out


def quantile_bins(vals: np.ndarray, q: int = 4) -> np.ndarray:
    if len(vals) == 0:
        return np.array([], dtype=int)
    edges = np.quantile(vals, np.linspace(0, 1, q + 1))
    edges = np.unique(edges)
    if len(edges) <= 2:
        return np.zeros(len(vals), dtype=int)
    return np.digitize(vals, edges[1:-1], right=False).astype(int)


def best_kmeans(X: np.ndarray, candidate_k=(8, 12, 16), sample_n: int = 3000) -> Tuple[np.ndarray, Dict[str, float], int]:
    rng = np.random.default_rng(2026)
    n = X.shape[0]
    if n <= sample_n:
        sidx = np.arange(n, dtype=int)
    else:
        sidx = rng.choice(n, size=sample_n, replace=False)
    best = None
    best_lab = None
    best_model = None
    for k in candidate_k:
        model = MiniBatchKMeans(n_clusters=k, random_state=2026, batch_size=2048, n_init=10)
        lab = model.fit_predict(X)
        sil = silhouette_score(X[sidx], lab[sidx]) if len(set(lab[sidx].tolist())) > 1 else -1.0
        db = davies_bouldin_score(X[sidx], lab[sidx]) if len(set(lab[sidx].tolist())) > 1 else 999.0
        score = sil - 0.05 * db
        if best is None or score > best:
            best = score
            best_lab = lab
            best_model = model
    # stability
    k_best = int(best_model.n_clusters) if best_model is not None else int(candidate_k[0])
    model2 = MiniBatchKMeans(n_clusters=k_best, random_state=77, batch_size=2048, n_init=10)
    lab2 = model2.fit_predict(X)
    ari = adjusted_rand_score(best_lab[sidx], lab2[sidx])
    metrics = {
        "k": k_best,
        "silhouette_sample": float(silhouette_score(X[sidx], best_lab[sidx])) if len(set(best_lab[sidx].tolist())) > 1 else -1.0,
        "davies_bouldin_sample": float(davies_bouldin_score(X[sidx], best_lab[sidx])) if len(set(best_lab[sidx].tolist())) > 1 else 999.0,
        "stability_ari_sample": float(ari),
    }
    return best_lab, metrics, k_best


def jaccard_binary(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.sum((a > 0) & (b > 0)))
    uni = float(np.sum((a > 0) | (b > 0)))
    return inter / uni if uni > 0 else 0.0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(2026)
    np.random.seed(2026)

    native_rows = read_csv(NATIVE_TABLE)
    if not native_rows:
        raise FileNotFoundError(f"Required input missing: {NATIVE_TABLE}")
    native_by_chain = {str(r.get("chain_id", "")): r for r in native_rows}

    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])

    # Predictor overlay for confidence / visibility.
    ds = bp.build_dataset()
    feat_keys = bp.feature_sets(ds.rows)["all_endpoint_blind_L2_model"]
    X_all = bp.matrix(ds.rows, feat_keys)
    y_all = np.array(ds.labels)
    tr, te = bp.split_indices(y_all, test_size=0.25, random_state=2026)
    te_set = set(te.tolist())
    clf = bp.fit_model(X_all[tr], y_all[tr], random_state=3001)
    pred_all = clf.predict(X_all)
    proba_all = clf.predict_proba(X_all)
    conf_all = np.max(proba_all, axis=1)
    overlay = {}
    for i, m in enumerate(ds.meta):
        cid = str(m.get("chain_id", ""))
        overlay[cid] = {
            "pred_label": str(pred_all[i]),
            "true_label": str(y_all[i]),
            "confidence": float(conf_all[i]),
            "visibility_tier": visibility_tier(float(conf_all[i])),
            "correct": int((i in te_set) and (pred_all[i] == y_all[i])),
            "in_test_split": int(i in te_set),
        }

    # Optional phase lookup by (chain,layer).
    phase_rows = read_csv(PHASE_TABLE)
    phase_lookup = {}
    for r in phase_rows:
        cid = str(r.get("chain_id", ""))
        layer = int(f(r.get("layer")))
        phase_lookup[(cid, layer)] = {
            "distance_to_terminal": f(r.get("distance_to_terminal")),
            "confidence": f(r.get("endpoint_blind_confidence")),
        }

    # Compression bins by chain.
    comp_ratio = []
    chain_ids = []
    for rec in records:
        cid = str(rec.get("chain_id", ""))
        p = bp.normalize_expr(str(rec.get("parent_expr", "")))
        i = bp.normalize_expr(str(rec.get("intermediate_expr", "")))
        r = (len(i) / len(p)) if len(p) > 0 else 1.0
        chain_ids.append(cid)
        comp_ratio.append(float(r))
    comp_bins = quantile_bins(np.array(comp_ratio, dtype=float), 4)
    chain_comp_bin = {cid: int(comp_bins[j]) for j, cid in enumerate(chain_ids)}

    # Build state table and fingerprints.
    state_rows = []
    subtree_global = Counter()
    path_global = Counter()
    subtree_example = {}
    path_example = {}

    for rec in records:
        cid = str(rec.get("chain_id", ""))
        label = str(native_by_chain.get(cid, {}).get("label", overlay.get(cid, {}).get("true_label", "Other")))
        ov = overlay.get(cid, {})
        for role, expr_key, layer_key in [
            ("parent", "parent_expr", "parent_layer"),
            ("intermediate", "intermediate_expr", "intermediate_layer"),
            ("child", "child_expr", "child_layer"),
        ]:
            expr = str(rec.get(expr_key, ""))
            if not expr:
                continue
            fp = state_fingerprint(expr)
            layer = int(f(rec.get(layer_key)))
            child_layer = int(f(rec.get("child_layer")))
            lead_simple = max(0, child_layer - layer)
            ph = phase_lookup.get((cid, layer), {})
            lead = float(ph.get("distance_to_terminal", lead_simple))
            conf = float(ph.get("confidence", ov.get("confidence", 0.0)))

            sub = fp.pop("_subtree_counts")
            pat = fp.pop("_path_counts")
            expr_norm = fp.pop("_expr")
            subtree_global.update(sub)
            path_global.update(pat)
            for k in sub.keys():
                subtree_example.setdefault(k, expr_norm)
            for k in pat.keys():
                path_example.setdefault(k, expr_norm)

            state_rows.append(
                {
                    "chain_id": cid,
                    "state_role": role,
                    "state_layer": layer,
                    "expr": expr_norm,
                    "terminal_proxy_label": label if label in LABELS else "Other",
                    "pred_label": str(ov.get("pred_label", "")),
                    "state_confidence": conf,
                    "visibility_tier": visibility_tier(conf),
                    "lead_to_terminal": lead,
                    "compression_bin": int(chain_comp_bin.get(cid, 0)),
                    "in_test_split": int(ov.get("in_test_split", 0)),
                    "correct_in_test": int(ov.get("correct", 0)),
                    "_sub": sub,
                    "_pat": pat,
                    **fp,
                }
            )

    # Select frequent subtree/path vocab.
    subtree_vocab = [k for k, c in subtree_global.most_common(180) if c >= 60]
    path_vocab = [k for k, c in path_global.most_common(120) if c >= 60]

    # Build numeric matrix.
    base_keys = sorted(
        [k for k in state_rows[0].keys() if not k.startswith("_") and k not in {"chain_id", "state_role", "expr", "terminal_proxy_label", "pred_label", "visibility_tier"}]
    )
    num_keys = [k for k in base_keys if isinstance(state_rows[0].get(k), (int, float))]
    vec_keys = num_keys + [f"sub::{k}" for k in subtree_vocab] + [f"path::{k}" for k in path_vocab]
    X = np.zeros((len(state_rows), len(vec_keys)), dtype=float)
    for i, r in enumerate(state_rows):
        for j, k in enumerate(num_keys):
            X[i, j] = float(r.get(k, 0.0))
        sub = r["_sub"]
        pat = r["_pat"]
        for ofs, k in enumerate(subtree_vocab):
            X[i, len(num_keys) + ofs] = float(sub.get(k, 0))
        for ofs, k in enumerate(path_vocab):
            X[i, len(num_keys) + len(subtree_vocab) + ofs] = float(pat.get(k, 0))

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)

    # Expression clustering (kmeans).
    expr_labels, expr_metrics, expr_k = best_kmeans(Xs, (8, 12, 16), sample_n=min(3000, len(state_rows)))
    for i, r in enumerate(state_rows):
        r["expr_cluster_kmeans"] = int(expr_labels[i])

    # Agglomerative on sample.
    rng = np.random.default_rng(2026)
    sample_n = min(3000, len(state_rows))
    sample_idx = rng.choice(len(state_rows), size=sample_n, replace=False) if len(state_rows) > sample_n else np.arange(len(state_rows))
    agg_labels = np.full(len(state_rows), -1, dtype=int)
    agg_metrics = {"status": "skipped"}
    if sample_n >= 300:
        agg = AgglomerativeClustering(n_clusters=expr_k)
        lab_s = agg.fit_predict(Xs[sample_idx])
        for loc, gidx in enumerate(sample_idx.tolist()):
            agg_labels[gidx] = int(lab_s[loc])
        sil = silhouette_score(Xs[sample_idx], lab_s) if len(set(lab_s.tolist())) > 1 else -1.0
        db = davies_bouldin_score(Xs[sample_idx], lab_s) if len(set(lab_s.tolist())) > 1 else 999.0
        agg_metrics = {"status": "ok_sampled", "sample_n": sample_n, "silhouette": float(sil), "davies_bouldin": float(db)}
    for i, r in enumerate(state_rows):
        r["expr_cluster_agglomerative_sample"] = int(agg_labels[i])

    # DBSCAN on PCA sample.
    db_labels = np.full(len(state_rows), -1, dtype=int)
    db_metrics = {"status": "skipped"}
    if sample_n >= 300:
        pca = PCA(n_components=min(24, Xs.shape[1]), random_state=2026)
        Z = pca.fit_transform(Xs[sample_idx])
        dbs = DBSCAN(eps=1.45, min_samples=18)
        lz = dbs.fit_predict(Z)
        for loc, gidx in enumerate(sample_idx.tolist()):
            db_labels[gidx] = int(lz[loc])
        non_noise = int(np.sum(lz >= 0))
        n_cl = len(set([x for x in lz.tolist() if x >= 0]))
        db_metrics = {"status": "ok_sampled", "sample_n": sample_n, "clusters": n_cl, "non_noise": non_noise}
    for i, r in enumerate(state_rows):
        r["expr_cluster_dbscan_sample"] = int(db_labels[i])

    # Optional HDBSCAN
    hdb_labels = np.full(len(state_rows), -1, dtype=int)
    hdb_metrics = {"status": "not_installed_or_skipped"}
    try:
        import hdbscan  # type: ignore

        if sample_n >= 300:
            pca = PCA(n_components=min(24, Xs.shape[1]), random_state=2026)
            Z = pca.fit_transform(Xs[sample_idx])
            hdb = hdbscan.HDBSCAN(min_cluster_size=25, min_samples=10)
            lz = hdb.fit_predict(Z)
            for loc, gidx in enumerate(sample_idx.tolist()):
                hdb_labels[gidx] = int(lz[loc])
            non_noise = int(np.sum(lz >= 0))
            n_cl = len(set([x for x in lz.tolist() if x >= 0]))
            hdb_metrics = {"status": "ok_sampled", "sample_n": sample_n, "clusters": n_cl, "non_noise": non_noise}
    except Exception:
        pass
    for i, r in enumerate(state_rows):
        r["expr_cluster_hdbscan_sample"] = int(hdb_labels[i])

    # Transition-shape clustering.
    state_key = {(r["chain_id"], r["state_role"]): i for i, r in enumerate(state_rows)}
    transition_rows = []
    dvecs = []
    dmeta = []
    for rec in records:
        cid = str(rec.get("chain_id", ""))
        idx_p = state_key.get((cid, "parent"))
        idx_i = state_key.get((cid, "intermediate"))
        idx_c = state_key.get((cid, "child"))
        if idx_p is None or idx_i is None or idx_c is None:
            continue
        v_p = Xs[idx_p]
        v_i = Xs[idx_i]
        v_c = Xs[idx_c]
        for tname, a, b in [("parent_to_intermediate", v_p, v_i), ("intermediate_to_child", v_i, v_c)]:
            d = b - a
            dvecs.append(d)
            dmeta.append((cid, tname, state_rows[idx_i]["terminal_proxy_label"], state_rows[idx_i]["visibility_tier"], state_rows[idx_i]["lead_to_terminal"], state_rows[idx_i]["compression_bin"]))
    D = np.array(dvecs, dtype=float)
    trans_labels, trans_metrics, trans_k = best_kmeans(D, (8, 12, 16), sample_n=min(3000, len(dvecs)))
    for i, (cid, tname, lab, tier, lead, cbin) in enumerate(dmeta):
        transition_rows.append(
            {
                "chain_id": cid,
                "transition_type": tname,
                "transition_cluster_kmeans": int(trans_labels[i]),
                "terminal_proxy_label": lab,
                "visibility_tier": tier,
                "lead_to_terminal": float(lead),
                "compression_bin": int(cbin),
            }
        )

    # Frequent subtree motifs table.
    # known motif capture check by binary jaccard with known motif indicators.
    known_vec = {}
    for name in KNOWN_MOTIF_NAMES:
        if name == "branch_symmetry":
            known_vec[name] = np.array([1 if float(r.get("branch_symmetry", 0.0)) >= 0.55 else 0 for r in state_rows], dtype=int)
        elif name == "branch_size_imbalance":
            known_vec[name] = np.array([1 if float(r.get("branch_size_imbalance", 0.0)) >= 25.0 else 0 for r in state_rows], dtype=int)
        else:
            known_vec[name] = np.array([1 if float(r.get(name, 0.0)) >= 1.0 else 0 for r in state_rows], dtype=int)

    subtree_rows = []
    subtree_presence = {}
    total_states = len(state_rows)
    for m, count in subtree_global.most_common(220):
        if count < 40:
            continue
        pres = np.array([1 if state_rows[i]["_sub"].get(m, 0) > 0 else 0 for i in range(total_states)], dtype=int)
        subtree_presence[m] = pres
        idx = np.where(pres > 0)[0]
        bas = Counter([state_rows[i]["terminal_proxy_label"] for i in idx.tolist()])
        tier = Counter([state_rows[i]["visibility_tier"] for i in idx.tolist()])
        cbin = Counter([int(state_rows[i]["compression_bin"]) for i in idx.tolist()])
        mean_lead = float(mean([float(state_rows[i]["lead_to_terminal"]) for i in idx.tolist()])) if len(idx) else None
        best_j, best_k = 0.0, ""
        for km, kv in known_vec.items():
            j = jaccard_binary(pres, kv)
            if j > best_j:
                best_j, best_k = j, km
        subtree_rows.append(
            {
                "motif_type": "subtree",
                "motif_hash": m,
                "frequency": int(count),
                "support": count / total_states,
                "representative_expression": subtree_example.get(m, ""),
                "basin_distribution": json.dumps(dict(bas)),
                "visibility_tier_distribution": json.dumps(dict(tier)),
                "avg_lead_to_terminal": mean_lead,
                "compression_bin_distribution": json.dumps(dict(cbin)),
                "best_known_motif_overlap": best_k,
                "best_known_motif_jaccard": float(best_j),
                "captured_by_known_motif": int(best_j >= 0.8),
            }
        )

    path_rows = []
    path_presence = {}
    for m, count in path_global.most_common(180):
        if count < 40:
            continue
        pres = np.array([1 if state_rows[i]["_pat"].get(m, 0) > 0 else 0 for i in range(total_states)], dtype=int)
        path_presence[m] = pres
        idx = np.where(pres > 0)[0]
        bas = Counter([state_rows[i]["terminal_proxy_label"] for i in idx.tolist()])
        tier = Counter([state_rows[i]["visibility_tier"] for i in idx.tolist()])
        cbin = Counter([int(state_rows[i]["compression_bin"]) for i in idx.tolist()])
        mean_lead = float(mean([float(state_rows[i]["lead_to_terminal"]) for i in idx.tolist()])) if len(idx) else None
        best_j, best_k = 0.0, ""
        for km, kv in known_vec.items():
            j = jaccard_binary(pres, kv)
            if j > best_j:
                best_j, best_k = j, km
        path_rows.append(
            {
                "motif_type": "path_ngram",
                "motif_hash": m,
                "frequency": int(count),
                "support": count / total_states,
                "representative_expression": path_example.get(m, ""),
                "basin_distribution": json.dumps(dict(bas)),
                "visibility_tier_distribution": json.dumps(dict(tier)),
                "avg_lead_to_terminal": mean_lead,
                "compression_bin_distribution": json.dumps(dict(cbin)),
                "best_known_motif_overlap": best_k,
                "best_known_motif_jaccard": float(best_j),
                "captured_by_known_motif": int(best_j >= 0.8),
            }
        )

    # Cluster-to-basin enrichment.
    cluster_rows = []
    motif_cols = [
        "exp_log_towers",
        "denominator_log_structures",
        "nested_p_ladders",
        "log_anchored_branches",
        "two_branch_separable_forms",
    ]
    for c in sorted(set(expr_labels.tolist())):
        idx = [i for i, r in enumerate(state_rows) if int(r["expr_cluster_kmeans"]) == int(c)]
        if not idx:
            continue
        bas = Counter([state_rows[i]["terminal_proxy_label"] for i in idx])
        tier = Counter([state_rows[i]["visibility_tier"] for i in idx])
        dom = bas.most_common(1)[0][0] if bas else "Other"
        avg_conf = float(mean([state_rows[i]["state_confidence"] for i in idx]))
        avg_lead = float(mean([state_rows[i]["lead_to_terminal"] for i in idx]))
        top_known = sorted([(m, mean([float(state_rows[i].get(m, 0.0)) for i in idx])) for m in motif_cols], key=lambda x: x[1], reverse=True)[:3]
        sub_ctr = Counter()
        for i in idx:
            for k, v in state_rows[i]["_sub"].items():
                if v > 0:
                    sub_ctr[k] += 1
        top_sub_new = []
        for m, _ in sub_ctr.most_common(20):
            mrow = next((r for r in subtree_rows if r["motif_hash"] == m), None)
            if mrow and int(mrow["captured_by_known_motif"]) == 0:
                top_sub_new.append(m)
            if len(top_sub_new) >= 3:
                break
        cluster_rows.append(
            {
                "expr_cluster_kmeans": int(c),
                "count": len(idx),
                "dominant_basin_label": dom,
                "H_family_count": int(bas.get("H_family", 0)),
                "R_family_count": int(bas.get("R_family", 0)),
                "Other_count": int(bas.get("Other", 0)),
                "visibility_tier_distribution": json.dumps(dict(tier)),
                "mean_confidence": avg_conf,
                "mean_lead_to_terminal": avg_lead,
                "top_known_motifs": "; ".join([f"{k}:{v:.3f}" for k, v in top_known]),
                "top_new_subtree_motifs": "; ".join(top_sub_new),
            }
        )

    # Unknown motif enrichment.
    unknown_rows = []
    tier_values = sorted({r["visibility_tier"] for r in state_rows})
    for row in subtree_rows + path_rows:
        if int(row["captured_by_known_motif"]) == 1:
            continue
        if int(row["frequency"]) < 80:
            continue
        m = row["motif_hash"]
        pres = subtree_presence.get(m, path_presence.get(m))
        if pres is None:
            continue
        idx = np.where(pres > 0)[0]
        support = len(idx) / total_states
        if support < 0.01:
            continue
        # best basin target by lift
        best_target = ("", 0.0, 0.0, 0.0)
        for t in LABELS:
            base = sum(1 for r in state_rows if r["terminal_proxy_label"] == t) / total_states
            conf = sum(1 for i in idx.tolist() if state_rows[i]["terminal_proxy_label"] == t) / max(1, len(idx))
            lift = conf / base if base > 0 else 0.0
            if lift > best_target[1]:
                best_target = (t, lift, conf, base)
        # best tier target
        best_tier = ("", 0.0, 0.0, 0.0)
        for t in tier_values:
            base = sum(1 for r in state_rows if r["visibility_tier"] == t) / total_states
            conf = sum(1 for i in idx.tolist() if state_rows[i]["visibility_tier"] == t) / max(1, len(idx))
            lift = conf / base if base > 0 else 0.0
            if lift > best_tier[1]:
                best_tier = (t, lift, conf, base)
        if best_target[1] < 1.1 and best_tier[1] < 1.1:
            continue
        unknown_rows.append(
            {
                "motif_type": row["motif_type"],
                "motif_hash": m,
                "frequency": row["frequency"],
                "support": support,
                "best_basin_target": best_target[0],
                "best_basin_confidence": best_target[2],
                "best_basin_lift": best_target[1],
                "best_visibility_target": best_tier[0],
                "best_visibility_confidence": best_tier[2],
                "best_visibility_lift": best_tier[1],
                "representative_expression": row["representative_expression"],
            }
        )
    unknown_rows.sort(key=lambda r: (r["best_basin_lift"], r["best_visibility_lift"], r["support"]), reverse=True)

    # Compression-controlled validation for clusters and unknown motifs.
    comp_ctrl_rows = []
    for b in sorted(set(chain_comp_bin.values())):
        idx_bin = [i for i, r in enumerate(state_rows) if int(r["compression_bin"]) == int(b)]
        if len(idx_bin) < 200:
            continue
        base_label = Counter([state_rows[i]["terminal_proxy_label"] for i in idx_bin])
        for c in sorted(set(expr_labels.tolist())):
            idx = [i for i in idx_bin if int(state_rows[i]["expr_cluster_kmeans"]) == int(c)]
            if len(idx) < 40:
                continue
            dom = Counter([state_rows[i]["terminal_proxy_label"] for i in idx]).most_common(1)[0][0]
            conf = sum(1 for i in idx if state_rows[i]["terminal_proxy_label"] == dom) / len(idx)
            prev = base_label[dom] / len(idx_bin)
            comp_ctrl_rows.append(
                {
                    "entity_type": "cluster",
                    "entity_id": f"cluster_{c}",
                    "compression_bin": int(b),
                    "bin_count": len(idx_bin),
                    "entity_count_in_bin": len(idx),
                    "target_label": dom,
                    "confidence_in_bin": conf,
                    "baseline_prevalence_in_bin": prev,
                    "lift_in_bin": conf / prev if prev > 0 else 0.0,
                    "predictive_beyond_bin_baseline": int(conf > prev),
                }
            )
        for u in unknown_rows[:80]:
            m = u["motif_hash"]
            pres = subtree_presence.get(m, path_presence.get(m))
            if pres is None:
                continue
            idx = [i for i in idx_bin if pres[i] > 0]
            if len(idx) < 30:
                continue
            tgt = u["best_basin_target"]
            conf = sum(1 for i in idx if state_rows[i]["terminal_proxy_label"] == tgt) / len(idx)
            prev = base_label[tgt] / len(idx_bin)
            comp_ctrl_rows.append(
                {
                    "entity_type": "unknown_motif",
                    "entity_id": m,
                    "compression_bin": int(b),
                    "bin_count": len(idx_bin),
                    "entity_count_in_bin": len(idx),
                    "target_label": tgt,
                    "confidence_in_bin": conf,
                    "baseline_prevalence_in_bin": prev,
                    "lift_in_bin": conf / prev if prev > 0 else 0.0,
                    "predictive_beyond_bin_baseline": int(conf > prev),
                }
            )

    # Human labeling export rows.
    example_rows = []
    for c in sorted(set(expr_labels.tolist())):
        idx = [i for i, r in enumerate(state_rows) if int(r["expr_cluster_kmeans"]) == int(c)]
        if not idx:
            continue
        sample = idx[:8]
        for i in sample:
            sub_ctr = Counter(state_rows[i]["_sub"])
            path_ctr = Counter(state_rows[i]["_pat"])
            example_rows.append(
                {
                    "expr_cluster_kmeans": int(c),
                    "chain_id": state_rows[i]["chain_id"],
                    "state_role": state_rows[i]["state_role"],
                    "terminal_proxy_label": state_rows[i]["terminal_proxy_label"],
                    "visibility_tier": state_rows[i]["visibility_tier"],
                    "state_confidence": state_rows[i]["state_confidence"],
                    "lead_to_terminal": state_rows[i]["lead_to_terminal"],
                    "top_subtree_hashes": "; ".join([k for k, _ in sub_ctr.most_common(3)]),
                    "top_path_hashes": "; ".join([k for k, _ in path_ctr.most_common(3)]),
                    "expression": state_rows[i]["expr"],
                }
            )

    # Export expression cluster rows.
    expr_export = []
    for r in state_rows:
        expr_export.append(
            {
                "chain_id": r["chain_id"],
                "state_role": r["state_role"],
                "state_layer": r["state_layer"],
                "terminal_proxy_label": r["terminal_proxy_label"],
                "visibility_tier": r["visibility_tier"],
                "state_confidence": r["state_confidence"],
                "lead_to_terminal": r["lead_to_terminal"],
                "compression_bin": r["compression_bin"],
                "expr_cluster_kmeans": r["expr_cluster_kmeans"],
                "expr_cluster_agglomerative_sample": r["expr_cluster_agglomerative_sample"],
                "expr_cluster_dbscan_sample": r["expr_cluster_dbscan_sample"],
                "expr_cluster_hdbscan_sample": r["expr_cluster_hdbscan_sample"],
            }
        )

    write_csv(EXPR_CLUSTER_CSV, expr_export)
    write_csv(TRANS_CLUSTER_CSV, transition_rows)
    write_csv(SUBTREE_CSV, subtree_rows)
    write_csv(PATH_CSV, path_rows)
    write_csv(CLUSTER_ENRICH_CSV, cluster_rows)
    write_csv(UNKNOWN_ENRICH_CSV, unknown_rows)
    write_csv(COMP_CTRL_CSV, comp_ctrl_rows)
    write_csv(EXAMPLES_CSV, example_rows)

    # Supporting snapshots from prior outputs.
    prior_snapshot = {
        "basin_predictor_scores_head": read_csv(BASIN_PRED_SCORES)[:6],
        "soft_visibility_tiers_head": read_csv(SOFT_TIER_SCORES)[:6],
        "compression_control_scores_head": read_csv(COMP_CTRL_SCORES)[:6],
        "shape_grammar_results_head": json.loads(SHAPE_GRAMMAR_RESULTS.read_text(encoding="utf-8")) if SHAPE_GRAMMAR_RESULTS.exists() else {},
    }

    # Report answers.
    # Q1 shape clusters naturally appear
    top_clusters = sorted(cluster_rows, key=lambda x: x["count"], reverse=True)[:8]
    # Q2 basin-facing
    basin_facing = sorted(cluster_rows, key=lambda x: max(x["H_family_count"], x["R_family_count"]) / max(1, x["count"]), reverse=True)[:8]
    # Q5 recurring transition moves
    trans_ctr = Counter([int(r["transition_cluster_kmeans"]) for r in transition_rows])
    top_trans = trans_ctr.most_common(8)
    # Q6 beyond compression
    comp_predictive = sum(int(r["predictive_beyond_bin_baseline"]) for r in comp_ctrl_rows)
    comp_total = len(comp_ctrl_rows)
    comp_share = comp_predictive / comp_total if comp_total else 0.0
    # Q7 new shapes to add
    add_candidates = unknown_rows[:20]

    results = {
        "safe_target_claim_tested": "Beyond the hand-defined motif list, the corpus contains automatically discovered candidate shape families and transition moves. Some of these clusters correlate with proxy basin identity or visibility tier beyond generic compression, providing new candidates for the evolving EML shape grammar.",
        "dataset": {
            "n_chains": len(records),
            "n_states": len(state_rows),
            "n_transitions": len(transition_rows),
            "label_counts_states": dict(Counter([r["terminal_proxy_label"] for r in state_rows])),
        },
        "clustering_quality": {
            "kmeans_expression": expr_metrics,
            "kmeans_transition": trans_metrics,
            "agglomerative_sample": agg_metrics,
            "dbscan_sample": db_metrics,
            "hdbscan_sample": hdb_metrics,
        },
        "report_answers": {
            "q1_shape_clusters": top_clusters,
            "q2_basin_facing_clusters": basin_facing,
            "q3_clusters_known_motif_overlap_summary": {
                "subtree_captured_share": float(mean([int(r["captured_by_known_motif"]) for r in subtree_rows])) if subtree_rows else 0.0,
                "path_captured_share": float(mean([int(r["captured_by_known_motif"]) for r in path_rows])) if path_rows else 0.0,
            },
            "q4_new_unnamed_motifs": add_candidates[:10],
            "q5_recurring_transition_moves": [{"cluster": c, "count": n} for c, n in top_trans],
            "q6_predictive_beyond_compression": {
                "predictive_rows": comp_predictive,
                "total_rows": comp_total,
                "share": comp_share,
            },
            "q7_shapes_to_add_to_dictionary": add_candidates[:15],
        },
        "prior_outputs_snapshot": prior_snapshot,
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Catalog markdown for human naming.
    cat_lines = []
    cat_lines.append("# EML Discovered Shape Catalog")
    cat_lines.append("")
    cat_lines.append("Candidate shape families discovered automatically (empirical, not laws).")
    cat_lines.append("")
    for c in top_clusters[:12]:
        cat_lines.append(f"## Cluster {c['expr_cluster_kmeans']}")
        cat_lines.append(f"- Count: `{c['count']}`")
        cat_lines.append(f"- Dominant basin: `{c['dominant_basin_label']}`")
        cat_lines.append(f"- H/R/Other: `{c['H_family_count']}/{c['R_family_count']}/{c['Other_count']}`")
        cat_lines.append(f"- Mean confidence: `{c['mean_confidence']:.4f}`")
        cat_lines.append(f"- Mean lead: `{c['mean_lead_to_terminal']:.4f}`")
        cat_lines.append(f"- Top known motifs: `{c['top_known_motifs']}`")
        cat_lines.append(f"- Top new subtree motifs: `{c['top_new_subtree_motifs']}`")
        ex = [r for r in example_rows if int(r["expr_cluster_kmeans"]) == int(c["expr_cluster_kmeans"])][:3]
        for e in ex:
            cat_lines.append(f"- Example ({e['state_role']}): `{e['expression']}`")
        cat_lines.append("")
    CATALOG_MD.write_text("\n".join(cat_lines) + "\n", encoding="utf-8")

    # Main report.
    lines = []
    lines.append("# EML Unsupervised Shape Discovery Report")
    lines.append("")
    lines.append("## 1. What shape clusters naturally appear in the corpus?")
    for c in top_clusters[:6]:
        lines.append(
            f"- Cluster {c['expr_cluster_kmeans']}: n={c['count']}, dominant={c['dominant_basin_label']}, mean_conf={c['mean_confidence']:.3f}, mean_lead={c['mean_lead_to_terminal']:.3f}"
        )
    lines.append("")
    lines.append("## 2. Which clusters are basin-facing?")
    for c in basin_facing[:6]:
        frac_h = c["H_family_count"] / max(1, c["count"])
        frac_r = c["R_family_count"] / max(1, c["count"])
        lines.append(f"- Cluster {c['expr_cluster_kmeans']}: H_share={frac_h:.3f}, R_share={frac_r:.3f}, dominant={c['dominant_basin_label']}")
    lines.append("")
    lines.append("## 3. Which clusters correspond to known motifs?")
    cap_sub = float(mean([int(r["captured_by_known_motif"]) for r in subtree_rows])) if subtree_rows else 0.0
    cap_path = float(mean([int(r["captured_by_known_motif"]) for r in path_rows])) if path_rows else 0.0
    lines.append(f"- Frequent subtree motifs captured by known motif list: `{cap_sub:.3f}` share.")
    lines.append(f"- Frequent path motifs captured by known motif list: `{cap_path:.3f}` share.")
    lines.append("")
    lines.append("## 4. Which clusters suggest new motifs we have not named yet?")
    for r in add_candidates[:8]:
        lines.append(
            f"- {r['motif_type']} `{r['motif_hash']}`: support={r['support']:.4f}, basin_target={r['best_basin_target']} (lift={r['best_basin_lift']:.3f}), visibility_target={r['best_visibility_target']} (lift={r['best_visibility_lift']:.3f})"
        )
    lines.append("")
    lines.append("## 5. Which transition moves recur most often?")
    for c, n in top_trans[:8]:
        lines.append(f"- Transition cluster {c}: count={n}")
    lines.append("")
    lines.append("## 6. Do discovered motifs remain predictive beyond compression?")
    lines.append(
        f"- Compression-controlled validation: {comp_predictive}/{comp_total} rows predictive beyond bin baseline (share={comp_share:.3f})."
    )
    lines.append("")
    lines.append("## 7. Which new shapes should be added to the grammar dictionary?")
    lines.append("- Prioritize the top unknown motifs listed above and in `EML_DISCOVERED_SHAPE_CATALOG.md` for manual naming.")
    lines.append("")
    lines.append("## Safe interpretation")
    lines.append(results["safe_target_claim_tested"])
    lines.append("")
    lines.append("## Caveats")
    lines.append("- Discovered clusters are candidate shape families, not laws.")
    lines.append("- No causality claim is made from clustering/enrichment.")
    lines.append("- No universality claim is made beyond the tested corpus.")
    lines.append("- R1-specific conclusions remain low-support.")
    lines.append("- No Lean core or theorem-stack changes were made.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {EXPR_CLUSTER_CSV}")
    print(f"Wrote {TRANS_CLUSTER_CSV}")
    print(f"Wrote {SUBTREE_CSV}")
    print(f"Wrote {PATH_CSV}")
    print(f"Wrote {CLUSTER_ENRICH_CSV}")
    print(f"Wrote {UNKNOWN_ENRICH_CSV}")
    print(f"Wrote {COMP_CTRL_CSV}")
    print(f"Wrote {EXAMPLES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {CATALOG_MD}")


if __name__ == "__main__":
    main()
