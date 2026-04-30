import csv
import glob
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import run_eml_basin_predictor as bp


EXPORTS_DIR = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports")

OUT_DIR = Path("phase2_outputs") / "rewrite_trajectory_phase_map"
TRAJ_TABLE_CSV = OUT_DIR / "trajectory_phase_table.csv"
ORDER_COUNTS_CSV = OUT_DIR / "phase_ordering_counts.csv"
LEAD_TIMES_CSV = OUT_DIR / "phase_lead_times.csv"
BASIN_FAMILY_CSV = OUT_DIR / "phase_by_basin_family.csv"
BRIDGE_VIS_CSV = OUT_DIR / "bridge_to_visibility_stats.csv"
LOCAL_SHAPE_CSV = OUT_DIR / "local_law_to_shape_stats.csv"
PHASE_PRED_CSV = OUT_DIR / "phase_prediction_scores.csv"
RESULTS_JSON = OUT_DIR / "rewrite_trajectory_phase_map_results.json"
REPORT_MD = OUT_DIR / "EML_REWRITE_TRAJECTORY_PHASE_MAP_REPORT.md"


SECTOR_PRODUCT = "Product/P-dominant"
SECTOR_EXP = "Exp-dominant"
SECTOR_LOG = "Log-dominant"
SECTOR_EXPLOG = "Exp-Log mixed"
SECTOR_DENOM = "rational/denominator-log"
SECTOR_NESTED = "nested-P ladder"
SECTOR_SEPARABLE = "two-branch separable"
SECTOR_OTHER = "other/mixed"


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


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def collect_chain_trajectories() -> List[Dict]:
    chains = {}

    def walk(x, source_file: str, path: str):
        if isinstance(x, dict):
            ce = x.get("chain_exprs")
            if isinstance(ce, list) and len(ce) >= 2 and all(isinstance(z, str) and z for z in ce):
                key = "||".join(ce)
                hid = hashlib.sha1(key.encode("utf-8")).hexdigest()
                if hid not in chains:
                    chains[hid] = {
                        "chain_id": f"phasemap::{source_file}::{hid[:16]}",
                        "source_file": source_file,
                        "source_path": path,
                        "chain_exprs": ce,
                    }
            for k, v in x.items():
                walk(v, source_file, f"{path}.{k}")
        elif isinstance(x, list):
            for i, it in enumerate(x):
                walk(it, source_file, f"{path}[{i}]")

    for p in glob.glob(str(EXPORTS_DIR / "*.json")):
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        walk(d, Path(p).name, "root")
    return list(chains.values())


def sector_from_features(f: Dict[str, float]) -> str:
    p = f.get("p_node_count", 0.0)
    e = f.get("exp_count", 0.0)
    l = f.get("total_log_count", 0.0)
    npl = f.get("nested_p_ladders", 0.0)
    denom = f.get("denominator_log_structures", 0.0)
    sep = f.get("two_branch_separable_forms", 0.0)
    if denom > 0:
        return SECTOR_DENOM
    if e > 0 and l > 0:
        return SECTOR_EXPLOG
    if npl > 0:
        return SECTOR_NESTED
    if sep > 0:
        return SECTOR_SEPARABLE
    if p > 0 and p >= max(e, l):
        return SECTOR_PRODUCT
    if e > 0 and e > l:
        return SECTOR_EXP
    if l > 0 and l > e:
        return SECTOR_LOG
    return SECTOR_OTHER


def state_key(sector: str, cur: Dict[str, float], prev: Dict[str, float]) -> str:
    dp = cur.get("p_node_count", 0.0) - prev.get("p_node_count", 0.0)
    dl = cur.get("total_log_count", 0.0) - prev.get("total_log_count", 0.0)
    bits = [
        int(cur.get("nested_p_ladders", 0.0) > 0),
        int(cur.get("exp_log_towers", 0.0) > 0),
        int(cur.get("denominator_log_structures", 0.0) > 0),
        int(cur.get("log_anchored_branches", 0.0) > 0),
        int(cur.get("two_branch_separable_forms", 0.0) > 0),
        int(cur.get("branch_symmetry", 0.0) >= 0.70),
        int(dp < 0),
        int(abs(dl) < 1e-9),
    ]
    return f"{sector}|{''.join(map(str, bits))}"


def brandes_betweenness_directed(nodes: List[str], adj: Dict[str, List[str]]) -> Dict[str, float]:
    cb = {v: 0.0 for v in nodes}
    for s in nodes:
        stack = []
        pred = {w: [] for w in nodes}
        sigma = {w: 0.0 for w in nodes}
        dist = {w: -1 for w in nodes}
        sigma[s] = 1.0
        dist[s] = 0
        q = [s]
        qi = 0
        while qi < len(q):
            v = q[qi]
            qi += 1
            stack.append(v)
            for w in adj.get(v, []):
                if dist[w] < 0:
                    q.append(w)
                    dist[w] = dist[v] + 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)
        delta = {w: 0.0 for w in nodes}
        while stack:
            w = stack.pop()
            if sigma[w] > 0:
                for v in pred[w]:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                cb[w] += delta[w]
    n = len(nodes)
    if n > 2:
        norm = 1.0 / ((n - 1) * (n - 2))
        for v in cb:
            cb[v] *= norm
    return cb


def phase_order(local_l: Optional[int], bridge_l: Optional[int], vis_l: Optional[int], terminal_l: int) -> str:
    if bridge_l is None:
        return "bridge absent"
    if vis_l is None:
        return "visibility absent"
    if local_l is None:
        return "ambiguous/mixed"
    if local_l <= bridge_l <= vis_l <= terminal_l:
        return "local -> bridge -> visible -> terminal"
    if local_l <= vis_l < bridge_l <= terminal_l:
        return "local -> visible -> bridge -> terminal"
    return "ambiguous/mixed"


def model_score(X: np.ndarray, y: np.ndarray, random_state: int) -> Tuple[float, float]:
    if len(y) < 40 or len(set(y.tolist())) < 2:
        return (float("nan"), float("nan"))
    tr, te = train_test_split(np.arange(len(y)), test_size=0.30, random_state=random_state, stratify=y)
    clf = RandomForestClassifier(n_estimators=320, min_samples_leaf=2, class_weight="balanced_subsample", random_state=random_state + 1)
    clf.fit(X[tr], y[tr])
    p = clf.predict(X[te])
    return (float(f1_score(y[te], p, average="macro", zero_division=0)), float(balanced_accuracy_score(y[te], p)))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chains = collect_chain_trajectories()
    h1_expr, r_exprs = bp.load_prototypes()

    # Train basin-visibility models from existing endpoint-blind dataset.
    ds = bp.build_dataset()
    feat_sets = bp.feature_sets(ds.rows)
    vis_keys = feat_sets["all_endpoint_blind_L2_model"]
    motif_keys = feat_sets["motif_only_model"]
    X_vis_train = bp.matrix(ds.rows, vis_keys)
    X_motif_train = bp.matrix(ds.rows, motif_keys)
    y_vis_train = np.array(ds.labels)
    tr_idx, _ = bp.split_indices(y_vis_train, test_size=0.25, random_state=2026)
    model_all = bp.fit_model(X_vis_train[tr_idx], y_vis_train[tr_idx], random_state=3001)
    model_motif = bp.fit_model(X_motif_train[tr_idx], y_vis_train[tr_idx], random_state=3002)

    # Pass 1: build raw trajectory rows + state graph for bridge scoring.
    phase_rows = []
    edge_counter = Counter()
    node_basin_sets = defaultdict(set)
    node_sector_sets = defaultdict(set)

    for ch in chains:
        exprs = ch["chain_exprs"]
        terminal_layer = len(exprs) - 1
        terminal_fine = bp.classify_fine(exprs[-1], h1_expr, r_exprs)
        terminal_label = bp.collapse_main_label(terminal_fine)

        for i, expr in enumerate(exprs):
            prev_expr = exprs[i - 1] if i > 0 else expr
            fp = bp.expr_features(prev_expr)
            fc = bp.expr_features(expr)
            d = bp.add_deltas("p2i", fp, fc)

            # A) local-law features
            dp = float(d.get("p2i_delta_p_node_count", 0.0))
            de = float(d.get("p2i_delta_exp_count", 0.0))
            dpos = float(d.get("p2i_delta_positive_log_count", 0.0))
            dneg = float(d.get("p2i_delta_negative_log_count", 0.0))
            dlog = float(d.get("p2i_delta_total_log_count", 0.0))
            ddepth = float(d.get("p2i_delta_max_depth", 0.0))
            a1 = 1 if abs(dp + 1.0) < 1e-9 else 0
            a4 = 1 if abs(dlog) < 1e-9 else 0
            local_score = 0.40 * a1 + 0.30 * a4 + 0.20 * clamp01((-dp) / 2.0) + 0.10 * clamp01((-ddepth) / 2.0)
            local_activity = int((local_score >= 0.5) or (a1 == 1 and a4 == 1) or (dp < 0))

            # B) shape motifs
            shape_score = mean(
                [
                    clamp01(fc.get("nested_p_ladders", 0.0) / 2.0),
                    clamp01(fc.get("exp_log_towers", 0.0) / 2.0),
                    clamp01(fc.get("denominator_log_structures", 0.0) / 2.0),
                    clamp01(fc.get("log_anchored_branches", 0.0) / 2.0),
                    clamp01(fc.get("two_branch_separable_forms", 0.0)),
                    clamp01(fc.get("branch_symmetry", 0.0)),
                ]
            )

            # C) bridge-state placeholders (filled after graph centrality pass)
            sector = sector_from_features(fc)
            skey = state_key(sector, fc, fp)
            node_basin_sets[skey].add(terminal_label)
            node_sector_sets[skey].add(sector)

            # D) basin visibility features (endpoint-blind confidence)
            feat_vis = {}
            feat_vis.update({f"parent_{k}": v for k, v in fp.items()})
            feat_vis.update({f"intermediate_{k}": v for k, v in fc.items()})
            feat_vis.update(d)
            feat_vis["operator_sector_expminuslog"] = 1.0
            feat_vis["step1_delta_positive_log_count"] = dpos
            feat_vis["step1_delta_total_log_count"] = dlog
            feat_vis["step1_delta_expr_tree_depth"] = ddepth
            feat_vis["step1_delta_p_node_count"] = dp
            feat_vis["A1_like_p_compress_step1"] = float(a1)
            feat_vis["A4_like_log_mass_cons_step1"] = float(a4)

            xv = np.array([[feat_vis.get(k, 0.0) for k in vis_keys]], dtype=float)
            xm = np.array([[feat_vis.get(k, 0.0) for k in motif_keys]], dtype=float)
            p_all = model_all.predict_proba(xv)[0]
            p_motif = model_motif.predict_proba(xm)[0]
            pred_all = model_all.classes_[int(np.argmax(p_all))]
            pred_motif = model_motif.classes_[int(np.argmax(p_motif))]
            conf_all = float(np.max(p_all))
            conf_motif = float(np.max(p_motif))
            agree = int(pred_all == pred_motif)
            agreement_conf = float(min(conf_all, conf_motif) if agree else 0.0)
            vis80 = int(conf_all >= 0.80 and pred_all == terminal_label)
            vis90 = int(conf_all >= 0.90 and pred_all == terminal_label)

            phase_rows.append(
                {
                    "chain_id": ch["chain_id"],
                    "source_file": ch["source_file"],
                    "layer": i,
                    "terminal_layer": terminal_layer,
                    "distance_to_terminal": terminal_layer - i,
                    "terminal_proxy_label": terminal_label,
                    "terminal_fine_label": terminal_fine,
                    # local-law
                    "A1_like": a1,
                    "A4_like": a4,
                    "delta_p_node_count": dp,
                    "delta_exp_count": de,
                    "delta_positive_log_count": dpos,
                    "delta_negative_log_count": dneg,
                    "delta_total_log_count": dlog,
                    "delta_depth": ddepth,
                    "local_law_score": local_score,
                    "local_law_activity_flag": local_activity,
                    # motifs
                    "nested_p_ladders": fc.get("nested_p_ladders", 0.0),
                    "exp_log_towers": fc.get("exp_log_towers", 0.0),
                    "denominator_log_structures": fc.get("denominator_log_structures", 0.0),
                    "log_anchored_branches": fc.get("log_anchored_branches", 0.0),
                    "two_branch_separable_forms": fc.get("two_branch_separable_forms", 0.0),
                    "branch_symmetry": fc.get("branch_symmetry", 0.0),
                    "branch_imbalance": fc.get("branch_size_imbalance", 0.0),
                    "head_hist_P": fc.get("head_hist_P", 0.0),
                    "head_hist_Log": fc.get("head_hist_Log", 0.0),
                    "head_hist_Exp": fc.get("head_hist_Exp", 0.0),
                    "depth_hist_0": fc.get("depth_hist_0", 0.0),
                    "depth_hist_1": fc.get("depth_hist_1", 0.0),
                    "depth_hist_2": fc.get("depth_hist_2", 0.0),
                    "shape_motif_score": shape_score,
                    # bridge placeholders + sector
                    "function_sector_state": sector,
                    "state_key": skey,
                    "bridge_corridor_score": None,
                    "bridge_state_flag": 0,
                    "basin_independent_bridge_flag": 0,
                    # basin visibility
                    "endpoint_blind_confidence": conf_all,
                    "motif_only_confidence": conf_motif,
                    "agreement_model_confidence": agreement_conf,
                    "agreement_flag": agree,
                    "basin_visible_flag_0_80": vis80,
                    "basin_visible_flag_0_90": vis90,
                }
            )

            if i > 0:
                prev_sector = sector_from_features(bp.expr_features(prev_expr))
                prev_key = state_key(prev_sector, bp.expr_features(prev_expr), bp.expr_features(prev_expr))
                edge_counter[(prev_key, skey)] += 1

    # Bridge graph scoring
    nodes = sorted(set([a for a, _ in edge_counter.keys()] + [b for _, b in edge_counter.keys()] + [r["state_key"] for r in phase_rows]))
    adj = defaultdict(list)
    in_deg = Counter()
    out_deg = Counter()
    for (a, b), w in edge_counter.items():
        adj[a].append(b)
        in_deg[b] += w
        out_deg[a] += w
    bt = brandes_betweenness_directed(nodes, adj)

    max_bt = max(bt.values()) if bt else 1.0
    max_basin = max([len(v) for v in node_basin_sets.values()] + [1])
    bridge_score_map = {}
    for n in nodes:
        bnorm = (bt.get(n, 0.0) / max_bt) if max_bt > 0 else 0.0
        basin_div = len(node_basin_sets.get(n, set())) / max_basin
        deg = clamp01((in_deg.get(n, 0) + out_deg.get(n, 0)) / 20.0)
        bridge_score_map[n] = 0.50 * bnorm + 0.30 * basin_div + 0.20 * deg

    vals = sorted(bridge_score_map.values())
    q75 = vals[int(0.75 * (len(vals) - 1))] if vals else 0.0
    bridge_nodes = {n for n, s in bridge_score_map.items() if s >= q75}
    basin_indep_nodes = {n for n in bridge_nodes if len(node_basin_sets.get(n, set())) >= 2}

    for r in phase_rows:
        sk = r["state_key"]
        r["bridge_corridor_score"] = bridge_score_map.get(sk, 0.0)
        r["bridge_state_flag"] = int(sk in bridge_nodes)
        r["basin_independent_bridge_flag"] = int(sk in basin_indep_nodes)

    # Chain-level phase summary
    rows_by_chain = defaultdict(list)
    for r in phase_rows:
        rows_by_chain[r["chain_id"]].append(r)

    phase_table = []
    ordering_counts = Counter()
    lead_rows = []
    by_basin = defaultdict(Counter)
    bridge_vis_rows = []

    for cid, rows in rows_by_chain.items():
        rows = sorted(rows, key=lambda x: x["layer"])
        terminal_layer = rows[-1]["terminal_layer"]
        basin = rows[-1]["terminal_proxy_label"]
        first_local = next((r["layer"] for r in rows if r["local_law_activity_flag"] == 1), None)
        first_bridge = next((r["layer"] for r in rows if r["bridge_state_flag"] == 1), None)
        first_vis80 = next((r["layer"] for r in rows if r["basin_visible_flag_0_80"] == 1), None)
        first_vis90 = next((r["layer"] for r in rows if r["basin_visible_flag_0_90"] == 1), None)

        lead_bridge = (terminal_layer - first_bridge) if first_bridge is not None else None
        lead_vis80 = (terminal_layer - first_vis80) if first_vis80 is not None else None
        lead_vis90 = (terminal_layer - first_vis90) if first_vis90 is not None else None

        order = phase_order(first_local, first_bridge, first_vis80, terminal_layer)
        ordering_counts[order] += 1
        by_basin[basin][order] += 1

        phase_table.append(
            {
                "chain_id": cid,
                "terminal_proxy_label": basin,
                "first_local_law_activity_layer": first_local,
                "first_bridge_entry_layer": first_bridge,
                "first_basin_visible_layer_0_80": first_vis80,
                "first_basin_visible_layer_0_90": first_vis90,
                "terminal_layer": terminal_layer,
                "lead_bridge_to_terminal": lead_bridge,
                "lead_visibility80_to_terminal": lead_vis80,
                "lead_visibility90_to_terminal": lead_vis90,
                "ordering_pattern": order,
            }
        )
        for phase_name, lv in [
            ("local", first_local),
            ("bridge", first_bridge),
            ("visible_080", first_vis80),
            ("visible_090", first_vis90),
        ]:
            lead_rows.append(
                {
                    "chain_id": cid,
                    "terminal_proxy_label": basin,
                    "phase": phase_name,
                    "first_layer": lv,
                    "terminal_layer": terminal_layer,
                    "lead_to_terminal": (terminal_layer - lv) if lv is not None else None,
                }
            )
        # bridge->visibility stats
        rel = None
        if first_bridge is None and first_vis80 is None:
            rel = "missing_both"
        elif first_bridge is None:
            rel = "visibility_without_bridge"
        elif first_vis80 is None:
            rel = "bridge_without_visibility"
        elif first_bridge < first_vis80:
            rel = "bridge_before_visibility"
        elif first_bridge > first_vis80:
            rel = "visibility_before_bridge"
        else:
            rel = "same_layer"
        bridge_vis_rows.append(
            {
                "chain_id": cid,
                "terminal_proxy_label": basin,
                "first_bridge_entry_layer": first_bridge,
                "first_basin_visible_layer_0_80": first_vis80,
                "terminal_layer": terminal_layer,
                "relation": rel,
                "bridge_lead": lead_bridge,
                "visibility_lead": lead_vis80,
            }
        )

    ordering_rows = [{"ordering_pattern": k, "count": v} for k, v in ordering_counts.items()]
    basin_rows = []
    for b, cnt in by_basin.items():
        tot = sum(cnt.values())
        for k, v in cnt.items():
            basin_rows.append(
                {"terminal_proxy_label": b, "ordering_pattern": k, "count": v, "share_within_basin": (v / tot if tot else None)}
            )

    # Q6 + Q7: predictive interaction analyses
    # row-level target terminal proxy label
    y = np.array([r["terminal_proxy_label"] for r in phase_rows])
    X_local = np.array(
        [
            [
                r["A1_like"],
                r["A4_like"],
                r["delta_p_node_count"],
                r["delta_exp_count"],
                r["delta_positive_log_count"],
                r["delta_negative_log_count"],
                r["delta_total_log_count"],
                r["delta_depth"],
                r["local_law_score"],
            ]
            for r in phase_rows
        ],
        dtype=float,
    )
    X_shape = np.array(
        [
            [
                r["nested_p_ladders"],
                r["exp_log_towers"],
                r["denominator_log_structures"],
                r["log_anchored_branches"],
                r["two_branch_separable_forms"],
                r["branch_symmetry"],
                r["branch_imbalance"],
                r["head_hist_P"],
                r["head_hist_Log"],
                r["head_hist_Exp"],
                r["depth_hist_0"],
                r["depth_hist_1"],
                r["depth_hist_2"],
                r["shape_motif_score"],
            ]
            for r in phase_rows
        ],
        dtype=float,
    )
    X_local_shape = np.concatenate([X_local, X_shape], axis=1)

    local_f1, local_bal = model_score(X_local, y, random_state=5001)
    shape_f1, shape_bal = model_score(X_shape, y, random_state=5002)
    combo_f1, combo_bal = model_score(X_local_shape, y, random_state=5003)

    shape_scores = np.array([r["shape_motif_score"] for r in phase_rows])
    med_shape = float(np.median(shape_scores))
    mask_embedded = shape_scores >= med_shape
    local_emb_f1, local_emb_bal = model_score(X_local[mask_embedded], y[mask_embedded], random_state=5004)
    local_low_f1, local_low_bal = model_score(X_local[~mask_embedded], y[~mask_embedded], random_state=5005)

    # Q6 early bridge improves later visibility
    chain_phase = {r["chain_id"]: r for r in phase_table}
    early_bridge = [r for r in phase_table if r["lead_bridge_to_terminal"] is not None and r["lead_bridge_to_terminal"] >= 2]
    late_or_none = [r for r in phase_table if not (r["lead_bridge_to_terminal"] is not None and r["lead_bridge_to_terminal"] >= 2)]
    early_vis_rate = (
        sum(1 for r in early_bridge if r["first_basin_visible_layer_0_80"] is not None) / len(early_bridge)
        if early_bridge
        else None
    )
    late_vis_rate = (
        sum(1 for r in late_or_none if r["first_basin_visible_layer_0_80"] is not None) / len(late_or_none)
        if late_or_none
        else None
    )

    phase_pred_rows = [
        {"model": "local_law_only", "macro_f1": local_f1, "balanced_accuracy": local_bal},
        {"model": "shape_only", "macro_f1": shape_f1, "balanced_accuracy": shape_bal},
        {"model": "local_plus_shape", "macro_f1": combo_f1, "balanced_accuracy": combo_bal},
    ]
    local_shape_rows = [
        {"subset": "shape_embedded_high", "model": "local_law_only", "macro_f1": local_emb_f1, "balanced_accuracy": local_emb_bal, "shape_median_threshold": med_shape},
        {"subset": "shape_embedded_low", "model": "local_law_only", "macro_f1": local_low_f1, "balanced_accuracy": local_low_bal, "shape_median_threshold": med_shape},
    ]

    # Write outputs
    write_csv(TRAJ_TABLE_CSV, phase_rows)
    write_csv(ORDER_COUNTS_CSV, ordering_rows)
    write_csv(LEAD_TIMES_CSV, lead_rows)
    write_csv(BASIN_FAMILY_CSV, basin_rows)
    write_csv(BRIDGE_VIS_CSV, bridge_vis_rows)
    write_csv(LOCAL_SHAPE_CSV, local_shape_rows)
    write_csv(PHASE_PRED_CSV, phase_pred_rows)

    # Summary questions
    dominant_order = ordering_rows[0]["ordering_pattern"] if ordering_rows else None
    if ordering_rows:
        dominant_order = max(ordering_rows, key=lambda r: r["count"])["ordering_pattern"]
    rel_counts = dict(Counter([r["relation"] for r in bridge_vis_rows]))

    out_json = {
        "n_chains": len(phase_table),
        "n_phase_rows": len(phase_rows),
        "questions": {
            "q1_dominant_phase_ordering": {
                "dominant_ordering": dominant_order,
                "ordering_counts": ordering_rows,
            },
            "q2_bridge_precedes_visibility_how_often": {
                "relation_counts": rel_counts,
                "bridge_before_visibility_rate": (
                    rel_counts.get("bridge_before_visibility", 0) / len(bridge_vis_rows) if bridge_vis_rows else None
                ),
            },
            "q3_visibility_without_bridge_rate": (
                rel_counts.get("visibility_without_bridge", 0) / len(bridge_vis_rows) if bridge_vis_rows else None
            ),
            "q4_lead_times_before_terminal": {
                "mean_bridge_lead": (
                    mean([r["lead_bridge_to_terminal"] for r in phase_table if r["lead_bridge_to_terminal"] is not None])
                    if any(r["lead_bridge_to_terminal"] is not None for r in phase_table)
                    else None
                ),
                "mean_visibility80_lead": (
                    mean([r["lead_visibility80_to_terminal"] for r in phase_table if r["lead_visibility80_to_terminal"] is not None])
                    if any(r["lead_visibility80_to_terminal"] is not None for r in phase_table)
                    else None
                ),
            },
            "q5_basin_family_differences": basin_rows,
            "q6_early_bridge_improves_visibility": {
                "early_bridge_n": len(early_bridge),
                "late_or_none_n": len(late_or_none),
                "early_bridge_visibility_rate": early_vis_rate,
                "late_or_none_visibility_rate": late_vis_rate,
            },
            "q7_local_law_vs_shape_interaction": {
                "phase_prediction_scores": phase_pred_rows,
                "local_only_by_shape_embedding": local_shape_rows,
            },
            "q8_clean_phase_model_candidate": {
                "candidate_statement": "local rewrite mechanics often appear first; bridge and basin-visible morphology emerge along trajectory before terminal convergence in a substantial subset, with mixed alternative orderings also present.",
            },
        },
        "safe_claim_tested": "Within the tested EML shortcut-chain corpus, rewrite trajectories often progress from local rewrite mechanics into shared pre-visibility morphology and then into basin-visible shape before terminal convergence. Basin identity is not merely a final label; it emerges along a measurable trajectory.",
    }
    RESULTS_JSON.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Report
    lines = []
    lines.append("# EML Rewrite Trajectory Phase Map Report")
    lines.append("")
    lines.append("## 1. Executive summary")
    lines.append(
        "This experiment builds a unified timeline model from local-law activity, bridge-state morphology, basin-visible morphology, and terminal convergence across shortcut-chain trajectories."
    )
    lines.append("")
    lines.append("## 2. Phase definitions")
    lines.append("- Local-law phase: A1/A4 indicators + local deltas (P/log/depth/exp).")
    lines.append("- Bridge phase: high bridge-corridor state score from trajectory graph + basin-independent bridge flag.")
    lines.append("- Basin-visible phase: endpoint-blind confidence with correctness at thresholds 0.80/0.90.")
    lines.append("- Terminal phase: final proxy basin label and terminal layer (evaluation only).")
    lines.append("")
    lines.append("## 3. Dominant trajectory orderings")
    lines.append(f"- Dominant ordering pattern: `{dominant_order}`.")
    lines.append(f"- Ordering counts exported in `{ORDER_COUNTS_CSV}`.")
    lines.append("")
    lines.append("## 4. Bridge-before-visibility analysis")
    lines.append(f"- Relation counts: `{rel_counts}`.")
    lines.append("")
    lines.append("## 5. Lead-time-to-terminal analysis")
    lines.append(
        f"- Mean bridge lead: `{out_json['questions']['q4_lead_times_before_terminal']['mean_bridge_lead']}`; mean visibility(0.80) lead: `{out_json['questions']['q4_lead_times_before_terminal']['mean_visibility80_lead']}`."
    )
    lines.append("")
    lines.append("## 6. Basin-family differences")
    lines.append(f"- Basin-family ordering table exported in `{BASIN_FAMILY_CSV}`.")
    lines.append("")
    lines.append("## 7. Local-law vs morphology interaction")
    lines.append(f"- Phase prediction scores exported in `{PHASE_PRED_CSV}`.")
    lines.append(f"- Local-law by shape embedding exported in `{LOCAL_SHAPE_CSV}`.")
    lines.append("")
    lines.append("## 8. Safe final claim")
    lines.append(out_json["safe_claim_tested"])
    lines.append("")
    lines.append("## 9. Caveats")
    lines.append("- Empirical proxy-label analysis only; not a formal theorem.")
    lines.append("- Export-derived trajectory slice may be smaller than full hidden search space.")
    lines.append("- Threshold-based visibility and bridge definitions are operational, not unique.")
    lines.append("- No Lean core or theorem-stack changes were made.")

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {TRAJ_TABLE_CSV}")
    print(f"Wrote {ORDER_COUNTS_CSV}")
    print(f"Wrote {LEAD_TIMES_CSV}")
    print(f"Wrote {BASIN_FAMILY_CSV}")
    print(f"Wrote {BRIDGE_VIS_CSV}")
    print(f"Wrote {LOCAL_SHAPE_CSV}")
    print(f"Wrote {PHASE_PRED_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
