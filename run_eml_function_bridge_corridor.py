import csv
import glob
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import run_eml_basin_predictor as bp


EXPORTS_DIR = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports")
SHORTCUT_JSON = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports\shortcut_chain_records.json")

OUT_DIR = Path("phase2_outputs") / "function_bridge_corridor"
SECTOR_EXPR_CSV = OUT_DIR / "function_sector_by_expression.csv"
SECTOR_EDGE_CSV = OUT_DIR / "sector_transition_edges.csv"
BRIDGE_SCORE_CSV = OUT_DIR / "bridge_corridor_scores.csv"
CENTRALITY_CSV = OUT_DIR / "bridge_centrality_scores.csv"
CONVERGENCE_CSV = OUT_DIR / "cross_sector_convergence.csv"
TRANSLATION_CSV = OUT_DIR / "sector_translation_paths.csv"
BRIDGE_VIS_CSV = OUT_DIR / "bridge_vs_basin_visibility.csv"
RESULTS_JSON = OUT_DIR / "function_bridge_corridor_results.json"
REPORT_MD = OUT_DIR / "EML_FUNCTION_BRIDGE_CORRIDOR_REPORT.md"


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


def collect_chain_expr_trajectories() -> List[List[str]]:
    chains = {}

    def walk(x):
        if isinstance(x, dict):
            ce = x.get("chain_exprs")
            if isinstance(ce, list) and len(ce) >= 2 and all(isinstance(z, str) and z for z in ce):
                key = "||".join(ce)
                hid = hashlib.sha1(key.encode("utf-8")).hexdigest()
                chains[hid] = ce
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for it in x:
                walk(it)

    for p in glob.glob(str(EXPORTS_DIR / "*.json")):
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        walk(d)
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


def motif_vector(cur: Dict[str, float], prev: Dict[str, float]) -> Dict[str, float]:
    dp = cur.get("p_node_count", 0.0) - prev.get("p_node_count", 0.0)
    dl = cur.get("total_log_count", 0.0) - prev.get("total_log_count", 0.0)
    return {
        "nested_p_ladder_count": float(cur.get("nested_p_ladders", 0.0)),
        "exp_log_tower_count": float(cur.get("exp_log_towers", 0.0)),
        "denominator_log_count": float(cur.get("denominator_log_structures", 0.0)),
        "log_anchored_branch_count": float(cur.get("log_anchored_branches", 0.0)),
        "two_branch_separable_count": float(cur.get("two_branch_separable_forms", 0.0)),
        "branch_symmetry": float(cur.get("branch_symmetry", 0.0)),
        "branch_imbalance": float(cur.get("branch_size_imbalance", 0.0)),
        "p_node_compression": 1.0 if dp < 0 else 0.0,
        "log_mass_conservation": 1.0 if abs(dl) < 1e-9 else 0.0,
    }


def sector_change_type(a: str, b: str) -> str:
    canonical = {SECTOR_EXPLOG, SECTOR_DENOM, SECTOR_SEPARABLE}
    if a == b:
        return "same_sector"
    if a == SECTOR_OTHER and b in canonical:
        return "mixed_to_canonical"
    if a in canonical and b == SECTOR_OTHER:
        return "canonical_to_mixed"
    if a in {SECTOR_PRODUCT, SECTOR_NESTED} and b in canonical:
        return "sector_merge"
    if a in canonical and b in {SECTOR_PRODUCT, SECTOR_NESTED}:
        return "sector_split"
    return "sector_shift"


def state_key(sector: str, m: Dict[str, float]) -> str:
    bits = [
        int(m["nested_p_ladder_count"] > 0),
        int(m["exp_log_tower_count"] > 0),
        int(m["denominator_log_count"] > 0),
        int(m["log_anchored_branch_count"] > 0),
        int(m["two_branch_separable_count"] > 0),
        int(m["branch_symmetry"] >= 0.70),
        int(m["p_node_compression"] > 0),
        int(m["log_mass_conservation"] > 0),
    ]
    return f"{sector}|{''.join(map(str,bits))}"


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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Build expression+transition records from shortcut chains.
    payload = json.loads(SHORTCUT_JSON.read_text(encoding="utf-8"))
    records = payload["records"]
    h1_expr, r_exprs = bp.load_prototypes()

    expr_rows = []
    edge_rows = []
    inter_state_parent_sectors = defaultdict(list)
    translation_counter = Counter()

    node_sector_sources_in = defaultdict(set)
    node_basin_targets_out = defaultdict(set)
    node_sector_pass = defaultdict(set)
    edge_counter = Counter()

    bridge_vis_rows = []

    # Load endpoint-blind predictor model for basin visibility comparison.
    ds = bp.build_dataset()
    feat_sets = bp.feature_sets(ds.rows)
    X_full = bp.matrix(ds.rows, feat_sets["all_endpoint_blind_L2_model"])
    y_full = np.array(ds.labels)
    tr, _ = bp.split_indices(y_full, test_size=0.25, random_state=2026)
    model_vis = bp.fit_model(X_full[tr], y_full[tr], random_state=3001)
    vis_keys = feat_sets["all_endpoint_blind_L2_model"]

    # Precompute predictor function for state visibility at a layer from prev->cur
    def build_endpoint_blind_features(prev_expr: str, cur_expr: str) -> Dict[str, float]:
        fp = bp.expr_features(prev_expr)
        fc = bp.expr_features(cur_expr)
        feat = {}
        feat.update({f"parent_{k}": v for k, v in fp.items()})
        feat.update({f"intermediate_{k}": v for k, v in fc.items()})
        feat.update(bp.add_deltas("p2i", fp, fc))
        feat["operator_sector_expminuslog"] = 1.0
        feat["step1_delta_positive_log_count"] = float(fc.get("positive_log_count", 0.0) - fp.get("positive_log_count", 0.0))
        feat["step1_delta_total_log_count"] = float(fc.get("total_log_count", 0.0) - fp.get("total_log_count", 0.0))
        feat["step1_delta_expr_tree_depth"] = float(fc.get("max_depth", 0.0) - fp.get("max_depth", 0.0))
        feat["step1_delta_p_node_count"] = float(fc.get("p_node_count", 0.0) - fp.get("p_node_count", 0.0))
        feat["A1_like_p_compress_step1"] = 1.0 if abs(feat["step1_delta_p_node_count"] + 1.0) < 1e-9 else 0.0
        feat["A4_like_log_mass_cons_step1"] = 1.0 if abs(feat["step1_delta_total_log_count"]) < 1e-9 else 0.0
        return feat

    chain_exprs_for_lead = collect_chain_expr_trajectories()
    chain_expr_map = {"||".join(c): c for c in chain_exprs_for_lead}

    # Main pass
    for rec in records:
        chain_id = rec["chain_id"]
        p_expr = rec["parent_expr"]
        i_expr = rec["intermediate_expr"]
        c_expr = rec["child_expr"]
        p_layer = int(float(rec.get("parent_layer", 0) or 0))
        i_layer = int(float(rec.get("intermediate_layer", 0) or 0))
        c_layer = int(float(rec.get("child_layer", 0) or 0))

        terminal_fine = bp.classify_fine(c_expr, h1_expr, r_exprs)
        terminal_label = bp.collapse_main_label(terminal_fine)

        fp = bp.expr_features(p_expr)
        fi = bp.expr_features(i_expr)
        fc = bp.expr_features(c_expr)

        sp = sector_from_features(fp)
        si = sector_from_features(fi)
        sc = sector_from_features(fc)

        mp = motif_vector(fp, fp)
        mi = motif_vector(fi, fp)
        mc = motif_vector(fc, fi)

        kp = state_key(sp, mp)
        ki = state_key(si, mi)
        kc = state_key(sc, mc)

        for pos, expr, layer, sec, f, m, k in [
            ("parent", p_expr, p_layer, sp, fp, mp, kp),
            ("intermediate", i_expr, i_layer, si, fi, mi, ki),
            ("child", c_expr, c_layer, sc, fc, mc, kc),
        ]:
            expr_rows.append(
                {
                    "chain_id": chain_id,
                    "position": pos,
                    "layer": layer,
                    "expr": expr,
                    "terminal_proxy_label": terminal_label,
                    "sector": sec,
                    "state_key": k,
                    "head_hist_P": f.get("head_hist_P", 0.0),
                    "head_hist_Log": f.get("head_hist_Log", 0.0),
                    "head_hist_Exp": f.get("head_hist_Exp", 0.0),
                    "depth_hist_0": f.get("depth_hist_0", 0.0),
                    "depth_hist_1": f.get("depth_hist_1", 0.0),
                    "depth_hist_2": f.get("depth_hist_2", 0.0),
                    **m,
                }
            )
            node_sector_pass[k].add(sec)

        # transitions
        for s_from, s_to, k_from, k_to, m_to, step_name in [
            (sp, si, kp, ki, mi, "parent_to_intermediate"),
            (si, sc, ki, kc, mc, "intermediate_to_child"),
        ]:
            ctype = sector_change_type(s_from, s_to)
            edge_rows.append(
                {
                    "chain_id": chain_id,
                    "step": step_name,
                    "parent_sector": s_from if step_name == "parent_to_intermediate" else si,
                    "intermediate_sector": si,
                    "child_sector": s_to if step_name == "intermediate_to_child" else sc,
                    "from_sector": s_from,
                    "to_sector": s_to,
                    "from_state_key": k_from,
                    "to_state_key": k_to,
                    "sector_change_type": ctype,
                    "terminal_proxy_label": terminal_label,
                    **m_to,
                }
            )
            edge_counter[(k_from, k_to)] += 1
            node_sector_sources_in[k_to].add(s_from)
            node_basin_targets_out[k_from].add(terminal_label)

        inter_state_parent_sectors[ki].append(sp)
        translation_counter[(sp, ki, sc, terminal_label)] += 1

        # lead-time bridge vs basin visibility on parent/intermediate/child layers
        # bridge entry here uses "state has high bridge potential" proxy later from centrality;
        # we first compute per-layer basin visibility.
        # We store raw and finalize after bridge states are known.
        bridge_vis_rows.append(
            {
                "chain_id": chain_id,
                "terminal_proxy_label": terminal_label,
                "parent_layer": p_layer,
                "intermediate_layer": i_layer,
                "terminal_layer": c_layer,
                "parent_state_key": kp,
                "intermediate_state_key": ki,
                "child_state_key": kc,
                "parent_expr": p_expr,
                "intermediate_expr": i_expr,
                "child_expr": c_expr,
            }
        )

    # Cross-sector convergence test
    convergence_rows = []
    distinct_obs = []
    state_counts = {}
    for st, parents in inter_state_parent_sectors.items():
        c = Counter(parents)
        d = len(c)
        state_counts[st] = d
        distinct_obs.append(d)
        convergence_rows.append(
            {
                "intermediate_state_key": st,
                "n_entries": len(parents),
                "distinct_parent_sectors": d,
                "parent_sector_counts": json.dumps(dict(c)),
            }
        )
    observed_mean = mean(distinct_obs) if distinct_obs else 0.0

    # permutation baseline (shuffle parent sectors among entries)
    random.seed(2603)
    pooled = []
    state_index = []
    for st, parents in inter_state_parent_sectors.items():
        for p in parents:
            pooled.append(p)
            state_index.append(st)
    perm_means = []
    if pooled:
        for _ in range(300):
            ps = pooled[:]
            random.shuffle(ps)
            tmp = defaultdict(set)
            for st, p in zip(state_index, ps):
                tmp[st].add(p)
            perm_means.append(mean([len(v) for v in tmp.values()]) if tmp else 0.0)
    p_ge = (
        sum(1 for v in perm_means if v >= observed_mean) / len(perm_means)
        if perm_means
        else None
    )
    convergence_rows.append(
        {
            "intermediate_state_key": "__summary__",
            "n_entries": len(pooled),
            "distinct_parent_sectors": None,
            "parent_sector_counts": "",
            "observed_mean_distinct_parent_sectors": observed_mean,
            "perm_mean_distinct_parent_sectors": (mean(perm_means) if perm_means else None),
            "perm_p_ge_observed": p_ge,
        }
    )

    # Build graph and centrality
    nodes = sorted(set([k for (k, _) in edge_counter.keys()] + [k for (_, k) in edge_counter.keys()]))
    adj = defaultdict(list)
    in_deg = Counter()
    out_deg = Counter()
    for (a, b), w in edge_counter.items():
        adj[a].append(b)
        out_deg[a] += w
        in_deg[b] += w
    bt = brandes_betweenness_directed(nodes, adj)

    max_in_sources = max([len(v) for v in node_sector_sources_in.values()] + [1])
    max_out_basins = max([len(v) for v in node_basin_targets_out.values()] + [1])
    max_pass = max([len(v) for v in node_sector_pass.values()] + [1])
    max_bt = max(bt.values()) if bt else 1.0

    centrality_rows = []
    bridge_rows = []
    bridge_scores = {}
    for n in nodes:
        b = bt.get(n, 0.0)
        in_src = len(node_sector_sources_in.get(n, set()))
        out_b = len(node_basin_targets_out.get(n, set()))
        pass_s = len(node_sector_pass.get(n, set()))
        b_norm = (b / max_bt) if max_bt > 0 else 0.0
        score = 0.40 * b_norm + 0.20 * (in_src / max_in_sources) + 0.20 * (out_b / max_out_basins) + 0.20 * (pass_s / max_pass)
        bridge_scores[n] = score
        sector_part = n.split("|")[0] if "|" in n else n
        centrality_rows.append(
            {
                "state_key": n,
                "sector": sector_part,
                "betweenness": b,
                "betweenness_norm": b_norm,
                "in_degree": int(in_deg.get(n, 0)),
                "out_degree": int(out_deg.get(n, 0)),
                "distinct_in_sectors": in_src,
                "distinct_out_basin_targets": out_b,
                "distinct_sectors_passing": pass_s,
            }
        )
        bridge_rows.append(
            {
                "state_key": n,
                "sector": sector_part,
                "bridge_score": score,
                "distinct_in_sectors": in_src,
                "distinct_out_basin_targets": out_b,
                "distinct_sectors_passing": pass_s,
                "is_bridge_candidate": 0,  # set later
            }
        )

    # Mark bridge candidates as top quartile by score.
    vals = sorted(bridge_scores.values())
    q75 = vals[int(0.75 * (len(vals) - 1))] if vals else 0.0
    for r in bridge_rows:
        r["is_bridge_candidate"] = int(r["bridge_score"] >= q75)

    bridge_set = {r["state_key"] for r in bridge_rows if r["is_bridge_candidate"] == 1}

    # Sector translation paths
    trans_rows = []
    for (s_from, k_mid, s_to, basin), c in translation_counter.most_common(300):
        trans_rows.append(
            {
                "source_sector": s_from,
                "bridge_state_key": k_mid,
                "target_sector": s_to,
                "terminal_proxy_label": basin,
                "count": c,
                "bridge_candidate": int(k_mid in bridge_set),
            }
        )

    # Bridge vs basin visibility
    bridge_vis_out = []
    for r in bridge_vis_rows:
        p_key = r["parent_state_key"]
        i_key = r["intermediate_state_key"]
        c_key = r["child_state_key"]
        p_layer = r["parent_layer"]
        i_layer = r["intermediate_layer"]
        t_layer = r["terminal_layer"]
        terminal = r["terminal_proxy_label"]

        first_bridge = None
        for key, layer in [(p_key, p_layer), (i_key, i_layer), (c_key, t_layer)]:
            if key in bridge_set:
                first_bridge = layer
                break

        # first basin visibility layer (confidence>=0.80 and pred==terminal)
        first_vis = None
        positions = [
            (r["parent_expr"], r["parent_expr"], p_layer),
            (r["parent_expr"], r["intermediate_expr"], i_layer),
            (r["intermediate_expr"], r["child_expr"], t_layer),
        ]
        for prev_expr, cur_expr, layer in positions:
            feat = build_endpoint_blind_features(prev_expr, cur_expr)
            x = np.array([[feat.get(k, 0.0) for k in vis_keys]], dtype=float)
            proba = model_vis.predict_proba(x)[0]
            pred = model_vis.classes_[int(np.argmax(proba))]
            conf = float(np.max(proba))
            if conf >= 0.80 and pred == terminal:
                first_vis = layer
                break

        if first_bridge is None and first_vis is None:
            rel = "missing_both"
        elif first_bridge is None:
            rel = "visibility_before_bridge"
        elif first_vis is None:
            rel = "bridge_before_visibility"
        elif first_bridge < first_vis:
            rel = "bridge_before_visibility"
        elif first_bridge > first_vis:
            rel = "visibility_before_bridge"
        else:
            rel = "same_layer"

        bridge_vis_out.append(
            {
                "chain_id": r["chain_id"],
                "terminal_proxy_label": terminal,
                "first_bridge_entry_layer": first_bridge,
                "first_basin_visibility_layer": first_vis,
                "terminal_layer": t_layer,
                "bridge_to_terminal_lead": (t_layer - first_bridge) if first_bridge is not None else None,
                "visibility_to_terminal_lead": (t_layer - first_vis) if first_vis is not None else None,
                "relation": rel,
            }
        )

    # Basin-independent bridge test summary
    bridge_node_basin_counts = defaultdict(Counter)
    state_to_chains = defaultdict(set)
    for r in expr_rows:
        state_to_chains[r["state_key"]].add((r["chain_id"], r["terminal_proxy_label"]))
    for n in bridge_set:
        for _, b in state_to_chains.get(n, set()):
            bridge_node_basin_counts[n][b] += 1
    basin_indep_counts = {
        "bridge_nodes_total": len(bridge_set),
        "bridge_nodes_with_2plus_basins": sum(1 for n, c in bridge_node_basin_counts.items() if len(c) >= 2),
        "bridge_nodes_with_all3_basins": sum(1 for n, c in bridge_node_basin_counts.items() if len(c) >= 3),
    }

    # Save CSV outputs
    write_csv(SECTOR_EXPR_CSV, expr_rows)
    write_csv(SECTOR_EDGE_CSV, edge_rows)
    write_csv(BRIDGE_SCORE_CSV, bridge_rows)
    write_csv(CENTRALITY_CSV, centrality_rows)
    write_csv(CONVERGENCE_CSV, convergence_rows)
    write_csv(TRANSLATION_CSV, trans_rows)
    write_csv(BRIDGE_VIS_CSV, bridge_vis_out)

    # Build JSON/report summary
    q1 = {
        "observed_mean_distinct_parent_sectors_per_intermediate_state": observed_mean,
        "perm_mean_distinct_parent_sectors": (mean(perm_means) if perm_means else None),
        "perm_p_ge_observed": p_ge,
        "interpretation": "lower p-value means stronger-than-chance cross-sector convergence into shared intermediate states",
    }
    top_bridges = sorted(bridge_rows, key=lambda r: r["bridge_score"], reverse=True)[:12]
    q2 = {
        "top_bridge_states": top_bridges,
        "note": "strong bridges have high betweenness and high sector/basin connectivity diversity",
    }
    q3 = basin_indep_counts
    rel_counts = dict(Counter([r["relation"] for r in bridge_vis_out]))
    q4 = {
        "relation_counts": rel_counts,
        "mean_bridge_lead": (
            mean([r["bridge_to_terminal_lead"] for r in bridge_vis_out if r["bridge_to_terminal_lead"] is not None])
            if any(r["bridge_to_terminal_lead"] is not None for r in bridge_vis_out)
            else None
        ),
        "mean_visibility_lead": (
            mean([r["visibility_to_terminal_lead"] for r in bridge_vis_out if r["visibility_to_terminal_lead"] is not None])
            if any(r["visibility_to_terminal_lead"] is not None for r in bridge_vis_out)
            else None
        ),
    }
    q5 = {
        "supports_interfunctional_corridor_interpretation": bool(
            (q1["perm_p_ge_observed"] is not None and q1["perm_p_ge_observed"] <= 0.10)
            and (basin_indep_counts["bridge_nodes_with_2plus_basins"] > 0)
        ),
        "safe_claim": "Within the tested EML rewrite corpus, some intermediate symbolic morphologies may function as bridge states between different function-sector regimes.",
    }

    out_json = {
        "n_records": len(records),
        "n_expression_rows": len(expr_rows),
        "n_transition_edges": len(edge_rows),
        "n_state_nodes": len(nodes),
        "questions": {
            "q1_cross_sector_shared_intermediate_states": q1,
            "q2_strongest_bridge_motifs": q2,
            "q3_bridge_states_basin_specific_or_independent": q3,
            "q4_bridge_states_before_basin_visibility": q4,
            "q5_interfunctional_corridor_support": q5,
        },
    }
    RESULTS_JSON.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Function Bridge Corridor Report")
    lines.append("")
    lines.append("This is an empirical bridge-structure analysis, not a proof of function equivalence.")
    lines.append("")
    lines.append("## 1) Do different function sectors share intermediate corridor states?")
    lines.append(
        f"- Observed mean distinct parent sectors per intermediate state: `{q1['observed_mean_distinct_parent_sectors_per_intermediate_state']:.4f}`."
    )
    lines.append(
        f"- Permutation mean: `{q1['perm_mean_distinct_parent_sectors']}`; p(perm>=obs): `{q1['perm_p_ge_observed']}`."
    )
    lines.append("")
    lines.append("## 2) Which motifs act as strongest bridges?")
    lines.append("- Strong bridge states are ranked in `bridge_corridor_scores.csv` by bridge_score (betweenness + sector/basin connectivity diversity).")
    lines.append("")
    lines.append("## 3) Are bridge states basin-specific or basin-independent?")
    lines.append(
        f"- Bridge nodes total `{q3['bridge_nodes_total']}`; with >=2 basins `{q3['bridge_nodes_with_2plus_basins']}`; with all 3 basins `{q3['bridge_nodes_with_all3_basins']}`."
    )
    lines.append("")
    lines.append("## 4) Do bridge states occur before basin visibility?")
    lines.append(f"- Relation counts: `{q4['relation_counts']}`.")
    lines.append(f"- Mean bridge lead to terminal: `{q4['mean_bridge_lead']}`.")
    lines.append(f"- Mean basin-visibility lead to terminal: `{q4['mean_visibility_lead']}`.")
    lines.append("")
    lines.append("## 5) Does this support an interfunctional corridor interpretation?")
    lines.append(f"- Support flag: `{q5['supports_interfunctional_corridor_interpretation']}`.")
    lines.append(f"- Safe claim: {q5['safe_claim']}")
    lines.append("")
    lines.append("Do not interpret this as proof of equivalence between math functions, and do not interpret it as a universal bridge across all mathematics.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {SECTOR_EXPR_CSV}")
    print(f"Wrote {SECTOR_EDGE_CSV}")
    print(f"Wrote {BRIDGE_SCORE_CSV}")
    print(f"Wrote {CENTRALITY_CSV}")
    print(f"Wrote {CONVERGENCE_CSV}")
    print(f"Wrote {TRANSLATION_CSV}")
    print(f"Wrote {BRIDGE_VIS_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
