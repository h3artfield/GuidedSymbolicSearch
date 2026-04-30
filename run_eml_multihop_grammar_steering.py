import csv
import json
import math
import random
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Tuple

import run_eml_basin_predictor as bp
from run_eml_h_completion_failure_dictionary import expression_indicators


OUT_DIR = Path("phase2_outputs") / "multihop_grammar_steering"
POLICY_SCORES_CSV = OUT_DIR / "multihop_policy_scores.csv"
TERMINAL_OUTCOMES_CSV = OUT_DIR / "multihop_terminal_outcomes.csv"
TRAJECTORY_CSV = OUT_DIR / "multihop_trajectory_features.csv"
BEAM_RESULTS_CSV = OUT_DIR / "multihop_beam_search_results.csv"
EXAMPLES_CSV = OUT_DIR / "multihop_steering_examples.csv"
RESULTS_JSON = OUT_DIR / "multihop_grammar_steering_results.json"
REPORT_MD = OUT_DIR / "EML_MULTIHOP_GRAMMAR_STEERING_REPORT.md"

COMP_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_completion_indicators_ranked.csv"
FAIL_RANKED_CSV = Path("phase2_outputs") / "h_completion_failure_dictionary" / "h_failure_indicators_ranked.csv"
HVF_IMPORTANCE_CSV = Path("phase2_outputs") / "h_vs_failed_h_discriminator" / "h_vs_failed_h_feature_importance.csv"
NATIVE_CSV = Path("phase2_outputs") / "multiscale_phase2_native" / "native_chain_feature_table.csv"
OTHER_SUBTYPES_CSV = Path("phase2_outputs") / "r_other_subtype_discovery" / "other_subtypes.csv"

POLICY_BASELINE = "baseline_default"
POLICY_GUIDED = "guided_h_completion"
POLICY_ANTI = "anti_h_obstruction"
POLICY_RANDOM = "random"
POLICY_GREEDY_VIS = "greedy_h_visibility"
POLICY_BEAM_3 = "beam_guided_w3"
POLICY_BEAM_5 = "beam_guided_w5"

HORIZONS = ["1", "2", "3", "4", "until_terminal"]
UNTIL_TERMINAL_MAX_H = 8
RANDOM_SEEDS = [11, 29, 47, 89, 133]
CONF_SCALE = 4.0
MIN_MULTI_HOP_STARTS = 20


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


def normalize_expr(expr: str) -> str:
    return re.sub(r"\s+", "", expr or "")


def slugify(s: str) -> str:
    s = s.lower()
    s = s.replace("/", " ")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def tier5(conf: float) -> str:
    if conf >= 0.80:
        return "hard basin-visible"
    if conf >= 0.75:
        return "likely basin-visible"
    if conf >= 0.70:
        return "soft basin-visible"
    if conf >= 0.60:
        return "emerging basin-visible"
    return "ambiguous"


def tier_rank(t: str) -> int:
    return {
        "ambiguous": 0,
        "emerging basin-visible": 1,
        "soft basin-visible": 2,
        "likely basin-visible": 3,
        "hard basin-visible": 4,
    }.get(t, 0)


def safe_div(a: float, b: float) -> float:
    if b <= 0:
        return 0.0
    return float(a / b)


def parse_chain_id(chain_id: str) -> Tuple[str, str, str]:
    parts = str(chain_id).split("::")
    if len(parts) < 5:
        return "", "", ""
    return parts[1], parts[2], parts[3]


def build_indicator_weights(rows: List[Dict[str, str]]) -> Dict[str, float]:
    out = defaultdict(float)
    for r in rows:
        score = max(0.0, f(r.get("aggregate_score"), 0.0))
        cat_slug = slugify(str(r.get("category", "")))
        if cat_slug:
            out[cat_slug] += score
    return dict(out)


def build_direction_map(rows: List[Dict[str, str]]) -> Dict[str, float]:
    out = {}
    for r in rows:
        feat = str(r.get("feature", "")).strip()
        if not feat:
            continue
        out[feat] = 1.0 if f(r.get("true_minus_failed"), 0.0) >= 0 else -1.0
    return out


def ensure_default_weights(comp_w: Dict[str, float], fail_w: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    comp_defaults = {
        "log_mass_conservation_inside_shape": 0.07,
        "branch_symmetry_increase": 0.02,
        "balanced_two_branch_exp_log_form": 0.01,
        "organized_exp_log_tower_formation": 0.01,
        "collapsed_two_arm_exp_log_form": 0.01,
        "p_node_compression": 0.01,
        "controlled_depth_or_size_reduction": 0.01,
    }
    fail_defaults = {
        "denominator_log_obstruction": 0.14,
        "mixed_h_r_motif_conflict": 0.14,
        "h_like_morphology_without_final_branch_symmetry": 0.01,
        "branch_imbalance_persistence": 0.01,
        "persistent_nested_p_ladder": 0.01,
        "log_anchored_branch_not_resolved": 0.01,
        "bridge_only_state_without_downstream_amplification": 0.01,
    }
    for k, v in comp_defaults.items():
        comp_w.setdefault(k, v)
    for k, v in fail_defaults.items():
        fail_w.setdefault(k, v)
    return comp_w, fail_w


def expression_level_terminal_label(expr: str, expr_outcomes: Dict[str, Counter], h1_expr: str, r_exprs: List[str]) -> str:
    key = normalize_expr(expr)
    cnt = expr_outcomes.get(key)
    if cnt and sum(cnt.values()) > 0:
        return cnt.most_common(1)[0][0]
    fine = bp.classify_fine(expr, h1_expr, r_exprs)
    if fine == "H_family":
        return "true_H"
    if fine in {"R_family", "R1"}:
        return "R_family"
    return "Other_non_failed_H"


def score_move(
    prev_expr: str,
    cur_expr: str,
    nxt_expr: str,
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    direction: Dict[str, float],
) -> Dict[str, float]:
    comp_inds, fail_inds = expression_indicators(prev_expr, cur_expr, nxt_expr)
    comp_score = sum(comp_w.get(k, 0.0) for k in comp_inds)
    fail_score = sum(fail_w.get(k, 0.0) for k in fail_inds)
    feats = bp.expr_features(nxt_expr)
    branch_sym = f(feats.get("branch_symmetry"), 0.0)
    denom_logs = f(feats.get("denominator_log_structures"), 0.0)
    branch_imb = f(feats.get("branch_size_imbalance"), 0.0)
    exp_towers = f(feats.get("exp_log_towers"), 0.0)
    nested_p = f(feats.get("nested_p_ladders"), 0.0)

    collapsed = 1.0 if "collapsed_two_arm_exp_log_form" in comp_inds else 0.0
    mixed_conflict = 1.0 if "mixed_H_R_motif_conflict" in fail_inds else 0.0
    denom_obstruction = 1.0 if "denominator_log_obstruction" in fail_inds else 0.0

    # Feature-direction proxy from H-vs-failed-H importances.
    hvf_term = (
        direction.get("intermediate_branch_symmetry", 1.0) * branch_sym * 0.08
        + direction.get("intermediate_denominator_log_structures", -1.0) * denom_logs * 0.04
        + direction.get("intermediate_exp_log_towers", 1.0) * exp_towers * 0.03
    )

    net = comp_score - fail_score + hvf_term + 0.10 * branch_sym + 0.08 * collapsed - 0.06 * denom_logs - 0.03 * branch_imb
    vis_conf = sigmoid(CONF_SCALE * net)

    guided_objective = net + 0.35 * vis_conf + 0.10 * branch_sym + 0.08 * collapsed - 0.10 * denom_obstruction - 0.08 * mixed_conflict
    anti_objective = (fail_score - comp_score) + 0.12 * denom_obstruction + 0.08 * mixed_conflict + 0.04 * nested_p + 0.03 * branch_imb
    greedy_vis_objective = vis_conf

    return {
        "completion_score": float(comp_score),
        "failure_score": float(fail_score),
        "net_score": float(net),
        "visibility_confidence": float(vis_conf),
        "visibility_tier": tier5(vis_conf),
        "branch_symmetry": float(branch_sym),
        "denominator_log_structures": float(denom_logs),
        "branch_size_imbalance": float(branch_imb),
        "exp_log_towers": float(exp_towers),
        "nested_p_ladders": float(nested_p),
        "collapsed_two_arm_exp_log_form": collapsed,
        "denominator_log_obstruction_penalty": denom_obstruction,
        "mixed_h_r_conflict_penalty": mixed_conflict,
        "guided_objective": float(guided_objective),
        "anti_objective": float(anti_objective),
        "greedy_visibility_objective": float(greedy_vis_objective),
    }


def choose_edge(policy: str, edges: List[Dict[str, object]], rng: random.Random) -> Dict[str, object]:
    if not edges:
        return {}
    if policy == POLICY_BASELINE:
        pri = {"A": 0, "B": 1, "H": 2, "C": 3}
        return sorted(edges, key=lambda e: (pri.get(str(e.get("family", "")), 99), str(e.get("dst", ""))))[0]
    if policy == POLICY_GUIDED:
        return max(edges, key=lambda e: (f(e["score"]["guided_objective"]), f(e["score"]["visibility_confidence"])))
    if policy == POLICY_ANTI:
        return max(edges, key=lambda e: (f(e["score"]["anti_objective"]), -f(e["score"]["visibility_confidence"])))
    if policy == POLICY_GREEDY_VIS:
        return max(edges, key=lambda e: f(e["score"]["greedy_visibility_objective"]))
    return rng.choice(edges)


def rollout_non_beam(
    start: str,
    horizon: str,
    policy: str,
    out_edges: Dict[str, List[Dict[str, object]]],
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    direction: Dict[str, float],
    rng: random.Random,
    expr_outcomes: Dict[str, Counter],
    h1_expr: str,
    r_exprs: List[str],
) -> Dict[str, object]:
    max_steps = UNTIL_TERMINAL_MAX_H if horizon == "until_terminal" else int(horizon)
    cur = start
    prev = start
    step_rows = []
    for step in range(1, max_steps + 1):
        cand_edges = []
        for e in out_edges.get(cur, []):
            sc = score_move(prev, cur, str(e["dst"]), comp_w, fail_w, direction)
            cand = dict(e)
            cand["score"] = sc
            cand_edges.append(cand)
        if not cand_edges:
            break
        chosen = choose_edge(policy, cand_edges, rng)
        s = dict(chosen["score"])
        s["step"] = step
        s["from_expr"] = cur
        s["to_expr"] = str(chosen["dst"])
        s["family"] = str(chosen.get("family", ""))
        step_rows.append(s)
        prev, cur = cur, str(chosen["dst"])
        if horizon == "until_terminal" and len(out_edges.get(cur, [])) == 0:
            break

    terminal_label = expression_level_terminal_label(cur, expr_outcomes, h1_expr, r_exprs)
    best_tier = max([r.get("visibility_tier", "ambiguous") for r in step_rows], key=tier_rank) if step_rows else "ambiguous"
    start_tier = step_rows[0]["visibility_tier"] if step_rows else "ambiguous"
    return {
        "terminal_expr": cur,
        "terminal_label": terminal_label,
        "steps": len(step_rows),
        "step_rows": step_rows,
        "start_tier": start_tier,
        "best_tier": best_tier,
    }


def rollout_beam(
    start: str,
    horizon: str,
    beam_width: int,
    out_edges: Dict[str, List[Dict[str, object]]],
    comp_w: Dict[str, float],
    fail_w: Dict[str, float],
    direction: Dict[str, float],
    expr_outcomes: Dict[str, Counter],
    h1_expr: str,
    r_exprs: List[str],
) -> Dict[str, object]:
    max_steps = UNTIL_TERMINAL_MAX_H if horizon == "until_terminal" else int(horizon)
    beam = [{"cur": start, "prev": start, "score_sum": 0.0, "steps": []}]
    for step in range(1, max_steps + 1):
        expanded = []
        for path in beam:
            cur = str(path["cur"])
            prev = str(path["prev"])
            edges = out_edges.get(cur, [])
            if not edges:
                expanded.append(path)
                continue
            for e in edges:
                sc = score_move(prev, cur, str(e["dst"]), comp_w, fail_w, direction)
                srow = dict(sc)
                srow["step"] = step
                srow["from_expr"] = cur
                srow["to_expr"] = str(e["dst"])
                srow["family"] = str(e.get("family", ""))
                expanded.append(
                    {
                        "cur": str(e["dst"]),
                        "prev": cur,
                        "score_sum": f(path["score_sum"]) + f(sc["guided_objective"]),
                        "steps": list(path["steps"]) + [srow],
                    }
                )
        beam = sorted(expanded, key=lambda p: f(p["score_sum"]), reverse=True)[:beam_width]
        if horizon == "until_terminal" and all(len(out_edges.get(str(p["cur"]), [])) == 0 for p in beam):
            break
    best = beam[0] if beam else {"cur": start, "steps": [], "score_sum": 0.0}
    step_rows = list(best.get("steps", []))
    terminal_expr = str(best.get("cur", start))
    terminal_label = expression_level_terminal_label(terminal_expr, expr_outcomes, h1_expr, r_exprs)
    best_tier = max([r.get("visibility_tier", "ambiguous") for r in step_rows], key=tier_rank) if step_rows else "ambiguous"
    start_tier = step_rows[0]["visibility_tier"] if step_rows else "ambiguous"
    return {
        "terminal_expr": terminal_expr,
        "terminal_label": terminal_label,
        "steps": len(step_rows),
        "step_rows": step_rows,
        "start_tier": start_tier,
        "best_tier": best_tier,
        "beam_score_sum": f(best.get("score_sum"), 0.0),
    }


def aggregate_scores(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by = defaultdict(list)
    for r in rows:
        by[(str(r["policy"]), str(r["horizon"]), str(r["seed"]))].append(r)
    out = []
    for (policy, horizon, seed), rs in sorted(by.items()):
        n = len(rs)
        cnt = Counter(str(r["terminal_label"]) for r in rs)
        out.append(
            {
                "policy": policy,
                "horizon": horizon,
                "seed": seed,
                "n_rollouts": n,
                "true_H_completion_rate": safe_div(cnt.get("true_H", 0), n),
                "Other_failed_H_rate": safe_div(cnt.get("Other_failed_H", 0), n),
                "R_family_rate": safe_div(cnt.get("R_family", 0), n),
                "Other_non_failed_H_rate": safe_div(cnt.get("Other_non_failed_H", 0), n),
                "mean_steps_to_terminal": mean([int(r["steps"]) for r in rs]) if rs else 0.0,
                "hard_or_likely_visibility_rate": safe_div(
                    sum(1 for r in rs if tier_rank(str(r["best_tier"])) >= tier_rank("likely basin-visible")),
                    n,
                ),
                "easy_start_n": sum(1 for r in rs if tier_rank(str(r["start_tier"])) >= tier_rank("soft basin-visible")),
                "easy_start_true_H_rate": safe_div(
                    sum(1 for r in rs if tier_rank(str(r["start_tier"])) >= tier_rank("soft basin-visible") and r["terminal_label"] == "true_H"),
                    sum(1 for r in rs if tier_rank(str(r["start_tier"])) >= tier_rank("soft basin-visible")),
                ),
                "ambiguous_start_n": sum(1 for r in rs if tier_rank(str(r["start_tier"])) < tier_rank("soft basin-visible")),
                "ambiguous_start_true_H_rate": safe_div(
                    sum(1 for r in rs if tier_rank(str(r["start_tier"])) < tier_rank("soft basin-visible") and r["terminal_label"] == "true_H"),
                    sum(1 for r in rs if tier_rank(str(r["start_tier"])) < tier_rank("soft basin-visible")),
                ),
                "mean_completion_score_traj": mean([f(r.get("mean_completion_score"), 0.0) for r in rs]) if rs else 0.0,
                "mean_failure_score_traj": mean([f(r.get("mean_failure_score"), 0.0) for r in rs]) if rs else 0.0,
                "mean_visibility_conf_traj": mean([f(r.get("mean_visibility_confidence"), 0.0) for r in rs]) if rs else 0.0,
            }
        )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    comp_ranked = read_csv(COMP_RANKED_CSV)
    fail_ranked = read_csv(FAIL_RANKED_CSV)
    hvf_rows = read_csv(HVF_IMPORTANCE_CSV)
    native_rows = read_csv(NATIVE_CSV)
    other_sub_rows = read_csv(OTHER_SUBTYPES_CSV)
    if not comp_ranked or not fail_ranked or not hvf_rows or not native_rows:
        raise FileNotFoundError("Missing required input files for multi-hop steering.")

    comp_w = build_indicator_weights(comp_ranked)
    fail_w = build_indicator_weights(fail_ranked)
    comp_w, fail_w = ensure_default_weights(comp_w, fail_w)
    direction = build_direction_map(hvf_rows)

    subtype_by_chain = {str(r.get("chain_id", "")): str(r.get("subtype_label", "")) for r in other_sub_rows}

    recs = json.loads(bp.CHAIN_JSON.read_text(encoding="utf-8")).get("records", [])
    h1_expr, r_exprs = bp.load_prototypes()

    # Build expression-level transition graph with both step1 and step2 edges.
    out_edges = defaultdict(list)
    expr_outcomes = defaultdict(Counter)  # by terminal expression -> label counts
    parent_nodes = set()
    intermediate_nodes = set()
    child_nodes = set()
    raw_expr_example = {}

    for r in recs:
        cid = str(r.get("chain_id", ""))
        fam, _, _ = parse_chain_id(cid)
        p_raw = str(r.get("parent_expr", ""))
        i_raw = str(r.get("intermediate_expr", ""))
        c_raw = str(r.get("child_expr", ""))
        p = normalize_expr(p_raw)
        i = normalize_expr(i_raw)
        c = normalize_expr(c_raw)
        if not p or not i or not c:
            continue
        raw_expr_example.setdefault(p, p_raw)
        raw_expr_example.setdefault(i, i_raw)
        raw_expr_example.setdefault(c, c_raw)
        out_edges[p].append({"dst": i, "family": fam, "step_kind": "step1", "chain_id": cid})
        out_edges[i].append({"dst": c, "family": fam, "step_kind": "step2", "chain_id": cid})
        parent_nodes.add(p)
        intermediate_nodes.add(i)
        child_nodes.add(c)

        native_label = str(next((nr.get("label") for nr in native_rows if str(nr.get("chain_id", "")) == cid), "Other"))
        subtype = subtype_by_chain.get(cid, "")
        if native_label == "H_family":
            out_label = "true_H"
        elif subtype == "Other_failed_H":
            out_label = "Other_failed_H"
        elif native_label == "R_family":
            out_label = "R_family"
        else:
            out_label = "Other_non_failed_H"
        expr_outcomes[c][out_label] += 1

    # Deduplicate outgoing edges by destination, keeping representative family priority.
    pri = {"A": 0, "B": 1, "H": 2, "C": 3}
    dedup_out = {}
    for src, edges in out_edges.items():
        best_by_dst = {}
        for e in edges:
            dst = str(e["dst"])
            cur = best_by_dst.get(dst)
            if cur is None:
                best_by_dst[dst] = e
            else:
                if pri.get(str(e.get("family", "")), 99) < pri.get(str(cur.get("family", "")), 99):
                    best_by_dst[dst] = e
        dedup_out[src] = list(best_by_dst.values())
    out_edges = dedup_out

    # Multi-hop viability check.
    candidate_starts = [s for s in parent_nodes if len(out_edges.get(s, [])) >= 2]
    depth2_starts = []
    for s in candidate_starts:
        ok = False
        for n1 in out_edges.get(s, []):
            if len(out_edges.get(str(n1["dst"]), [])) > 0:
                ok = True
                break
        if ok:
            depth2_starts.append(s)

    generated_controlled_rollout = False
    if len(depth2_starts) < MIN_MULTI_HOP_STARTS:
        # Fallback controlled rollout starts from any node with branching and outgoing continuation.
        fallback = []
        for s in out_edges.keys():
            if len(out_edges.get(s, [])) < 2:
                continue
            has_cont = any(len(out_edges.get(str(e["dst"]), [])) > 0 for e in out_edges[s])
            if has_cont:
                fallback.append(s)
        depth2_starts = fallback
        generated_controlled_rollout = True

    starts = sorted(depth2_starts)
    if not starts:
        raise RuntimeError("No valid starts for multi-hop steering.")

    episode_rows = []
    traj_rows = []
    beam_rows = []

    policy_configs = [
        (POLICY_BASELINE, [0]),
        (POLICY_GUIDED, [0]),
        (POLICY_ANTI, [0]),
        (POLICY_RANDOM, RANDOM_SEEDS),
        (POLICY_GREEDY_VIS, [0]),
    ]

    for horizon in HORIZONS:
        for policy, seeds in policy_configs:
            for seed in seeds:
                rng = random.Random(1000 + seed + len(horizon) + len(policy))
                for s in starts:
                    res = rollout_non_beam(
                        start=s,
                        horizon=horizon,
                        policy=policy,
                        out_edges=out_edges,
                        comp_w=comp_w,
                        fail_w=fail_w,
                        direction=direction,
                        rng=rng,
                        expr_outcomes=expr_outcomes,
                        h1_expr=h1_expr,
                        r_exprs=r_exprs,
                    )
                    step_rows = list(res["step_rows"])
                    ep = {
                        "policy": policy,
                        "horizon": horizon,
                        "seed": str(seed),
                        "start_expr": raw_expr_example.get(s, s),
                        "start_state_id": s,
                        "terminal_expr": raw_expr_example.get(str(res["terminal_expr"]), str(res["terminal_expr"])),
                        "terminal_label": str(res["terminal_label"]),
                        "steps": int(res["steps"]),
                        "start_tier": str(res["start_tier"]),
                        "best_tier": str(res["best_tier"]),
                        "mean_completion_score": mean([f(r["completion_score"]) for r in step_rows]) if step_rows else 0.0,
                        "mean_failure_score": mean([f(r["failure_score"]) for r in step_rows]) if step_rows else 0.0,
                        "mean_visibility_confidence": mean([f(r["visibility_confidence"]) for r in step_rows]) if step_rows else 0.0,
                    }
                    episode_rows.append(ep)
                    for sr in step_rows:
                        traj_rows.append(
                            {
                                "policy": policy,
                                "horizon": horizon,
                                "seed": str(seed),
                                "start_state_id": s,
                                "step": int(sr["step"]),
                                "from_expr": raw_expr_example.get(str(sr["from_expr"]), str(sr["from_expr"])),
                                "to_expr": raw_expr_example.get(str(sr["to_expr"]), str(sr["to_expr"])),
                                "family": str(sr.get("family", "")),
                                "completion_score": f(sr.get("completion_score"), 0.0),
                                "failure_score": f(sr.get("failure_score"), 0.0),
                                "visibility_confidence": f(sr.get("visibility_confidence"), 0.0),
                                "visibility_tier": str(sr.get("visibility_tier", "ambiguous")),
                                "branch_symmetry": f(sr.get("branch_symmetry"), 0.0),
                                "denominator_log_obstruction_penalty": f(sr.get("denominator_log_obstruction_penalty"), 0.0),
                                "mixed_h_r_conflict_penalty": f(sr.get("mixed_h_r_conflict_penalty"), 0.0),
                            }
                        )

        # Beam search guided policies.
        for policy, width in [(POLICY_BEAM_3, 3), (POLICY_BEAM_5, 5)]:
            for s in starts:
                res = rollout_beam(
                    start=s,
                    horizon=horizon,
                    beam_width=width,
                    out_edges=out_edges,
                    comp_w=comp_w,
                    fail_w=fail_w,
                    direction=direction,
                    expr_outcomes=expr_outcomes,
                    h1_expr=h1_expr,
                    r_exprs=r_exprs,
                )
                step_rows = list(res["step_rows"])
                ep = {
                    "policy": policy,
                    "horizon": horizon,
                    "seed": "beam",
                    "start_expr": raw_expr_example.get(s, s),
                    "start_state_id": s,
                    "terminal_expr": raw_expr_example.get(str(res["terminal_expr"]), str(res["terminal_expr"])),
                    "terminal_label": str(res["terminal_label"]),
                    "steps": int(res["steps"]),
                    "start_tier": str(res["start_tier"]),
                    "best_tier": str(res["best_tier"]),
                    "mean_completion_score": mean([f(r["completion_score"]) for r in step_rows]) if step_rows else 0.0,
                    "mean_failure_score": mean([f(r["failure_score"]) for r in step_rows]) if step_rows else 0.0,
                    "mean_visibility_confidence": mean([f(r["visibility_confidence"]) for r in step_rows]) if step_rows else 0.0,
                }
                episode_rows.append(ep)
                beam_rows.append(
                    {
                        "policy": policy,
                        "horizon": horizon,
                        "beam_width": width,
                        "start_state_id": s,
                        "terminal_label": str(res["terminal_label"]),
                        "steps": int(res["steps"]),
                        "beam_score_sum": f(res.get("beam_score_sum"), 0.0),
                        "start_tier": str(res["start_tier"]),
                        "best_tier": str(res["best_tier"]),
                    }
                )
                for sr in step_rows:
                    traj_rows.append(
                        {
                            "policy": policy,
                            "horizon": horizon,
                            "seed": "beam",
                            "start_state_id": s,
                            "step": int(sr["step"]),
                            "from_expr": raw_expr_example.get(str(sr["from_expr"]), str(sr["from_expr"])),
                            "to_expr": raw_expr_example.get(str(sr["to_expr"]), str(sr["to_expr"])),
                            "family": str(sr.get("family", "")),
                            "completion_score": f(sr.get("completion_score"), 0.0),
                            "failure_score": f(sr.get("failure_score"), 0.0),
                            "visibility_confidence": f(sr.get("visibility_confidence"), 0.0),
                            "visibility_tier": str(sr.get("visibility_tier", "ambiguous")),
                            "branch_symmetry": f(sr.get("branch_symmetry"), 0.0),
                            "denominator_log_obstruction_penalty": f(sr.get("denominator_log_obstruction_penalty"), 0.0),
                            "mixed_h_r_conflict_penalty": f(sr.get("mixed_h_r_conflict_penalty"), 0.0),
                        }
                    )

    score_rows = aggregate_scores(episode_rows)

    term_rows = []
    term_by = defaultdict(Counter)
    total_by = Counter()
    for e in episode_rows:
        key = (str(e["policy"]), str(e["horizon"]), str(e["seed"]))
        term_by[key][str(e["terminal_label"])] += 1
        total_by[key] += 1
    for (policy, horizon, seed), cnt in sorted(term_by.items()):
        n = total_by[(policy, horizon, seed)]
        for label, c in cnt.items():
            term_rows.append(
                {
                    "policy": policy,
                    "horizon": horizon,
                    "seed": seed,
                    "terminal_label": label,
                    "count": int(c),
                    "rate": safe_div(c, n),
                }
            )

    examples = []
    for policy in [POLICY_GUIDED, POLICY_ANTI, POLICY_RANDOM, POLICY_BEAM_3, POLICY_BEAM_5]:
        sub = [e for e in episode_rows if str(e["policy"]) == policy and str(e["horizon"]) == "until_terminal"]
        if not sub:
            continue
        top_true = sorted(sub, key=lambda r: (r["terminal_label"] == "true_H", f(r["mean_visibility_confidence"])), reverse=True)[:10]
        top_fail = sorted(sub, key=lambda r: (r["terminal_label"] == "Other_failed_H", f(r["mean_failure_score"])), reverse=True)[:10]
        for e in top_true:
            examples.append(
                {
                    "policy": policy,
                    "example_type": "high_true_H_like",
                    "horizon": e["horizon"],
                    "seed": e["seed"],
                    "start_expr": e["start_expr"],
                    "terminal_expr": e["terminal_expr"],
                    "terminal_label": e["terminal_label"],
                    "steps": e["steps"],
                    "mean_visibility_confidence": e["mean_visibility_confidence"],
                }
            )
        for e in top_fail:
            examples.append(
                {
                    "policy": policy,
                    "example_type": "high_failed_H_like",
                    "horizon": e["horizon"],
                    "seed": e["seed"],
                    "start_expr": e["start_expr"],
                    "terminal_expr": e["terminal_expr"],
                    "terminal_label": e["terminal_label"],
                    "steps": e["steps"],
                    "mean_failure_score": e["mean_failure_score"],
                }
            )

    write_csv(POLICY_SCORES_CSV, score_rows)
    write_csv(TERMINAL_OUTCOMES_CSV, term_rows)
    write_csv(TRAJECTORY_CSV, traj_rows)
    write_csv(BEAM_RESULTS_CSV, beam_rows)
    write_csv(EXAMPLES_CSV, examples)

    # Compact comparison at until_terminal horizon.
    def get_row(pol: str) -> Dict[str, object]:
        for r in score_rows:
            if str(r["policy"]) == pol and str(r["horizon"]) == "until_terminal":
                return r
        return {}

    g = get_row(POLICY_GUIDED)
    b = get_row(POLICY_BASELINE)
    rr = [r for r in score_rows if str(r["policy"]) == POLICY_RANDOM and str(r["horizon"]) == "until_terminal"]
    r_mean_true = mean([f(r["true_H_completion_rate"]) for r in rr]) if rr else 0.0
    r_mean_fail = mean([f(r["Other_failed_H_rate"]) for r in rr]) if rr else 0.0
    a = get_row(POLICY_ANTI)

    results = {
        "safe_target_claim_tested": "Multi-hop grammar steering tests whether the V4 shape grammar can guide sequential rewrite choices over multiple steps, moving from one-decision bias toward controlled trajectory navigation.",
        "graph_stats": {
            "n_parent_nodes": len(parent_nodes),
            "n_intermediate_nodes": len(intermediate_nodes),
            "n_child_nodes": len(child_nodes),
            "n_graph_nodes": len(set(parent_nodes) | set(intermediate_nodes) | set(child_nodes)),
            "n_start_nodes_with_branch_and_continuation": len(starts),
            "generated_controlled_rollout_dataset": generated_controlled_rollout,
        },
        "horizons": HORIZONS,
        "policies": [
            POLICY_BASELINE,
            POLICY_RANDOM,
            POLICY_GUIDED,
            POLICY_ANTI,
            POLICY_GREEDY_VIS,
            POLICY_BEAM_3,
            POLICY_BEAM_5,
        ],
        "random_seeds": RANDOM_SEEDS,
        "policy_scores": score_rows,
        "terminal_outcomes": term_rows,
        "until_terminal_comparison": {
            "guided_minus_baseline_true_H_delta": f(g.get("true_H_completion_rate"), 0.0) - f(b.get("true_H_completion_rate"), 0.0),
            "guided_minus_baseline_failed_H_delta": f(g.get("Other_failed_H_rate"), 0.0) - f(b.get("Other_failed_H_rate"), 0.0),
            "guided_minus_random_true_H_delta": f(g.get("true_H_completion_rate"), 0.0) - r_mean_true,
            "guided_minus_random_failed_H_delta": f(g.get("Other_failed_H_rate"), 0.0) - r_mean_fail,
            "guided_minus_anti_true_H_delta": f(g.get("true_H_completion_rate"), 0.0) - f(a.get("true_H_completion_rate"), 0.0),
            "guided_minus_anti_failed_H_delta": f(g.get("Other_failed_H_rate"), 0.0) - f(a.get("Other_failed_H_rate"), 0.0),
        },
        "caveat": (
            "If the current corpus lacks enough chained outgoing transitions, this runner switches to a controlled rollout dataset constructed from "
            "branching expression-level states with continuation. Results should then be interpreted as controlled exploratory rollouts, not broad claims."
        ),
        "no_lean_core_or_theorem_stack_changes": True,
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Multi-hop Grammar Steering Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("Extend grammar-guided steering from one-decision branching to multi-hop controlled rollout.")
    lines.append("")
    lines.append("## Core question")
    lines.append("Can the V4 shape grammar guide a sequence of rewrite choices over multiple steps to increase true H completion and reduce Other_failed_H?")
    lines.append("")
    lines.append("## Transition graph status")
    lines.append(f"- start nodes with branching and continuation: {len(starts)}")
    lines.append(f"- controlled-rollout fallback used: {generated_controlled_rollout}")
    lines.append("- edges are built from both parent->intermediate and intermediate->child transitions.")
    lines.append("")
    lines.append("## Policies and horizons")
    lines.append(f"- horizons: {HORIZONS}")
    lines.append(
        f"- policies: {POLICY_BASELINE}, {POLICY_RANDOM}, {POLICY_GUIDED}, {POLICY_ANTI}, {POLICY_GREEDY_VIS}, {POLICY_BEAM_3}, {POLICY_BEAM_5}"
    )
    lines.append(f"- random seeds: {RANDOM_SEEDS}")
    lines.append("")
    lines.append("## Until-terminal comparison (guided deltas)")
    lines.append(
        f"- guided vs baseline: delta true_H={results['until_terminal_comparison']['guided_minus_baseline_true_H_delta']:+.4f}, "
        f"delta Other_failed_H={results['until_terminal_comparison']['guided_minus_baseline_failed_H_delta']:+.4f}"
    )
    lines.append(
        f"- guided vs random: delta true_H={results['until_terminal_comparison']['guided_minus_random_true_H_delta']:+.4f}, "
        f"delta Other_failed_H={results['until_terminal_comparison']['guided_minus_random_failed_H_delta']:+.4f}"
    )
    lines.append(
        f"- guided vs anti-H: delta true_H={results['until_terminal_comparison']['guided_minus_anti_true_H_delta']:+.4f}, "
        f"delta Other_failed_H={results['until_terminal_comparison']['guided_minus_anti_failed_H_delta']:+.4f}"
    )
    lines.append("")
    lines.append("## Safe target claim")
    lines.append("Multi-hop grammar steering tests whether the V4 shape grammar can guide sequential rewrite choices over multiple steps, moving from one-decision bias toward controlled trajectory navigation.")
    lines.append("")
    lines.append("## Caveat")
    lines.append("If the current corpus does not contain enough chained outgoing transitions, this experiment uses a controlled rollout dataset built from branching states with continuation rather than overclaiming from one-decision data. Results are empirical exploratory evidence, not a Lean theorem, not causal proof of universal control, and no Lean core or theorem-stack changes were made.")
    lines.append("")
    lines.append("## Output files")
    lines.append(f"- `{POLICY_SCORES_CSV}`")
    lines.append(f"- `{TERMINAL_OUTCOMES_CSV}`")
    lines.append(f"- `{TRAJECTORY_CSV}`")
    lines.append(f"- `{BEAM_RESULTS_CSV}`")
    lines.append(f"- `{EXAMPLES_CSV}`")
    lines.append(f"- `{RESULTS_JSON}`")
    lines.append(f"- `{REPORT_MD}`")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {POLICY_SCORES_CSV}")
    print(f"Wrote {TERMINAL_OUTCOMES_CSV}")
    print(f"Wrote {TRAJECTORY_CSV}")
    print(f"Wrote {BEAM_RESULTS_CSV}")
    print(f"Wrote {EXAMPLES_CSV}")
    print(f"Wrote {RESULTS_JSON}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
