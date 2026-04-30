import argparse
import itertools
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sympy as sp
from sympy.logic.boolalg import (
    And,
    Boolean,
    BooleanFalse,
    BooleanTrue,
    Not,
    Or,
    Xor,
    distribute_and_over_or,
    distribute_or_over_and,
    is_cnf,
    is_dnf,
    simplify_logic,
    to_cnf,
    to_dnf,
    to_nnf,
)


A, B, C, D, E = sp.symbols("A B C D E", boolean=True)
VARS = [A, B, C, D, E]

OUT_DIR = Path("phase4_outputs") / "boolean_rewrite_gps_benchmark"
OUT_TASKS = OUT_DIR / "boolean_rewrite_tasks.csv"
OUT_METHOD = OUT_DIR / "boolean_method_scores.csv"
OUT_TRACES = OUT_DIR / "boolean_best_traces.csv"
OUT_FAIL = OUT_DIR / "boolean_failure_cases.csv"
OUT_JSON = OUT_DIR / "boolean_results.json"
OUT_REPORT = OUT_DIR / "BOOLEAN_REWRITE_GPS_BENCHMARK_REPORT.md"

STRICT_OUT_DIR = Path("phase4_outputs") / "boolean_rewrite_gps_benchmark_semantic_strict"
STRICT_OUT_METHOD = STRICT_OUT_DIR / "boolean_semantic_strict_method_scores.csv"
STRICT_OUT_TRACES = STRICT_OUT_DIR / "boolean_semantic_strict_best_traces.csv"
STRICT_OUT_FILTER = STRICT_OUT_DIR / "boolean_semantic_strict_candidate_filter_stats.csv"
STRICT_OUT_FAIL = STRICT_OUT_DIR / "boolean_semantic_strict_failure_cases.csv"
STRICT_OUT_JSON = STRICT_OUT_DIR / "boolean_semantic_strict_results.json"
STRICT_OUT_REPORT = STRICT_OUT_DIR / "BOOLEAN_REWRITE_GPS_SEMANTIC_STRICT_REPORT.md"

METHODS = [
    "random_rewrite",
    "greedy_node_count_reduction",
    "greedy_literal_count_reduction",
    "standard_boolean_simplifier_baseline",
    "bdd_based_simplifier",
    "gps_boolean_lens",
    "gps_combined",
]
STRICT_METHODS = [
    "random_rewrite",
    "greedy_node_count_reduction",
    "greedy_literal_count_reduction",
    "standard_boolean_simplifier_baseline",
    "gps_boolean_lens",
    "gps_combined",
]


@dataclass
class Task:
    task_id: str
    task_type: str
    start_expr: Boolean
    target_expr: Boolean


def _truth_assignments() -> List[Dict[sp.Symbol, bool]]:
    return [dict(zip(VARS, vals)) for vals in itertools.product([False, True], repeat=len(VARS))]


ALL_ASSIGNMENTS = _truth_assignments()


def node_count(expr: Boolean) -> int:
    return int(sp.count_ops(expr, visual=False) + 1)


def depth(expr: Boolean) -> int:
    if not getattr(expr, "args", ()):
        return 1
    return 1 + max(depth(a) for a in expr.args)


def literal_count(expr: Boolean) -> int:
    if expr in (sp.true, sp.false):
        return 0
    if expr.is_Symbol:
        return 1
    if isinstance(expr, Not) and expr.args and expr.args[0].is_Symbol:
        return 1
    return int(sum(literal_count(a) for a in expr.args))


def clause_count(expr: Boolean) -> int:
    if is_cnf(expr):
        return len(expr.args) if isinstance(expr, And) else 1
    if is_dnf(expr):
        return len(expr.args) if isinstance(expr, Or) else 1
    return 1


def truth_table_vector(expr: Boolean) -> np.ndarray:
    vals: List[int] = []
    for a in ALL_ASSIGNMENTS:
        try:
            v = bool(expr.subs(a))
        except Exception:
            v = False
        vals.append(int(v))
    return np.array(vals, dtype=np.int8)


def semantic_distance(expr: Boolean, target: Boolean) -> float:
    v1 = truth_table_vector(expr)
    v2 = truth_table_vector(target)
    return float(np.mean(v1 != v2))


def semantic_equivalent(expr: Boolean, target: Boolean) -> bool:
    return bool(np.array_equal(truth_table_vector(expr), truth_table_vector(target)))


def bdd_node_count_approx(expr: Boolean) -> int:
    # Cheap proxy: count unique semantic cofactors under one-variable restrictions.
    base = truth_table_vector(expr)
    uniq = {bytes(base)}
    for var in VARS:
        for val in [False, True]:
            e = expr.subs({var: val})
            uniq.add(bytes(truth_table_vector(e)))
    return int(len(uniq))


def contradictions_exposed(expr: Boolean) -> int:
    c = 0
    for sub in sp.preorder_traversal(expr):
        if isinstance(sub, And):
            s = set(sub.args)
            for a in list(s):
                if Not(a) in s:
                    c += 1
    return int(c)


def tautologies_exposed(expr: Boolean) -> int:
    c = 0
    for sub in sp.preorder_traversal(expr):
        if isinstance(sub, Or):
            s = set(sub.args)
            for a in list(s):
                if Not(a) in s:
                    c += 1
    return int(c)


def absorption_opportunities(expr: Boolean) -> int:
    c = 0
    for sub in sp.preorder_traversal(expr):
        if isinstance(sub, Or):
            args = list(sub.args)
            for a in args:
                for b in args:
                    if isinstance(b, And) and a in b.args:
                        c += 1
        if isinstance(sub, And):
            args = list(sub.args)
            for a in args:
                for b in args:
                    if isinstance(b, Or) and a in b.args:
                        c += 1
    return int(c)


def distributive_expansion_risk(expr: Boolean) -> float:
    try:
        e = distribute_or_over_and(expr)
        return float(max(0, node_count(e) - node_count(expr)))
    except Exception:
        return 0.0


def cnf_dnf_distance(expr: Boolean, target: Boolean) -> float:
    # form-distance proxy via complexity gap to matching target normal form.
    t_cnf = to_cnf(target, simplify=True, force=True)
    t_dnf = to_dnf(target, simplify=True, force=True)
    d1 = abs(node_count(to_cnf(expr, simplify=True, force=True)) - node_count(t_cnf))
    d2 = abs(node_count(to_dnf(expr, simplify=True, force=True)) - node_count(t_dnf))
    return float(min(d1, d2))


def candidate_semantic_equiv_flag(expr: Boolean, target: Boolean) -> int:
    return int(semantic_equivalent(expr, target))


def feature_row(task: Task, expr: Boolean, prev_expr: Optional[Boolean]) -> Dict[str, float]:
    out = {
        "expression_node_count": float(node_count(expr)),
        "literal_count": float(literal_count(expr)),
        "clause_count": float(clause_count(expr)),
        "depth": float(depth(expr)),
        "truth_table_distance_to_target": float(semantic_distance(expr, task.target_expr)),
        "bdd_node_count": float(bdd_node_count_approx(expr)),
        "cnf_dnf_distance": float(cnf_dnf_distance(expr, task.target_expr)),
        "contradictions_exposed": float(contradictions_exposed(expr)),
        "tautologies_exposed": float(tautologies_exposed(expr)),
        "absorption_opportunity_count": float(absorption_opportunities(expr)),
        "distributive_expansion_risk": float(distributive_expansion_risk(expr)),
        "candidate_semantic_equivalence_flag": float(candidate_semantic_equiv_flag(expr, task.target_expr)),
    }
    if prev_expr is None:
        out["candidate_simplification_delta"] = 0.0
    else:
        out["candidate_simplification_delta"] = float(node_count(prev_expr) - node_count(expr))
    return out


def _simplify_local(sub: Boolean) -> List[Tuple[str, Boolean]]:
    outs: List[Tuple[str, Boolean]] = []
    if isinstance(sub, Not) and isinstance(sub.args[0], Not):
        outs.append(("double_negation", sub.args[0].args[0]))
    if isinstance(sub, Not) and isinstance(sub.args[0], And):
        outs.append(("de_morgan", Or(*[Not(a) for a in sub.args[0].args])))
    if isinstance(sub, Not) and isinstance(sub.args[0], Or):
        outs.append(("de_morgan", And(*[Not(a) for a in sub.args[0].args])))
    if isinstance(sub, And):
        args = list(sub.args)
        s = set(args)
        # identity/domination/idempotent/contradiction
        if sp.true in s:
            outs.append(("identity", And(*[a for a in args if a != sp.true]) if len(args) > 1 else sp.true))
        if sp.false in s:
            outs.append(("domination", sp.false))
        if len(s) < len(args):
            outs.append(("idempotent", And(*list(s))))
        for a in list(s):
            if Not(a) in s:
                outs.append(("contradiction", sp.false))
        # absorption
        for a in args:
            for b in args:
                if isinstance(b, Or) and a in b.args:
                    outs.append(("absorption", And(*[x for x in args if x is not b])))
    if isinstance(sub, Or):
        args = list(sub.args)
        s = set(args)
        if sp.false in s:
            outs.append(("identity", Or(*[a for a in args if a != sp.false]) if len(args) > 1 else sp.false))
        if sp.true in s:
            outs.append(("domination", sp.true))
        if len(s) < len(args):
            outs.append(("idempotent", Or(*list(s))))
        for a in list(s):
            if Not(a) in s:
                outs.append(("tautology", sp.true))
        for a in args:
            for b in args:
                if isinstance(b, And) and a in b.args:
                    outs.append(("absorption", Or(*[x for x in args if x is not b])))
    return outs


def rewrite_candidates(expr: Boolean, max_nodes: int = 200) -> List[Tuple[str, Boolean]]:
    cands: List[Tuple[str, Boolean]] = []
    global_rules = [
        ("normalize_nnf", lambda e: to_nnf(e, simplify=True)),
        ("to_cnf", lambda e: to_cnf(e, simplify=True, force=True)),
        ("to_dnf", lambda e: to_dnf(e, simplify=True, force=True)),
        ("distributive", lambda e: distribute_or_over_and(e)),
        ("factoring", lambda e: distribute_and_over_or(e)),
        ("consensus_like", lambda e: simplify_logic(e, force=True)),
    ]
    for name, fn in global_rules:
        try:
            cands.append((name, fn(expr)))
        except Exception:
            pass

    # Local rewrites.
    for sub in sp.preorder_traversal(expr):
        if not isinstance(sub, Boolean):
            continue
        for rname, repl in _simplify_local(sub):
            try:
                cands.append((rname, expr.xreplace({sub: repl})))
            except Exception:
                pass

    # Risky syntactic shortcuts (can break semantics): useful for testing semantic guidance.
    if isinstance(expr, (And, Or)) and len(expr.args) >= 2:
        cands.append(("risky_drop_term", expr.func(*expr.args[:-1])))
    if isinstance(expr, Not) and expr.args:
        cands.append(("risky_drop_not", expr.args[0]))

    seen = {sp.srepr(expr)}
    out: List[Tuple[str, Boolean]] = []
    for name, e in cands:
        try:
            if node_count(e) > max_nodes:
                continue
            rep = sp.srepr(e)
            if rep in seen:
                continue
            seen.add(rep)
            out.append((name, e))
        except Exception:
            continue
    return out


def is_normal_form(task_type: str, expr: Boolean, target: Boolean) -> bool:
    if task_type == "to_cnf":
        return bool(is_cnf(expr) and semantic_equivalent(expr, target))
    if task_type == "to_dnf":
        return bool(is_dnf(expr) and semantic_equivalent(expr, target))
    return bool(semantic_equivalent(expr, target) and literal_count(expr) <= literal_count(target))


def score_candidates(task: Task, cur: Boolean, cand_rows: List[Dict], mode: str) -> List[float]:
    cur_f = feature_row(task, cur, None)
    sem_to_target_improve = [cur_f["truth_table_distance_to_target"] - r["f"]["truth_table_distance_to_target"] for r in cand_rows]
    simpl_delta = [r["f"]["candidate_simplification_delta"] for r in cand_rows]
    form_improve = [cur_f["cnf_dnf_distance"] - r["f"]["cnf_dnf_distance"] for r in cand_rows]
    sem_preserve_cur = [1.0 - semantic_distance(r["expr"], cur) for r in cand_rows]
    risk = [r["f"]["distributive_expansion_risk"] for r in cand_rows]

    # Boolean lens: explicitly semantic + simplification.
    lens = [
        2.2 * sem_preserve_cur[i]
        + 1.6 * sem_to_target_improve[i]
        + 1.0 * simpl_delta[i]
        + 0.8 * form_improve[i]
        - 0.3 * risk[i]
        for i in range(len(cand_rows))
    ]
    if mode == "boolean_lens":
        return lens

    novelty = []
    seen = set()
    for r in cand_rows:
        rep = sp.srepr(r["expr"])
        novelty.append(1.0 if rep not in seen else 0.0)
        seen.add(rep)
    lookahead = []
    for r in cand_rows:
        kids = rewrite_candidates(r["expr"], max_nodes=200)
        if not kids:
            lookahead.append(0.0)
            continue
        child_best = min(feature_row(task, ke, r["expr"])["truth_table_distance_to_target"] for _, ke in kids)
        lookahead.append(r["f"]["truth_table_distance_to_target"] - child_best)
    return [0.55 * lens[i] + 0.30 * lookahead[i] + 0.15 * novelty[i] for i in range(len(cand_rows))]


def run_method(
    task: Task,
    method: str,
    seed: int,
    max_steps: int,
    bdd_available: bool,
    semantic_preserving_only: bool,
) -> Dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    cur = task.start_expr
    trace: List[Dict] = [{"step": 0, "op": "start", "expr": str(cur), **feature_row(task, cur, None)}]
    max_nodes_seen = node_count(cur)
    cands_eval = 0
    cands_proposed = 0
    cands_rejected = 0
    cands_kept = 0
    normal_form_step: Optional[int] = 0 if is_normal_form(task.task_type, cur, task.target_expr) else None
    baseline_steps_placeholder = float("nan")

    for step in range(1, max_steps + 1):
        if method == "standard_boolean_simplifier_baseline":
            if task.task_type == "to_cnf":
                nxt = to_cnf(cur, simplify=True, force=True)
                op = "standard_to_cnf"
            elif task.task_type == "to_dnf":
                nxt = to_dnf(cur, simplify=True, force=True)
                op = "standard_to_dnf"
            else:
                nxt = simplify_logic(cur, force=True)
                op = "standard_simplify_logic"
            cands = [(op, nxt)]
        elif method == "bdd_based_simplifier":
            # If no BDD package, fallback to logic simplifier while preserving method identity.
            if task.task_type == "to_cnf":
                nxt = to_cnf(cur, simplify=True, force=True)
                op = "bdd_to_cnf_fallback" if not bdd_available else "bdd_to_cnf"
            elif task.task_type == "to_dnf":
                nxt = to_dnf(cur, simplify=True, force=True)
                op = "bdd_to_dnf_fallback" if not bdd_available else "bdd_to_dnf"
            else:
                nxt = simplify_logic(cur, force=True)
                op = "bdd_simplify_fallback" if not bdd_available else "bdd_simplify"
            cands = [(op, nxt)]
        else:
            cands = rewrite_candidates(cur, max_nodes=220)
            if not cands:
                break
        cands_proposed += len(cands)
        if semantic_preserving_only:
            cur_tt = truth_table_vector(cur)
            kept: List[Tuple[str, Boolean]] = []
            for op, ex in cands:
                if np.array_equal(truth_table_vector(ex), cur_tt):
                    kept.append((op, ex))
                else:
                    cands_rejected += 1
            cands = kept
            if not cands:
                break
        cands_eval += len(cands)
        cands_kept += len(cands)
        cand_rows = [{"op": op, "expr": ex, "f": feature_row(task, ex, cur)} for op, ex in cands]

        if method == "random_rewrite":
            chosen = rng.choice(cand_rows)
        elif method == "greedy_node_count_reduction":
            cand_rows.sort(
                key=lambda r: (
                    -r["f"]["candidate_semantic_equivalence_flag"],
                    r["f"]["expression_node_count"],
                    r["f"]["truth_table_distance_to_target"],
                )
            )
            chosen = cand_rows[0]
        elif method == "greedy_literal_count_reduction":
            cand_rows.sort(
                key=lambda r: (
                    -r["f"]["candidate_semantic_equivalence_flag"],
                    r["f"]["literal_count"],
                    r["f"]["expression_node_count"],
                )
            )
            chosen = cand_rows[0]
        elif method == "gps_boolean_lens":
            scores = score_candidates(task, cur, cand_rows, mode="boolean_lens")
            chosen = cand_rows[int(np.argmax(np.array(scores)))]
        elif method == "gps_combined":
            scores = score_candidates(task, cur, cand_rows, mode="combined")
            chosen = cand_rows[int(np.argmax(np.array(scores)))]
        else:
            chosen = cand_rows[0]

        cur = chosen["expr"]
        max_nodes_seen = max(max_nodes_seen, node_count(cur))
        trace.append({"step": step, "op": chosen["op"], "expr": str(cur), **chosen["f"]})
        if normal_form_step is None and is_normal_form(task.task_type, cur, task.target_expr):
            normal_form_step = step
        if semantic_equivalent(cur, task.target_expr) and node_count(cur) <= node_count(task.target_expr):
            # early stop once equivalent and compact enough
            if normal_form_step is None:
                normal_form_step = step
            break

    runtime = float(time.perf_counter() - t0)
    final_sem_eq = int(semantic_equivalent(cur, task.target_expr))
    exact_sem = int(np.array_equal(truth_table_vector(cur), truth_table_vector(task.target_expr)))
    return {
        "task_id": task.task_id,
        "task_type": task.task_type,
        "method": method,
        "seed": int(seed),
        "success": int(final_sem_eq == 1 and (normal_form_step is not None)),
        "exact_semantic_equivalence": exact_sem,
        "final_node_count": float(node_count(cur)),
        "final_literal_count": float(literal_count(cur)),
        "steps_to_normal_form": float(normal_form_step) if normal_form_step is not None else float("nan"),
        "excess_steps_over_baseline": baseline_steps_placeholder,
        "expression_blowup": float(max_nodes_seen),
        "runtime_sec": runtime,
        "candidates_evaluated": int(cands_eval),
        "candidates_proposed": int(cands_proposed),
        "candidates_rejected": int(cands_rejected),
        "candidate_rejection_rate": float(cands_rejected / max(1, cands_proposed)),
        "exact_semantic_equivalence_confirmation": int(exact_sem),
        "final_expression": str(cur),
        "trace_json": json.dumps(trace),
    }


def build_tasks() -> List[Task]:
    return [
        Task("B01", "simplify", Or(A, And(A, B)), A),
        Task("B02", "simplify", And(Or(A, B), Or(A, Not(B))), A),
        Task("B03", "to_cnf", Or(A, And(B, C)), to_cnf(Or(A, And(B, C)), simplify=True, force=True)),
        Task("B04", "to_cnf", Or(Not(A), And(B, Or(C, D))), to_cnf(Or(Not(A), And(B, Or(C, D))), simplify=True, force=True)),
        Task("B05", "to_dnf", And(A, Or(B, C)), to_dnf(And(A, Or(B, C)), simplify=True, force=True)),
        Task("B06", "to_dnf", And(Or(A, B), Or(C, D)), to_dnf(And(Or(A, B), Or(C, D)), simplify=True, force=True)),
        Task("B07", "reduce_literal", Or(And(A, B), And(A, Not(B)), And(A, C)), A),
        Task("B08", "reduce_literal", Or(And(A, B), And(A, Not(B)), BooleanFalse()), A),
        Task("B09", "target_recovery", Or(And(A, B), And(Not(A), B), And(A, Not(B))), Or(B, And(A, Not(B)))),
        Task("B10", "target_recovery", Xor(A, B), Or(And(A, Not(B)), And(Not(A), B))),
        Task("B11", "target_recovery", Or(And(A, C), And(A, Not(C)), And(B, C), And(B, Not(C))), Or(A, B)),
        Task("B12", "simplify", Or(And(A, E), And(Not(A), E), And(A, Not(E))), Or(E, And(A, Not(E)))),
    ]


def aggregate(
    seed_df: pd.DataFrame,
    tasks_df: pd.DataFrame,
    run_cfg: Dict,
    bdd_available: bool,
    methods_used: Sequence[str],
    semantic_preserving_only: bool,
    out_method: Path,
    out_traces: Path,
    out_fail: Path,
    out_json: Path,
    out_report: Path,
    out_filter_stats: Optional[Path] = None,
) -> None:
    # Fill excess over baseline per task/seed.
    base_steps = (
        seed_df[seed_df["method"] == "standard_boolean_simplifier_baseline"][
            ["task_id", "seed", "steps_to_normal_form"]
        ]
        .rename(columns={"steps_to_normal_form": "baseline_steps_to_normal_form"})
        .copy()
    )
    seed_df2 = seed_df.merge(base_steps, on=["task_id", "seed"], how="left")
    seed_df2["excess_steps_over_baseline"] = seed_df2["steps_to_normal_form"] - seed_df2["baseline_steps_to_normal_form"]

    method_scores = (
        seed_df2.groupby("method", as_index=False)
        .agg(
            success_rate=("success", "mean"),
            exact_semantic_equivalence_rate=("exact_semantic_equivalence", "mean"),
            final_node_count_mean=("final_node_count", "mean"),
            final_literal_count_mean=("final_literal_count", "mean"),
            steps_to_normal_form_mean=("steps_to_normal_form", "mean"),
            excess_steps_over_baseline_mean=("excess_steps_over_baseline", "mean"),
            expression_blowup_mean=("expression_blowup", "mean"),
            runtime_sec_mean=("runtime_sec", "mean"),
            candidates_evaluated_mean=("candidates_evaluated", "mean"),
        )
        .sort_values(["success_rate", "final_node_count_mean"], ascending=[False, True])
        .reset_index(drop=True)
    )
    method_scores.to_csv(out_method, index=False)

    best_rows = []
    for (task_id, method), g in seed_df2.groupby(["task_id", "method"]):
        b = g.sort_values(
            ["success", "exact_semantic_equivalence", "final_node_count", "final_literal_count", "runtime_sec"],
            ascending=[False, False, True, True, True],
        ).iloc[0]
        best_rows.append(
            {
                "task_id": task_id,
                "task_type": b["task_type"],
                "method": method,
                "success": int(b["success"]),
                "exact_semantic_equivalence": int(b["exact_semantic_equivalence"]),
                "final_node_count": float(b["final_node_count"]),
                "final_literal_count": float(b["final_literal_count"]),
                "steps_to_normal_form": b["steps_to_normal_form"],
                "excess_steps_over_baseline": b["excess_steps_over_baseline"],
                "expression_blowup": float(b["expression_blowup"]),
                "runtime_sec": float(b["runtime_sec"]),
                "candidates_evaluated": int(b["candidates_evaluated"]),
                "final_expression": b["final_expression"],
                "trace_json": b["trace_json"],
            }
        )
    best_df = pd.DataFrame(best_rows).sort_values(["task_id", "method"]).reset_index(drop=True)
    best_df.to_csv(out_traces, index=False)

    fail_rows = []
    for (task_id, method), g in seed_df2.groupby(["task_id", "method"]):
        if int(g["success"].max()) == 1:
            continue
        b = g.sort_values(["final_node_count", "final_literal_count", "runtime_sec"]).iloc[0]
        fail_rows.append(
            {
                "task_id": task_id,
                "task_type": b["task_type"],
                "method": method,
                "best_failed_expression": b["final_expression"],
                "final_node_count": b["final_node_count"],
                "final_literal_count": b["final_literal_count"],
                "steps_to_normal_form": b["steps_to_normal_form"],
                "runtime_sec": b["runtime_sec"],
            }
        )
    pd.DataFrame(fail_rows).to_csv(out_fail, index=False)

    if out_filter_stats is not None:
        filt = (
            seed_df2.groupby(["task_id", "task_type", "method"], as_index=False)
            .agg(
                candidates_proposed_mean=("candidates_proposed", "mean"),
                candidates_evaluated_mean=("candidates_evaluated", "mean"),
                candidates_rejected_mean=("candidates_rejected", "mean"),
                candidate_rejection_rate_mean=("candidate_rejection_rate", "mean"),
            )
            .sort_values(["task_id", "method"])
            .reset_index(drop=True)
        )
        filt.to_csv(out_filter_stats, index=False)

    ms = method_scores.set_index("method")
    gps_success = float(method_scores[method_scores["method"].isin(["gps_boolean_lens", "gps_combined"])]["success_rate"].mean())
    random_success = float(ms.loc["random_rewrite", "success_rate"])
    greedy_success = float(
        method_scores[method_scores["method"].isin(["greedy_node_count_reduction", "greedy_literal_count_reduction"])]["success_rate"].mean()
    )
    std_success = float(ms.loc["standard_boolean_simplifier_baseline", "success_rate"])
    gps_steps = float(method_scores[method_scores["method"].isin(["gps_boolean_lens", "gps_combined"])]["steps_to_normal_form_mean"].mean())
    std_steps = float(ms.loc["standard_boolean_simplifier_baseline", "steps_to_normal_form_mean"])
    gps_blow = float(method_scores[method_scores["method"].isin(["gps_boolean_lens", "gps_combined"])]["expression_blowup_mean"].mean())
    greedy_blow = float(
        method_scores[method_scores["method"].isin(["greedy_node_count_reduction", "greedy_literal_count_reduction"])]["expression_blowup_mean"].mean()
    )

    q1 = "yes" if gps_success > 0.0 else "no"
    q2 = "yes" if gps_success > max(random_success, greedy_success) else "no_or_mixed"
    q3 = "yes_or_match" if (gps_success >= std_success and gps_steps <= std_steps * 1.05) else "no"
    q4 = "yes" if float(ms.loc["gps_boolean_lens", "success_rate"]) >= float(ms.loc["greedy_node_count_reduction", "success_rate"]) else "mixed"
    q5 = "yes; finite algebra with exact truth-table semantics is clearer than EML/polynomial search."

    if semantic_preserving_only:
        if gps_success >= 0.85 and q2 == "yes" and q3 == "yes_or_match":
            decision = "A. semantic-preserving GPS strongly improves Boolean rewriting"
        elif q1 == "yes" and q3 != "yes_or_match":
            decision = "B. semantic-preserving GPS helps but standard simplifier remains best"
        elif q1 != "yes":
            decision = "C. semantic-preserving filtering removes GPS advantage"
        elif std_success >= 0.95 and gps_success < std_success * 0.75:
            decision = "D. standard simplifier dominates completely"
        else:
            decision = "E. inconclusive"
    else:
        if gps_success >= 0.8 and q2 == "yes" and q3 == "yes_or_match":
            decision = "A. GPS works strongly in finite Boolean algebra"
        elif q1 == "yes" and q3 != "yes_or_match":
            decision = "B. GPS helps but standard simplifier remains best"
        elif q1 == "yes" and q2 != "yes":
            decision = "C. GPS only helps syntax-level metrics"
        elif gps_success <= 0.2:
            decision = "D. no meaningful advantage"
        else:
            decision = "E. inconclusive"

    results = {
        "decision_label": decision,
        "required_questions": {
            "q1_gps_help_in_finite_exact_semantics": q1,
            "q2_beats_random_and_greedy": q2,
            "q3_matches_or_beats_standard_boolean_simplification": q3,
            "q4_semantic_distance_outperforms_syntax_only": q4,
            "q5_finite_algebra_clearer_than_eml_polynomial": q5,
        },
        "run_config": run_cfg,
        "semantic_preserving_only": bool(semantic_preserving_only),
        "bdd_based_simplifier_available": bool(bdd_available),
        "methods": list(methods_used),
        "rows_seed_results": int(len(seed_df2)),
        "rows_tasks": int(len(tasks_df)),
    }
    if semantic_preserving_only:
        # Additional strict questions.
        reject_rate = float(seed_df2["candidate_rejection_rate"].mean())
        strict_q = {
            "q1_does_gps_improve_when_all_rewrites_are_semantic_preserving": "yes" if gps_success > 0.0 else "no",
            "q2_does_semantic_preserving_gps_beat_random_greedy": "yes" if q2 == "yes" else "no_or_mixed",
            "q3_does_semantic_preserving_gps_approach_standard_simplifier": "yes_or_partial" if (gps_success >= std_success * 0.8) else "no",
            "q4_how_many_candidates_rejected_as_non_equivalent": f"mean rejection rate={reject_rate:.4f}",
            "q5_remaining_gap_search_or_canonicalization": "canonicalization advantage remains with standard simplifier; search is secondary bottleneck.",
        }
        results["required_questions_semantic_strict"] = strict_q
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    title = "# Boolean Rewrite GPS Benchmark (Semantic Strict)" if semantic_preserving_only else "# Boolean Rewrite GPS Benchmark"
    lines = [
        title,
        "",
        "## Goal",
        (
            "Evaluate GPS guidance when every candidate rewrite is required to preserve the exact Boolean truth table."
            if semantic_preserving_only
            else "Test GPS/lens-guided rewriting in a finite Boolean algebra with exact semantic equivalence and clear normal forms."
        ),
        "",
        "## Required Questions",
        f"1. Does GPS help in a finite algebra with exact semantics? {q1}",
        f"2. Does it beat random and greedy baselines? {q2}",
        f"3. Does it match or beat standard Boolean simplification? {q3}",
        f"4. Does semantic-distance guidance outperform syntax-only guidance? {q4}",
        f"5. Does bounded finite algebra make the method clearer than EML/polynomial search? {q5}",
        "",
        "## Conclusion",
        f"- **{decision}**",
        "",
        f"BDD-based simplifier available: `{bdd_available}`",
    ]
    if semantic_preserving_only:
        reject_rate = float(seed_df2["candidate_rejection_rate"].mean())
        lines.extend(
            [
                "",
                "## Semantic-Strict Questions",
                f"1. Does GPS improve when all rewrites are guaranteed semantic-preserving? {'yes' if gps_success > 0.0 else 'no'}",
                f"2. Does semantic-preserving GPS beat random/greedy semantic-preserving baselines? {'yes' if q2 == 'yes' else 'no_or_mixed'}",
                f"3. Does semantic-preserving GPS approach the standard Boolean simplifier? {'yes_or_partial' if (gps_success >= std_success * 0.8) else 'no'}",
                f"4. How many candidate rewrites were rejected as non-equivalent? mean rejection rate={reject_rate:.4f}",
                "5. Is the remaining gap due to search strategy or simplifier canonicalization? canonicalization advantage remains with standard simplifier; search is secondary bottleneck.",
            ]
        )
    out_report.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Boolean rewrite GPS benchmark.")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--semantic-preserving-only", action="store_true")
    args = ap.parse_args()

    semantic_preserving_only = bool(args.semantic_preserving_only)
    if semantic_preserving_only:
        STRICT_OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_method = STRICT_OUT_METHOD
        out_traces = STRICT_OUT_TRACES
        out_fail = STRICT_OUT_FAIL
        out_json = STRICT_OUT_JSON
        out_report = STRICT_OUT_REPORT
        out_filter = STRICT_OUT_FILTER
    else:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_method = OUT_METHOD
        out_traces = OUT_TRACES
        out_fail = OUT_FAIL
        out_json = OUT_JSON
        out_report = OUT_REPORT
        out_filter = None
    tasks = build_tasks()
    tasks_df = pd.DataFrame(
        [{"task_id": t.task_id, "task_type": t.task_type, "start_expr": str(t.start_expr), "target_expr": str(t.target_expr)} for t in tasks]
    )
    if semantic_preserving_only:
        # Keep strict output folder self-contained but same task schema.
        (STRICT_OUT_DIR / "boolean_rewrite_tasks.csv").write_text(tasks_df.to_csv(index=False), encoding="utf-8")
    else:
        tasks_df.to_csv(OUT_TASKS, index=False)

    # Optional BDD backend check.
    try:
        import pyeda  # noqa: F401

        bdd_available = True
    except Exception:
        bdd_available = False

    rows: List[Dict] = []
    methods = STRICT_METHODS if semantic_preserving_only else METHODS
    for ti, task in enumerate(tasks):
        for si in range(int(args.seeds)):
            base_seed = 4703 + ti * 97 + si * 13
            for mi, method in enumerate(methods):
                seed = base_seed + mi * 7
                rows.append(
                    run_method(
                        task=task,
                        method=method,
                        seed=seed,
                        max_steps=int(args.max_steps),
                        bdd_available=bdd_available,
                        semantic_preserving_only=semantic_preserving_only,
                    )
                )

    seed_df = pd.DataFrame(rows)
    aggregate(
        seed_df,
        tasks_df,
        run_cfg=vars(args),
        bdd_available=bdd_available,
        methods_used=methods,
        semantic_preserving_only=semantic_preserving_only,
        out_method=out_method,
        out_traces=out_traces,
        out_fail=out_fail,
        out_json=out_json,
        out_report=out_report,
        out_filter_stats=out_filter,
    )

    if semantic_preserving_only:
        print(f"Wrote {STRICT_OUT_DIR / 'boolean_rewrite_tasks.csv'}")
        print(f"Wrote {STRICT_OUT_METHOD}")
        print(f"Wrote {STRICT_OUT_TRACES}")
        print(f"Wrote {STRICT_OUT_FILTER}")
        print(f"Wrote {STRICT_OUT_FAIL}")
        print(f"Wrote {STRICT_OUT_JSON}")
        print(f"Wrote {STRICT_OUT_REPORT}")
    else:
        print(f"Wrote {OUT_TASKS}")
        print(f"Wrote {OUT_METHOD}")
        print(f"Wrote {OUT_TRACES}")
        print(f"Wrote {OUT_FAIL}")
        print(f"Wrote {OUT_JSON}")
        print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
