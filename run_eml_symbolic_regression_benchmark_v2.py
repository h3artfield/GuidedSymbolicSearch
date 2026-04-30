import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


OUT_DIR = Path("phase4_outputs") / "symbolic_regression_benchmark_v2"
OUT_METHOD = OUT_DIR / "v2_method_scores.csv"
OUT_TARGET = OUT_DIR / "v2_target_breakdown.csv"
OUT_PA_HO = OUT_DIR / "v2_primitive_allowed_vs_heldout.csv"
OUT_EML_ONLY = OUT_DIR / "v2_eml_only_scores.csv"
OUT_DELTA = OUT_DIR / "v2_ablation_deltas.csv"
OUT_BEST = OUT_DIR / "v2_best_expressions.csv"
OUT_JSON = OUT_DIR / "v2_results.json"
OUT_REPORT = OUT_DIR / "EML_SYMBOLIC_REGRESSION_BENCHMARK_V2_REPORT.md"


MODES = [
    "A_primitive_allowed",
    "B_primitive_heldout",
    "C_eml_only",
]

METHODS = [
    "M1_random_standard_expression_tree_search",
    "M2_greedy_standard_expression_tree_search",
    "M3_symbolic_regression_baseline_beam",
    "M4_eml_random",
    "M5_eml_greedy",
    "M6_eml_gps_safe_geometry",
    "M7_eml_gps_combined",
    "M8_eml_gps_shuffled_guidance",
    "M9_eml_gps_random_ranking",
    "M10_eml_gps_complexity_only",
]


@dataclass(frozen=True)
class Expr:
    op: str
    args: Tuple["Expr", ...] = ()
    value: float = 0.0


def var_x() -> Expr:
    return Expr("x")


def const(v: float) -> Expr:
    return Expr("const", value=float(v))


def node_count(e: Expr) -> int:
    return 1 + sum(node_count(a) for a in e.args)


def depth(e: Expr) -> int:
    if not e.args:
        return 1
    return 1 + max(depth(a) for a in e.args)


def collect_paths(e: Expr, path: Tuple[int, ...] = ()) -> List[Tuple[int, ...]]:
    out = [path]
    for i, a in enumerate(e.args):
        out.extend(collect_paths(a, path + (i,)))
    return out


def get_subexpr(e: Expr, path: Tuple[int, ...]) -> Expr:
    cur = e
    for idx in path:
        cur = cur.args[idx]
    return cur


def replace_subexpr(e: Expr, path: Tuple[int, ...], repl: Expr) -> Expr:
    if not path:
        return repl
    idx = path[0]
    new_args = list(e.args)
    new_args[idx] = replace_subexpr(new_args[idx], path[1:], repl)
    return Expr(e.op, tuple(new_args), e.value)


def eval_expr(e: Expr, x: np.ndarray) -> np.ndarray:
    op = e.op
    if op == "x":
        return x
    if op == "const":
        return np.full_like(x, float(e.value), dtype=float)
    if op == "add":
        return eval_expr(e.args[0], x) + eval_expr(e.args[1], x)
    if op == "sub":
        return eval_expr(e.args[0], x) - eval_expr(e.args[1], x)
    if op in {"mul", "p"}:
        return eval_expr(e.args[0], x) * eval_expr(e.args[1], x)
    if op == "div":
        den = eval_expr(e.args[1], x)
        den = np.where(np.abs(den) < 1e-6, np.sign(den) * 1e-6 + (den == 0) * 1e-6, den)
        return eval_expr(e.args[0], x) / den
    if op == "sin":
        return np.sin(eval_expr(e.args[0], x))
    if op == "cos":
        return np.cos(eval_expr(e.args[0], x))
    if op == "exp":
        return np.exp(np.clip(eval_expr(e.args[0], x), -20, 20))
    if op == "log":
        z = np.abs(eval_expr(e.args[0], x))
        return np.log(np.clip(z, 1e-6, None))
    if op == "neg":
        return -eval_expr(e.args[0], x)
    if op == "square":
        z = eval_expr(e.args[0], x)
        return z * z
    raise ValueError(op)


def expr_to_string(e: Expr) -> str:
    op = e.op
    if op == "x":
        return "x"
    if op == "const":
        return f"{e.value:.4g}"
    if op == "add":
        return f"({expr_to_string(e.args[0])} + {expr_to_string(e.args[1])})"
    if op == "sub":
        return f"({expr_to_string(e.args[0])} - {expr_to_string(e.args[1])})"
    if op in {"mul", "p"}:
        return f"({expr_to_string(e.args[0])} * {expr_to_string(e.args[1])})"
    if op == "div":
        return f"({expr_to_string(e.args[0])} / {expr_to_string(e.args[1])})"
    if op == "sin":
        return f"sin({expr_to_string(e.args[0])})"
    if op == "cos":
        return f"cos({expr_to_string(e.args[0])})"
    if op == "exp":
        return f"exp({expr_to_string(e.args[0])})"
    if op == "log":
        return f"log({expr_to_string(e.args[0])})"
    if op == "neg":
        return f"-({expr_to_string(e.args[0])})"
    if op == "square":
        return f"({expr_to_string(e.args[0])})^2"
    return op


def expr_to_eml_like(e: Expr) -> str:
    op = e.op
    if op == "x":
        return "x"
    if op == "const":
        return f"{e.value:.4g}"
    if op == "add":
        return f"Add[{expr_to_eml_like(e.args[0])},{expr_to_eml_like(e.args[1])}]"
    if op == "sub":
        return f"Sub[{expr_to_eml_like(e.args[0])},{expr_to_eml_like(e.args[1])}]"
    if op in {"mul", "p"}:
        return f"P[{expr_to_eml_like(e.args[0])},{expr_to_eml_like(e.args[1])}]"
    if op == "div":
        return f"Div[{expr_to_eml_like(e.args[0])},{expr_to_eml_like(e.args[1])}]"
    if op == "sin":
        return f"Sin[{expr_to_eml_like(e.args[0])}]"
    if op == "cos":
        return f"Cos[{expr_to_eml_like(e.args[0])}]"
    if op == "exp":
        return f"E^[{expr_to_eml_like(e.args[0])}]"
    if op == "log":
        return f"Log[{expr_to_eml_like(e.args[0])}]"
    if op == "neg":
        return f"Neg[{expr_to_eml_like(e.args[0])}]"
    if op == "square":
        inner = expr_to_eml_like(e.args[0])
        return f"P[{inner},{inner}]"
    return expr_to_string(e)


def is_interpretable(e: Expr) -> bool:
    return node_count(e) <= 16 and depth(e) <= 6


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(err * err))
    rmse = float(math.sqrt(max(mse, 0.0)))
    mae = float(np.mean(np.abs(err)))
    den = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float("nan") if den <= 1e-12 else float(1.0 - np.sum(err * err) / den)
    return {"rmse": rmse, "mae": mae, "r2": r2}


def score_expr(e: Expr, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    yp = eval_expr(e, x)
    m = metrics(y, yp)
    m["depth"] = float(depth(e))
    m["node_count"] = float(node_count(e))
    return m


def z_norm(vals: Sequence[float]) -> List[float]:
    arr = np.array(list(vals), dtype=float)
    if arr.size == 0:
        return []
    m = float(np.mean(arr))
    s = float(np.std(arr))
    if s < 1e-12:
        return [0.0 for _ in arr]
    return [float((v - m) / s) for v in arr]


def random_const(rng: random.Random) -> Expr:
    v = rng.uniform(-3.0, 3.0)
    if rng.random() < 0.35:
        v = round(v)
    return const(v)


def random_leaf(rng: random.Random) -> Expr:
    return var_x() if rng.random() < 0.55 else random_const(rng)


def random_tree(
    rng: random.Random,
    max_depth: int,
    unary_ops: Sequence[str],
    binary_ops: Sequence[str],
    p_stop: float = 0.30,
    d: int = 1,
) -> Expr:
    if d >= max_depth or rng.random() < p_stop:
        return random_leaf(rng)
    if unary_ops and rng.random() < 0.45:
        op = rng.choice(list(unary_ops))
        return Expr(op, (random_tree(rng, max_depth, unary_ops, binary_ops, p_stop, d + 1),))
    op = rng.choice(list(binary_ops))
    return Expr(
        op,
        (
            random_tree(rng, max_depth, unary_ops, binary_ops, p_stop, d + 1),
            random_tree(rng, max_depth, unary_ops, binary_ops, p_stop, d + 1),
        ),
    )


def mutate_expr(
    e: Expr,
    rng: random.Random,
    unary_ops: Sequence[str],
    binary_ops: Sequence[str],
    max_depth: int,
) -> Expr:
    paths = collect_paths(e)
    path = rng.choice(paths)
    target = get_subexpr(e, path)
    actions = ["replace_subtree", "grow_binary", "const_tweak"]
    if unary_ops:
        actions.append("wrap_unary")
    action = rng.choice(actions)
    if action == "replace_subtree":
        repl = random_tree(rng, max_depth=max_depth, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.40)
        return replace_subexpr(e, path, repl)
    if action == "wrap_unary":
        op = rng.choice(list(unary_ops))
        return replace_subexpr(e, path, Expr(op, (target,)))
    if action == "grow_binary":
        op = rng.choice(list(binary_ops))
        return replace_subexpr(e, path, Expr(op, (target, random_leaf(rng))))
    if target.op == "const":
        return replace_subexpr(e, path, const(target.value + rng.uniform(-0.8, 0.8)))
    return replace_subexpr(e, path, random_const(rng))


def budget_exhausted(evals: int, t0: float, max_evals: int, runtime_cap_sec: float) -> bool:
    if evals >= max_evals:
        return True
    if (time.perf_counter() - t0) >= runtime_cap_sec:
        return True
    return False


def random_search(
    rng: random.Random,
    x: np.ndarray,
    y: np.ndarray,
    unary_ops: Sequence[str],
    binary_ops: Sequence[str],
    max_depth: int,
    max_evals: int,
    runtime_cap_sec: float,
) -> Tuple[Expr, Dict[str, float], int]:
    t0 = time.perf_counter()
    best_e, best_m = None, None
    evals = 0
    while not budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
        e = random_tree(rng, max_depth=max_depth, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.35)
        m = score_expr(e, x, y)
        evals += 1
        if best_m is None or m["rmse"] < best_m["rmse"]:
            best_e, best_m = e, m
    return best_e, best_m, evals


def greedy_search(
    rng: random.Random,
    x: np.ndarray,
    y: np.ndarray,
    unary_ops: Sequence[str],
    binary_ops: Sequence[str],
    max_depth: int,
    max_evals: int,
    runtime_cap_sec: float,
) -> Tuple[Expr, Dict[str, float], int]:
    t0 = time.perf_counter()
    cur = random_tree(rng, max_depth=max_depth, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.45)
    cur_m = score_expr(cur, x, y)
    best_e, best_m = cur, cur_m
    evals = 1
    stall = 0
    while not budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
        cands = []
        for _ in range(12):
            if budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
                break
            c = mutate_expr(cur, rng, unary_ops, binary_ops, max_depth=max_depth)
            m = score_expr(c, x, y)
            evals += 1
            cands.append((c, m))
            if m["rmse"] < best_m["rmse"]:
                best_e, best_m = c, m
        if not cands:
            break
        cands = sorted(cands, key=lambda cm: (cm[1]["rmse"] + 0.005 * cm[1]["node_count"] + 0.01 * cm[1]["depth"]))
        next_e, next_m = cands[0]
        if next_m["rmse"] + 1e-12 < cur_m["rmse"]:
            cur, cur_m = next_e, next_m
            stall = 0
        else:
            stall += 1
            if stall >= 3:
                cur = random_tree(rng, max_depth=max_depth, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.5)
                cur_m = score_expr(cur, x, y)
                evals += 1
                stall = 0
    return best_e, best_m, evals


def baseline_beam_search(
    rng: random.Random,
    x: np.ndarray,
    y: np.ndarray,
    unary_ops: Sequence[str],
    binary_ops: Sequence[str],
    max_depth: int,
    max_evals: int,
    runtime_cap_sec: float,
) -> Tuple[Expr, Dict[str, float], int]:
    t0 = time.perf_counter()
    beam = [random_tree(rng, max_depth=max_depth, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.45) for _ in range(6)]
    beam_m = [score_expr(e, x, y) for e in beam]
    evals = len(beam)
    bi = int(np.argmin([m["rmse"] for m in beam_m]))
    best_e, best_m = beam[bi], beam_m[bi]
    while not budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
        rows = []
        for i, p in enumerate(beam):
            for _ in range(5):
                if budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
                    break
                c = mutate_expr(p, rng, unary_ops, binary_ops, max_depth=max_depth)
                m = score_expr(c, x, y)
                evals += 1
                rows.append((c, m))
                if m["rmse"] < best_m["rmse"]:
                    best_e, best_m = c, m
        if not rows:
            break
        rows = sorted(rows, key=lambda cm: (cm[1]["rmse"], cm[1]["node_count"], cm[1]["depth"]))
        beam = [cm[0] for cm in rows[:6]]
        beam_m = [cm[1] for cm in rows[:6]]
    return best_e, best_m, evals


def gps_search_ablation(
    rng: random.Random,
    x: np.ndarray,
    y: np.ndarray,
    unary_ops: Sequence[str],
    binary_ops: Sequence[str],
    max_depth: int,
    max_evals: int,
    runtime_cap_sec: float,
    mode: str,
) -> Tuple[Expr, Dict[str, float], int]:
    t0 = time.perf_counter()
    beam = [random_tree(rng, max_depth=max_depth, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.45) for _ in range(5)]
    beam_m = [score_expr(e, x, y) for e in beam]
    evals = len(beam)
    bi = int(np.argmin([m["rmse"] for m in beam_m]))
    best_e, best_m = beam[bi], beam_m[bi]
    while not budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
        cand_rows = []
        for bi, parent in enumerate(beam):
            p_rmse = beam_m[bi]["rmse"]
            for _ in range(6):
                if budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
                    break
                c = mutate_expr(parent, rng, unary_ops, binary_ops, max_depth=max_depth)
                m = score_expr(c, x, y)
                evals += 1
                cand_rows.append({"expr": c, "metrics": m, "parent_rmse": p_rmse})
                if m["rmse"] < best_m["rmse"]:
                    best_e, best_m = c, m
        if not cand_rows:
            break

        improv = [r["parent_rmse"] - r["metrics"]["rmse"] for r in cand_rows]
        neg_rmse = [-r["metrics"]["rmse"] for r in cand_rows]
        safe_scores = [a + b for a, b in zip(z_norm(improv), z_norm(neg_rmse))]

        if mode == "safe_geometry":
            final_scores = list(safe_scores)
        elif mode == "combined":
            look_gain = []
            novelty = []
            seen = {expr_to_eml_like(b) for b in beam}
            for r in cand_rows:
                probe_best = r["metrics"]["rmse"]
                for _ in range(2):
                    if budget_exhausted(evals, t0, max_evals, runtime_cap_sec):
                        break
                    p = mutate_expr(r["expr"], rng, unary_ops, binary_ops, max_depth=max_depth)
                    pm = score_expr(p, x, y)
                    evals += 1
                    probe_best = min(probe_best, pm["rmse"])
                    if pm["rmse"] < best_m["rmse"]:
                        best_e, best_m = p, pm
                look_gain.append(r["metrics"]["rmse"] - probe_best)
                novelty.append(1.0 if expr_to_eml_like(r["expr"]) not in seen else 0.0)
            final_scores = [0.50 * s + 0.35 * l + 0.15 * n for s, l, n in zip(safe_scores, z_norm(look_gain), z_norm(novelty))]
        elif mode == "shuffled":
            final_scores = list(safe_scores)
            rng.shuffle(final_scores)
        elif mode == "random":
            final_scores = [rng.uniform(-1.0, 1.0) for _ in cand_rows]
        elif mode == "complexity_only":
            final_scores = [-(0.7 * a + 0.3 * b) for a, b in zip(z_norm([r["metrics"]["node_count"] for r in cand_rows]), z_norm([r["metrics"]["depth"] for r in cand_rows]))]
        else:
            raise ValueError(mode)

        idx = np.argsort(np.array(final_scores))[::-1][:5]
        beam = [cand_rows[i]["expr"] for i in idx]
        beam_m = [cand_rows[i]["metrics"] for i in idx]
    return best_e, best_m, evals


def build_targets(noise_std: float = 0.0, n_grid: int = 220) -> List[Dict]:
    def tg(name: str, fn, lo: float, hi: float, success_rmse: float) -> Dict:
        x = np.linspace(lo, hi, n_grid, dtype=float)
        y = fn(x)
        if noise_std > 0:
            y = y + np.random.default_rng(3507).normal(0.0, noise_std, size=y.shape[0])
        return {
            "target_name": name,
            "x_min": lo,
            "x_max": hi,
            "noise_std": noise_std,
            "success_rmse_threshold": success_rmse,
            "x": x,
            "y": y,
        }

    return [
        tg("x^2 + x + 1", lambda x: x * x + x + 1.0, -2.0, 2.0, 0.08),
        tg("sin(x)", lambda x: np.sin(x), -2.0, 2.0, 0.05),
        tg("exp(-x)", lambda x: np.exp(-x), -2.0, 2.0, 0.08),
        tg("log(1+x)", lambda x: np.log1p(x), 0.1, 3.0, 0.07),
        tg("sin(x) + x^2", lambda x: np.sin(x) + x * x, -2.0, 2.0, 0.12),
        tg("exp(-x) * cos(3x)", lambda x: np.exp(-x) * np.cos(3.0 * x), -2.0, 2.0, 0.12),
    ]


def get_targets(noise_std: float, grid_size: int) -> List[Dict]:
    return build_targets(noise_std=float(noise_std), n_grid=int(grid_size))


def heldout_unary_for_target(target_name: str) -> List[str]:
    if target_name == "sin(x)":
        return ["sin"]
    if target_name == "exp(-x)":
        return ["exp"]
    if target_name == "log(1+x)":
        return ["log"]
    if target_name == "exp(-x) * cos(3x)":
        return ["exp", "cos"]
    return []


def op_sets(mode: str, target_name: str) -> Tuple[List[str], List[str], List[str], List[str]]:
    # returns: standard_unary, standard_binary, eml_unary, eml_binary
    std_unary = ["exp", "log", "sin", "cos", "neg"]
    std_binary = ["add", "sub", "mul", "div"]
    eml_unary = ["exp", "log", "sin", "cos", "neg", "square"]
    eml_binary = ["p", "add", "sub", "div"]

    if mode == "A_primitive_allowed":
        return std_unary, std_binary, eml_unary, eml_binary
    if mode == "B_primitive_heldout":
        blocked = set(heldout_unary_for_target(target_name))
        std_u = [u for u in std_unary if u not in blocked]
        eml_u = [u for u in eml_unary if u not in blocked]
        return std_u, std_binary, eml_u, eml_binary
    if mode == "C_eml_only":
        # no direct elementary primitives for standard branch; EML construction-only subset.
        std_u = ["neg"]
        std_b = ["add", "sub", "mul", "div"]
        eml_u = ["neg", "square"]
        eml_b = ["p", "add", "sub", "div"]
        return std_u, std_b, eml_u, eml_b
    raise ValueError(mode)


def run_method(
    method: str,
    seed: int,
    x: np.ndarray,
    y: np.ndarray,
    std_unary: Sequence[str],
    std_binary: Sequence[str],
    eml_unary: Sequence[str],
    eml_binary: Sequence[str],
    max_depth: int,
    max_evals: int,
    runtime_cap_sec: float,
) -> Dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    if method == "M1_random_standard_expression_tree_search":
        e, m, evals = random_search(rng, x, y, std_unary, std_binary, max_depth, max_evals, runtime_cap_sec)
    elif method == "M2_greedy_standard_expression_tree_search":
        e, m, evals = greedy_search(rng, x, y, std_unary, std_binary, max_depth, max_evals, runtime_cap_sec)
    elif method == "M3_symbolic_regression_baseline_beam":
        e, m, evals = baseline_beam_search(rng, x, y, std_unary, std_binary, max_depth, max_evals, runtime_cap_sec)
    elif method == "M4_eml_random":
        e, m, evals = random_search(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec)
    elif method == "M5_eml_greedy":
        e, m, evals = greedy_search(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec)
    elif method == "M6_eml_gps_safe_geometry":
        e, m, evals = gps_search_ablation(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec, mode="safe_geometry")
    elif method == "M7_eml_gps_combined":
        e, m, evals = gps_search_ablation(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec, mode="combined")
    elif method == "M8_eml_gps_shuffled_guidance":
        e, m, evals = gps_search_ablation(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec, mode="shuffled")
    elif method == "M9_eml_gps_random_ranking":
        e, m, evals = gps_search_ablation(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec, mode="random")
    elif method == "M10_eml_gps_complexity_only":
        e, m, evals = gps_search_ablation(rng, x, y, eml_unary, eml_binary, max_depth, max_evals, runtime_cap_sec, mode="complexity_only")
    else:
        raise ValueError(method)
    dt = float(time.perf_counter() - t0)
    return {
        "rmse": float(m["rmse"]),
        "mae": float(m["mae"]),
        "r2": float(m["r2"]),
        "expression_depth": int(m["depth"]),
        "node_count": int(m["node_count"]),
        "candidates_evaluated": int(evals),
        "runtime_sec": dt,
        "best_expression": expr_to_string(e),
        "best_expression_eml_like": expr_to_eml_like(e),
        "interpretable": int(is_interpretable(e)),
    }


def decision_label(method_scores: pd.DataFrame) -> str:
    if method_scores.empty:
        return "E. inconclusive"
    standard_methods = {
        "M1_random_standard_expression_tree_search",
        "M2_greedy_standard_expression_tree_search",
        "M3_symbolic_regression_baseline_beam",
    }
    gps_methods = {
        "M6_eml_gps_safe_geometry",
        "M7_eml_gps_combined",
    }
    eml_base_methods = {
        "M4_eml_random",
        "M5_eml_greedy",
    }

    rows = []
    for (mode, target), g in method_scores.groupby(["mode", "target_name"]):
        g_std = g[g["method"].isin(standard_methods)]
        g_gps = g[g["method"].isin(gps_methods)]
        g_eml = g[g["method"].isin(eml_base_methods)]
        if g_std.empty or g_gps.empty or g_eml.empty:
            continue
        std_best = float(g_std["rmse_mean"].min())
        gps_best = float(g_gps["rmse_mean"].min())
        eml_best = float(g_eml["rmse_mean"].min())
        rows.append(
            {
                "mode": mode,
                "target_name": target,
                "gps_beats_std": int(gps_best < std_best * 0.98),
                "gps_beats_eml_internal": int(gps_best < eml_best * 0.98),
                "gps_competitive_std": int(gps_best <= std_best * 1.05),
            }
        )
    if not rows:
        return "E. inconclusive"
    d = pd.DataFrame(rows)
    a_mode = d[d["mode"] == "A_primitive_allowed"]
    b_mode = d[d["mode"].isin(["B_primitive_heldout", "C_eml_only"])]
    if not a_mode.empty and float(a_mode["gps_beats_std"].mean()) >= 0.50:
        return "A. EML-GPS beats real baselines"
    if (not a_mode.empty and float(a_mode["gps_beats_std"].mean()) < 0.40) and (not b_mode.empty and float(b_mode["gps_beats_std"].mean()) >= 0.50):
        return "B. EML-GPS helps only in EML-only/heldout settings"
    if float(d["gps_beats_eml_internal"].mean()) >= 0.50 and float(d["gps_beats_std"].mean()) < 0.40:
        return "C. GPS guidance improves EML internally but does not beat standard symbolic regression"
    if float(d["gps_beats_eml_internal"].mean()) < 0.30 and float(d["gps_competitive_std"].mean()) < 0.30:
        return "D. no meaningful advantage"
    return "E. inconclusive"


def main() -> None:
    ap = argparse.ArgumentParser(description="Stricter symbolic regression benchmark v2 with primitive controls.")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--max-evals", type=int, default=220)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--runtime-cap-sec", type=float, default=1.25)
    ap.add_argument("--noise-std", type=float, default=0.0)
    ap.add_argument("--grid-size", type=int, default=220)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(3507)
    targets = get_targets(noise_std=float(args.noise_std), grid_size=int(args.grid_size))

    seed_rows: List[Dict] = []
    for mode in MODES:
        for ti, tgt in enumerate(targets):
            target_name = str(tgt["target_name"])
            x, y = tgt["x"], tgt["y"]
            std_unary, std_binary, eml_unary, eml_binary = op_sets(mode, target_name)
            for si in range(int(args.seeds)):
                base_seed = 3507 + ti * 1000 + si * 31
                for mi, method in enumerate(METHODS):
                    seed = base_seed + mi * 7
                    r = run_method(
                        method=method,
                        seed=seed,
                        x=x,
                        y=y,
                        std_unary=std_unary,
                        std_binary=std_binary,
                        eml_unary=eml_unary,
                        eml_binary=eml_binary,
                        max_depth=int(args.max_depth),
                        max_evals=int(args.max_evals),
                        runtime_cap_sec=float(args.runtime_cap_sec),
                    )
                    seed_rows.append(
                        {
                            "mode": mode,
                            "target_name": target_name,
                            "x_min": float(tgt["x_min"]),
                            "x_max": float(tgt["x_max"]),
                            "noise_std": float(tgt["noise_std"]),
                            "success_rmse_threshold": float(tgt["success_rmse_threshold"]),
                            "method": method,
                            "seed": int(seed),
                            **r,
                            "success": int(r["rmse"] <= float(tgt["success_rmse_threshold"])),
                        }
                    )

    seed_df = pd.DataFrame(seed_rows)
    method_scores = (
        seed_df.groupby(["mode", "target_name", "method"], as_index=False)
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            r2_mean=("r2", "mean"),
            expression_complexity_mean=("node_count", "mean"),
            depth_mean=("expression_depth", "mean"),
            node_count_mean=("node_count", "mean"),
            candidates_evaluated_mean=("candidates_evaluated", "mean"),
            runtime_sec_mean=("runtime_sec", "mean"),
            success_rate=("success", "mean"),
            interpretable_rate=("interpretable", "mean"),
        )
        .sort_values(["mode", "target_name", "rmse_mean", "node_count_mean"])
        .reset_index(drop=True)
    )

    winners = (
        method_scores.sort_values(["mode", "target_name", "rmse_mean", "node_count_mean"])
        .groupby(["mode", "target_name"], as_index=False)
        .first()[["mode", "target_name", "method", "rmse_mean", "node_count_mean", "success_rate"]]
        .rename(columns={"method": "per_target_winner"})
    )

    best_rows = []
    for (mode, tgt, method), g in seed_df.groupby(["mode", "target_name", "method"]):
        b = g.sort_values(["rmse", "node_count", "expression_depth"]).iloc[0]
        best_rows.append(
            {
                "mode": mode,
                "target_name": tgt,
                "method": method,
                "best_expression": b["best_expression"],
                "best_expression_eml_like": b["best_expression_eml_like"],
                "rmse": float(b["rmse"]),
                "mae": float(b["mae"]),
                "r2": float(b["r2"]),
                "depth": int(b["expression_depth"]),
                "node_count": int(b["node_count"]),
                "interpretable": int(b["interpretable"]),
            }
        )
    best_df = pd.DataFrame(best_rows).sort_values(["mode", "target_name", "rmse", "node_count"]).reset_index(drop=True)

    # primitive-allowed vs heldout
    pivot_rows = []
    for method in METHODS:
        for tgt in sorted(method_scores["target_name"].unique().tolist()):
            a = method_scores[(method_scores["mode"] == "A_primitive_allowed") & (method_scores["target_name"] == tgt) & (method_scores["method"] == method)]
            b = method_scores[(method_scores["mode"] == "B_primitive_heldout") & (method_scores["target_name"] == tgt) & (method_scores["method"] == method)]
            if a.empty or b.empty:
                continue
            ra = float(a.iloc[0]["rmse_mean"])
            rb = float(b.iloc[0]["rmse_mean"])
            pivot_rows.append(
                {
                    "method": method,
                    "target_name": tgt,
                    "rmse_primitive_allowed": ra,
                    "rmse_primitive_heldout": rb,
                    "heldout_minus_allowed_rmse": rb - ra,
                    "success_allowed": float(a.iloc[0]["success_rate"]),
                    "success_heldout": float(b.iloc[0]["success_rate"]),
                }
            )
    pa_ho_df = pd.DataFrame(pivot_rows)

    # eml-only slice
    eml_only_df = method_scores[method_scores["mode"] == "C_eml_only"].copy()

    # ablation deltas (gps vs shuffled/random/complexity)
    delta_rows = []
    for (mode, tgt), g in method_scores.groupby(["mode", "target_name"]):
        idx = g.set_index("method")
        for guided in ["M6_eml_gps_safe_geometry", "M7_eml_gps_combined"]:
            if guided not in idx.index:
                continue
            gr = float(idx.loc[guided, "rmse_mean"])
            gs = float(idx.loc[guided, "success_rate"])
            for comp in ["M8_eml_gps_shuffled_guidance", "M9_eml_gps_random_ranking", "M10_eml_gps_complexity_only"]:
                if comp not in idx.index:
                    continue
                cr = float(idx.loc[comp, "rmse_mean"])
                cs = float(idx.loc[comp, "success_rate"])
                delta_rows.append(
                    {
                        "mode": mode,
                        "target_name": tgt,
                        "guided_method": guided,
                        "comparison_method": comp,
                        "guided_vs_comparison_rmse_delta": cr - gr,
                        "guided_vs_comparison_success_delta": gs - cs,
                    }
                )
    delta_df = pd.DataFrame(delta_rows)

    method_scores.to_csv(OUT_METHOD, index=False)
    winners.to_csv(OUT_TARGET, index=False)
    pa_ho_df.to_csv(OUT_PA_HO, index=False)
    eml_only_df.to_csv(OUT_EML_ONLY, index=False)
    delta_df.to_csv(OUT_DELTA, index=False)
    best_df.to_csv(OUT_BEST, index=False)

    decision = decision_label(method_scores)
    results = {
        "decision_label": decision,
        "safe_target_claim": "Symbolic regression benchmark v2 tests whether EML-GPS provides practical search value under fair primitive availability controls and real baseline comparison.",
        "run_config": vars(args),
        "modes": MODES,
        "methods": METHODS,
        "targets": [t["target_name"] for t in targets],
        "symbolic_regression_baseline_available": True,
        "rows_seed_results": int(len(seed_df)),
        "rows_method_scores": int(len(method_scores)),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Symbolic Regression Benchmark V2")
    lines.append("")
    lines.append("## Goal")
    lines.append("Benchmark EML-GPS under strict primitive-availability controls against fair standard baselines.")
    lines.append("")
    lines.append("## Run Config")
    lines.append(f"- seeds: **{args.seeds}**")
    lines.append(f"- max evals: **{args.max_evals}**")
    lines.append(f"- max depth: **{args.max_depth}**")
    lines.append(f"- runtime cap sec: **{args.runtime_cap_sec}**")
    lines.append(f"- noise std: **{args.noise_std}**")
    lines.append("")
    lines.append("## Required Conclusion")
    lines.append(f"- **{decision}**")
    lines.append("")
    lines.append("## Primitive Mode Read")
    for mode in MODES:
        g = method_scores[method_scores["mode"] == mode]
        if g.empty:
            continue
        best = (
            g.groupby("method", as_index=False)["rmse_mean"]
            .mean()
            .sort_values("rmse_mean")
            .head(3)
            .to_dict(orient="records")
        )
        lines.append(f"- {mode}: top mean-RMSE methods `{best}`")
    lines.append("")
    lines.append("## Safe Target Claim")
    lines.append(results["safe_target_claim"])
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_METHOD}")
    print(f"Wrote {OUT_TARGET}")
    print(f"Wrote {OUT_PA_HO}")
    print(f"Wrote {OUT_EML_ONLY}")
    print(f"Wrote {OUT_DELTA}")
    print(f"Wrote {OUT_BEST}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()
