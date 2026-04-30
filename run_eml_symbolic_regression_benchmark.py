import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


OUT_DIR = Path("phase4_outputs") / "symbolic_regression_benchmark"
OUT_TARGETS = OUT_DIR / "symbolic_regression_targets.csv"
OUT_METHOD_SCORES = OUT_DIR / "symbolic_regression_method_scores.csv"
OUT_BEST = OUT_DIR / "symbolic_regression_best_expressions.csv"
OUT_SEED = OUT_DIR / "symbolic_regression_seed_results.csv"
OUT_TRADE = OUT_DIR / "symbolic_regression_complexity_tradeoff.csv"
OUT_JSON = OUT_DIR / "symbolic_regression_results.json"
OUT_REPORT = OUT_DIR / "EML_SYMBOLIC_REGRESSION_BENCHMARK_REPORT.md"


METHODS = [
    "A_random_eml_tree_search",
    "B_greedy_low_complexity_search",
    "C_random_standard_tree_search",
    "D_eml_gps_safe_geometry_search",
    "E_eml_gps_combined_search",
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
        return np.full_like(x, fill_value=float(e.value), dtype=float)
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
    if op == "neg":
        return -eval_expr(e.args[0], x)
    if op == "square":
        z = eval_expr(e.args[0], x)
        return z * z
    if op == "exp":
        z = np.clip(eval_expr(e.args[0], x), -20, 20)
        return np.exp(z)
    if op == "log":
        z = np.abs(eval_expr(e.args[0], x))
        return np.log(np.clip(z, 1e-6, None))
    raise ValueError(f"Unknown op: {op}")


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
    s = expr_to_string(e)
    if node_count(e) > 14 or depth(e) > 6:
        return False
    if s.count("exp(") > 2 or s.count("log(") > 2:
        return False
    return True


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
    p_stop: float = 0.25,
    d: int = 1,
) -> Expr:
    if d >= max_depth or rng.random() < p_stop:
        return random_leaf(rng)
    if rng.random() < 0.45:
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
    action = rng.choice(["replace_subtree", "wrap_unary", "grow_binary", "const_tweak"])
    if action == "replace_subtree":
        repl = random_tree(rng, max_depth=max_depth, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.40)
        return replace_subexpr(e, path, repl)
    if action == "wrap_unary":
        op = rng.choice(list(unary_ops))
        repl = Expr(op, (target,))
        return replace_subexpr(e, path, repl)
    if action == "grow_binary":
        op = rng.choice(list(binary_ops))
        extra = random_leaf(rng)
        repl = Expr(op, (target, extra))
        return replace_subexpr(e, path, repl)
    if target.op == "const":
        jitter = rng.uniform(-0.75, 0.75)
        return replace_subexpr(e, path, const(target.value + jitter))
    return replace_subexpr(e, path, random_const(rng))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(err * err))
    rmse = float(math.sqrt(max(mse, 0.0)))
    mae = float(np.mean(np.abs(err)))
    den = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if den <= 1e-12:
        r2 = float("nan")
    else:
        r2 = float(1.0 - np.sum(err * err) / den)
    return {"rmse": rmse, "mae": mae, "r2": r2}


def score_expr(e: Expr, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    yp = eval_expr(e, x)
    m = regression_metrics(y, yp)
    m["depth"] = float(depth(e))
    m["node_count"] = float(node_count(e))
    return m


def low_complexity_objective(metrics: Dict[str, float]) -> float:
    return float(metrics["rmse"] + 0.005 * metrics["node_count"] + 0.01 * metrics["depth"])


def method_random_search(
    rng: random.Random,
    x: np.ndarray,
    y: np.ndarray,
    max_evals: int,
    eml_style: bool,
) -> Tuple[Expr, Dict[str, float], int]:
    if eml_style:
        unary_ops = ["sin", "exp", "log", "neg", "square"]
        binary_ops = ["p", "sub", "add"]
    else:
        unary_ops = ["sin", "cos", "exp", "log", "neg"]
        binary_ops = ["add", "sub", "mul", "div"]
    best_e = None
    best_m = None
    for _ in range(max_evals):
        e = random_tree(rng, max_depth=5, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.35)
        m = score_expr(e, x, y)
        if best_m is None or m["rmse"] < best_m["rmse"]:
            best_e = e
            best_m = m
    return best_e, best_m, max_evals


def method_greedy_low_complexity(
    rng: random.Random,
    x: np.ndarray,
    y: np.ndarray,
    max_evals: int,
) -> Tuple[Expr, Dict[str, float], int]:
    unary_ops = ["sin", "cos", "exp", "log", "neg", "square"]
    binary_ops = ["add", "sub", "mul", "div"]
    seeds = [
        var_x(),
        Expr("add", (var_x(), const(1.0))),
        Expr("mul", (var_x(), var_x())),
        Expr("sin", (var_x(),)),
        Expr("exp", (Expr("neg", (var_x(),)),)),
        Expr("log", (Expr("add", (var_x(), const(1.0))),)),
    ]
    cur = rng.choice(seeds)
    cur_m = score_expr(cur, x, y)
    best_e, best_m = cur, cur_m
    evals = 1
    no_improve_rounds = 0
    while evals < max_evals:
        candidates: List[Expr] = []
        for _ in range(14):
            candidates.append(mutate_expr(cur, rng, unary_ops, binary_ops, max_depth=5))
        round_best_e = None
        round_best_obj = float("inf")
        round_best_m = None
        for c in candidates:
            if evals >= max_evals:
                break
            m = score_expr(c, x, y)
            evals += 1
            obj = low_complexity_objective(m)
            if obj < round_best_obj:
                round_best_obj = obj
                round_best_m = m
                round_best_e = c
            if m["rmse"] < best_m["rmse"]:
                best_e, best_m = c, m
        if round_best_e is None:
            break
        if round_best_obj + 1e-12 < low_complexity_objective(cur_m):
            cur, cur_m = round_best_e, round_best_m
            no_improve_rounds = 0
        else:
            no_improve_rounds += 1
            if no_improve_rounds >= 3:
                cur = random_tree(rng, max_depth=4, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.45)
                cur_m = score_expr(cur, x, y)
                evals += 1
                no_improve_rounds = 0
    return best_e, best_m, evals


def z_norm(vals: List[float]) -> List[float]:
    arr = np.array(vals, dtype=float)
    if arr.size == 0:
        return []
    m = float(np.mean(arr))
    s = float(np.std(arr))
    if s < 1e-12:
        return [0.0 for _ in vals]
    return [float((v - m) / s) for v in vals]


def method_eml_gps_guided(
    rng: random.Random,
    x: np.ndarray,
    y: np.ndarray,
    max_evals: int,
    mode: str,
) -> Tuple[Expr, Dict[str, float], int]:
    unary_ops = ["sin", "exp", "log", "neg", "square"]
    binary_ops = ["p", "sub", "add"]
    beam = [random_tree(rng, max_depth=4, unary_ops=unary_ops, binary_ops=binary_ops, p_stop=0.45) for _ in range(5)]
    beam_m = [score_expr(e, x, y) for e in beam]
    evals = len(beam)
    best_i = int(np.argmin([m["rmse"] for m in beam_m]))
    best_e, best_m = beam[best_i], beam_m[best_i]

    while evals < max_evals:
        cand_rows = []
        for bi, parent in enumerate(beam):
            parent_rmse = beam_m[bi]["rmse"]
            for _ in range(6):
                if evals >= max_evals:
                    break
                c = mutate_expr(parent, rng, unary_ops, binary_ops, max_depth=5)
                m = score_expr(c, x, y)
                evals += 1
                improvement = parent_rmse - m["rmse"]
                cand_rows.append({"expr": c, "metrics": m, "parent_rmse": parent_rmse, "improvement": improvement})
                if m["rmse"] < best_m["rmse"]:
                    best_e, best_m = c, m

        if not cand_rows:
            break

        improvs = [r["improvement"] for r in cand_rows]
        neg_rmse = [-r["metrics"]["rmse"] for r in cand_rows]
        safe_part_a = z_norm(improvs)
        safe_part_b = z_norm(neg_rmse)
        safe_scores = [a + b for a, b in zip(safe_part_a, safe_part_b)]

        if mode == "safe_geometry":
            final_scores = safe_scores
        else:
            lookahead_gain = []
            novelty = []
            seen_strings = {expr_to_eml_like(b) for b in beam}
            for i, r in enumerate(cand_rows):
                # tiny lookahead probe
                probe_best = r["metrics"]["rmse"]
                probes = 0
                for _ in range(2):
                    if evals >= max_evals:
                        break
                    p = mutate_expr(r["expr"], rng, unary_ops, binary_ops, max_depth=5)
                    pm = score_expr(p, x, y)
                    evals += 1
                    probes += 1
                    probe_best = min(probe_best, pm["rmse"])
                    if pm["rmse"] < best_m["rmse"]:
                        best_e, best_m = p, pm
                lg = r["metrics"]["rmse"] - probe_best
                lookahead_gain.append(float(lg))
                novelty.append(1.0 if expr_to_eml_like(r["expr"]) not in seen_strings else 0.0)
            look_z = z_norm(lookahead_gain)
            nov_z = z_norm(novelty)
            final_scores = [0.5 * s + 0.35 * l + 0.15 * n for s, l, n in zip(safe_scores, look_z, nov_z)]

        idx = np.argsort(np.array(final_scores))[::-1][:5]
        beam = [cand_rows[i]["expr"] for i in idx]
        beam_m = [cand_rows[i]["metrics"] for i in idx]

    return best_e, best_m, evals


def build_targets(noise_std: float = 0.0, n_grid: int = 220) -> List[Dict]:
    def tg(name: str, fn: Callable[[np.ndarray], np.ndarray], lo: float, hi: float, success_rmse: float) -> Dict:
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


def run_one_method(
    method: str,
    seed: int,
    x: np.ndarray,
    y: np.ndarray,
    max_evals: int,
) -> Dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    if method == "A_random_eml_tree_search":
        best_e, best_m, evals = method_random_search(rng, x, y, max_evals=max_evals, eml_style=True)
    elif method == "B_greedy_low_complexity_search":
        best_e, best_m, evals = method_greedy_low_complexity(rng, x, y, max_evals=max_evals)
    elif method == "C_random_standard_tree_search":
        best_e, best_m, evals = method_random_search(rng, x, y, max_evals=max_evals, eml_style=False)
    elif method == "D_eml_gps_safe_geometry_search":
        best_e, best_m, evals = method_eml_gps_guided(rng, x, y, max_evals=max_evals, mode="safe_geometry")
    elif method == "E_eml_gps_combined_search":
        best_e, best_m, evals = method_eml_gps_guided(rng, x, y, max_evals=max_evals, mode="combined")
    else:
        raise ValueError(method)
    dt = float(time.perf_counter() - t0)
    return {
        "method": method,
        "seed": seed,
        "rmse": float(best_m["rmse"]),
        "mae": float(best_m["mae"]),
        "r2": float(best_m["r2"]),
        "expression_depth": int(best_m["depth"]),
        "node_count": int(best_m["node_count"]),
        "candidates_evaluated": int(evals),
        "runtime_sec": dt,
        "best_expression_string": expr_to_string(best_e),
        "best_expression_eml_like": expr_to_eml_like(best_e),
        "interpretable": int(is_interpretable(best_e)),
        "expr_obj": best_e,
    }


def decision_label(method_scores: pd.DataFrame) -> str:
    if method_scores.empty:
        return "E. inconclusive"
    gps = method_scores[method_scores["method"].isin(["D_eml_gps_safe_geometry_search", "E_eml_gps_combined_search"])].copy()
    base = method_scores[method_scores["method"].isin(["A_random_eml_tree_search", "B_greedy_low_complexity_search", "C_random_standard_tree_search"])].copy()
    if gps.empty or base.empty:
        return "E. inconclusive"
    rows = []
    for tgt in sorted(method_scores["target_name"].unique().tolist()):
        g = gps[gps["target_name"] == tgt]
        b = base[base["target_name"] == tgt]
        if g.empty or b.empty:
            continue
        g_best_acc = float(g["rmse_mean"].min())
        g_best_cplx = float(g["node_count_mean"].min())
        b_best_acc = float(b["rmse_mean"].min())
        b_best_cplx = float(b["node_count_mean"].min())
        rows.append(
            {
                "target_name": tgt,
                "gps_better_acc": int(g_best_acc < b_best_acc * 0.98),
                "gps_better_cplx": int(g_best_cplx < b_best_cplx * 0.98),
                "gps_competitive_acc": int(g_best_acc <= b_best_acc * 1.05),
            }
        )
    if not rows:
        return "E. inconclusive"
    d = pd.DataFrame(rows)
    both = int(((d["gps_better_acc"] == 1) & (d["gps_better_cplx"] == 1)).sum())
    cplx_only = int(((d["gps_better_acc"] == 0) & (d["gps_better_cplx"] == 1)).sum())
    comp = int((d["gps_competitive_acc"] == 1).sum())
    n = len(d)
    if both >= max(3, math.ceil(0.5 * n)):
        return "A. EML-GPS beats baselines on accuracy and complexity"
    if cplx_only >= max(3, math.ceil(0.5 * n)):
        return "B. EML-GPS beats baselines only on complexity"
    if comp >= max(3, math.ceil(0.5 * n)):
        return "C. EML-GPS is competitive but not better"
    return "D. EML-GPS loses to standard methods"


def main() -> None:
    ap = argparse.ArgumentParser(description="Symbolic regression benchmark for EML-GPS-guided search.")
    ap.add_argument("--seeds", type=int, default=4, help="Number of random seeds per method/target.")
    ap.add_argument("--max-evals", type=int, default=220, help="Candidate evaluations per run.")
    ap.add_argument("--noise-std", type=float, default=0.0, help="Optional Gaussian noise on targets.")
    ap.add_argument("--grid-size", type=int, default=220, help="Number of x-grid points per target.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(3507)

    targets = build_targets(noise_std=float(args.noise_std), n_grid=int(args.grid_size))
    target_rows = []
    seed_rows = []

    for tgt_idx, tgt in enumerate(targets):
        x = tgt["x"]
        y = tgt["y"]
        for method in METHODS:
            for seed_i in range(int(args.seeds)):
                seed = 3507 + tgt_idx * 1000 + seed_i * 31 + METHODS.index(method) * 7
                r = run_one_method(method, seed, x, y, max_evals=int(args.max_evals))
                success = int(r["rmse"] <= float(tgt["success_rmse_threshold"]))
                seed_rows.append(
                    {
                        "target_name": tgt["target_name"],
                        "method": method,
                        "seed": seed,
                        "rmse": r["rmse"],
                        "mae": r["mae"],
                        "r2": r["r2"],
                        "expression_depth": r["expression_depth"],
                        "node_count": r["node_count"],
                        "candidates_evaluated": r["candidates_evaluated"],
                        "runtime_sec": r["runtime_sec"],
                        "success": success,
                        "interpretable": r["interpretable"],
                        "best_expression_string": r["best_expression_string"],
                        "best_expression_eml_like": r["best_expression_eml_like"],
                    }
                )
        target_rows.append(
            {
                "target_name": tgt["target_name"],
                "x_min": tgt["x_min"],
                "x_max": tgt["x_max"],
                "noise_std": tgt["noise_std"],
                "grid_size": len(tgt["x"]),
                "success_rmse_threshold": tgt["success_rmse_threshold"],
            }
        )

    target_df = pd.DataFrame(target_rows)
    seed_df = pd.DataFrame(seed_rows)

    method_scores = (
        seed_df.groupby(["target_name", "method"], as_index=False)
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            r2_mean=("r2", "mean"),
            expression_depth_mean=("expression_depth", "mean"),
            node_count_mean=("node_count", "mean"),
            candidates_evaluated_mean=("candidates_evaluated", "mean"),
            runtime_sec_mean=("runtime_sec", "mean"),
            success_rate=("success", "mean"),
            interpretable_rate=("interpretable", "mean"),
        )
        .sort_values(["target_name", "rmse_mean", "node_count_mean"])
        .reset_index(drop=True)
    )
    method_scores = method_scores.rename(columns={"expression_depth_mean": "depth_mean"})

    best_rows = []
    for (tgt, method), g in seed_df.groupby(["target_name", "method"]):
        b = g.sort_values(["rmse", "node_count", "expression_depth"], ascending=[True, True, True]).iloc[0]
        best_rows.append(
            {
                "target_name": tgt,
                "method": method,
                "best_expression_string": b["best_expression_string"],
                "best_expression_eml_like": b["best_expression_eml_like"],
                "rmse": float(b["rmse"]),
                "mae": float(b["mae"]),
                "r2": float(b["r2"]),
                "depth": int(b["expression_depth"]),
                "node_count": int(b["node_count"]),
                "interpretable": int(b["interpretable"]),
            }
        )
    best_df = pd.DataFrame(best_rows).sort_values(["target_name", "rmse", "node_count"]).reset_index(drop=True)

    trade_df = method_scores[["target_name", "method", "rmse_mean", "node_count_mean", "depth_mean", "runtime_sec_mean"]].copy()
    trade_df["pareto_front"] = 0
    for tgt, g in trade_df.groupby("target_name"):
        for i, row_i in g.iterrows():
            dominated = False
            for j, row_j in g.iterrows():
                if i == j:
                    continue
                better_or_equal = (row_j["rmse_mean"] <= row_i["rmse_mean"] + 1e-12) and (row_j["node_count_mean"] <= row_i["node_count_mean"] + 1e-12)
                strictly_better = (row_j["rmse_mean"] < row_i["rmse_mean"] - 1e-12) or (row_j["node_count_mean"] < row_i["node_count_mean"] - 1e-12)
                if better_or_equal and strictly_better:
                    dominated = True
                    break
            trade_df.loc[i, "pareto_front"] = 0 if dominated else 1

    dec = decision_label(method_scores)
    results = {
        "decision_label": dec,
        "safe_target_claim": "Symbolic regression benchmarking tests whether EML-GPS provides practical search value beyond internal rewrite-geometry diagnostics.",
        "run_config": vars(args),
        "targets": [t["target_name"] for t in targets],
        "methods": METHODS,
        "rows_seed_results": int(len(seed_df)),
        "summary_head": method_scores.head(20).to_dict(orient="records"),
        "caveats": [
            "Noise-free run by default; add --noise-std for noisy regimes.",
            "Empirical benchmark only; not a theorem claim.",
            "Interpretability is heuristic (depth/node simplicity).",
        ],
    }

    target_df.to_csv(OUT_TARGETS, index=False)
    method_scores.to_csv(OUT_METHOD_SCORES, index=False)
    best_df.to_csv(OUT_BEST, index=False)
    seed_df.to_csv(OUT_SEED, index=False)
    trade_df.to_csv(OUT_TRADE, index=False)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Symbolic Regression Benchmark")
    lines.append("")
    lines.append("## Goal")
    lines.append("Benchmark whether EML-GPS-guided symbolic search solves standard targets better than non-GPS baselines.")
    lines.append("")
    lines.append("## Run Config")
    lines.append(f"- seeds per target/method: **{args.seeds}**")
    lines.append(f"- max evaluations per run: **{args.max_evals}**")
    lines.append(f"- noise std: **{args.noise_std}**")
    lines.append(f"- grid size: **{args.grid_size}**")
    lines.append("")
    lines.append("## Required Conclusion")
    lines.append(f"- **{dec}**")
    lines.append("")
    lines.append("## Best Mean RMSE By Target (method)")
    for tgt, g in method_scores.groupby("target_name"):
        best = g.sort_values(["rmse_mean", "node_count_mean"]).iloc[0]
        lines.append(
            f"- {tgt}: `{best['method']}` rmse={float(best['rmse_mean']):.6f}, node_count={float(best['node_count_mean']):.2f}"
        )
    lines.append("")
    lines.append("## Safe Target Claim")
    lines.append(results["safe_target_claim"])
    lines.append("")
    lines.append("## Caveats")
    for c in results["caveats"]:
        lines.append(f"- {c}")
    OUT_REPORT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_TARGETS}")
    print(f"Wrote {OUT_METHOD_SCORES}")
    print(f"Wrote {OUT_BEST}")
    print(f"Wrote {OUT_SEED}")
    print(f"Wrote {OUT_TRADE}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_REPORT}")
    print(f"Decision: {dec}")


if __name__ == "__main__":
    main()
