from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Tuple
import json


@dataclass(frozen=True)
class E:
    pass


@dataclass(frozen=True)
class V(E):
    n: str


@dataclass(frozen=True)
class Exp(E):
    x: E


@dataclass(frozen=True)
class Log(E):
    x: E


@dataclass(frozen=True)
class Sub(E):
    a: E
    b: E


@dataclass(frozen=True)
class Div(E):
    a: E
    b: E


@dataclass(frozen=True)
class P(E):
    a: E
    b: E


def s(e: E) -> str:
    if isinstance(e, V):
        return e.n
    if isinstance(e, Exp):
        return f"exp({s(e.x)})"
    if isinstance(e, Log):
        return f"log({s(e.x)})"
    if isinstance(e, Sub):
        return f"({s(e.a)} - {s(e.b)})"
    if isinstance(e, Div):
        return f"({s(e.a)} / {s(e.b)})"
    if isinstance(e, P):
        return f"P[{s(e.a)}, {s(e.b)}]"
    raise TypeError


def depth(e: E) -> int:
    if isinstance(e, V):
        return 1
    if isinstance(e, (Exp, Log)):
        return 1 + depth(e.x)
    return 1 + max(depth(e.a), depth(e.b))


def p_heads(e: E) -> int:
    if isinstance(e, V):
        return 0
    if isinstance(e, (Exp, Log)):
        return p_heads(e.x)
    if isinstance(e, P):
        return 1 + p_heads(e.a) + p_heads(e.b)
    return p_heads(e.a) + p_heads(e.b)


def logs_pos_neg(e: E, sign: int = 1) -> Tuple[int, int]:
    if isinstance(e, V):
        return (0, 0)
    if isinstance(e, Exp):
        return logs_pos_neg(e.x, sign)
    if isinstance(e, Log):
        p, n = logs_pos_neg(e.x, sign)
        return (p + 1, n) if sign > 0 else (p, n + 1)
    if isinstance(e, Sub):
        p1, n1 = logs_pos_neg(e.a, sign)
        p2, n2 = logs_pos_neg(e.b, -sign)
        return (p1 + p2, n1 + n2)
    if isinstance(e, (Div, P)):
        p1, n1 = logs_pos_neg(e.a, sign)
        p2, n2 = logs_pos_neg(e.b, sign)
        return (p1 + p2, n1 + n2)
    return (0, 0)


def total_logs(e: E):
    p, n = logs_pos_neg(e, 1)
    return p + n, p, n


def count_nodes(e: E) -> int:
    if isinstance(e, V):
        return 1
    if isinstance(e, (Exp, Log)):
        return 1 + count_nodes(e.x)
    return 1 + count_nodes(e.a) + count_nodes(e.b)


def readability(e: E) -> float:
    tl, p, n = total_logs(e)
    return 100.0 - 1.4 * depth(e) - 2.2 * p_heads(e) - 1.0 * tl - 0.35 * count_nodes(e)


def r_logexp_div(e: E):
    if isinstance(e, Log) and isinstance(e.x, Div) and isinstance(e.x.a, Exp):
        return Sub(e.x.a.x, Log(e.x.b)), True
    return e, False


def r_exp_logsub(e: E):
    if isinstance(e, Exp) and isinstance(e.x, Sub) and isinstance(e.x.a, Log) and isinstance(e.x.b, Log):
        return Div(e.x.a.x, e.x.b.x), True
    return e, False


def r_broad(e: E):
    if isinstance(e, P) and isinstance(e.b, P) and isinstance(e.b.a, Sub) and isinstance(e.b.a.a, Exp) and isinstance(
        e.b.a.b, Log
    ):
        a = e.a
        u = e.b.a.a.x
        v = e.b.a.b.x
        w = e.b.b
        return P(a, Sub(Div(Exp(Exp(u)), w), Log(v))), True
    return e, False


def walk_once(e: E, rules):
    for rr in rules:
        ne, ok = rr(e)
        if ok:
            return ne, True
    if isinstance(e, (Exp, Log)):
        cx, ok = walk_once(e.x, rules)
        if ok:
            return (Exp(cx) if isinstance(e, Exp) else Log(cx)), True
        return e, False
    if isinstance(e, (Sub, Div, P)):
        ca, ok = walk_once(e.a, rules)
        if ok:
            if isinstance(e, Sub):
                return Sub(ca, e.b), True
            if isinstance(e, Div):
                return Div(ca, e.b), True
            return P(ca, e.b), True
        cb, ok = walk_once(e.b, rules)
        if ok:
            if isinstance(e, Sub):
                return Sub(e.a, cb), True
            if isinstance(e, Div):
                return Div(e.a, cb), True
            return P(e.a, cb), True
        return e, False
    return e, False


def normalize(e: E, rules, lim: int = 200):
    cur = e
    for _ in range(lim):
        nxt, ok = walk_once(cur, rules)
        if not ok:
            return cur
        cur = nxt
    return cur


def main() -> None:
    out_dir = Path(r"C:\Users\h3art\PycharmProjects\MATHRAG\mechanization\review_packet")
    md_path = out_dir / "APPLICATION_DEMO_SOFTMAX_LOG_LIKELIHOOD.md"
    json_path = out_dir / "APPLICATION_DEMO_SOFTMAX_LOG_LIKELIHOOD.json"

    v = lambda x: V(x)
    exprs = [
        P(v("alpha"), P(Sub(Exp(v("score_i")), Log(v("Z"))), v("w"))),
        P(v("beta"), P(Sub(Exp(Sub(v("score_j"), Log(v("temp")))), Log(v("norm_j"))), v("m"))),
        P(v("gamma"), P(Sub(Exp(v("logit_k")), Log(P(v("Zk"), v("scale")))), v("r"))),
        P(v("theta"), P(Sub(Exp(v("score_a")), Log(v("normalizer_a"))), Exp(Sub(Log(v("p_a")), Log(v("q_a")))))),
        P(v("eta"), P(Sub(Exp(Sub(v("score_b"), Log(v("tau_b")))), Log(v("normalizer_b"))), Exp(Sub(Log(v("p_b")), Log(v("q_b")))))),
        P(v("phi"), P(Sub(Exp(v("score_c")), Log(v("normalizer_c"))), P(v("kappa"), v("rho")))),
        P(v("mu"), P(Sub(Exp(Sub(v("s_d"), Log(v("tau_d")))), Log(v("Z_d"))), P(v("g1"), v("g2")))),
        P(v("nu"), P(Sub(Exp(v("score_e")), Log(v("Z_e"))), Div(v("extra_e"), v("den_e")))),
        P(v("xi"), P(Sub(Exp(v("score_f")), Log(v("norm_f"))), Exp(Sub(Log(v("p_f")), Log(v("q_f")))))),
        P(v("omega"), P(Sub(Exp(Sub(v("score_g"), Log(v("temp_g")))), Log(v("norm_g"))), v("tail_g"))),
    ]

    baseline = [r_logexp_div, r_exp_logsub]
    broad = [r_logexp_div, r_exp_logsub, r_broad]

    rows = []
    for i, e0 in enumerate(exprs, 1):
        eb = normalize(e0, baseline)
        eg = normalize(e0, broad)
        target = s(eg)
        sim_b = SequenceMatcher(None, s(eb), target).ratio()
        sim_g = SequenceMatcher(None, s(eg), target).ratio()
        tl0, p0, n0 = total_logs(e0)
        tlb, pb, nb = total_logs(eb)
        tlg, pg, ng = total_logs(eg)
        rows.append(
            {
                "id": i,
                "before": s(e0),
                "baseline": s(eb),
                "broad": s(eg),
                "metrics": {
                    "product_head_count": {"before": p_heads(e0), "baseline": p_heads(eb), "broad": p_heads(eg)},
                    "log_counts": {
                        "before": {"total": tl0, "positive": p0, "negative": n0},
                        "baseline": {"total": tlb, "positive": pb, "negative": nb},
                        "broad": {"total": tlg, "positive": pg, "negative": ng},
                    },
                    "expression_depth": {"before": depth(e0), "baseline": depth(eb), "broad": depth(eg)},
                    "canonical_endpoint_similarity": {"baseline": sim_b, "broad": sim_g},
                    "human_readability": {"baseline": round(readability(eb), 3), "broad": round(readability(eg), 3)},
                },
            }
        )

    summary = {
        "n": len(rows),
        "avg_broad_minus_baseline_product_head_count": sum(
            r["metrics"]["product_head_count"]["broad"] - r["metrics"]["product_head_count"]["baseline"] for r in rows
        )
        / len(rows),
        "avg_broad_minus_baseline_depth": sum(
            r["metrics"]["expression_depth"]["broad"] - r["metrics"]["expression_depth"]["baseline"] for r in rows
        )
        / len(rows),
        "log_count_preservation_rate_broad_vs_before": sum(
            1 for r in rows if r["metrics"]["log_counts"]["before"] == r["metrics"]["log_counts"]["broad"]
        )
        / len(rows),
        "avg_canonical_similarity_baseline": sum(
            r["metrics"]["canonical_endpoint_similarity"]["baseline"] for r in rows
        )
        / len(rows),
        "avg_canonical_similarity_broad": sum(r["metrics"]["canonical_endpoint_similarity"]["broad"] for r in rows)
        / len(rows),
        "avg_readability_baseline": sum(r["metrics"]["human_readability"]["baseline"] for r in rows) / len(rows),
        "avg_readability_broad": sum(r["metrics"]["human_readability"]["broad"] for r in rows) / len(rows),
    }

    payload = {
        "title": "Application demo: symbolic cleanup on softmax/log-likelihood-style expressions.",
        "setup": {
            "expression_family": "synthetic nested softmax/log-likelihood-style exp-log expressions",
            "comparison": "baseline simplification vs baseline + broad-law compression",
            "sample_size": len(rows),
        },
        "baseline_rules": ["log(exp(x)/y) -> x - log(y)", "exp(log p - log q) -> p/q"],
        "broad_law_rule": "P[a, P[(exp(u) - log(v)), w]] -> P[a, ((exp(exp(u))/w) - log(v))]",
        "aggregate_metrics": summary,
        "examples": rows,
        "caveat": "This is a synthetic symbolic stress demo and not yet a real ML benchmark.",
    }

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md: list[str] = []
    md.append("# Application demo: symbolic cleanup on softmax/log-likelihood-style expressions.")
    md.append("")
    md.append("This is a practical demonstration, not additional theorem proof.")
    md.append("")
    md.append("## 1) Setup")
    md.append("")
    md.append(f"- **Expression family:** {payload['setup']['expression_family']}")
    md.append(f"- **Comparison:** {payload['setup']['comparison']}")
    md.append(f"- **Sample size:** {payload['setup']['sample_size']}")
    md.append("")
    md.append("## 2) Baseline rules")
    md.append("")
    for r in payload["baseline_rules"]:
        md.append(f"- `{r}`")
    md.append("")
    md.append("## 3) Broad-law rule")
    md.append("")
    md.append(f"- `{payload['broad_law_rule']}`")
    md.append("")
    md.append("## 4) Aggregate metrics")
    md.append("")
    am = payload["aggregate_metrics"]
    md.append(f"- **Avg broad minus baseline product-head count:** {am['avg_broad_minus_baseline_product_head_count']:.3f}")
    md.append(f"- **Avg broad minus baseline depth:** {am['avg_broad_minus_baseline_depth']:.3f}")
    md.append(f"- **Log-count preservation rate (broad vs before):** {am['log_count_preservation_rate_broad_vs_before']:.3f}")
    md.append(f"- **Avg canonical endpoint similarity (baseline):** {am['avg_canonical_similarity_baseline']:.4f}")
    md.append(f"- **Avg canonical endpoint similarity (broad):** {am['avg_canonical_similarity_broad']:.4f}")
    md.append(f"- **Avg human readability (baseline):** {am['avg_readability_baseline']:.3f}")
    md.append(f"- **Avg human readability (broad):** {am['avg_readability_broad']:.3f}")
    md.append("")
    md.append("## 5) 10 before/after examples")
    md.append("")
    for r in rows:
        m = r["metrics"]
        md.append(f"### Example {r['id']}")
        md.append(f"- **Before:** `{r['before']}`")
        md.append(f"- **Baseline:** `{r['baseline']}`")
        md.append(f"- **Broad-law compression:** `{r['broad']}`")
        md.append(
            f"- **Product-head count (before/baseline/broad):** {m['product_head_count']['before']} / {m['product_head_count']['baseline']} / {m['product_head_count']['broad']}"
        )
        md.append(
            f"- **Log counts (before/baseline/broad total):** {m['log_counts']['before']['total']} / {m['log_counts']['baseline']['total']} / {m['log_counts']['broad']['total']}"
        )
        md.append(
            f"- **Depth (before/baseline/broad):** {m['expression_depth']['before']} / {m['expression_depth']['baseline']} / {m['expression_depth']['broad']}"
        )
        md.append(
            f"- **Canonical endpoint similarity (baseline/broad):** {m['canonical_endpoint_similarity']['baseline']:.4f} / {m['canonical_endpoint_similarity']['broad']:.4f}"
        )
        md.append(
            f"- **Human readability (baseline/broad):** {m['human_readability']['baseline']:.3f} / {m['human_readability']['broad']:.3f}"
        )
        md.append("")
    md.append("## 6) Caveat")
    md.append("")
    md.append(f"- {payload['caveat']}")
    md_path.write_text("\n".join(md), encoding="utf-8")

    print(str(md_path))
    print(str(json_path))


if __name__ == "__main__":
    main()
