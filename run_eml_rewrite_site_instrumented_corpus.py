import argparse
import hashlib
import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


IN_A1A4 = Path("phase3_outputs") / "a1a4_delta_geometry_by_family" / "a1a4_delta_feature_table.csv"
IN_EXT = Path("phase3_outputs") / "external_fork_lookahead_validation" / "external_fork_candidates.csv"
IN_ROLLOUT = Path("phase3_outputs") / "controlled_fork_dataset" / "controlled_fork_rollouts.csv"

OUT_DIR = Path("phase3_outputs") / "rewrite_site_instrumented_corpus_v2"
OUT_TRANS = OUT_DIR / "rewrite_site_transitions_v2.csv"
OUT_LOCAL = OUT_DIR / "rewrite_site_local_features_v2.csv"
OUT_OPP = OUT_DIR / "rewrite_site_candidate_opportunities_v2.csv"
OUT_TRIPLES = OUT_DIR / "rewrite_site_triples_v2.csv"
OUT_QUALITY = OUT_DIR / "site_extraction_quality_report.csv"
OUT_JSON = OUT_DIR / "rewrite_site_instrumented_corpus_v2_summary.json"
OUT_MD = OUT_DIR / "EML_REWRITE_SITE_INSTRUMENTED_CORPUS_V2_README.md"

TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\d+\.\d+|\d+|[\[\](),+\-*/^]")
SYMBOL_RE = re.compile(r"^[A-Za-z_]\w*$")
PRECEDENCE = {"+": 10, "-": 10, "*": 20, "/": 20, "^": 30}
RIGHT_ASSOC = {"^"}


@dataclass
class Node:
    head: str
    value: str = ""
    children: List["Node"] = field(default_factory=list)
    parent: Optional["Node"] = None
    child_index: int = 0
    depth: int = 0
    node_id: int = -1
    path: Tuple[int, ...] = field(default_factory=tuple)
    subtree_str: str = ""

    def attach(self, child: "Node", idx: int) -> None:
        child.parent = self
        child.child_index = idx


class Parser:
    def __init__(self, text: str):
        self.tokens = TOKEN_RE.findall(text if isinstance(text, str) else "")
        self.i = 0

    def peek(self) -> str:
        return self.tokens[self.i] if self.i < len(self.tokens) else ""

    def pop(self) -> str:
        t = self.peek()
        if t:
            self.i += 1
        return t

    def parse(self) -> Optional[Node]:
        if not self.tokens:
            return None
        n = self.parse_expr(0)
        return n

    def parse_expr(self, min_prec: int) -> Optional[Node]:
        left = self.parse_prefix()
        if left is None:
            return None
        while True:
            op = self.peek()
            if op not in PRECEDENCE:
                break
            prec = PRECEDENCE[op]
            if prec < min_prec:
                break
            self.pop()
            next_min = prec if op in RIGHT_ASSOC else prec + 1
            right = self.parse_expr(next_min)
            if right is None:
                break
            if op == "^" and left.head == "Symbol" and left.value == "E":
                left = Node(head="Exp", children=[right])
            else:
                head = {"+": "Add", "-": "Sub", "*": "Mul", "/": "Div", "^": "Pow"}[op]
                left = Node(head=head, children=[left, right])
        return left

    def parse_prefix(self) -> Optional[Node]:
        t = self.peek()
        if not t:
            return None
        if t == "-":
            self.pop()
            child = self.parse_prefix()
            if child and child.head == "Call" and child.value == "Log":
                return Node(head="NegLog", children=child.children)
            return Node(head="Neg", children=[child] if child else [])
        if t == "(":
            self.pop()
            inner = self.parse_expr(0)
            if self.peek() == ")":
                self.pop()
            return inner
        if SYMBOL_RE.match(t) or re.match(r"^\d", t):
            self.pop()
            if self.peek() == "[":
                return self.parse_call(t)
            if t in ("Exp", "Log", "P") and self.peek() == "(":
                self.pop()
                arg = self.parse_expr(0)
                if self.peek() == ")":
                    self.pop()
                return Node(head=t, children=[arg] if arg else [])
            return Node(head="Symbol", value=t)
        self.pop()
        return Node(head="Symbol", value=t)

    def parse_call(self, name: str) -> Node:
        self.pop()  # [
        args: List[Node] = []
        while self.peek() and self.peek() != "]":
            a = self.parse_expr(0)
            if a is not None:
                args.append(a)
            if self.peek() == ",":
                self.pop()
            else:
                break
        if self.peek() == "]":
            self.pop()
        head = name if name in ("P", "Exp", "Log") else "Call"
        return Node(head=head, value="" if head != "Call" else name, children=args)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
    else:
        df.to_csv(path, index=False)


def canonical(n: Optional[Node]) -> str:
    if n is None:
        return ""
    if n.head == "Symbol":
        return n.value
    if n.head == "Call":
        return f"{n.value}[{','.join(canonical(c) for c in n.children)}]"
    if n.head == "NegLog":
        return f"-Log[{','.join(canonical(c) for c in n.children)}]"
    if not n.children:
        return n.head
    return f"{n.head}[{','.join(canonical(c) for c in n.children)}]"


def annotate_tree(root: Optional[Node]) -> List[Node]:
    if root is None:
        return []
    nodes: List[Node] = []

    def rec(n: Node, depth: int, path: Tuple[int, ...]) -> None:
        n.depth = depth
        n.path = path
        n.node_id = len(nodes)
        for i, c in enumerate(n.children):
            n.attach(c, i)
            rec(c, depth + 1, path + (i,))
        n.subtree_str = canonical(n)
        nodes.append(n)

    rec(root, 0, tuple())
    return nodes


def count_nodes(n: Optional[Node]) -> int:
    if n is None:
        return 0
    return 1 + sum(count_nodes(c) for c in n.children)


def count_head(n: Optional[Node], head: str) -> int:
    if n is None:
        return 0
    this = 1 if n.head == head else 0
    return this + sum(count_head(c, head) for c in n.children)


def tree_depth(n: Optional[Node]) -> int:
    if n is None:
        return 0
    if not n.children:
        return 1
    return 1 + max(tree_depth(c) for c in n.children)


def diff_nodes(a: Optional[Node], b: Optional[Node], path: Tuple[int, ...], out: List[Tuple[Tuple[int, ...], Optional[Node], Optional[Node]]]) -> None:
    if a is None and b is None:
        return
    if a is None or b is None:
        out.append((path, a, b))
        return
    if a.subtree_str == b.subtree_str:
        return
    same_shape = a.head == b.head and len(a.children) == len(b.children)
    if same_shape and a.children:
        changed = []
        for i, (ac, bc) in enumerate(zip(a.children, b.children)):
            if ac.subtree_str != bc.subtree_str:
                changed.append(i)
        if len(changed) == 1:
            k = changed[0]
            diff_nodes(a.children[k], b.children[k], path + (k,), out)
            return
    out.append((path, a, b))


def path_heads(n: Optional[Node]) -> List[str]:
    if n is None:
        return []
    cur = n.parent
    heads = []
    while cur is not None:
        heads.append(cur.head if cur.head != "Call" else cur.value)
        cur = cur.parent
    return list(reversed(heads))


def lr_path(path: Tuple[int, ...]) -> str:
    if not path:
        return "root"
    items = []
    for idx in path:
        if idx == 0:
            items.append("L")
        elif idx == 1:
            items.append("R")
        else:
            items.append(f"R{idx}")
    return "/".join(items)


def first_sibling(n: Optional[Node]) -> Optional[Node]:
    if n is None or n.parent is None:
        return None
    for c in n.parent.children:
        if c is not n:
            return c
    return None


def subtree_metrics(n: Optional[Node]) -> Dict[str, float]:
    if n is None:
        return {}
    exp_c = count_head(n, "Exp")
    log_c = count_head(n, "Log") + count_head(n, "NegLog")
    p_c = count_head(n, "P")
    neg_log = count_head(n, "NegLog")
    pos_log = max(0, log_c - neg_log)
    altern = 0.0

    def walk(x: Node) -> None:
        nonlocal altern
        if x.head == "Exp":
            for c in x.children:
                if c.head in ("Log", "NegLog"):
                    altern += 1.0
        for c in x.children:
            walk(c)

    walk(n)
    denom = count_head(n, "Div")
    prod = count_head(n, "Mul")
    return {
        "subtree_head": n.head if n.head != "Call" else n.value,
        "subtree_size": float(count_nodes(n)),
        "subtree_depth": float(tree_depth(n)),
        "local_P_count": float(p_c),
        "local_Exp_count": float(exp_c),
        "local_Log_count": float(log_c),
        "local_negative_Log_count": float(neg_log),
        "local_positive_Log_count": float(pos_log),
        "local_signed_log_imbalance": float(pos_log - neg_log),
        "local_branch_imbalance": float(np.std([p_c, exp_c, log_c])),
        "local_Exp_Log_alternation": float(altern),
        "local_product_head_flag": float(prod > 0),
        "local_denominator_log_flag": float(denom > 0),
    }


def fuzzy_match(parent_nodes: List[Node], child_nodes: List[Node]) -> Tuple[Optional[Node], Optional[Node], float]:
    if not parent_nodes or not child_nodes:
        return None, None, 0.0
    best = (None, None, 0.0)
    for pn in parent_nodes:
        a = pn.subtree_str
        for cn in child_nodes:
            b = cn.subtree_str
            score = SequenceMatcher(None, a, b).ratio()
            if score > best[2] and score < 0.999:
                best = (pn, cn, score)
    return best


def token_diff_fallback(parent_expr: str, child_expr: str) -> Dict[str, object]:
    pt = TOKEN_RE.findall(parent_expr if isinstance(parent_expr, str) else "")
    ct = TOKEN_RE.findall(child_expr if isinstance(child_expr, str) else "")
    idx = 0
    for i in range(min(len(pt), len(ct))):
        if pt[i] != ct[i]:
            idx = i
            break
    heads = []
    args = []
    stack = []
    pending = ""
    for i, t in enumerate(pt):
        if i > idx:
            break
        if SYMBOL_RE.match(t):
            pending = t
        if t == "[":
            stack.append({"h": pending or "anon", "arg": 0})
            pending = ""
        elif t == "," and stack:
            stack[-1]["arg"] += 1
        elif t == "]" and stack:
            stack.pop()
        heads = [x["h"] for x in stack]
        args = [x["arg"] for x in stack]
    path = "/".join(heads) if heads else "root"
    lr = "/".join("L" if a == 0 else ("R" if a == 1 else f"R{a}") for a in args) if args else "root"
    before = " ".join(pt[max(0, idx - 4) : min(len(pt), idx + 5)])
    after = " ".join(ct[max(0, idx - 4) : min(len(ct), idx + 5)])
    return {
        "selected_rewrite_position_path": path,
        "selected_left_right_path": lr,
        "path_length": float(len(heads)),
        "rewrite_site_depth": float(len(heads)),
        "root_to_site_ancestor_heads": "|".join(heads),
        "num_P_ancestors": float(sum(1 for h in heads if h == "P")),
        "num_Exp_ancestors": float(sum(1 for h in heads if h == "Exp")),
        "num_Log_ancestors": float(sum(1 for h in heads if h == "Log")),
        "inside_Log_context": float(any(h == "Log" for h in heads)),
        "inside_negative_log_context": float("-Log" in before),
        "inside_denominator_like_context": float("/" in parent_expr),
        "selected_subtree_before_rewrite": before,
        "selected_subtree_after_rewrite": after,
        "local_parent_head": heads[-1] if heads else "root",
        "local_grandparent_head": heads[-2] if len(heads) > 1 else "root",
        "subtree_head": "token_window",
        "subtree_size": float(max(1, len(before.split()))),
        "subtree_depth": 1.0,
        "local_P_count": float(before.count("P")),
        "local_Exp_count": float(before.count("Exp")),
        "local_Log_count": float(before.count("Log")),
        "local_negative_Log_count": float(before.count("- Log") + before.count("-Log")),
        "local_positive_Log_count": float(max(0, before.count("Log") - before.count("- Log") - before.count("-Log"))),
        "local_signed_log_imbalance": float(before.count("Log") - 2 * (before.count("- Log") + before.count("-Log"))),
        "local_branch_imbalance": 0.0,
        "local_Exp_Log_alternation": 0.0,
        "local_product_head_flag": float("*" in before),
        "local_denominator_log_flag": float("/" in before),
        "sibling_head": "",
        "sibling_subtree_size": np.nan,
        "sibling_subtree_depth": np.nan,
        "sibling_P_count": np.nan,
        "sibling_Exp_count": np.nan,
        "sibling_Log_count": np.nan,
        "sibling_signed_log_imbalance": np.nan,
        "candidate_depth_delta": float(len(ct) - len(pt)),
        "site_extraction_confidence": "token_diff",
        "number_of_changed_nodes": float(abs(len(ct) - len(pt)) + 1),
        "changed_subtree_size_before": float(max(1, len(before.split()))),
        "changed_subtree_size_after": float(max(1, len(after.split()))),
        "exact_site_found": 0,
        "ambiguous_site_count": 1,
        "fallback_used": 1,
    }


def ast_extract(parent_expr: str, child_expr: str, mode: str) -> Dict[str, object]:
    p = Parser(parent_expr).parse()
    c = Parser(child_expr).parse()
    p_nodes = annotate_tree(p)
    c_nodes = annotate_tree(c)
    if p is None or c is None:
        return {
            "site_extraction_confidence": "failed",
            "exact_site_found": 0,
            "fallback_used": 1,
            "ambiguous_site_count": 0,
            "number_of_changed_nodes": 0.0,
            "changed_subtree_size_before": np.nan,
            "changed_subtree_size_after": np.nan,
        }

    changes: List[Tuple[Tuple[int, ...], Optional[Node], Optional[Node]]] = []
    diff_nodes(p, c, tuple(), changes)
    exact_pair = None
    confidence = "failed"
    fallback_used = 0
    ambiguous = max(0, len(changes) - 1)

    if len(changes) == 1 and changes[0][1] is not None and changes[0][2] is not None:
        _, pb, cb = changes[0]
        exact_pair = (pb, cb)
        confidence = "exact"
    elif mode == "ast_fuzzy":
        pb, cb, score = fuzzy_match(p_nodes, c_nodes)
        if pb is not None and cb is not None:
            exact_pair = (pb, cb)
            fallback_used = 1
            if score >= 0.75:
                confidence = "high_confidence_fuzzy"
            elif score >= 0.50:
                confidence = "low_confidence_fuzzy"
            else:
                confidence = "failed"

    if exact_pair is None:
        return {
            "site_extraction_confidence": confidence if mode != "ast_exact" else "failed",
            "exact_site_found": 0,
            "fallback_used": 1 if mode == "ast_fuzzy" else 0,
            "ambiguous_site_count": float(ambiguous),
            "number_of_changed_nodes": float(max(1, len(changes))),
            "changed_subtree_size_before": np.nan,
            "changed_subtree_size_after": np.nan,
        }

    before_node, after_node = exact_pair
    anc = path_heads(before_node)
    sib = first_sibling(before_node)
    sm = subtree_metrics(before_node)
    ssm = subtree_metrics(sib) if sib is not None else {}
    num_changed = sum(count_nodes(x[1]) + count_nodes(x[2]) for x in changes)

    return {
        "selected_rewrite_position_path": "/".join(str(i) for i in before_node.path) if before_node.path else "root",
        "selected_left_right_path": lr_path(before_node.path),
        "path_length": float(len(before_node.path)),
        "rewrite_site_depth": float(before_node.depth),
        "root_to_site_ancestor_heads": "|".join(anc),
        "num_P_ancestors": float(sum(1 for h in anc if h == "P")),
        "num_Exp_ancestors": float(sum(1 for h in anc if h == "Exp")),
        "num_Log_ancestors": float(sum(1 for h in anc if h == "Log")),
        "inside_Log_context": float(any(h == "Log" for h in anc)),
        "inside_negative_log_context": float(any(h == "NegLog" for h in anc)),
        "inside_denominator_like_context": float(any(h == "Div" for h in anc)),
        "selected_subtree_before_rewrite": before_node.subtree_str,
        "selected_subtree_after_rewrite": after_node.subtree_str,
        "local_parent_head": before_node.parent.head if before_node.parent is not None else "root",
        "local_grandparent_head": before_node.parent.parent.head if before_node.parent is not None and before_node.parent.parent is not None else "root",
        **sm,
        "sibling_head": ssm.get("subtree_head", ""),
        "sibling_subtree_size": ssm.get("subtree_size", np.nan),
        "sibling_subtree_depth": ssm.get("subtree_depth", np.nan),
        "sibling_P_count": ssm.get("local_P_count", np.nan),
        "sibling_Exp_count": ssm.get("local_Exp_count", np.nan),
        "sibling_Log_count": ssm.get("local_Log_count", np.nan),
        "sibling_signed_log_imbalance": ssm.get("local_signed_log_imbalance", np.nan),
        "candidate_depth_delta": float(tree_depth(c) - tree_depth(p)),
        "site_extraction_confidence": confidence,
        "number_of_changed_nodes": float(max(1, num_changed)),
        "changed_subtree_size_before": float(count_nodes(before_node)),
        "changed_subtree_size_after": float(count_nodes(after_node)),
        "exact_site_found": int(confidence == "exact"),
        "ambiguous_site_count": float(ambiguous),
        "fallback_used": int(fallback_used),
    }


def extract_transition(parent_expr: str, child_expr: str, mode: str) -> Dict[str, object]:
    if mode == "token_diff":
        return token_diff_fallback(parent_expr, child_expr)
    if mode in ("ast_exact", "ast_fuzzy"):
        return ast_extract(parent_expr, child_expr, mode)
    return token_diff_fallback(parent_expr, child_expr)


def make_transition_id(chain_id: str, state_id: str, child_expr: str) -> str:
    key = f"{chain_id}||{state_id}||{child_expr}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build rewrite-site instrumented corpus (V2).")
    p.add_argument("--site-extraction-mode", choices=["token_diff", "ast_exact", "ast_fuzzy"], default="ast_fuzzy")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    a1a4 = read_csv(IN_A1A4)
    ext = read_csv(IN_EXT)
    roll = read_csv(IN_ROLLOUT)
    if ext.empty or a1a4.empty:
        raise RuntimeError("Required inputs missing for instrumentation.")

    label_chain = set(a1a4["chain_id"].astype(str).unique())
    ext = ext[ext["chain_id"].astype(str).isin(label_chain)].copy()
    if ext.empty:
        raise RuntimeError("No overlapping chains between external candidates and labeled shortcut chains.")

    label_meta = (
        a1a4.groupby("chain_id", as_index=False)
        .agg(
            family=("family", lambda s: str(s.mode().iloc[0]) if not s.mode().empty else str(s.iloc[0])),
            operator=("operator", lambda s: str(s.mode().iloc[0]) if not s.mode().empty else str(s.iloc[0])),
            step2_delta_expr_tree_depth=("step2_delta_expr_tree_depth", "first"),
        )
    )
    ext = ext.merge(label_meta, on="chain_id", how="left")

    observed_map = {}
    if not roll.empty and {"state_id", "reached_expression", "rollout_depth"}.issubset(set(roll.columns)):
        r1 = roll[pd.to_numeric(roll["rollout_depth"], errors="coerce").fillna(0).astype(int) == 1].copy()
        for _, rr in r1.iterrows():
            observed_map[str(rr["state_id"])] = str(rr.get("reached_expression", ""))

    cache: Dict[Tuple[str, str, str], Dict[str, object]] = {}
    trans_rows, local_rows, opp_rows = [], [], []
    for _, r in ext.iterrows():
        chain_id = str(r.get("chain_id", ""))
        state_id = str(r.get("state_id", ""))
        parent_expr = str(r.get("current_expression", ""))
        child_expr = str(r.get("candidate_next_expression", ""))
        key = (parent_expr, child_expr, args.site_extraction_mode)
        if key not in cache:
            cache[key] = extract_transition(parent_expr, child_expr, args.site_extraction_mode)
        a = cache[key]

        transition_id = make_transition_id(chain_id, state_id, child_expr)
        observed_child = observed_map.get(state_id, "")
        is_observed = int(bool(observed_child) and observed_child == child_expr)

        trans_rows.append(
            {
                "transition_id": transition_id,
                "chain_id": chain_id,
                "parent_state_id": state_id,
                "child_state_id": hashlib.sha1(child_expr.encode("utf-8")).hexdigest()[:16],
                "layer": 2,
                "operator": r.get("operator", ""),
                "selected_rewrite_position_path": a.get("selected_rewrite_position_path", ""),
                "selected_subtree_before_rewrite": a.get("selected_subtree_before_rewrite", ""),
                "selected_subtree_after_rewrite": a.get("selected_subtree_after_rewrite", ""),
                "parent_expression": parent_expr,
                "child_expression": child_expr,
                "family": r.get("family", ""),
                "site_extraction_mode": args.site_extraction_mode,
                "site_extraction_confidence": a.get("site_extraction_confidence", "failed"),
                "changed_subtree_size_before": a.get("changed_subtree_size_before", np.nan),
                "changed_subtree_size_after": a.get("changed_subtree_size_after", np.nan),
                "number_of_changed_nodes": a.get("number_of_changed_nodes", np.nan),
                "exact_site_found": a.get("exact_site_found", 0),
                "ambiguous_site_count": a.get("ambiguous_site_count", 0),
                "fallback_used": a.get("fallback_used", 0),
                "is_observed_child_in_rollout_depth1": is_observed,
            }
        )

        local_rows.append(
            {
                "transition_id": transition_id,
                "chain_id": chain_id,
                "state_id": state_id,
                "operator": r.get("operator", ""),
                "family": r.get("family", ""),
                "parent_expression": parent_expr,
                "child_expression": child_expr,
                "path_from_root_to_rewrite_site": a.get("selected_rewrite_position_path", ""),
                "left_right_path_encoding": a.get("selected_left_right_path", ""),
                "path_length": a.get("path_length", np.nan),
                "rewrite_site_depth": a.get("rewrite_site_depth", np.nan),
                "root_to_site_ancestor_heads": a.get("root_to_site_ancestor_heads", ""),
                "num_P_ancestors": a.get("num_P_ancestors", np.nan),
                "num_Exp_ancestors": a.get("num_Exp_ancestors", np.nan),
                "num_Log_ancestors": a.get("num_Log_ancestors", np.nan),
                "inside_Log_context": a.get("inside_Log_context", np.nan),
                "inside_negative_Log_context": a.get("inside_negative_log_context", np.nan),
                "inside_denominator_like_context": a.get("inside_denominator_like_context", np.nan),
                "subtree_head": a.get("subtree_head", ""),
                "subtree_size": a.get("subtree_size", np.nan),
                "subtree_depth": a.get("subtree_depth", np.nan),
                "local_P_count": a.get("local_P_count", np.nan),
                "local_Exp_count": a.get("local_Exp_count", np.nan),
                "local_Log_count": a.get("local_Log_count", np.nan),
                "local_negative_Log_count": a.get("local_negative_Log_count", np.nan),
                "local_positive_Log_count": a.get("local_positive_Log_count", np.nan),
                "local_signed_log_imbalance": a.get("local_signed_log_imbalance", np.nan),
                "local_branch_imbalance": a.get("local_branch_imbalance", np.nan),
                "local_Exp_Log_alternation": a.get("local_Exp_Log_alternation", np.nan),
                "local_product_head_flag": a.get("local_product_head_flag", np.nan),
                "local_denominator_log_flag": a.get("local_denominator_log_flag", np.nan),
                "sibling_head": a.get("sibling_head", ""),
                "sibling_subtree_size": a.get("sibling_subtree_size", np.nan),
                "sibling_subtree_depth": a.get("sibling_subtree_depth", np.nan),
                "sibling_P_count": a.get("sibling_P_count", np.nan),
                "sibling_Exp_count": a.get("sibling_Exp_count", np.nan),
                "sibling_Log_count": a.get("sibling_Log_count", np.nan),
                "sibling_signed_log_imbalance": a.get("sibling_signed_log_imbalance", np.nan),
                "local_parent_head": a.get("local_parent_head", ""),
                "local_grandparent_head": a.get("local_grandparent_head", ""),
                "site_extraction_mode": args.site_extraction_mode,
                "site_extraction_confidence": a.get("site_extraction_confidence", "failed"),
                "exact_site_found": a.get("exact_site_found", 0),
            }
        )

        opp_rows.append(
            {
                "transition_id": transition_id,
                "chain_id": chain_id,
                "state_id": state_id,
                "candidate_rewrite_path": a.get("selected_rewrite_position_path", ""),
                "candidate_subtree_before_rewrite": a.get("selected_subtree_before_rewrite", ""),
                "candidate_child_expression": child_expr,
                "candidate_depth_delta": a.get("candidate_depth_delta", np.nan),
                "candidate_local_depth_change": a.get("candidate_depth_delta", np.nan),
                "candidate_local_log_delta": pd.to_numeric(r.get("delta_completion_score", np.nan), errors="coerce"),
                "candidate_Exp_delta": pd.to_numeric(r.get("delta_true_H_likelihood_proxy", np.nan), errors="coerce"),
                "candidate_P_node_delta": pd.to_numeric(r.get("delta_branch_symmetry", np.nan), errors="coerce"),
                "candidate_branch_imbalance_delta": pd.to_numeric(r.get("delta_branch_symmetry", np.nan), errors="coerce"),
                "candidate_visibility_proxy": pd.to_numeric(r.get("delta_visibility_rank", np.nan), errors="coerce"),
                "candidate_H_distance_proxy": pd.to_numeric(r.get("delta_failed_H_risk_proxy", np.nan), errors="coerce"),
                "matches_observed_child": is_observed,
                "candidate_score_proxy": pd.to_numeric(r.get("h1_best_utility", np.nan), errors="coerce"),
                "site_extraction_mode": args.site_extraction_mode,
                "site_extraction_confidence": a.get("site_extraction_confidence", "failed"),
                "exact_site_found": a.get("exact_site_found", 0),
            }
        )

    transitions = pd.DataFrame(trans_rows).drop_duplicates(["transition_id"])
    local = pd.DataFrame(local_rows).drop_duplicates(["transition_id"])
    opportunities = pd.DataFrame(opp_rows).copy()
    if not opportunities.empty:
        opportunities["state_rank_desc"] = opportunities.groupby("state_id")["candidate_score_proxy"].rank(method="dense", ascending=False)
        grp = opportunities.groupby("state_id")
        top = grp["candidate_score_proxy"].transform("max")
        sec = grp["candidate_score_proxy"].transform(lambda s: s.nlargest(2).iloc[-1] if len(s) >= 2 else s.max())
        opportunities["chosen_vs_alt_margin"] = top - sec
        opportunities["H_mode_candidate_existed"] = grp["candidate_depth_delta"].transform(lambda s: int(np.any(pd.to_numeric(s, errors="coerce") <= -1)))
        opportunities["B_mode_candidate_existed"] = grp["candidate_depth_delta"].transform(lambda s: int(np.any(pd.to_numeric(s, errors="coerce") == 0)))
        opportunities["C_mode_candidate_existed"] = grp["candidate_depth_delta"].transform(lambda s: int(np.any(pd.to_numeric(s, errors="coerce") == 1)))
        opportunities["A_mode_candidate_existed"] = grp["candidate_depth_delta"].transform(lambda s: int(np.any(pd.to_numeric(s, errors="coerce") >= 2)))

    triples = a1a4.copy()
    triples = triples[triples["chain_id"].astype(str).isin(label_meta["chain_id"].astype(str))].copy()
    triples["step_index_in_triple"] = 2
    triples["step2_depth_mode_class"] = pd.to_numeric(triples["step2_delta_expr_tree_depth"], errors="coerce").astype("Int64")
    triples = triples[triples["step2_depth_mode_class"].isin([-1, 0, 1, 2])].copy()
    triples["step2_depth_mode_name"] = triples["step2_depth_mode_class"].map({-1: "H", 0: "B", 1: "C", 2: "A"})
    triples = triples.merge(
        transitions.groupby("chain_id", as_index=False).agg(
            intermediate_expression_proxy=("parent_expression", "first"),
            child_expression_proxy=("child_expression", "first"),
            dominant_site_extraction_confidence=("site_extraction_confidence", "first"),
            dominant_site_extraction_mode=("site_extraction_mode", "first"),
        ),
        on="chain_id",
        how="left",
    )
    triples["parent_expression_proxy"] = np.nan
    triples["has_expression_proxies"] = (
        triples["intermediate_expression_proxy"].notna() & triples["child_expression_proxy"].notna()
    ).astype(int)

    quality = (
        transitions.groupby(["site_extraction_mode", "site_extraction_confidence"], as_index=False)
        .agg(
            rows=("transition_id", "count"),
            exact_site_rate=("exact_site_found", "mean"),
            avg_changed_nodes=("number_of_changed_nodes", "mean"),
            avg_ambiguous_site_count=("ambiguous_site_count", "mean"),
        )
        .sort_values(["site_extraction_mode", "rows"], ascending=[True, False])
    )

    write_csv(OUT_TRANS, transitions)
    write_csv(OUT_LOCAL, local)
    write_csv(OUT_OPP, opportunities)
    write_csv(OUT_TRIPLES, triples)
    write_csv(OUT_QUALITY, quality)

    summary = {
        "site_extraction_mode": args.site_extraction_mode,
        "goal": "Regenerate/augment corpus with explicit rewrite-site annotations for predictive local-law testing (V2).",
        "input_rows_external_candidates": int(len(ext)),
        "rewrite_site_transitions_rows": int(len(transitions)),
        "rewrite_site_local_features_rows": int(len(local)),
        "rewrite_site_candidate_opportunities_rows": int(len(opportunities)),
        "rewrite_site_triples_rows": int(len(triples)),
        "confidence_distribution": {k: int(v) for k, v in transitions["site_extraction_confidence"].value_counts(dropna=False).to_dict().items()},
        "safe_target_claim": "Rewrite-site forecast V2 tests whether the weak local forecast result was caused by noisy token-diff site reconstruction rather than absence of local rewrite-site signal.",
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    readme = [
        "# EML Rewrite-Site Instrumented Corpus V2",
        "",
        "This V2 corpus adds AST-based rewrite-site extraction and quality diagnostics.",
        "",
        "## Site extraction modes",
        "- `token_diff`: token diff/bracket-context reconstruction (fallback baseline).",
        "- `ast_exact`: exact AST subtree-change matching only.",
        "- `ast_fuzzy`: exact AST first, then fuzzy subtree matching fallback.",
        "",
        "## Confidence labels",
        "- `exact`",
        "- `high_confidence_fuzzy`",
        "- `low_confidence_fuzzy`",
        "- `failed`",
        "",
        "## Safe target claim",
        "Rewrite-site forecast V2 tests whether the weak local forecast result was caused by noisy token-diff site reconstruction rather than absence of local rewrite-site signal.",
    ]
    OUT_MD.write_text("\n".join(readme).strip() + "\n", encoding="utf-8")

    print(f"Wrote {OUT_TRANS}")
    print(f"Wrote {OUT_LOCAL}")
    print(f"Wrote {OUT_OPP}")
    print(f"Wrote {OUT_TRIPLES}")
    print(f"Wrote {OUT_QUALITY}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()

