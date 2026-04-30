import csv
import json
import math
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


CHAIN_JSON = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports\shortcut_chain_records.json")
TWO_ENDPOINT_JSON = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt\rag_exports\family_h_two_endpoint_study.json")
FINAL_THEORY_REPORT = Path("EML_REWRITE_SPACE_THEORY_REPORT.md")

OUT_DIR = Path("phase2_outputs") / "multiscale_phase2_native"
OUT_MD = Path("EML_MULTISCALE_EXPERIMENTS_PHASE2.md")


HEAD_KEYS = ["P_head", "Log_head", "Exp_head", "Add_head", "Sub_head", "Div_head", "Sin_head"]
DEPTH_KEYS = [f"depth_hist_{i}" for i in range(8)]


def normalize_expr(expr: str) -> str:
    return re.sub(r"\s+", "", expr or "")


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_expr(a), normalize_expr(b)).ratio()


def split_root_p_args(expr: str) -> List[str]:
    s = normalize_expr(expr)
    if not s.startswith("P["):
        return []
    depth = 0
    cur = []
    args = []
    for ch in s[2:]:
        if ch == "[":
            depth += 1
            cur.append(ch)
            continue
        if ch == "]":
            if depth == 0:
                if cur:
                    args.append("".join(cur))
                break
            depth -= 1
            cur.append(ch)
            continue
        if ch == "," and depth == 0:
            args.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    return [a for a in args if a]


def token_depth_hist(expr: str) -> Tuple[int, List[float]]:
    s = normalize_expr(expr)
    depth = 0
    max_depth = 0
    hist = [0.0] * 8
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "[":
            depth += 1
            max_depth = max(max_depth, depth)
            i += 1
            continue
        if ch == "]":
            depth = max(0, depth - 1)
            i += 1
            continue
        # token heads
        if s.startswith("P[", i):
            hist[min(depth, 7)] += 1
            i += 2
            continue
        if s.startswith("Log[", i):
            hist[min(depth, 7)] += 1
            i += 4
            continue
        if s.startswith("E^", i):
            hist[min(depth, 7)] += 1
            i += 2
            continue
        i += 1
    return max_depth, hist


def expr_features(expr: str) -> Dict[str, float]:
    s = normalize_expr(expr)
    root_args = split_root_p_args(s)
    max_depth, d_hist = token_depth_hist(s)

    p_count = s.count("P[")
    log_count = s.count("Log[")
    exp_count = s.count("E^")
    pos_log_count = len(re.findall(r"(?<!-)Log\[", s))
    neg_log_count = len(re.findall(r"-Log\[", s))
    total_log_count = pos_log_count + neg_log_count
    add_count = s.count("+")
    sub_count = s.count("-")
    div_count = s.count("/")
    sin_count = s.count("Sin[")

    nested_p_ladders = max(0, len(re.findall(r"P\[P\[", s)))
    exp_log_towers = len(re.findall(r"E\^[^\]]{0,80}Log\[", s))
    denominator_log_structures = len(re.findall(r"/[^\],]{0,80}Log\[", s))
    log_anchored_branches = len(re.findall(r"(?:^|,)-?Log\[", s))
    two_branch_separable_form = 1.0 if len(root_args) == 2 else 0.0
    product_head_compression_opportunity = 1.0 if p_count >= 2 else 0.0

    branch_count_under_root_p = float(len(root_args))
    if len(root_args) >= 2:
        b1 = root_args[0]
        b2 = root_args[1]
        b1_depth = token_depth_hist(b1)[0]
        b2_depth = token_depth_hist(b2)[0]
        branch_depth_imbalance = abs(b1_depth - b2_depth)
        branch_size_imbalance = abs(len(b1) - len(b2))
        # symmetry proxy: normalized inverse imbalance
        denom = max(1.0, len(b1) + len(b2))
        branch_symmetry = 1.0 - (branch_size_imbalance / denom)
    else:
        branch_depth_imbalance = 0.0
        branch_size_imbalance = 0.0
        branch_symmetry = 0.0

    feats: Dict[str, float] = {
        "max_depth": float(max_depth),
        "p_node_count": float(p_count),
        "exp_count": float(exp_count),
        "positive_log_count": float(pos_log_count),
        "negative_log_count": float(neg_log_count),
        "total_log_count": float(total_log_count),
        "branch_count_under_root_p": branch_count_under_root_p,
        "branch_depth_imbalance": float(branch_depth_imbalance),
        "branch_size_imbalance": float(branch_size_imbalance),
        "branch_symmetry": float(branch_symmetry),
        "nested_p_ladders": float(nested_p_ladders),
        "exp_log_towers": float(exp_log_towers),
        "denominator_log_structures": float(denominator_log_structures),
        "log_anchored_branches": float(log_anchored_branches),
        "two_branch_separable_forms": float(two_branch_separable_form),
        "product_head_compression_opportunity": float(product_head_compression_opportunity),
        "head_hist_P": float(p_count),
        "head_hist_Log": float(log_count),
        "head_hist_Exp": float(exp_count),
        "head_hist_Add": float(add_count),
        "head_hist_Sub": float(sub_count),
        "head_hist_Div": float(div_count),
        "head_hist_Sin": float(sin_count),
    }
    for i, v in enumerate(d_hist):
        feats[f"depth_hist_{i}"] = float(v)
    return feats


def add_deltas(prefix: str, a: Dict[str, float], b: Dict[str, float]) -> Dict[str, float]:
    out = {}
    keys = sorted(set(a.keys()) | set(b.keys()))
    for k in keys:
        out[f"{prefix}_delta_{k}"] = float(b.get(k, 0.0) - a.get(k, 0.0))
    return out


def load_r_prototypes() -> Tuple[str, List[str]]:
    d = json.loads(TWO_ENDPOINT_JSON.read_text(encoding="utf-8"))
    h1 = ""
    # try canonical H1 from examples
    ex = d.get("examples_h1_wins_canonical_but_loses_readability", [])
    if ex:
        h1 = ex[0]["canonical_endpoint"]["expr"]
    r_clusters = d.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    r_exprs = [c.get("representative_expr", "") for c in r_clusters if c.get("representative_expr")]
    return h1, r_exprs


def classify_terminal(expr: str, h1_expr: str, r_exprs: List[str]) -> str:
    s_h1 = similarity(expr, h1_expr) if h1_expr else 0.0
    s_r = max([similarity(expr, r) for r in r_exprs], default=0.0)
    s_r1 = similarity(expr, r_exprs[0]) if r_exprs else 0.0
    # Proxy basin labels from nearest-attractor similarity because shortcut-chain
    # records do not include longer-horizon terminal labels.
    if s_h1 >= 0.68:
        return "H1"
    if s_h1 >= 0.62:
        return "H_family"
    if s_r1 >= 0.995:
        return "R1"
    if s_r >= 0.86:
        return "R_family"
    return "Other"


def build_dataset() -> Tuple[List[Dict[str, float]], List[str], List[Dict[str, str]]]:
    payload = json.loads(CHAIN_JSON.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    h1_expr, r_exprs = load_r_prototypes()

    x_rows: List[Dict[str, float]] = []
    y: List[str] = []
    meta: List[Dict[str, str]] = []

    for r in records:
        parent = r.get("parent_expr", "")
        inter = r.get("intermediate_expr", "")
        child = r.get("child_expr", "")
        if not parent or not inter or not child:
            continue
        fp = expr_features(parent)
        fi = expr_features(inter)
        fc = expr_features(child)
        feat = {}
        # Predict from intermediate-stage structure (parent/intermediate + step deltas),
        # not from absolute child-state descriptors.
        feat.update({f"parent_{k}": v for k, v in fp.items()})
        feat.update({f"intermediate_{k}": v for k, v in fi.items()})
        feat.update(add_deltas("p2i", fp, fi))
        feat.update(add_deltas("i2c", fi, fc))

        # operator-sector and local-step signatures
        feat["operator_sector_expminuslog"] = 1.0 if (r.get("operator") == "ExpMinusLog") else 0.0
        feat["step1_delta_positive_log_count"] = float(r.get("step1_delta_positive_log_count", 0.0) or 0.0)
        feat["step2_delta_positive_log_count"] = float(r.get("step2_delta_positive_log_count", 0.0) or 0.0)
        feat["step1_delta_total_log_count"] = float(r.get("step1_delta_total_log_count", 0.0) or 0.0)
        feat["step2_delta_total_log_count"] = float(r.get("step2_delta_total_log_count", 0.0) or 0.0)
        feat["step1_delta_expr_tree_depth"] = float(r.get("step1_delta_expr_tree_depth", 0.0) or 0.0)
        feat["step2_delta_expr_tree_depth"] = float(r.get("step2_delta_expr_tree_depth", 0.0) or 0.0)
        feat["step1_delta_p_node_count"] = float(r.get("step1_delta_p_node_count", 0.0) or 0.0)
        feat["step2_delta_p_node_count"] = float(r.get("step2_delta_p_node_count", 0.0) or 0.0)
        feat["A1_like_p_compress_step2"] = 1.0 if abs(feat["step2_delta_p_node_count"] + 1.0) < 1e-9 else 0.0
        feat["A4_like_log_mass_cons_step2"] = 1.0 if abs(feat["step2_delta_total_log_count"]) < 1e-9 else 0.0
        feat["operator_plus_second_step_shape_delta"] = feat["operator_sector_expminuslog"] * (
            abs(feat["i2c_delta_branch_symmetry"]) + abs(feat["i2c_delta_max_depth"]) + abs(feat["i2c_delta_head_hist_P"])
        )

        label = classify_terminal(child, h1_expr, r_exprs)
        x_rows.append(feat)
        y.append(label)
        meta.append(
            {
                "chain_id": str(r.get("chain_id", "")),
                "family": str(r.get("family", "")),
                "operator": str(r.get("operator", "")),
                "label": label,
            }
        )
    return x_rows, y, meta


def matrix(rows: List[Dict[str, float]], keys: List[str]) -> np.ndarray:
    return np.array([[r.get(k, 0.0) for k in keys] for r in rows], dtype=float)


def run_model_ablation(x_rows: List[Dict[str, float]], y: List[str], feature_sets: Dict[str, List[str]], repeats: int = 15):
    all_rows = []
    summary = {}
    for name, keys in feature_sets.items():
        X = matrix(x_rows, keys)
        metrics = []
        for rep in range(repeats):
            tr, te = train_test_split(np.arange(len(y)), test_size=0.25, random_state=900 + rep, stratify=y)
            clf = RandomForestClassifier(
                n_estimators=280,
                random_state=1000 + rep,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
            )
            clf.fit(X[tr], np.array(y)[tr])
            p = clf.predict(X[te])
            acc = accuracy_score(np.array(y)[te], p)
            f1m = f1_score(np.array(y)[te], p, average="macro")
            metrics.append((acc, f1m))
            all_rows.append({"ablation": name, "replicate": rep, "accuracy": acc, "macro_f1": f1m, "n_features": len(keys)})
        summary[name] = {
            "n_features": len(keys),
            "accuracy_mean": mean([m[0] for m in metrics]),
            "accuracy_std": stdev([m[0] for m in metrics]) if len(metrics) > 1 else 0.0,
            "macro_f1_mean": mean([m[1] for m in metrics]),
            "macro_f1_std": stdev([m[1] for m in metrics]) if len(metrics) > 1 else 0.0,
        }
    return all_rows, summary


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def build_feature_sets(x_rows: List[Dict[str, float]]) -> Dict[str, List[str]]:
    all_keys = sorted(x_rows[0].keys())
    depth_keys = [k for k in all_keys if "depth_hist_" in k]
    head_keys = [k for k in all_keys if "head_hist_" in k]
    branch_sym_keys = [k for k in all_keys if "branch_symmetry" in k or "branch_depth_imbalance" in k or "branch_size_imbalance" in k]
    operator_keys = [k for k in all_keys if k.startswith("operator_sector_")]
    a1a4_keys = [k for k in all_keys if "A1_like" in k or "A4_like" in k or "delta_p_node_count" in k or "delta_total_log_count" in k]
    motif_keys = [
        k
        for k in all_keys
        if any(
            t in k
            for t in [
                "nested_p_ladders",
                "exp_log_towers",
                "denominator_log_structures",
                "log_anchored_branches",
                "two_branch_separable_forms",
                "product_head_compression_opportunity",
                "branch_symmetry",
                "branch_depth_imbalance",
                "branch_size_imbalance",
            ]
        )
    ]
    return {
        "all_L2_plus_deltas": all_keys,
        "remove_depth_histogram": [k for k in all_keys if k not in set(depth_keys)],
        "remove_head_histogram": [k for k in all_keys if k not in set(head_keys)],
        "remove_branch_symmetry": [k for k in all_keys if k not in set(branch_sym_keys)],
        "remove_operator_sector": [k for k in all_keys if k not in set(operator_keys)],
        "remove_A1A4_compression": [k for k in all_keys if k not in set(a1a4_keys)],
        "only_A1A4_features": sorted(set(a1a4_keys)),
        "only_shape_motifs": sorted(set(motif_keys)),
        "only_operator_sector": sorted(set(operator_keys)),
    }


def update_strongest_claim_if_supported(best_name: str, summary: Dict[str, Dict], md_path: Path):
    # Upgrade if all-features meaningfully beats operator-only and A1/A4-only.
    all_f1 = summary["all_L2_plus_deltas"]["macro_f1_mean"]
    op_f1 = summary["only_operator_sector"]["macro_f1_mean"]
    a_f1 = summary["only_A1A4_features"]["macro_f1_mean"]
    if not (all_f1 >= op_f1 + 0.05 and all_f1 >= a_f1 + 0.05):
        return False
    if not md_path.exists():
        return False
    txt = md_path.read_text(encoding="utf-8")
    marker = "## Strongest claim update (multiscale phase 2)"
    add = (
        "\n- **Native chain-ablation support:** data-native shortcut-chain ablations show that "
        "intermediate shape+deltas outperform operator-sector-only and A1/A4-only predictors "
        "for terminal basin family identity.\n"
    )
    if marker in txt and "Native chain-ablation support" not in txt:
        txt = txt.replace(marker, marker + add)
        md_path.write_text(txt, encoding="utf-8")
        return True
    return False


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    x_rows, y, meta = build_dataset()
    if not x_rows:
        raise RuntimeError("No usable chain records found.")

    label_counts = dict(Counter(y))
    feature_sets = build_feature_sets(x_rows)
    ablation_rows, summary = run_model_ablation(x_rows, y, feature_sets, repeats=15)

    # feature importance on full model
    X_all = matrix(x_rows, feature_sets["all_L2_plus_deltas"])
    clf = RandomForestClassifier(n_estimators=400, random_state=777, class_weight="balanced_subsample", min_samples_leaf=2)
    clf.fit(X_all, np.array(y))
    importances = clf.feature_importances_
    imp_rows = [
        {"feature": f, "importance": float(w)}
        for f, w in sorted(zip(feature_sets["all_L2_plus_deltas"], importances), key=lambda x: x[1], reverse=True)
    ]

    write_csv(OUT_DIR / "native_chain_feature_table.csv", [{**m, **x} for m, x in zip(meta, x_rows)])
    write_csv(OUT_DIR / "native_chain_ablation_scores.csv", ablation_rows)
    write_csv(OUT_DIR / "native_chain_feature_importance.csv", imp_rows[:120])

    ordered = sorted(summary.items(), key=lambda kv: kv[1]["macro_f1_mean"], reverse=True)
    best_name = ordered[0][0]
    strongest_updated = update_strongest_claim_if_supported(best_name, summary, FINAL_THEORY_REPORT)

    out_json = {
        "n_chains": len(x_rows),
        "label_counts": label_counts,
        "ablation_summary": summary,
        "best_ablation": best_name,
        "top_importance_features": imp_rows[:25],
        "strongest_claim_updated": strongest_updated,
    }
    (OUT_DIR / "eml_multiscale_phase2_native_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    lines = []
    lines.append("# EML Multiscale Experiments Phase 2")
    lines.append("")
    lines.append("## Data-native setup")
    lines.append(f"- Shortcut chains analyzed: {len(x_rows)}")
    lines.append(f"- Terminal basin classes: {label_counts}")
    lines.append("- Features computed on parent/intermediate structure + parent->intermediate and intermediate->child deltas.")
    lines.append("")
    lines.append("## RAG-motif hypotheses as measurable ablations")
    for name, s in ordered:
        lines.append(
            f"- {name}: macro_f1={s['macro_f1_mean']:.4f} (+/- {s['macro_f1_std']:.4f}), "
            f"acc={s['accuracy_mean']:.4f}, n_features={s['n_features']}"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append(
        "- Compare `all_L2_plus_deltas` against `only_operator_sector`, `only_A1A4_features`, and `only_shape_motifs` to identify whether shape-delta signal dominates operator-only or compression-only signals."
    )
    lines.append("- Top predictive features (importance) are exported for direct motif inspection.")
    lines.append("")
    lines.append("## Output tables")
    lines.append(f"- `{OUT_DIR / 'native_chain_feature_table.csv'}`")
    lines.append(f"- `{OUT_DIR / 'native_chain_ablation_scores.csv'}`")
    lines.append(f"- `{OUT_DIR / 'native_chain_feature_importance.csv'}`")
    lines.append(f"- `{OUT_DIR / 'eml_multiscale_phase2_native_results.json'}`")
    lines.append("")
    if strongest_updated:
        lines.append("## Strongest-claim section update")
        lines.append("- Updated in `EML_REWRITE_SPACE_THEORY_REPORT.md` with native chain-ablation support note.")
    else:
        lines.append("## Strongest-claim section update")
        lines.append("- Not updated automatically (support threshold not met).")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD}")
    print(f"Wrote tables and JSON under {OUT_DIR}")
    print(f"Strongest claim updated: {strongest_updated}")


if __name__ == "__main__":
    main()
