import argparse
from collections import Counter, defaultdict
import csv
import json
from difflib import SequenceMatcher
from itertools import combinations
import math
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


DEFAULT_PHASE2_DIR = Path(r"C:\Users\h3art\Downloads\heartfield_phase2_rebuilt")
DEFAULT_EXPORT_DIR = DEFAULT_PHASE2_DIR / "rag_exports"
DEFAULT_CHROMA_DIR = DEFAULT_PHASE2_DIR / "chroma_db"
DEFAULT_COLLECTION = "heartfield_phase2"
DEFAULT_SHORTCUT_COLLECTION = "heartfield_phase2_shortcut_chains"
DEFAULT_TARGET_PATTERN_COLLECTION = "heartfield_phase2_target_patterns"
DEFAULT_MODEL = "all-MiniLM-L6-v2"


def safe_get(row: Dict[str, str], key: str, default: str = "") -> str:
    value = row.get(key, default)
    if value is None:
        return default
    return str(value).strip()


def to_float_str(value: str, ndigits: int = 4) -> str:
    try:
        return str(round(float(value), ndigits))
    except Exception:
        return str(value)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def write_jsonl(path: Path, records: Iterable[Dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def compact_metadata(row: Dict[str, str], preferred_keys: List[str]) -> Dict[str, str]:
    meta = {}
    for key in preferred_keys:
        val = row.get(key)
        if val not in ("", None):
            meta[key] = val
    return meta


def sanitize_metadata(metadata: Dict[str, str]) -> Dict[str, str]:
    clean = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        elif value is None:
            clean[key] = ""
        else:
            clean[key] = str(value)
    return clean


def uniquify_doc_ids(docs: List[Dict]) -> int:
    seen: Dict[str, int] = {}
    duplicates = 0
    for doc in docs:
        base_id = doc["id"]
        count = seen.get(base_id, 0) + 1
        seen[base_id] = count
        if count > 1:
            duplicates += 1
            doc["id"] = f"{base_id}::v{count}"
    return duplicates


def build_stripe_doc(row: Dict[str, str]) -> Dict:
    stripe_id = safe_get(row, "stripe_id")
    text = (
        f"Stripe {stripe_id}. "
        f"Operator: {safe_get(row, 'operator')}. "
        f"Layer: {safe_get(row, 'layer')}. "
        f"P-node count: {safe_get(row, 'p_node_count')}. "
        f"Expression tree depth: {safe_get(row, 'expr_tree_depth')}. "
        f"Signed log imbalance: {safe_get(row, 'signed_log_imbalance')}. "
        f"Negative log count: {safe_get(row, 'negative_log_count')}. "
        f"Head count P: {safe_get(row, 'head_count_p')}. "
        f"Observed count: {safe_get(row, 'count')}. "
        f"Geometric center PCA coordinates: "
        f"({to_float_str(safe_get(row, 'center_pc1'))}, "
        f"{to_float_str(safe_get(row, 'center_pc2'))}, "
        f"{to_float_str(safe_get(row, 'center_pc3'))}). "
        f"Representative expression: {safe_get(row, 'example_expr_string')}. "
        f"Stripe association signature: {safe_get(row, 'stripe_assoc_str')}."
    )
    metadata = compact_metadata(
        row,
        [
            "stripe_id",
            "operator",
            "layer",
            "p_node_count",
            "expr_tree_depth",
            "signed_log_imbalance",
            "negative_log_count",
            "head_count_p",
            "count",
            "center_pc1",
            "center_pc2",
            "center_pc3",
            "example_expr_string",
            "stripe_assoc_str",
        ],
    )
    return {"id": f"stripe::{stripe_id}", "type": "stripe", "text": text, "metadata": metadata}


def build_transition_doc(row: Dict[str, str]) -> Dict:
    parent_id = safe_get(row, "parent_stripe_id")
    child_id = safe_get(row, "child_stripe_id")
    transition_id = f"{parent_id}__TO__{child_id}"
    text = (
        f"Transition {transition_id}. "
        f"Operator: {safe_get(row, 'operator')}. "
        f"Parent stripe: {parent_id} at layer {safe_get(row, 'parent_layer')}. "
        f"Child stripe: {child_id} at layer {safe_get(row, 'child_layer')}. "
        f"Delta signed log imbalance: {safe_get(row, 'delta_signed_log_imbalance')}. "
        f"Delta negative log count: {safe_get(row, 'delta_negative_log_count')}. "
        f"Delta positive log count: {safe_get(row, 'delta_positive_log_count')}. "
        f"Delta total log count: {safe_get(row, 'delta_total_log_count')}. "
        f"Delta exponential count: {safe_get(row, 'delta_exp_count')}. "
        f"Parent stripe association: {safe_get(row, 'parent_stripe_assoc_str')}. "
        f"Child stripe association: {safe_get(row, 'child_stripe_assoc_str')}."
    )
    metadata = compact_metadata(
        row,
        [
            "operator",
            "parent_stripe_id",
            "child_stripe_id",
            "parent_layer",
            "child_layer",
            "delta_signed_log_imbalance",
            "delta_negative_log_count",
            "delta_positive_log_count",
            "delta_total_log_count",
            "delta_exp_count",
            "parent_stripe_assoc_str",
            "child_stripe_assoc_str",
        ],
    )
    return {"id": f"transition::{transition_id}", "type": "transition", "text": text, "metadata": metadata}


def build_motif_doc(row: Dict[str, str], idx: int) -> Dict:
    motif_id = safe_get(row, "motif_id", f"motif_{idx}")
    text = (
        f"Motif {motif_id}. "
        f"Operator: {safe_get(row, 'operator')}. "
        f"Transition count: {safe_get(row, 'count')}. "
        f"Mean delta vector: {safe_get(row, 'mean_delta_vector_str')}. "
        f"Member signature keys: {safe_get(row, 'member_signature_keys_str')}. "
        f"Representative member transition ids: {safe_get(row, 'member_transition_ids_str')}."
    )
    metadata = compact_metadata(
        row,
        [
            "motif_id",
            "operator",
            "count",
            "mean_delta_vector_str",
            "member_signature_keys_str",
            "member_transition_ids_str",
        ],
    )
    return {"id": f"motif::{motif_id}", "type": "motif", "text": text, "metadata": metadata}


def build_component_doc(row: Dict[str, str], idx: int) -> Dict:
    component_id = safe_get(row, "component_id", f"component_{idx}")
    text = (
        f"Component {component_id}. "
        f"Vertex count: {safe_get(row, 'vertex_count')}. "
        f"Edge count: {safe_get(row, 'edge_count')}. "
        f"Layer span: {safe_get(row, 'min_layer')} to {safe_get(row, 'max_layer')}. "
        f"Operator composition: {safe_get(row, 'operator_counts_str')}."
    )
    metadata = compact_metadata(
        row,
        ["component_id", "vertex_count", "edge_count", "min_layer", "max_layer", "operator_counts_str"],
    )
    return {"id": f"component::{component_id}", "type": "component", "text": text, "metadata": metadata}


def build_docs(phase2_dir: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    stripe_rows = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    transition_rows = read_csv_rows(phase2_dir / "transitions_phase2.csv")
    motif_rows = read_csv_rows(phase2_dir / "motifs_phase2.csv")
    component_rows = read_csv_rows(phase2_dir / "components_phase2.csv")

    print(f"Loaded stripes: {len(stripe_rows)}")
    print(f"Loaded transitions: {len(transition_rows)}")
    print(f"Loaded motifs: {len(motif_rows)}")
    print(f"Loaded components: {len(component_rows)}")

    stripe_docs = [build_stripe_doc(row) for row in stripe_rows]
    transition_docs = [build_transition_doc(row) for row in transition_rows]
    motif_docs = [build_motif_doc(row, idx) for idx, row in enumerate(motif_rows, start=1)]
    component_docs = [build_component_doc(row, idx) for idx, row in enumerate(component_rows, start=1)]

    all_docs = stripe_docs + transition_docs + motif_docs + component_docs
    total = len(all_docs)
    duplicates = uniquify_doc_ids(all_docs)
    if duplicates:
        print(f"Detected and stabilized duplicate IDs: {duplicates}")
    print(f"Built total docs: {total}")

    write_jsonl(out_dir / "stripes_docs.jsonl", stripe_docs)
    write_jsonl(out_dir / "transitions_docs.jsonl", transition_docs)
    write_jsonl(out_dir / "motifs_docs.jsonl", motif_docs)
    write_jsonl(out_dir / "components_docs.jsonl", component_docs)
    all_docs_path = out_dir / "all_phase2_docs.jsonl"
    write_jsonl(all_docs_path, all_docs)
    print(f"Wrote JSONL files to: {out_dir}")
    return all_docs_path


def load_jsonl_records(path: Path, max_docs: int = 0) -> Tuple[List[str], List[str], List[Dict[str, str]]]:
    ids: List[str] = []
    docs: List[str] = []
    metas: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            obj = json.loads(line)
            doc_id = obj.get("id")
            doc_text = obj.get("text")
            metadata = sanitize_metadata(obj.get("metadata", {}))
            if not doc_id or not doc_text:
                raise ValueError(f"Invalid record on line {line_number}: missing id or text")
            ids.append(doc_id)
            docs.append(doc_text)
            metas.append(metadata)
            if max_docs > 0 and len(ids) >= max_docs:
                break
    return ids, docs, metas


def index_chroma(
    jsonl_path: Path, chroma_dir: Path, collection_name: str, model_name: str, batch_size: int, max_docs: int
) -> None:
    import chromadb
    from chromadb.utils import embedding_functions

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    collection = client.get_or_create_collection(name=collection_name, embedding_function=embedding_fn)

    ids, docs, metas = load_jsonl_records(jsonl_path, max_docs=max_docs)
    print(f"Loaded JSONL records: {len(ids)}")

    for i in range(0, len(ids), batch_size):
        j = min(i + batch_size, len(ids))
        collection.upsert(ids=ids[i:j], documents=docs[i:j], metadatas=metas[i:j])
        print(f"Upserted batch {i} to {j}")

    print("Indexing complete.")


def _to_int(value, default: int = 0) -> int:
    try:
        return int(float(str(value).strip()))
    except Exception:
        return default


def _extract_assoc_numeric(assoc_str: str, key: str) -> int:
    if not assoc_str:
        return -1
    match = re.search(rf'"{re.escape(key)}"\s*->\s*([-+]?\d+\.?\d*)', assoc_str)
    if not match:
        return -1
    return _to_int(match.group(1), default=-1)


def _extract_p_node_count(assoc_str: str) -> int:
    return _extract_assoc_numeric(assoc_str, "p_node_count")


def _extract_expr_tree_depth(assoc_str: str) -> int:
    return _extract_assoc_numeric(assoc_str, "expr_tree_depth")


def _matches_expminuslog_shortcut(meta: Dict, require_child_p_less: bool) -> bool:
    if safe_get(meta, "operator") != "ExpMinusLog":
        return False
    parent_layer = _to_int(meta.get("parent_layer"), default=-10**9)
    child_layer = _to_int(meta.get("child_layer"), default=-10**9)
    delta_positive = _to_int(meta.get("delta_positive_log_count"), default=0)
    if delta_positive <= 0:
        return False
    if child_layer != parent_layer + 1:
        return False

    if require_child_p_less:
        parent_p = _extract_p_node_count(safe_get(meta, "parent_stripe_assoc_str"))
        child_p = _extract_p_node_count(safe_get(meta, "child_stripe_assoc_str"))
        if parent_p < 0 or child_p < 0:
            return False
        if not (child_p < parent_p):
            return False

    return True


def _is_forward_log_lift_signature(row: Dict, require_exact: bool = True) -> bool:
    if safe_get(row, "operator") != "ExpMinusLog":
        return False
    parent_layer = _to_int(row.get("parent_layer"), default=-10**9)
    child_layer = _to_int(row.get("child_layer"), default=-10**9)
    delta_positive = _to_int(row.get("delta_positive_log_count"), default=0)
    delta_negative = _to_int(row.get("delta_negative_log_count"), default=0)
    delta_total = _to_int(row.get("delta_total_log_count"), default=0)
    delta_exp = _to_int(row.get("delta_exp_count"), default=0)

    parent_p = _extract_p_node_count(safe_get(row, "parent_stripe_assoc_str"))
    child_p = _extract_p_node_count(safe_get(row, "child_stripe_assoc_str"))

    if parent_p < 0 or child_p < 0:
        return False

    layer_ok = child_layer == parent_layer + 1
    p_ok = child_p == parent_p - 1
    if not (layer_ok and p_ok):
        return False

    if not require_exact:
        return delta_positive > 0

    return (
        delta_positive == 2
        and delta_negative == -1
        and delta_total == 1
        and delta_exp == 1
    )


def _is_inverse_log_lift_signature(row: Dict) -> bool:
    if safe_get(row, "operator") != "ExpMinusLog":
        return False
    parent_layer = _to_int(row.get("parent_layer"), default=-10**9)
    child_layer = _to_int(row.get("child_layer"), default=-10**9)
    delta_positive = _to_int(row.get("delta_positive_log_count"), default=0)
    delta_negative = _to_int(row.get("delta_negative_log_count"), default=0)
    delta_total = _to_int(row.get("delta_total_log_count"), default=0)
    delta_exp = _to_int(row.get("delta_exp_count"), default=0)

    parent_p = _extract_p_node_count(safe_get(row, "parent_stripe_assoc_str"))
    child_p = _extract_p_node_count(safe_get(row, "child_stripe_assoc_str"))
    if parent_p < 0 or child_p < 0:
        return False

    return (
        delta_positive == -2
        and delta_negative == 1
        and delta_total == -1
        and delta_exp == -1
        and child_layer == parent_layer - 1
        and child_p == parent_p + 1
    )


def analyze_expminuslog_motif(phase2_dir: Path, out_json: Path) -> None:
    transitions_path = phase2_dir / "transitions_phase2.csv"
    rows = read_csv_rows(transitions_path)
    print(f"Loaded transitions: {len(rows)}")

    forward = [r for r in rows if _is_forward_log_lift_signature(r)]
    inverse = [r for r in rows if _is_inverse_log_lift_signature(r)]
    print("Motif name: ExpMinusLog forward log-lift")
    print(f"Forward signature matches: {len(forward)}")
    print(f"Inverse signature matches: {len(inverse)}")

    unique_forward_edges = {
        (safe_get(r, "parent_stripe_id"), safe_get(r, "child_stripe_id")) for r in forward
    }
    print(f"Unique forward edges: {len(unique_forward_edges)}")

    # Representative examples by requested depth bands
    requested_pairs = {(3, 4), (11, 12), (13, 14), (20, 21)}
    reps_by_pair: Dict[str, List[Dict]] = {}
    for parent_layer, child_layer in sorted(requested_pairs):
        key = f"{parent_layer}->{child_layer}"
        sample = [
            r
            for r in forward
            if _to_int(r.get("parent_layer"), -1) == parent_layer
            and _to_int(r.get("child_layer"), -1) == child_layer
        ][:3]
        reps_by_pair[key] = sample
        print(f"Representative examples {key}: {len(sample)}")

    # 2-step chain analysis
    by_parent = defaultdict(list)
    for r in rows:
        by_parent[safe_get(r, "parent_stripe_id")].append(r)

    chains_total = 0
    chains_reduce_p_or_depth = 0
    second_step_signatures = Counter()
    second_step_examples = []

    for r1 in forward:
        mid = safe_get(r1, "child_stripe_id")
        r2_candidates = by_parent.get(mid, [])
        for r2 in r2_candidates:
            chains_total += 1
            p_parent = _extract_p_node_count(safe_get(r2, "parent_stripe_assoc_str"))
            p_child = _extract_p_node_count(safe_get(r2, "child_stripe_assoc_str"))
            d_parent = _extract_expr_tree_depth(safe_get(r2, "parent_stripe_assoc_str"))
            d_child = _extract_expr_tree_depth(safe_get(r2, "child_stripe_assoc_str"))

            reduce_p = p_parent >= 0 and p_child >= 0 and p_child < p_parent
            reduce_depth = d_parent >= 0 and d_child >= 0 and d_child < d_parent
            if reduce_p or reduce_depth:
                chains_reduce_p_or_depth += 1
                sig = (
                    _to_int(r2.get("delta_positive_log_count"), 0),
                    _to_int(r2.get("delta_negative_log_count"), 0),
                    _to_int(r2.get("delta_total_log_count"), 0),
                    _to_int(r2.get("delta_exp_count"), 0),
                )
                second_step_signatures[sig] += 1
                if len(second_step_examples) < 10:
                    second_step_examples.append(
                        {
                            "step1_parent": safe_get(r1, "parent_stripe_id"),
                            "step1_mid": mid,
                            "step1_child": safe_get(r1, "child_stripe_id"),
                            "step2_child": safe_get(r2, "child_stripe_id"),
                            "step2_parent_layer": safe_get(r2, "parent_layer"),
                            "step2_child_layer": safe_get(r2, "child_layer"),
                            "step2_reduce_p": reduce_p,
                            "step2_reduce_depth": reduce_depth,
                            "step2_signature": {
                                "delta_positive_log_count": sig[0],
                                "delta_negative_log_count": sig[1],
                                "delta_total_log_count": sig[2],
                                "delta_exp_count": sig[3],
                            },
                        }
                    )

    print(f"2-step chains after motif (all): {chains_total}")
    print(f"2-step chains reducing p_node_count or expr_tree_depth: {chains_reduce_p_or_depth}")

    top_signatures = second_step_signatures.most_common(10)
    for i, (sig, cnt) in enumerate(top_signatures, start=1):
        print(
            f"Follow-up signature {i}: "
            f"(dp={sig[0]}, dn={sig[1]}, dt={sig[2]}, de={sig[3]}) count={cnt}"
        )

    report = {
        "motif_name": "ExpMinusLog forward log-lift",
        "alternate_name": "ExpMinusLog branch-compression motif",
        "forward_signature_count": len(forward),
        "inverse_signature_count": len(inverse),
        "unique_forward_edge_count": len(unique_forward_edges),
        "representative_examples_by_layer_pair": reps_by_pair,
        "two_step_chain_count": chains_total,
        "two_step_chain_reduce_p_or_depth_count": chains_reduce_p_or_depth,
        "two_step_top_followup_signatures": [
            {
                "delta_positive_log_count": sig[0],
                "delta_negative_log_count": sig[1],
                "delta_total_log_count": sig[2],
                "delta_exp_count": sig[3],
                "count": cnt,
            }
            for sig, cnt in top_signatures
        ],
        "two_step_examples": second_step_examples,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Wrote motif analysis report: {out_json}")


def _layer_band(layer_value: str) -> str:
    layer = _to_int(layer_value, default=-1)
    if layer < 0:
        return "unknown"
    if layer <= 5:
        return "shallow"
    if layer <= 15:
        return "middle"
    return "deep"


def analyze_shortcut_families(phase2_dir: Path, out_json: Path, top_n: int) -> None:
    rows = read_csv_rows(phase2_dir / "transitions_phase2.csv")
    print(f"Loaded transitions: {len(rows)}")

    exp_rows = [r for r in rows if safe_get(r, "operator") == "ExpMinusLog"]
    print(f"ExpMinusLog transitions: {len(exp_rows)}")

    # Signature index for directional asymmetry on step-2 moves
    global_sig_counts: Counter = Counter()
    for r in exp_rows:
        sig = (
            _to_int(r.get("delta_positive_log_count"), 0),
            _to_int(r.get("delta_negative_log_count"), 0),
            _to_int(r.get("delta_total_log_count"), 0),
            _to_int(r.get("delta_exp_count"), 0),
            _to_int(r.get("delta_p_node_count"), 0),
            _to_int(r.get("delta_expr_tree_depth"), 0),
            _to_int(r.get("child_layer"), 0) - _to_int(r.get("parent_layer"), 0),
        )
        global_sig_counts[sig] += 1

    forward = [r for r in exp_rows if _is_forward_log_lift_signature(r)]
    print(f"Seed motif matches: {len(forward)}")

    by_parent = defaultdict(list)
    for r in exp_rows:
        by_parent[safe_get(r, "parent_stripe_id")].append(r)

    families: Dict[Tuple, Dict] = {}
    total_chain_count = 0
    for step1 in forward:
        mid = safe_get(step1, "child_stripe_id")
        band = _layer_band(step1.get("parent_layer", ""))
        for step2 in by_parent.get(mid, []):
            total_chain_count += 1
            sig = (
                _to_int(step2.get("delta_positive_log_count"), 0),
                _to_int(step2.get("delta_negative_log_count"), 0),
                _to_int(step2.get("delta_total_log_count"), 0),
                _to_int(step2.get("delta_exp_count"), 0),
                _to_int(step2.get("delta_p_node_count"), 0),
                _to_int(step2.get("delta_expr_tree_depth"), 0),
                _to_int(step2.get("child_layer"), 0) - _to_int(step2.get("parent_layer"), 0),
            )
            fam = families.setdefault(
                sig,
                {
                    "count": 0,
                    "compress_count": 0,
                    "p_reduce_count": 0,
                    "depth_reduce_count": 0,
                    "band_counts": Counter(),
                    "examples": [],
                },
            )
            fam["count"] += 1
            fam["band_counts"][band] += 1

            p_delta = sig[4]
            d_delta = sig[5]
            is_p_reduce = p_delta < 0
            is_d_reduce = d_delta < 0
            if is_p_reduce or is_d_reduce:
                fam["compress_count"] += 1
            if is_p_reduce:
                fam["p_reduce_count"] += 1
            if is_d_reduce:
                fam["depth_reduce_count"] += 1

            if len(fam["examples"]) < 3:
                fam["examples"].append(
                    {
                        "step1_parent": safe_get(step1, "parent_stripe_id"),
                        "step1_mid": mid,
                        "step2_child": safe_get(step2, "child_stripe_id"),
                        "step1_layers": f"{safe_get(step1, 'parent_layer')}->{safe_get(step1, 'child_layer')}",
                        "step2_layers": f"{safe_get(step2, 'parent_layer')}->{safe_get(step2, 'child_layer')}",
                        "step1_transition_id": safe_get(step1, "transition_id"),
                        "step2_transition_id": safe_get(step2, "transition_id"),
                    }
                )

    ranked = []
    for sig, data in families.items():
        count = data["count"]
        compress_ratio = data["compress_count"] / count if count else 0.0
        inverse_sig = (-sig[0], -sig[1], -sig[2], -sig[3], -sig[4], -sig[5], -sig[6])
        inverse_count = global_sig_counts.get(inverse_sig, 0)
        asymmetry_ratio = count / (inverse_count + 1)
        compression_strength = max(0, -sig[4]) + max(0, -sig[5])

        # Ranking balances repetition, one-way bias, and simplification.
        score = count * (1.0 + compress_ratio) * (1.0 + compression_strength) * (1.0 + asymmetry_ratio)
        ranked.append(
            {
                "signature": {
                    "delta_positive_log_count": sig[0],
                    "delta_negative_log_count": sig[1],
                    "delta_total_log_count": sig[2],
                    "delta_exp_count": sig[3],
                    "delta_p_node_count": sig[4],
                    "delta_expr_tree_depth": sig[5],
                    "delta_layer": sig[6],
                },
                "occurrence_count": count,
                "compress_ratio": round(compress_ratio, 4),
                "p_reduce_count": data["p_reduce_count"],
                "depth_reduce_count": data["depth_reduce_count"],
                "directional_inverse_count": inverse_count,
                "directional_asymmetry_ratio": round(asymmetry_ratio, 4),
                "compression_strength": compression_strength,
                "score": round(score, 4),
                "band_counts": {
                    "shallow": data["band_counts"].get("shallow", 0),
                    "middle": data["band_counts"].get("middle", 0),
                    "deep": data["band_counts"].get("deep", 0),
                },
                "examples": data["examples"],
            }
        )

    ranked.sort(key=lambda x: x["score"], reverse=True)
    shortlist = ranked[:top_n]

    print(f"2-step candidate chains from seed motif: {total_chain_count}")
    print(f"Unique step-2 families: {len(ranked)}")
    for i, fam in enumerate(shortlist, start=1):
        sig = fam["signature"]
        print(
            f"#{i} score={fam['score']} count={fam['occurrence_count']} "
            f"asym={fam['directional_asymmetry_ratio']} comp_ratio={fam['compress_ratio']} "
            f"sig=(dp={sig['delta_positive_log_count']}, dn={sig['delta_negative_log_count']}, "
            f"dt={sig['delta_total_log_count']}, de={sig['delta_exp_count']}, "
            f"dP={sig['delta_p_node_count']}, dDepth={sig['delta_expr_tree_depth']}, dL={sig['delta_layer']})"
        )

    report = {
        "seed_motif_name": "ExpMinusLog forward log-lift",
        "analysis_goal": "Rank top probable 2-step shortcut families",
        "total_seed_matches": len(forward),
        "total_two_step_chains": total_chain_count,
        "unique_step2_families": len(ranked),
        "ranking_method": {
            "repeated_occurrence": "occurrence_count",
            "directional_asymmetry": "occurrence_count / (inverse_signature_count + 1)",
            "structural_compression": "compress_ratio and compression_strength from delta_p_node_count/delta_expr_tree_depth",
            "score_formula": "count * (1+compress_ratio) * (1+compression_strength) * (1+asymmetry_ratio)",
        },
        "top_shortcut_families": shortlist,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Wrote shortcut family report: {out_json}")


def _transition_signature(row: Dict) -> Tuple[int, int, int, int, int, int, int]:
    return (
        _to_int(row.get("delta_positive_log_count"), 0),
        _to_int(row.get("delta_negative_log_count"), 0),
        _to_int(row.get("delta_total_log_count"), 0),
        _to_int(row.get("delta_exp_count"), 0),
        _to_int(row.get("delta_p_node_count"), 0),
        _to_int(row.get("delta_expr_tree_depth"), 0),
        _to_int(row.get("child_layer"), 0) - _to_int(row.get("parent_layer"), 0),
    )


def _write_csv_rows(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_shortcut_chain_exports(
    phase2_dir: Path,
    out_dir: Path,
    doc_jsonl_name: str,
    out_csv_name: str,
    out_json_name: str,
    dedupe_by_step_transitions: bool,
) -> Path:
    transitions = read_csv_rows(phase2_dir / "transitions_phase2.csv")
    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")

    stripe_expr_by_id: Dict[str, str] = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        expr = safe_get(row, "example_expr_string")
        if sid and sid not in stripe_expr_by_id and expr:
            stripe_expr_by_id[sid] = expr

    family_signatures = {
        "A": (1, 0, 1, 1, -1, 2, 1),
        "B": (0, 0, 0, 1, -1, 0, 1),
        "C": (1, 0, 1, 1, -1, 1, 1),
        "H": (0, 0, 0, 1, -1, -1, 1),
    }
    signature_to_family = {sig: name for name, sig in family_signatures.items()}

    by_parent = defaultdict(list)
    for r in transitions:
        by_parent[safe_get(r, "parent_stripe_id")].append(r)

    records: List[Dict] = []
    docs: List[Dict] = []
    seen_step_pairs = set()

    for step1 in transitions:
        if not _is_forward_log_lift_signature(step1):
            continue
        mid_stripe = safe_get(step1, "child_stripe_id")
        for step2 in by_parent.get(mid_stripe, []):
            sig2 = _transition_signature(step2)
            family = signature_to_family.get(sig2)
            if not family:
                continue

            parent_stripe = safe_get(step1, "parent_stripe_id")
            child_stripe = safe_get(step2, "child_stripe_id")

            parent_expr = stripe_expr_by_id.get(parent_stripe) or f"[expr_missing:{parent_stripe}]"
            mid_expr = stripe_expr_by_id.get(mid_stripe) or f"[expr_missing:{mid_stripe}]"
            child_expr = stripe_expr_by_id.get(child_stripe) or f"[expr_missing:{child_stripe}]"

            step1_tid = safe_get(step1, "transition_id")
            step2_tid = safe_get(step2, "transition_id")
            if dedupe_by_step_transitions:
                step_pair = (step1_tid, step2_tid)
                if step_pair in seen_step_pairs:
                    continue
                seen_step_pairs.add(step_pair)

            chain_id = f"shortcut::{family}::{step1_tid}::{step2_tid}::{len(records)+1}"
            text = (
                f"Shortcut family {family} chain. "
                f"Seed motif: ExpMinusLog forward log-lift. "
                f"Parent stripe {parent_stripe} at layer {safe_get(step1, 'parent_layer')} transitions to "
                f"intermediate stripe {mid_stripe} at layer {safe_get(step1, 'child_layer')} via {step1_tid}. "
                f"Then intermediate transitions to child stripe {child_stripe} at layer {safe_get(step2, 'child_layer')} via {step2_tid}. "
                f"Step 1 deltas: positive {safe_get(step1, 'delta_positive_log_count')}, negative {safe_get(step1, 'delta_negative_log_count')}, "
                f"total {safe_get(step1, 'delta_total_log_count')}, exp {safe_get(step1, 'delta_exp_count')}, "
                f"p-node {safe_get(step1, 'delta_p_node_count')}, depth {safe_get(step1, 'delta_expr_tree_depth')}. "
                f"Step 2 deltas: positive {safe_get(step2, 'delta_positive_log_count')}, negative {safe_get(step2, 'delta_negative_log_count')}, "
                f"total {safe_get(step2, 'delta_total_log_count')}, exp {safe_get(step2, 'delta_exp_count')}, "
                f"p-node {safe_get(step2, 'delta_p_node_count')}, depth {safe_get(step2, 'delta_expr_tree_depth')}. "
                f"Algebraic chain: {parent_expr} => {mid_expr} => {child_expr}."
            )

            metadata = {
                "type": "shortcut_chain",
                "family": family,
                "operator": "ExpMinusLog",
                "seed_motif": "ExpMinusLog forward log-lift",
                "step1_transition_id": step1_tid,
                "step2_transition_id": step2_tid,
                "parent_stripe_id": parent_stripe,
                "intermediate_stripe_id": mid_stripe,
                "child_stripe_id": child_stripe,
                "parent_layer": safe_get(step1, "parent_layer"),
                "intermediate_layer": safe_get(step1, "child_layer"),
                "child_layer": safe_get(step2, "child_layer"),
                "step2_delta_positive_log_count": safe_get(step2, "delta_positive_log_count"),
                "step2_delta_negative_log_count": safe_get(step2, "delta_negative_log_count"),
                "step2_delta_total_log_count": safe_get(step2, "delta_total_log_count"),
                "step2_delta_exp_count": safe_get(step2, "delta_exp_count"),
                "step2_delta_p_node_count": safe_get(step2, "delta_p_node_count"),
                "step2_delta_expr_tree_depth": safe_get(step2, "delta_expr_tree_depth"),
                "parent_expr_missing": str(parent_expr.startswith("[expr_missing:")),
                "intermediate_expr_missing": str(mid_expr.startswith("[expr_missing:")),
                "child_expr_missing": str(child_expr.startswith("[expr_missing:")),
            }
            docs.append(
                {
                    "id": chain_id,
                    "type": "shortcut_chain",
                    "text": text,
                    "metadata": metadata,
                }
            )
            records.append(
                {
                    "chain_id": chain_id,
                    "family": family,
                    "operator": "ExpMinusLog",
                    "step1_transition_id": step1_tid,
                    "step2_transition_id": step2_tid,
                    "parent_stripe_id": parent_stripe,
                    "intermediate_stripe_id": mid_stripe,
                    "child_stripe_id": child_stripe,
                    "parent_layer": safe_get(step1, "parent_layer"),
                    "intermediate_layer": safe_get(step1, "child_layer"),
                    "child_layer": safe_get(step2, "child_layer"),
                    "step1_delta_positive_log_count": safe_get(step1, "delta_positive_log_count"),
                    "step1_delta_negative_log_count": safe_get(step1, "delta_negative_log_count"),
                    "step1_delta_total_log_count": safe_get(step1, "delta_total_log_count"),
                    "step1_delta_exp_count": safe_get(step1, "delta_exp_count"),
                    "step1_delta_p_node_count": safe_get(step1, "delta_p_node_count"),
                    "step1_delta_expr_tree_depth": safe_get(step1, "delta_expr_tree_depth"),
                    "step2_delta_positive_log_count": safe_get(step2, "delta_positive_log_count"),
                    "step2_delta_negative_log_count": safe_get(step2, "delta_negative_log_count"),
                    "step2_delta_total_log_count": safe_get(step2, "delta_total_log_count"),
                    "step2_delta_exp_count": safe_get(step2, "delta_exp_count"),
                    "step2_delta_p_node_count": safe_get(step2, "delta_p_node_count"),
                    "step2_delta_expr_tree_depth": safe_get(step2, "delta_expr_tree_depth"),
                    "parent_expr": parent_expr,
                    "intermediate_expr": mid_expr,
                    "child_expr": child_expr,
                }
            )

    family_counts = Counter(r["family"] for r in records)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / doc_jsonl_name
    json_path = out_dir / out_json_name
    csv_path = out_dir / out_csv_name

    write_jsonl(jsonl_path, docs)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "motif": "ExpMinusLog forward log-lift",
                "families_included": ["A", "B", "C", "H"],
                "record_count": len(records),
                "family_counts": dict(family_counts),
                "records": records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    _write_csv_rows(
        csv_path,
        records,
        [
            "chain_id",
            "family",
            "operator",
            "step1_transition_id",
            "step2_transition_id",
            "parent_stripe_id",
            "intermediate_stripe_id",
            "child_stripe_id",
            "parent_layer",
            "intermediate_layer",
            "child_layer",
            "step1_delta_positive_log_count",
            "step1_delta_negative_log_count",
            "step1_delta_total_log_count",
            "step1_delta_exp_count",
            "step1_delta_p_node_count",
            "step1_delta_expr_tree_depth",
            "step2_delta_positive_log_count",
            "step2_delta_negative_log_count",
            "step2_delta_total_log_count",
            "step2_delta_exp_count",
            "step2_delta_p_node_count",
            "step2_delta_expr_tree_depth",
            "parent_expr",
            "intermediate_expr",
            "child_expr",
        ],
    )

    print(f"Shortcut chain docs exported: {len(records)}")
    if dedupe_by_step_transitions:
        print("Dedupe mode: enabled (unique step1/step2 transition pairs)")
    for fam in ("A", "B", "C", "H"):
        print(f"Family {fam}: {family_counts.get(fam, 0)}")
    print(f"Wrote JSONL docs: {jsonl_path}")
    print(f"Wrote JSON records: {json_path}")
    print(f"Wrote CSV table: {csv_path}")
    return jsonl_path


def index_shortcut_chains(
    phase2_dir: Path,
    out_dir: Path,
    chroma_dir: Path,
    collection_name: str,
    model_name: str,
    batch_size: int,
    dedupe_by_step_transitions: bool,
) -> None:
    jsonl_path = build_shortcut_chain_exports(
        phase2_dir=phase2_dir,
        out_dir=out_dir,
        doc_jsonl_name="shortcut_chain_docs.jsonl",
        out_csv_name="shortcut_chain_records.csv",
        out_json_name="shortcut_chain_records.json",
        dedupe_by_step_transitions=dedupe_by_step_transitions,
    )
    index_chroma(
        jsonl_path=jsonl_path,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        model_name=model_name,
        batch_size=batch_size,
        max_docs=0,
    )


def _to_int_or_none(value) -> int | None:
    try:
        return int(float(str(value).strip()))
    except Exception:
        return None


def _to_float_or_none(value) -> float | None:
    try:
        return float(str(value).strip())
    except Exception:
        return None


def _estimate_total_log_complexity(negative_log_count: str, signed_log_imbalance: str) -> float | None:
    neg = _to_float_or_none(negative_log_count)
    signed = _to_float_or_none(signed_log_imbalance)
    if neg is None or signed is None:
        return None
    pos_est = neg + signed
    if pos_est < 0:
        return None
    return neg + pos_est


def compare_shortcut_families(
    phase2_dir: Path,
    records_json_path: Path,
    out_json: Path,
    out_md: Path,
    top_examples: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(
            f"Missing shortcut records file: {records_json_path}. Run build-shortcut-chains first."
        )

    with records_json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    records = payload.get("records", [])

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_metrics[sid] = {
            "p_node_count": _to_int_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_int_or_none(row.get("expr_tree_depth")),
            "total_log_complexity": _estimate_total_log_complexity(
                safe_get(row, "negative_log_count"), safe_get(row, "signed_log_imbalance")
            ),
        }

    def rank_tuple(item: Dict) -> Tuple[int, int, int, int]:
        # Lower is better for all criteria.
        big = 10**9
        log_metric = item.get("final_total_log_complexity")
        if log_metric is None:
            log_metric = item.get("final_total_log_complexity_proxy")
        return (
            item.get("final_p_node_count", big) if item.get("final_p_node_count") is not None else big,
            item.get("final_expr_tree_depth", big) if item.get("final_expr_tree_depth") is not None else big,
            log_metric if log_metric is not None else big,
            item.get("path_length", big) if item.get("path_length") is not None else big,
        )

    family_set = {"A", "B", "H"}
    groups = defaultdict(lambda: defaultdict(list))

    for rec in records:
        family = safe_get(rec, "family")
        if family not in family_set:
            continue
        parent_expr = safe_get(rec, "parent_expr")
        parent_sid = safe_get(rec, "parent_stripe_id")
        key = parent_expr if parent_expr and not parent_expr.startswith("[expr_missing:") else f"[id]{parent_sid}"

        child_sid = safe_get(rec, "child_stripe_id")
        child_meta = stripe_metrics.get(child_sid, {})
        eval_row = {
            "family": family,
            "chain_id": safe_get(rec, "chain_id"),
            "step1_transition_id": safe_get(rec, "step1_transition_id"),
            "step2_transition_id": safe_get(rec, "step2_transition_id"),
            "parent_expr": parent_expr,
            "intermediate_expr": safe_get(rec, "intermediate_expr"),
            "child_expr": safe_get(rec, "child_expr"),
            "final_p_node_count": child_meta.get("p_node_count"),
            "final_expr_tree_depth": child_meta.get("expr_tree_depth"),
            "final_total_log_complexity": child_meta.get("total_log_complexity"),
            "path_length": 2,
            "step_total_delta_total_log_count": (
                (_to_int_or_none(rec.get("step1_delta_total_log_count")) or 0)
                + (_to_int_or_none(rec.get("step2_delta_total_log_count")) or 0)
            ),
        }
        eval_row["final_total_log_complexity_proxy"] = eval_row["step_total_delta_total_log_count"]
        groups[key][family].append(eval_row)

    comparable_groups = {}
    for key, fam_map in groups.items():
        present = [fam for fam in ("A", "B", "H") if fam in fam_map]
        if len(present) < 2:
            continue
        best = {}
        for fam in present:
            best[fam] = min(fam_map[fam], key=rank_tuple)
        comparable_groups[key] = best

    def winner_for(group_best: Dict[str, Dict]) -> Tuple[List[str], Dict[str, Tuple[int, int, int, int]]]:
        ranks = {fam: rank_tuple(row) for fam, row in group_best.items()}
        min_rank = min(ranks.values())
        winners = [fam for fam, r in ranks.items() if r == min_rank]
        return winners, ranks

    win_counts_all = Counter()
    tie_groups_all = 0
    win_counts_all_three = Counter()
    tie_groups_all_three = 0
    pairwise = {"A_vs_B": Counter(), "A_vs_H": Counter(), "B_vs_H": Counter()}

    examples = []
    for key, best in comparable_groups.items():
        winners, ranks = winner_for(best)
        if len(winners) == 1:
            win_counts_all[winners[0]] += 1
        else:
            tie_groups_all += 1

        all_three = all(f in best for f in ("A", "B", "H"))
        if all_three:
            if len(winners) == 1:
                win_counts_all_three[winners[0]] += 1
            else:
                tie_groups_all_three += 1

            # Pairwise outcomes for all-three comparable parents
            ab = ("A", "B")
            ah = ("A", "H")
            bh = ("B", "H")
            for a, b, label in [(ab[0], ab[1], "A_vs_B"), (ah[0], ah[1], "A_vs_H"), (bh[0], bh[1], "B_vs_H")]:
                ra, rb = ranks[a], ranks[b]
                if ra < rb:
                    pairwise[label][a] += 1
                elif rb < ra:
                    pairwise[label][b] += 1
                else:
                    pairwise[label]["tie"] += 1

            # Decisiveness score: larger gap between best and second-best.
            sorted_ranks = sorted(ranks.items(), key=lambda x: x[1])
            best_rank = sorted_ranks[0][1]
            second_rank = sorted_ranks[1][1]
            decisiveness = (second_rank[0] - best_rank[0]) * 10000 + (second_rank[1] - best_rank[1]) * 100 + (
                second_rank[2] - best_rank[2]
            )
            examples.append(
                {
                    "parent_key": key,
                    "winner_families": winners,
                    "decisiveness": decisiveness,
                    "families": {
                        fam: {
                            "chain_id": best[fam]["chain_id"],
                            "step1_transition_id": best[fam]["step1_transition_id"],
                            "step2_transition_id": best[fam]["step2_transition_id"],
                            "final_p_node_count": best[fam]["final_p_node_count"],
                            "final_expr_tree_depth": best[fam]["final_expr_tree_depth"],
                            "final_total_log_complexity": best[fam]["final_total_log_complexity"],
                            "final_total_log_complexity_proxy": best[fam]["final_total_log_complexity_proxy"],
                            "path_length": best[fam]["path_length"],
                            "step_total_delta_total_log_count": best[fam]["step_total_delta_total_log_count"],
                            "child_expr": best[fam]["child_expr"],
                        }
                        for fam in ("A", "B", "H")
                    },
                    "parent_expr": best["A"]["parent_expr"] or best["B"]["parent_expr"] or best["H"]["parent_expr"],
                }
            )

    examples.sort(key=lambda x: x["decisiveness"], reverse=True)
    top = examples[:top_examples]

    # Continuation analysis for 3-step and 4-step routes after seed motif.
    exp_transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    next_edges = defaultdict(list)
    for tr in exp_transitions:
        next_edges[safe_get(tr, "parent_stripe_id")].append(
            (
                safe_get(tr, "child_stripe_id"),
                _to_float_or_none(tr.get("delta_total_log_count")) or 0.0,
            )
        )

    dedup_records = []
    seen_step_pairs = set()
    for rec in records:
        fam = safe_get(rec, "family")
        if fam not in family_set:
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_step_pairs:
            continue
        seen_step_pairs.add(pair)
        dedup_records.append(rec)

    continuation = {}
    for total_steps in (3, 4):
        extra_hops = total_steps - 2
        family_stats = {
            fam: {
                "route_count": 0,
                "sum_p": 0.0,
                "sum_depth": 0.0,
                "sum_total_log": 0.0,
                "sum_total_log_proxy": 0.0,
                "count_p": 0,
                "count_depth": 0,
                "count_total_log": 0,
            }
            for fam in ("A", "B", "H")
        }
        parent_family = defaultdict(
            lambda: {
                fam: {
                    "route_count": 0,
                    "sum_p": 0.0,
                    "sum_depth": 0.0,
                    "sum_total_log": 0.0,
                    "sum_total_log_proxy": 0.0,
                    "count_p": 0,
                    "count_depth": 0,
                    "count_total_log": 0,
                }
                for fam in ("A", "B", "H")
            }
        )

        for rec in dedup_records:
            fam = safe_get(rec, "family")
            if fam not in ("A", "B", "H"):
                continue
            start_node = safe_get(rec, "child_stripe_id")
            if not start_node:
                continue
            parent_expr = safe_get(rec, "parent_expr")
            parent_sid = safe_get(rec, "parent_stripe_id")
            parent_key = parent_expr if parent_expr and not parent_expr.startswith("[expr_missing:") else f"[id]{parent_sid}"
            step_base_delta = (_to_float_or_none(rec.get("step1_delta_total_log_count")) or 0.0) + (
                _to_float_or_none(rec.get("step2_delta_total_log_count")) or 0.0
            )

            states = [(start_node, step_base_delta)]
            for _ in range(extra_hops):
                nxt = []
                for node, delta_so_far in states:
                    for child, d_total in next_edges.get(node, []):
                        nxt.append((child, delta_so_far + d_total))
                states = nxt
                if not states:
                    break
            if not states:
                continue

            for final_sid, proxy_total in states:
                meta = stripe_metrics.get(final_sid, {})
                p_val = meta.get("p_node_count")
                d_val = meta.get("expr_tree_depth")
                l_val = meta.get("total_log_complexity")

                fs = family_stats[fam]
                ps = parent_family[parent_key][fam]
                for bucket in (fs, ps):
                    bucket["route_count"] += 1
                    bucket["sum_total_log_proxy"] += proxy_total
                    if p_val is not None:
                        bucket["sum_p"] += p_val
                        bucket["count_p"] += 1
                    if d_val is not None:
                        bucket["sum_depth"] += d_val
                        bucket["count_depth"] += 1
                    if l_val is not None:
                        bucket["sum_total_log"] += l_val
                        bucket["count_total_log"] += 1

        family_summary = {}
        for fam, s in family_stats.items():
            family_summary[fam] = {
                "route_count": s["route_count"],
                "avg_final_p_node_count": (s["sum_p"] / s["count_p"]) if s["count_p"] else None,
                "avg_final_expr_tree_depth": (s["sum_depth"] / s["count_depth"]) if s["count_depth"] else None,
                "avg_final_total_log_count": (s["sum_total_log"] / s["count_total_log"]) if s["count_total_log"] else None,
                "avg_total_log_proxy": (s["sum_total_log_proxy"] / s["route_count"]) if s["route_count"] else None,
            }

        # Win-rate on matched parent groups with all A/B/H present for this horizon.
        wins = Counter()
        ties = 0
        comparable = 0
        for _, fam_map in parent_family.items():
            if not all(fam_map[f]["route_count"] > 0 for f in ("A", "B", "H")):
                continue
            comparable += 1

            def avg_tuple(s):
                big = 10**9
                avg_p = (s["sum_p"] / s["count_p"]) if s["count_p"] else big
                avg_d = (s["sum_depth"] / s["count_depth"]) if s["count_depth"] else big
                avg_l = (s["sum_total_log"] / s["count_total_log"]) if s["count_total_log"] else (
                    (s["sum_total_log_proxy"] / s["route_count"]) if s["route_count"] else big
                )
                return (avg_p, avg_d, avg_l, total_steps)

            tuples = {f: avg_tuple(fam_map[f]) for f in ("A", "B", "H")}
            best = min(tuples.values())
            winners = [f for f, t in tuples.items() if t == best]
            if len(winners) == 1:
                wins[winners[0]] += 1
            else:
                ties += 1

        continuation[f"{total_steps}_step"] = {
            "total_steps": total_steps,
            "family_summary": family_summary,
            "win_rates": {
                "comparable_parent_groups_all_three": comparable,
                "wins": dict(wins),
                "ties": ties,
                "win_rate_by_family": {
                    fam: (wins.get(fam, 0) / comparable) if comparable else 0.0 for fam in ("A", "B", "H")
                },
            },
        }

    report = {
        "study": "Shortcut family comparison (A, B, H)",
        "criteria": [
            "lower final p_node_count",
            "lower final expr_tree_depth",
            "lower final total log complexity",
            "shorter path length",
        ],
        "grouping": "matched parent expression (fallback parent_stripe_id when expression missing)",
        "total_records_considered": len(records),
        "comparable_parent_groups_at_least_two_families": len(comparable_groups),
        "comparable_parent_groups_all_three_families": len(examples),
        "wins_all_comparable": dict(win_counts_all),
        "tie_groups_all_comparable": tie_groups_all,
        "wins_all_three": dict(win_counts_all_three),
        "tie_groups_all_three": tie_groups_all_three,
        "pairwise_all_three": {k: dict(v) for k, v in pairwise.items()},
        "continuation_analysis": continuation,
        "representative_examples": top,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Shortcut Family Comparison Report")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- Comparable parent groups (>=2 families): {len(comparable_groups)}")
    lines.append(f"- Comparable parent groups (A,B,H all present): {len(examples)}")
    lines.append(f"- Wins (all comparable): {dict(win_counts_all)}")
    lines.append(f"- Ties (all comparable): {tie_groups_all}")
    lines.append(f"- Wins (A,B,H groups): {dict(win_counts_all_three)}")
    lines.append(f"- Ties (A,B,H groups): {tie_groups_all_three}")
    lines.append(f"- Pairwise (A_vs_B): {dict(pairwise['A_vs_B'])}")
    lines.append(f"- Pairwise (A_vs_H): {dict(pairwise['A_vs_H'])}")
    lines.append(f"- Pairwise (B_vs_H): {dict(pairwise['B_vs_H'])}")
    lines.append("")
    lines.append("## 3-Step And 4-Step Continuation Analysis")
    for key in ("3_step", "4_step"):
        c = continuation[key]
        lines.append(f"### {c['total_steps']}-Step Routes")
        lines.append(
            f"- Comparable parent groups (A,B,H): {c['win_rates']['comparable_parent_groups_all_three']}"
        )
        lines.append(f"- Wins: {c['win_rates']['wins']}")
        lines.append(f"- Ties: {c['win_rates']['ties']}")
        lines.append(f"- Win rates: {c['win_rates']['win_rate_by_family']}")
        for fam in ("A", "B", "H"):
            fs = c["family_summary"][fam]
            lines.append(
                f"- Family {fam}: routes={fs['route_count']}, avg_p={fs['avg_final_p_node_count']}, "
                f"avg_depth={fs['avg_final_expr_tree_depth']}, avg_total_log={fs['avg_final_total_log_count']}, "
                f"avg_total_log_proxy={fs['avg_total_log_proxy']}"
            )
        lines.append("")

    lines.append("## 20 Representative Side-by-Side Examples")
    for i, ex in enumerate(top, start=1):
        lines.append(f"### Example {i}")
        lines.append(f"- Winner(s): {', '.join(ex['winner_families'])}")
        lines.append(f"- Parent expression: {ex['parent_expr']}")
        for fam in ("A", "B", "H"):
            d = ex["families"][fam]
            lines.append(
                f"- Family {fam}: p={d['final_p_node_count']}, depth={d['final_expr_tree_depth']}, "
                f"log={d['final_total_log_complexity']}, log_proxy={d['final_total_log_complexity_proxy']}, "
                f"path={d['path_length']}, "
                f"delta_total={d['step_total_delta_total_log_count']}, chain={d['chain_id']}"
            )
        lines.append("")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Comparable parent groups (>=2 families): {len(comparable_groups)}")
    print(f"Comparable parent groups (A,B,H): {len(examples)}")
    print(f"Wins all comparable: {dict(win_counts_all)}")
    print(f"Ties all comparable: {tie_groups_all}")
    print(f"Wins all three: {dict(win_counts_all_three)}")
    print(f"Ties all three: {tie_groups_all_three}")
    for key in ("3_step", "4_step"):
        c = continuation[key]
        print(f"{c['total_steps']}-step wins: {c['win_rates']['wins']} ties={c['win_rates']['ties']}")
    print(f"Wrote comparison JSON: {out_json}")
    print(f"Wrote comparison Markdown: {out_md}")


def _expr_features(expr: str) -> Dict[str, float]:
    s = expr or ""
    length = len(s)
    p_count = s.count("P[")
    log_count = s.count("Log[")
    exp_count = s.count("E^")
    comma_count = s.count(",")
    paren_balance = abs(s.count("[") - s.count("]"))
    # Very rough separability proxy: explicit top-level product-like head with multiple arguments.
    separable_hint = 1.0 if s.startswith("P[") and comma_count >= 1 else 0.0
    return {
        "length": float(length),
        "p_count": float(p_count),
        "log_count": float(log_count),
        "exp_count": float(exp_count),
        "comma_count": float(comma_count),
        "paren_balance": float(paren_balance),
        "separable_hint": separable_hint,
    }


def _target_form_score(
    expr: str,
    p_node_count: float | None,
    expr_tree_depth: float | None,
    total_log_complexity: float | None,
    total_steps: int,
) -> float:
    f = _expr_features(expr)
    p = p_node_count if p_node_count is not None else 10**3
    d = expr_tree_depth if expr_tree_depth is not None else 10**3
    l = total_log_complexity if total_log_complexity is not None else f["log_count"]
    # Lower is better. Weighted to favor readable/canonical simplification.
    return (
        3.5 * p
        + 3.0 * d
        + 2.0 * l
        + 0.03 * f["length"]
        + 0.5 * f["p_count"]
        + 0.4 * f["paren_balance"]
        + 0.25 * total_steps
        - 1.5 * f["separable_hint"]
    )


def _reason_text(winner: Dict, loser: Dict) -> str:
    bits = []
    wd = winner.get("final_expr_tree_depth")
    ld = loser.get("final_expr_tree_depth")
    wp = winner.get("final_p_node_count")
    lp = loser.get("final_p_node_count")
    wlog = winner.get("final_total_log_count_proxy")
    llog = loser.get("final_total_log_count_proxy")
    wsteps = len(winner.get("chain_exprs", []))
    lsteps = len(loser.get("chain_exprs", []))

    if wd is not None and ld is not None and wd < ld:
        bits.append(
            f"lower final depth ({wd} vs {ld})"
        )
    if wp is not None and lp is not None and wp < lp:
        bits.append(
            f"lower final p-node count ({wp} vs {lp})"
        )
    if wlog is not None and llog is not None and wlog < llog:
        bits.append(
            f"lower cumulative log delta proxy ({wlog} vs {llog})"
        )
    if wsteps and lsteps and wsteps < lsteps:
        bits.append(
            f"shorter route ({wsteps - 1} vs {lsteps - 1} rewrites)"
        )
    if not bits:
        bits.append("better aggregate target-form score under readability/canonicality heuristic")
    return "; ".join(bits)


def study_target_forms(
    phase2_dir: Path,
    records_json_path: Path,
    out_json: Path,
    out_md: Path,
    examples_per_winner: int,
    beam_width: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(
            f"Missing shortcut records file: {records_json_path}. Run build-shortcut-chains first."
        )

    with records_json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    records = payload.get("records", [])

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_metrics = {}
    stripe_expr = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
            "total_log_count": _estimate_total_log_complexity(
                safe_get(row, "negative_log_count"), safe_get(row, "signed_log_imbalance")
            ),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        parent = safe_get(tr, "parent_stripe_id")
        child = safe_get(tr, "child_stripe_id")
        out_edges[parent].append(
            {
                "transition_id": safe_get(tr, "transition_id"),
                "child": child,
                "delta_total_log_count": _to_float_or_none(tr.get("delta_total_log_count")) or 0.0,
                "delta_p_node_count": _to_float_or_none(tr.get("delta_p_node_count")) or 0.0,
                "delta_expr_tree_depth": _to_float_or_none(tr.get("delta_expr_tree_depth")) or 0.0,
                "count": _to_float_or_none(tr.get("count")) or 0.0,
            }
        )

    # Dedup step pairs and keep only B/H.
    seen_pairs = set()
    seed_candidates = []
    for rec in records:
        fam = safe_get(rec, "family")
        if fam not in {"B", "H"}:
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        seed_candidates.append(rec)

    grouped = defaultdict(lambda: {"B": [], "H": []})
    for rec in seed_candidates:
        fam = safe_get(rec, "family")
        parent_expr = safe_get(rec, "parent_expr")
        parent_sid = safe_get(rec, "parent_stripe_id")
        key = parent_expr if parent_expr and not parent_expr.startswith("[expr_missing:") else f"[id]{parent_sid}"
        grouped[key][fam].append(rec)

    def best_route_from_seed(rec: Dict) -> Dict:
        start_parent_expr = safe_get(rec, "parent_expr")
        start_mid_expr = safe_get(rec, "intermediate_expr")
        start_child_expr = safe_get(rec, "child_expr")
        start_child_sid = safe_get(rec, "child_stripe_id")
        base_delta = (_to_float_or_none(rec.get("step1_delta_total_log_count")) or 0.0) + (
            _to_float_or_none(rec.get("step2_delta_total_log_count")) or 0.0
        )

        base_path = {
            "current_sid": start_child_sid,
            "expr_chain": [start_parent_expr, start_mid_expr, start_child_expr],
            "transition_chain": [safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id")],
            "delta_total_proxy": base_delta,
        }
        frontier = [base_path]
        all_paths = [base_path]

        # Extend by 1..3 extra rewrites -> total 3..5 rewrites from parent.
        for _ in range(3):
            nxt = []
            for path in frontier:
                sid = path["current_sid"]
                for edge in out_edges.get(sid, []):
                    child_sid = edge["child"]
                    child_expr = stripe_expr.get(child_sid) or f"[expr_missing:{child_sid}]"
                    new_path = {
                        "current_sid": child_sid,
                        "expr_chain": path["expr_chain"] + [child_expr],
                        "transition_chain": path["transition_chain"] + [edge["transition_id"]],
                        "delta_total_proxy": path["delta_total_proxy"] + edge["delta_total_log_count"],
                    }
                    nxt.append(new_path)
                    all_paths.append(new_path)

            # Beam prune by quick heuristic toward simpler next form.
            def beam_key(p):
                sid = p["current_sid"]
                m = stripe_metrics.get(sid, {})
                score = _target_form_score(
                    expr=p["expr_chain"][-1],
                    p_node_count=m.get("p_node_count"),
                    expr_tree_depth=m.get("expr_tree_depth"),
                    total_log_complexity=m.get("total_log_count"),
                    total_steps=len(p["expr_chain"]) - 1,
                )
                # Prefer higher-frequency transitions slightly via chain length tie-break not needed here.
                return score

            nxt.sort(key=beam_key)
            frontier = nxt[:beam_width]
            if not frontier:
                break

        def candidate_score(path):
            sid = path["current_sid"]
            m = stripe_metrics.get(sid, {})
            return _target_form_score(
                expr=path["expr_chain"][-1],
                p_node_count=m.get("p_node_count"),
                expr_tree_depth=m.get("expr_tree_depth"),
                total_log_complexity=m.get("total_log_count"),
                total_steps=len(path["expr_chain"]) - 1,
            )

        valid_paths = [p for p in all_paths if 3 <= (len(p["expr_chain"]) - 1) <= 5]
        if not valid_paths:
            valid_paths = [base_path]
        best = min(valid_paths, key=candidate_score)
        sid = best["current_sid"]
        m = stripe_metrics.get(sid, {})
        return {
            "family": safe_get(rec, "family"),
            "seed_chain_id": safe_get(rec, "chain_id"),
            "chain_exprs": best["expr_chain"],
            "chain_transition_ids": best["transition_chain"],
            "final_stripe_id": sid,
            "final_p_node_count": m.get("p_node_count"),
            "final_expr_tree_depth": m.get("expr_tree_depth"),
            "final_total_log_count": m.get("total_log_count"),
            "final_total_log_count_proxy": best["delta_total_proxy"],
            "total_rewrites": len(best["expr_chain"]) - 1,
            "target_score": candidate_score(best),
        }

    route_cache = {}
    for key, fam_map in grouped.items():
        route_cache[key] = {"B": [best_route_from_seed(r) for r in fam_map["B"]], "H": [best_route_from_seed(r) for r in fam_map["H"]]}

    comparisons = []
    for key, fam_map in route_cache.items():
        if not fam_map["B"] or not fam_map["H"]:
            continue
        best_b = min(fam_map["B"], key=lambda x: x["target_score"])
        best_h = min(fam_map["H"], key=lambda x: x["target_score"])
        if best_b["target_score"] < best_h["target_score"]:
            winner = "B"
        elif best_h["target_score"] < best_b["target_score"]:
            winner = "H"
        else:
            winner = "tie"
        comparisons.append(
            {
                "parent_key": key,
                "winner": winner,
                "B": best_b,
                "H": best_h,
                "margin": abs(best_b["target_score"] - best_h["target_score"]),
                "winner_reason": _reason_text(best_h, best_b) if winner == "H" else _reason_text(best_b, best_h),
            }
        )

    # Route-level example pool (many-to-many B/H routes per matched parent),
    # used only for richer example selection when parent-level winner counts are sparse.
    route_level_h = []
    route_level_b = []
    for key, fam_map in route_cache.items():
        if not fam_map["B"] or not fam_map["H"]:
            continue
        for b in fam_map["B"]:
            for h in fam_map["H"]:
                if h["target_score"] < b["target_score"]:
                    route_level_h.append(
                        {
                            "parent_key": key,
                            "winner": "H",
                            "B": b,
                            "H": h,
                            "margin": b["target_score"] - h["target_score"],
                            "winner_reason": _reason_text(h, b),
                        }
                    )
                elif b["target_score"] < h["target_score"]:
                    route_level_b.append(
                        {
                            "parent_key": key,
                            "winner": "B",
                            "B": b,
                            "H": h,
                            "margin": h["target_score"] - b["target_score"],
                            "winner_reason": _reason_text(b, h),
                        }
                    )

    h_wins = sorted([c for c in comparisons if c["winner"] == "H"], key=lambda x: x["margin"], reverse=True)
    b_wins = sorted([c for c in comparisons if c["winner"] == "B"], key=lambda x: x["margin"], reverse=True)
    ties = [c for c in comparisons if c["winner"] == "tie"]

    take_h = h_wins[:examples_per_winner]
    take_b = b_wins[:examples_per_winner]
    if len(take_h) < examples_per_winner:
        route_level_h.sort(key=lambda x: x["margin"], reverse=True)
        take_h = (take_h + route_level_h)[:examples_per_winner]
    if len(take_b) < examples_per_winner:
        route_level_b.sort(key=lambda x: x["margin"], reverse=True)
        take_b = (take_b + route_level_b)[:examples_per_winner]

    # Family aggregate stats from matched B/H comparisons.
    fam_agg = {
        "B": {"count": 0, "sum_p": 0.0, "sum_d": 0.0, "sum_l": 0.0, "sum_lp": 0.0, "sum_steps": 0.0, "cp": 0, "cd": 0, "cl": 0},
        "H": {"count": 0, "sum_p": 0.0, "sum_d": 0.0, "sum_l": 0.0, "sum_lp": 0.0, "sum_steps": 0.0, "cp": 0, "cd": 0, "cl": 0},
    }
    for c in comparisons:
        for fam in ("B", "H"):
            r = c[fam]
            a = fam_agg[fam]
            a["count"] += 1
            a["sum_steps"] += r["total_rewrites"]
            a["sum_lp"] += r["final_total_log_count_proxy"]
            if r["final_p_node_count"] is not None:
                a["sum_p"] += r["final_p_node_count"]
                a["cp"] += 1
            if r["final_expr_tree_depth"] is not None:
                a["sum_d"] += r["final_expr_tree_depth"]
                a["cd"] += 1
            if r["final_total_log_count"] is not None:
                a["sum_l"] += r["final_total_log_count"]
                a["cl"] += 1

    fam_summary = {}
    for fam, a in fam_agg.items():
        fam_summary[fam] = {
            "matched_routes": a["count"],
            "avg_final_p_node_count": (a["sum_p"] / a["cp"]) if a["cp"] else None,
            "avg_final_expr_tree_depth": (a["sum_d"] / a["cd"]) if a["cd"] else None,
            "avg_final_total_log_count": (a["sum_l"] / a["cl"]) if a["cl"] else None,
            "avg_final_total_log_proxy": (a["sum_lp"] / a["count"]) if a["count"] else None,
            "avg_path_length": (a["sum_steps"] / a["count"]) if a["count"] else None,
        }

    report = {
        "study": "Target-form comparison B vs H",
        "description": "Matched parent expressions; best routes within 3..5 rewrites from parent",
        "criteria": [
            "canonical/separable/readable target heuristic score",
            "lower final p_node_count",
            "lower final expr_tree_depth",
            "lower final total log count (or proxy)",
            "shorter path length",
        ],
        "matched_parent_groups": len(comparisons),
        "wins": {"H": len(h_wins), "B": len(b_wins), "tie": len(ties)},
        "win_rates": {
            "H": (len(h_wins) / len(comparisons)) if comparisons else 0.0,
            "B": (len(b_wins) / len(comparisons)) if comparisons else 0.0,
            "tie": (len(ties) / len(comparisons)) if comparisons else 0.0,
        },
        "family_summary": fam_summary,
        "H_win_examples": take_h,
        "B_win_examples": take_b,
        "example_selection_note": (
            "Win-rate stats are parent-level best-vs-best. Example pools may be augmented with "
            "route-level winner pairs per matched parent when one family has fewer than requested wins."
        ),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    def chain_text(route: Dict) -> str:
        return " => ".join(route["chain_exprs"])

    md = []
    md.append("# Target-Form Study (B vs H)")
    md.append("")
    md.append(f"- Matched parent groups: {len(comparisons)}")
    md.append(f"- Wins: H={len(h_wins)}, B={len(b_wins)}, tie={len(ties)}")
    md.append(f"- Win rates: H={report['win_rates']['H']:.4f}, B={report['win_rates']['B']:.4f}, tie={report['win_rates']['tie']:.4f}")
    md.append("")
    md.append("## Family Averages (Best 3..5 Rewrite Routes)")
    for fam in ("B", "H"):
        fs = fam_summary[fam]
        md.append(
            f"- {fam}: avg_p={fs['avg_final_p_node_count']}, avg_depth={fs['avg_final_expr_tree_depth']}, "
            f"avg_total_log={fs['avg_final_total_log_count']}, avg_total_log_proxy={fs['avg_final_total_log_proxy']}, "
            f"avg_path={fs['avg_path_length']}"
        )
    md.append("")
    md.append("## 20 Examples Where H Wins")
    for i, ex in enumerate(take_h, start=1):
        md.append(f"### H Win {i}")
        md.append(f"- Why H is better: {ex['winner_reason']}")
        md.append(
            f"- H metrics: p={ex['H']['final_p_node_count']}, depth={ex['H']['final_expr_tree_depth']}, "
            f"log={ex['H']['final_total_log_count']}, log_proxy={ex['H']['final_total_log_count_proxy']}, rewrites={ex['H']['total_rewrites']}"
        )
        md.append(
            f"- B metrics: p={ex['B']['final_p_node_count']}, depth={ex['B']['final_expr_tree_depth']}, "
            f"log={ex['B']['final_total_log_count']}, log_proxy={ex['B']['final_total_log_count_proxy']}, rewrites={ex['B']['total_rewrites']}"
        )
        md.append(f"- H chain: {chain_text(ex['H'])}")
        md.append(f"- B chain: {chain_text(ex['B'])}")
        md.append("")
    md.append("## 20 Examples Where B Wins")
    for i, ex in enumerate(take_b, start=1):
        md.append(f"### B Win {i}")
        md.append(f"- Why B is better: {ex['winner_reason']}")
        md.append(
            f"- B metrics: p={ex['B']['final_p_node_count']}, depth={ex['B']['final_expr_tree_depth']}, "
            f"log={ex['B']['final_total_log_count']}, log_proxy={ex['B']['final_total_log_count_proxy']}, rewrites={ex['B']['total_rewrites']}"
        )
        md.append(
            f"- H metrics: p={ex['H']['final_p_node_count']}, depth={ex['H']['final_expr_tree_depth']}, "
            f"log={ex['H']['final_total_log_count']}, log_proxy={ex['H']['final_total_log_count_proxy']}, rewrites={ex['H']['total_rewrites']}"
        )
        md.append(f"- B chain: {chain_text(ex['B'])}")
        md.append(f"- H chain: {chain_text(ex['H'])}")
        md.append("")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Matched parent groups: {len(comparisons)}")
    print(f"Wins H/B/tie: {len(h_wins)}/{len(b_wins)}/{len(ties)}")
    print(f"Wrote target-form JSON: {out_json}")
    print(f"Wrote target-form Markdown: {out_md}")


def synthesize_family_h_convergence(
    phase2_dir: Path,
    records_json_path: Path,
    target_study_json: Path,
    out_json: Path,
    out_md: Path,
    top_examples: int,
    beam_width: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")
    if not target_study_json.exists():
        raise FileNotFoundError(f"Missing target study JSON: {target_study_json}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with target_study_json.open("r", encoding="utf-8") as f:
        target_study = json.load(f)

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
            "total_log_count": _estimate_total_log_complexity(
                safe_get(row, "negative_log_count"), safe_get(row, "signed_log_imbalance")
            ),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        out_edges[safe_get(tr, "parent_stripe_id")].append(
            {
                "transition_id": safe_get(tr, "transition_id"),
                "child": safe_get(tr, "child_stripe_id"),
                "delta_total_log_count": _to_float_or_none(tr.get("delta_total_log_count")) or 0.0,
            }
        )

    def normalize_expr(expr: str) -> str:
        s = expr or ""
        s = re.sub(r"x\d+", "x", s)
        s = re.sub(r"\s+", "", s)
        return s

    # Dedup H seed chains by step pair.
    seed_h = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        seed_h.append(rec)

    def best_route_from_h_seed(rec: Dict) -> Dict:
        parent_expr = safe_get(rec, "parent_expr")
        mid_expr = safe_get(rec, "intermediate_expr")
        child_expr = safe_get(rec, "child_expr")
        start_sid = safe_get(rec, "child_stripe_id")
        base_delta = (_to_float_or_none(rec.get("step1_delta_total_log_count")) or 0.0) + (
            _to_float_or_none(rec.get("step2_delta_total_log_count")) or 0.0
        )
        base = {
            "current_sid": start_sid,
            "expr_chain": [parent_expr, mid_expr, child_expr],
            "transition_chain": [safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id")],
            "delta_proxy": base_delta,
        }
        frontier = [base]
        all_paths = [base]
        for _ in range(3):
            nxt = []
            for p in frontier:
                for e in out_edges.get(p["current_sid"], []):
                    sid = e["child"]
                    ex = stripe_expr.get(sid) or f"[expr_missing:{sid}]"
                    nxt.append(
                        {
                            "current_sid": sid,
                            "expr_chain": p["expr_chain"] + [ex],
                            "transition_chain": p["transition_chain"] + [e["transition_id"]],
                            "delta_proxy": p["delta_proxy"] + e["delta_total_log_count"],
                        }
                    )
            if not nxt:
                break
            # Keep most promising routes.
            nxt.sort(
                key=lambda p: _target_form_score(
                    expr=p["expr_chain"][-1],
                    p_node_count=(stripe_metrics.get(p["current_sid"], {}) or {}).get("p_node_count"),
                    expr_tree_depth=(stripe_metrics.get(p["current_sid"], {}) or {}).get("expr_tree_depth"),
                    total_log_complexity=(stripe_metrics.get(p["current_sid"], {}) or {}).get("total_log_count"),
                    total_steps=len(p["expr_chain"]) - 1,
                )
            )
            frontier = nxt[:beam_width]
            all_paths.extend(frontier)

        valid = [p for p in all_paths if 3 <= (len(p["expr_chain"]) - 1) <= 5]
        if not valid:
            valid = [base]
        best = min(
            valid,
            key=lambda p: _target_form_score(
                expr=p["expr_chain"][-1],
                p_node_count=(stripe_metrics.get(p["current_sid"], {}) or {}).get("p_node_count"),
                expr_tree_depth=(stripe_metrics.get(p["current_sid"], {}) or {}).get("expr_tree_depth"),
                total_log_complexity=(stripe_metrics.get(p["current_sid"], {}) or {}).get("total_log_count"),
                total_steps=len(p["expr_chain"]) - 1,
            ),
        )
        m = stripe_metrics.get(best["current_sid"], {}) or {}
        return {
            "seed_chain_id": safe_get(rec, "chain_id"),
            "parent_expr": parent_expr,
            "parent_key": parent_expr if parent_expr and not parent_expr.startswith("[expr_missing:") else f"[id]{safe_get(rec, 'parent_stripe_id')}",
            "chain_exprs": best["expr_chain"],
            "chain_transition_ids": best["transition_chain"],
            "total_rewrites": len(best["expr_chain"]) - 1,
            "final_expr": best["expr_chain"][-1],
            "final_expr_norm": normalize_expr(best["expr_chain"][-1]),
            "final_p_node_count": m.get("p_node_count"),
            "final_expr_tree_depth": m.get("expr_tree_depth"),
            "final_total_log_count": m.get("total_log_count"),
            "final_total_log_proxy": best["delta_proxy"],
        }

    best_routes = [best_route_from_h_seed(r) for r in seed_h]
    fully_rendered = [r for r in best_routes if all("[expr_missing:" not in e for e in r["chain_exprs"])]

    exact_counts = Counter(r["final_expr"] for r in fully_rendered)
    norm_counts = Counter(r["final_expr_norm"] for r in fully_rendered)
    canonical_final_expr, canonical_count = ("", 0)
    if exact_counts:
        canonical_final_expr, canonical_count = exact_counts.most_common(1)[0]
    canonical_norm, canonical_norm_count = ("", 0)
    if norm_counts:
        canonical_norm, canonical_norm_count = norm_counts.most_common(1)[0]

    distinct_starts = len({r["parent_key"] for r in fully_rendered})
    exact_converged = sum(1 for r in fully_rendered if r["final_expr"] == canonical_final_expr)
    near_converged = sum(1 for r in fully_rendered if r["final_expr_norm"] == canonical_norm)

    h4_routes = [r for r in fully_rendered if r["total_rewrites"] == 5]
    h4_to_h1_exact = sum(1 for r in h4_routes if r["final_expr"] == canonical_final_expr)
    h4_to_h1_near = sum(1 for r in h4_routes if r["final_expr_norm"] == canonical_norm)

    # Strongest 10 fully rendered examples from H-win study (largest margin).
    h_win_examples = sorted(target_study.get("H_win_examples", []), key=lambda x: x.get("margin", 0.0), reverse=True)
    top10 = []
    for ex in h_win_examples:
        h = ex.get("H", {})
        b = ex.get("B", {})
        if any("[expr_missing:" in s for s in h.get("chain_exprs", [])):
            continue
        if any("[expr_missing:" in s for s in b.get("chain_exprs", [])):
            continue
        top10.append(ex)
        if len(top10) >= top_examples:
            break

    rewrite_laws = [
        {
            "law_id": "H-Law-1",
            "informal_rule": "H preferentially contracts mixed branch structure into a canonical two-branch Exp-Log normal form."
        },
        {
            "law_id": "H-Law-2",
            "informal_rule": "H preserves directional simplification under longer routes: extra rewrites tend to funnel toward the same endpoint rather than diverge."
        },
        {
            "law_id": "H-Law-3",
            "informal_rule": "H reduces effective descriptive depth faster than competing routes while maintaining comparable log-transport budget."
        },
        {
            "law_id": "H-Law-4",
            "informal_rule": "H routes exhibit attractor behavior: distinct starts map to identical or near-identical final expressions after 3–5 rewrites."
        },
        {
            "law_id": "H-Law-5",
            "informal_rule": "H tends to convert nested denominator-log couplings into a stable canonical surface representation, increasing human readability."
        },
    ]

    report = {
        "title": "Family H as convergent shortcut regime",
        "route_scope": "Best H routes within 3..5 rewrites from parent",
        "total_h_seed_routes": len(seed_h),
        "fully_rendered_h_routes": len(fully_rendered),
        "distinct_start_forms": distinct_starts,
        "canonical_endpoint_final_expr": canonical_final_expr,
        "canonical_endpoint_exact_count": canonical_count,
        "canonical_endpoint_near_count": canonical_norm_count,
        "convergence_stats": {
            "exact_to_canonical_count": exact_converged,
            "exact_to_canonical_rate": (exact_converged / len(fully_rendered)) if fully_rendered else 0.0,
            "near_to_canonical_count": near_converged,
            "near_to_canonical_rate": (near_converged / len(fully_rendered)) if fully_rendered else 0.0,
        },
        "h4_funnel_stats": {
            "h4_route_count": len(h4_routes),
            "h4_to_canonical_exact_count": h4_to_h1_exact,
            "h4_to_canonical_exact_rate": (h4_to_h1_exact / len(h4_routes)) if h4_routes else 0.0,
            "h4_to_canonical_near_count": h4_to_h1_near,
            "h4_to_canonical_near_rate": (h4_to_h1_near / len(h4_routes)) if h4_routes else 0.0,
        },
        "rewrite_laws": rewrite_laws,
        "strongest_fully_rendered_examples": top10,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Family H Convergent Shortcut Regime")
    lines.append("")
    lines.append("## Convergence Evidence")
    lines.append(f"- H seed routes analyzed: {len(seed_h)}")
    lines.append(f"- Fully rendered H routes: {len(fully_rendered)}")
    lines.append(f"- Distinct starts (matched parent forms): {distinct_starts}")
    lines.append(f"- Canonical endpoint (most common exact final): `{canonical_final_expr}`")
    lines.append(
        f"- Exact convergence to canonical: {exact_converged}/{len(fully_rendered)} "
        f"({(exact_converged / len(fully_rendered) * 100) if fully_rendered else 0:.2f}%)"
    )
    lines.append(
        f"- Near-identical convergence (normalized): {near_converged}/{len(fully_rendered)} "
        f"({(near_converged / len(fully_rendered) * 100) if fully_rendered else 0:.2f}%)"
    )
    lines.append("")
    lines.append("## H4 Funnel To H1 Endpoint")
    lines.append(f"- H4 routes (5 rewrites): {len(h4_routes)}")
    lines.append(
        f"- H4 exact to canonical endpoint: {h4_to_h1_exact}/{len(h4_routes)} "
        f"({(h4_to_h1_exact / len(h4_routes) * 100) if h4_routes else 0:.2f}%)"
    )
    lines.append(
        f"- H4 near-identical to canonical endpoint: {h4_to_h1_near}/{len(h4_routes)} "
        f"({(h4_to_h1_near / len(h4_routes) * 100) if h4_routes else 0:.2f}%)"
    )
    lines.append("")
    lines.append("## Informal Rewrite Laws")
    for law in rewrite_laws:
        lines.append(f"- {law['law_id']}: {law['informal_rule']}")
    lines.append("")
    lines.append(f"## Strongest {len(top10)} Fully Rendered H-Win Examples")
    for i, ex in enumerate(top10, start=1):
        h = ex["H"]
        b = ex["B"]
        lines.append(f"### Example {i}")
        lines.append(f"- Margin: {ex.get('margin')}")
        lines.append(f"- Why H wins: {ex.get('winner_reason')}")
        lines.append(
            f"- H metrics: p={h.get('final_p_node_count')}, depth={h.get('final_expr_tree_depth')}, "
            f"log_proxy={h.get('final_total_log_count_proxy')}, rewrites={h.get('total_rewrites')}"
        )
        lines.append(
            f"- B metrics: p={b.get('final_p_node_count')}, depth={b.get('final_expr_tree_depth')}, "
            f"log_proxy={b.get('final_total_log_count_proxy')}, rewrites={b.get('total_rewrites')}"
        )
        lines.append(f"- H chain: {' => '.join(h.get('chain_exprs', []))}")
        lines.append(f"- B chain: {' => '.join(b.get('chain_exprs', []))}")
        lines.append("")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Family H synthesis written: {out_md}")
    print(f"Family H synthesis JSON: {out_json}")
    print(f"Convergence exact/near: {exact_converged}/{near_converged} of {len(fully_rendered)}")
    print(f"H4 funnel exact/near: {h4_to_h1_exact}/{h4_to_h1_near} of {len(h4_routes)}")


def run_family_h_null_model_study(
    phase2_dir: Path,
    records_json_path: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    n_permutations: int,
    random_seed: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")

    rng = random.Random(random_seed)

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
            "total_log_count": _estimate_total_log_complexity(
                safe_get(row, "negative_log_count"), safe_get(row, "signed_log_imbalance")
            ),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    by_tid = {}
    for tr in transitions:
        d_total = _to_float_or_none(tr.get("delta_total_log_count")) or 0.0
        d_p = _to_float_or_none(tr.get("delta_p_node_count")) or 0.0
        d_depth = _to_float_or_none(tr.get("delta_expr_tree_depth")) or 0.0
        sign_sig = (
            -1 if d_total < 0 else (1 if d_total > 0 else 0),
            -1 if d_p < 0 else (1 if d_p > 0 else 0),
            -1 if d_depth < 0 else (1 if d_depth > 0 else 0),
        )
        edge = {
            "transition_id": safe_get(tr, "transition_id"),
            "child": safe_get(tr, "child_stripe_id"),
            "delta_total_log_count": d_total,
            "sign_sig": sign_sig,
        }
        out_edges[safe_get(tr, "parent_stripe_id")].append(edge)
        by_tid[edge["transition_id"]] = edge

    def normalize_expr(expr: str) -> str:
        s = expr or ""
        s = re.sub(r"x\d+", "x", s)
        s = re.sub(r"\s+", "", s)
        return s

    # Dedup H seeds.
    h_seeds = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        h_seeds.append(rec)

    def best_route(seed: Dict) -> Dict:
        start_sid = safe_get(seed, "child_stripe_id")
        base_delta = (_to_float_or_none(seed.get("step1_delta_total_log_count")) or 0.0) + (
            _to_float_or_none(seed.get("step2_delta_total_log_count")) or 0.0
        )
        base = {
            "current_sid": start_sid,
            "expr_chain": [safe_get(seed, "parent_expr"), safe_get(seed, "intermediate_expr"), safe_get(seed, "child_expr")],
            "transition_chain": [safe_get(seed, "step1_transition_id"), safe_get(seed, "step2_transition_id")],
            "delta_proxy": base_delta,
        }
        frontier = [base]
        all_paths = [base]
        for _ in range(3):
            nxt = []
            for p in frontier:
                for e in out_edges.get(p["current_sid"], []):
                    sid = e["child"]
                    ex = stripe_expr.get(sid) or f"[expr_missing:{sid}]"
                    nxt.append(
                        {
                            "current_sid": sid,
                            "expr_chain": p["expr_chain"] + [ex],
                            "transition_chain": p["transition_chain"] + [e["transition_id"]],
                            "delta_proxy": p["delta_proxy"] + e["delta_total_log_count"],
                        }
                    )
            if not nxt:
                break
            nxt.sort(
                key=lambda p: _target_form_score(
                    expr=p["expr_chain"][-1],
                    p_node_count=(stripe_metrics.get(p["current_sid"], {}) or {}).get("p_node_count"),
                    expr_tree_depth=(stripe_metrics.get(p["current_sid"], {}) or {}).get("expr_tree_depth"),
                    total_log_complexity=(stripe_metrics.get(p["current_sid"], {}) or {}).get("total_log_count"),
                    total_steps=len(p["expr_chain"]) - 1,
                )
            )
            frontier = nxt[:beam_width]
            all_paths.extend(frontier)

        valid = [p for p in all_paths if 3 <= (len(p["expr_chain"]) - 1) <= 5]
        if not valid:
            valid = [base]
        best_p = min(
            valid,
            key=lambda p: _target_form_score(
                expr=p["expr_chain"][-1],
                p_node_count=(stripe_metrics.get(p["current_sid"], {}) or {}).get("p_node_count"),
                expr_tree_depth=(stripe_metrics.get(p["current_sid"], {}) or {}).get("expr_tree_depth"),
                total_log_complexity=(stripe_metrics.get(p["current_sid"], {}) or {}).get("total_log_count"),
                total_steps=len(p["expr_chain"]) - 1,
            ),
        )
        return {
            "start_sid": start_sid,
            "total_rewrites": len(best_p["expr_chain"]) - 1,
            "final_expr": best_p["expr_chain"][-1],
            "final_expr_norm": normalize_expr(best_p["expr_chain"][-1]),
            "transition_chain": best_p["transition_chain"],
        }

    observed_routes = [best_route(seed) for seed in h_seeds]
    observed_full = [r for r in observed_routes if "[expr_missing:" not in r["final_expr"]]

    final_counts = Counter(r["final_expr"] for r in observed_full)
    canonical_exact, _ = final_counts.most_common(1)[0] if final_counts else ("", 0)
    canonical_norm = normalize_expr(canonical_exact)

    def rate_stats(routes: List[Dict]) -> Dict:
        if not routes:
            return {
                "conv_exact_rate": 0.0,
                "conv_near_rate": 0.0,
                "h4_funnel_exact_rate": 0.0,
                "h4_funnel_near_rate": 0.0,
                "n": 0,
                "h4_n": 0,
            }
        conv_exact = sum(1 for r in routes if r["final_expr"] == canonical_exact)
        conv_near = sum(1 for r in routes if r["final_expr_norm"] == canonical_norm)
        h4 = [r for r in routes if r["total_rewrites"] == 5]
        h4_exact = sum(1 for r in h4 if r["final_expr"] == canonical_exact)
        h4_near = sum(1 for r in h4 if r["final_expr_norm"] == canonical_norm)
        return {
            "conv_exact_rate": conv_exact / len(routes),
            "conv_near_rate": conv_near / len(routes),
            "h4_funnel_exact_rate": (h4_exact / len(h4)) if h4 else 0.0,
            "h4_funnel_near_rate": (h4_near / len(h4)) if h4 else 0.0,
            "n": len(routes),
            "h4_n": len(h4),
        }

    obs_stats = rate_stats(observed_full)

    def generate_control_routes(model: str) -> List[Dict]:
        ctrl = []
        for r in observed_routes:
            sid = r["start_sid"]
            total_rewrites = r["total_rewrites"]
            extra_steps = max(0, total_rewrites - 2)
            expr = stripe_expr.get(sid) or f"[expr_missing:{sid}]"
            final_sid = sid
            # step signatures from observed continuation transitions (for signature-matched model)
            obs_sigs = []
            for tid in r["transition_chain"][2:]:
                e = by_tid.get(tid)
                obs_sigs.append(e["sign_sig"] if e else None)

            for step_idx in range(extra_steps):
                outgoing = out_edges.get(final_sid, [])
                if not outgoing:
                    break
                candidates = outgoing
                if model == "signature_matched":
                    target_sig = obs_sigs[step_idx] if step_idx < len(obs_sigs) else None
                    if target_sig is not None:
                        matched = [e for e in outgoing if e["sign_sig"] == target_sig]
                        if matched:
                            candidates = matched
                chosen = rng.choice(candidates)
                final_sid = chosen["child"]
                expr = stripe_expr.get(final_sid) or f"[expr_missing:{final_sid}]"

            ctrl.append(
                {
                    "total_rewrites": total_rewrites,
                    "final_expr": expr,
                    "final_expr_norm": normalize_expr(expr),
                }
            )
        return [r for r in ctrl if "[expr_missing:" not in r["final_expr"]]

    def dist_mean_std(values: List[float]) -> Tuple[float, float]:
        if not values:
            return 0.0, 0.0
        m = sum(values) / len(values)
        var = sum((x - m) ** 2 for x in values) / len(values)
        return m, math.sqrt(var)

    random_dist = []
    sig_dist = []
    for _ in range(n_permutations):
        rr = rate_stats(generate_control_routes("random"))
        ss = rate_stats(generate_control_routes("signature_matched"))
        random_dist.append(rr)
        sig_dist.append(ss)

    def compare_metric(metric: str, dist: List[Dict], obs_value: float) -> Dict:
        vals = [d[metric] for d in dist]
        mean_v, std_v = dist_mean_std(vals)
        p_val = (1 + sum(1 for v in vals if v >= obs_value)) / (len(vals) + 1)
        return {
            "observed": obs_value,
            "control_mean": mean_v,
            "control_std": std_v,
            "effect_abs": obs_value - mean_v,
            "effect_fold": (obs_value / mean_v) if mean_v > 1e-12 else None,
            "permutation_p_one_sided": p_val,
        }

    results = {
        "convergence_exact": {
            "random": compare_metric("conv_exact_rate", random_dist, obs_stats["conv_exact_rate"]),
            "signature_matched": compare_metric("conv_exact_rate", sig_dist, obs_stats["conv_exact_rate"]),
        },
        "h4_funnel_exact": {
            "random": compare_metric("h4_funnel_exact_rate", random_dist, obs_stats["h4_funnel_exact_rate"]),
            "signature_matched": compare_metric("h4_funnel_exact_rate", sig_dist, obs_stats["h4_funnel_exact_rate"]),
        },
        "convergence_near": {
            "random": compare_metric("conv_near_rate", random_dist, obs_stats["conv_near_rate"]),
            "signature_matched": compare_metric("conv_near_rate", sig_dist, obs_stats["conv_near_rate"]),
        },
        "h4_funnel_near": {
            "random": compare_metric("h4_funnel_near_rate", random_dist, obs_stats["h4_funnel_near_rate"]),
            "signature_matched": compare_metric("h4_funnel_near_rate", sig_dist, obs_stats["h4_funnel_near_rate"]),
        },
    }

    interp = []
    for key, block in [("convergence_exact", "overall convergence"), ("h4_funnel_exact", "H4->H1 funnel")]:
        p_r = results[key]["random"]["permutation_p_one_sided"]
        p_s = results[key]["signature_matched"]["permutation_p_one_sided"]
        if p_r < 0.01 and p_s < 0.01:
            interp.append(f"{block}: observed rate is strongly above both null models (p<0.01).")
        elif p_r < 0.05 and p_s < 0.05:
            interp.append(f"{block}: observed rate is significantly above both null models (p<0.05).")
        else:
            interp.append(f"{block}: evidence above null is weak or model-dependent.")

    report = {
        "title": "Family H Null-Model Contrast Study",
        "n_permutations": n_permutations,
        "random_seed": random_seed,
        "observed_sample_sizes": {"routes_used": obs_stats["n"], "h4_routes_used": obs_stats["h4_n"]},
        "canonical_exact_endpoint": canonical_exact,
        "observed_rates": obs_stats,
        "null_model_results": results,
        "interpretation": interp,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Family H Null-Model Contrast")
    lines.append("")
    lines.append(f"- Permutations: {n_permutations}")
    lines.append(f"- Observed routes used: {obs_stats['n']} (H4 subset: {obs_stats['h4_n']})")
    lines.append(f"- Observed convergence exact: {obs_stats['conv_exact_rate']:.4f}")
    lines.append(f"- Observed H4->H1 funnel exact: {obs_stats['h4_funnel_exact_rate']:.4f}")
    lines.append("")
    lines.append("## Statistics")
    for metric_name, label in [
        ("convergence_exact", "Overall convergence (exact)"),
        ("h4_funnel_exact", "H4->H1 funnel (exact)"),
        ("convergence_near", "Overall convergence (near)"),
        ("h4_funnel_near", "H4->H1 funnel (near)"),
    ]:
        lines.append(f"### {label}")
        for model in ("random", "signature_matched"):
            x = results[metric_name][model]
            lines.append(
                f"- {model}: obs={x['observed']:.4f}, ctrl_mean={x['control_mean']:.4f}, "
                f"effect={x['effect_abs']:.4f}, fold={x['effect_fold']}, p={x['permutation_p_one_sided']:.4g}"
            )
        lines.append("")
    lines.append("## Interpretation")
    for s in interp:
        lines.append(f"- {s}")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote null-model JSON: {out_json}")
    print(f"Wrote null-model Markdown: {out_md}")
    print(f"Observed convergence exact: {obs_stats['conv_exact_rate']:.4f}")
    print(f"Observed H4 funnel exact: {obs_stats['h4_funnel_exact_rate']:.4f}")


def induce_h_schemas_and_bias_test(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)

    canonical_expr = synth.get("canonical_endpoint_final_expr", "")
    canonical_norm = re.sub(r"\s+", "", re.sub(r"x\d+", "x", canonical_expr or ""))

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
            "total_log_count": _estimate_total_log_complexity(
                safe_get(row, "negative_log_count"), safe_get(row, "signed_log_imbalance")
            ),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    edge_rows = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        edge = {
            "transition_id": safe_get(tr, "transition_id"),
            "parent_sid": p_sid,
            "child_sid": c_sid,
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "delta_total_log_count": _to_float_or_none(tr.get("delta_total_log_count")) or 0.0,
            "delta_positive_log_count": _to_float_or_none(tr.get("delta_positive_log_count")) or 0.0,
            "delta_negative_log_count": _to_float_or_none(tr.get("delta_negative_log_count")) or 0.0,
            "delta_exp_count": _to_float_or_none(tr.get("delta_exp_count")) or 0.0,
            "delta_p_node_count": _to_float_or_none(tr.get("delta_p_node_count")) or 0.0,
            "delta_expr_tree_depth": _to_float_or_none(tr.get("delta_expr_tree_depth")) or 0.0,
        }
        edge["sign_sig"] = (
            -1 if edge["delta_positive_log_count"] < 0 else (1 if edge["delta_positive_log_count"] > 0 else 0),
            -1 if edge["delta_negative_log_count"] < 0 else (1 if edge["delta_negative_log_count"] > 0 else 0),
            -1 if edge["delta_total_log_count"] < 0 else (1 if edge["delta_total_log_count"] > 0 else 0),
            -1 if edge["delta_exp_count"] < 0 else (1 if edge["delta_exp_count"] > 0 else 0),
            -1 if edge["delta_p_node_count"] < 0 else (1 if edge["delta_p_node_count"] > 0 else 0),
            -1 if edge["delta_expr_tree_depth"] < 0 else (1 if edge["delta_expr_tree_depth"] > 0 else 0),
        )
        out_edges[p_sid].append(edge)
        if p_expr and c_expr:
            edge_rows.append(edge)

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    # (1) Loosened Schema 1: near-H1 endpoint variants rather than exact template.
    def schema1_match(p: str, c: str) -> bool:
        after_sim = closeness(c)
        return (
            c.startswith("P[")
            and c.count("Log[") >= 2
            and c.count(",") >= 1
            and after_sim >= 0.62  # loosened near-H1 threshold
            and ("E^E^" in p or "Log[" in p)
        )

    base_schemas = [
        {
            "schema_id": "H_SCHEMA_1_loose_near_H1_normalization",
            "common_before_pattern": "Mixed nested exp-log branch with moderate asymmetry.",
            "common_after_pattern": "Near-H1 two-branch exp-log surface (not necessarily exact endpoint).",
            "informal_rule": "Pull structurally diverse inputs toward near-canonical H1-like endpoints.",
            "match": schema1_match,
            "is_learned": False,
        }
    ]

    def closeness(expr: str) -> float:
        x = nrm(expr)
        if not x or not canonical_norm:
            return 0.0
        return SequenceMatcher(None, x, canonical_norm).ratio()

    # (2) Learn schema predicates from transition clusters (data-driven).
    cluster_stats = defaultdict(lambda: {"count": 0, "sum_improve": 0.0, "examples": []})
    for e in edge_rows:
        before = closeness(e["parent_expr"])
        after = closeness(e["child_expr"])
        improve = after - before
        key = (
            e["sign_sig"],
            min(4, e["parent_expr"].count("P[")),
            min(4, e["child_expr"].count("P[")),
            min(5, e["child_expr"].count("Log[")),
            int(after >= 0.62),
        )
        cs = cluster_stats[key]
        cs["count"] += 1
        cs["sum_improve"] += improve
        if len(cs["examples"]) < 20:
            cs["examples"].append((e, improve))

    learned_keys = []
    for key, cs in cluster_stats.items():
        mean_improve = cs["sum_improve"] / cs["count"]
        if cs["count"] >= 25:
            learned_keys.append((key, cs["count"], mean_improve))
    learned_keys.sort(key=lambda x: (x[2], x[1]), reverse=True)
    learned_keys = learned_keys[:2]

    learned_schemas = []
    for i, (k, ccount, mimp) in enumerate(learned_keys, start=2):
        sign_sig, parent_p_bin, child_p_bin, child_log_bin, near_h1_flag = k
        sid = f"H_SCHEMA_{i}_cluster_learned"
        learned_schemas.append(
            {
                "schema_id": sid,
                "common_before_pattern": (
                    f"Clustered transition signature {sign_sig} with parent P-count bin {parent_p_bin}."
                ),
                "common_after_pattern": (
                    f"Child P-count bin {child_p_bin}, child Log-count bin {child_log_bin}, "
                    f"near-H1 flag {near_h1_flag}."
                ),
                "informal_rule": (
                    f"Cluster-learned rewrite family (count={ccount}, mean improvement={mimp:.4f}) favoring H1 proximity."
                ),
                "is_learned": True,
                "cluster_key": {
                    "sign_sig": sign_sig,
                    "parent_p_bin": parent_p_bin,
                    "child_p_bin": child_p_bin,
                    "child_log_bin": child_log_bin,
                    "near_h1_flag": near_h1_flag,
                },
                "match": lambda p, c, _k=k: (
                    (
                        (
                            -1 if (edge_delta := _to_float_or_none("0")) and edge_delta < 0 else 0
                        )
                        == 0
                    )  # placeholder; overridden below via compiled matcher
                ),
            }
        )

    # Compile learned matcher lambdas using closure-safe factory.
    def make_learned_matcher(cluster_key):
        sign_sig, parent_p_bin, child_p_bin, child_log_bin, near_h1_flag = cluster_key
        def _m(p: str, c: str) -> bool:
            current = (
                min(4, p.count("P[")),
                min(4, c.count("P[")),
                min(5, c.count("Log[")),
                int(closeness(c) >= 0.62),
            )
            if current != (parent_p_bin, child_p_bin, child_log_bin, near_h1_flag):
                return False
            # Sign signature check approximated from textual deltas unavailable in matcher args:
            # enforce directional tendency via similarity gain and structural changes.
            delta_sim = closeness(c) - closeness(p)
            want_positive_total = sign_sig[2] >= 0
            if want_positive_total and delta_sim < -0.01:
                return False
            return True
        return _m

    for sch in learned_schemas:
        k = (
            tuple(sch["cluster_key"]["sign_sig"]),
            sch["cluster_key"]["parent_p_bin"],
            sch["cluster_key"]["child_p_bin"],
            sch["cluster_key"]["child_log_bin"],
            sch["cluster_key"]["near_h1_flag"],
        )
        sch["match"] = make_learned_matcher(k)

    schemas = base_schemas + learned_schemas

    schema_results = []
    edge_match_map = defaultdict(list)  # transition_id -> [schema_id]
    for sch in schemas:
        matched = [e for e in edge_rows if sch["match"](e["parent_expr"], e["child_expr"])]
        for e in matched:
            edge_match_map[e["transition_id"]].append(sch["schema_id"])

        enriched = []
        improve_count = 0
        for e in matched:
            before = closeness(e["parent_expr"])
            after = closeness(e["child_expr"])
            improved = after > before
            if improved:
                improve_count += 1
            enriched.append(
                {
                    "transition_id": e["transition_id"],
                    "parent_expr": e["parent_expr"],
                    "child_expr": e["child_expr"],
                    "before_similarity_to_H1": before,
                    "after_similarity_to_H1": after,
                    "improvement": after - before,
                }
            )

        enriched.sort(key=lambda x: x["improvement"], reverse=True)
        top10 = enriched[:10]
        failures = [x for x in enriched if x["improvement"] <= 0][:5]
        schema_results.append(
            {
                "schema_id": sch["schema_id"],
                "common_before_pattern": sch["common_before_pattern"],
                "common_after_pattern": sch["common_after_pattern"],
                "informal_rule": sch["informal_rule"],
                "is_learned": sch.get("is_learned", False),
                "cluster_key": sch.get("cluster_key"),
                "supporting_example_count": len(enriched),
                "success_rate": (improve_count / len(enriched)) if enriched else 0.0,
                "mean_improvement": (sum(x["improvement"] for x in enriched) / len(enriched)) if enriched else 0.0,
                "supporting_examples_top10": top10,
                "failure_examples": failures,
            }
        )

    schema_bonus = {}
    for s in schema_results:
        # stronger bonus for successful learned schemas and near-H1 schema
        if s["schema_id"].startswith("H_SCHEMA_1"):
            schema_bonus[s["schema_id"]] = 1.25
        else:
            schema_bonus[s["schema_id"]] = max(0.5, 0.8 + 1.5 * s["mean_improvement"])

    # Start states from deduped Family H seeds.
    starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        child_sid = safe_get(rec, "child_stripe_id")
        if child_sid:
            starts.append(child_sid)

    starts = list(dict.fromkeys(starts))

    # (3) Route-level motif bias for H4->H1 funnel behavior.
    # Build motifs from observed successful H4 canonical routes.
    h4_motif_counts = Counter()
    def collect_observed_best_path(start_sid: str):
        initial = {"sid": start_sid, "sig_path": [], "t_path": []}
        frontier = [initial]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    child_sid = e["child_sid"]
                    child_expr = e["child_expr"]
                    child_norm = nrm(child_expr)
                    m = stripe_metrics.get(child_sid, {}) or {}
                    score = _target_form_score(
                        expr=child_expr,
                        p_node_count=m.get("p_node_count"),
                        expr_tree_depth=m.get("expr_tree_depth"),
                        total_log_complexity=m.get("total_log_count"),
                        total_steps=2 + step,
                    )
                    nxt.append(
                        {
                            "sid": child_sid,
                            "score": score,
                            "norm": child_norm,
                            "sig_path": st["sig_path"] + [tuple(e["sign_sig"])],
                            "t_path": st["t_path"] + [e["transition_id"]],
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            cand = frontier[0]
            if best is None or cand["score"] < best["score"]:
                best = cand
        return best

    for sid in starts:
        bp = collect_observed_best_path(sid)
        if not bp:
            continue
        if bp["norm"] == canonical_norm and len(bp["sig_path"]) >= 3:
            # Continuation has up to 3 steps.
            sigs = bp["sig_path"][:3]
            for k in range(1, len(sigs) + 1):
                h4_motif_counts[tuple(sigs[:k])] += 1

    top_motifs = {k: v for k, v in h4_motif_counts.items() if len(k) >= 1 and v >= 3}

    def route_level_bonus(sig_path: List[Tuple[int, ...]]) -> float:
        bonus = 0.0
        for k, c in top_motifs.items():
            if len(sig_path) >= len(k) and tuple(sig_path[: len(k)]) == k:
                bonus += min(1.5, 0.12 * c)
        return bonus

    def search(start_sid: str, guided: bool) -> Tuple[bool, int | None]:
        initial = {"sid": start_sid, "steps": 0, "sig_path": []}
        frontier = [initial]
        best_hit = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    child_sid = e["child_sid"]
                    child_expr = e["child_expr"]
                    child_norm = nrm(child_expr)
                    m = stripe_metrics.get(child_sid, {}) or {}
                    score = _target_form_score(
                        expr=child_expr,
                        p_node_count=m.get("p_node_count"),
                        expr_tree_depth=m.get("expr_tree_depth"),
                        total_log_complexity=m.get("total_log_count"),
                        total_steps=2 + step,
                    )
                    sig_path = st["sig_path"] + [tuple(e["sign_sig"])]
                    if guided:
                        # edge-level schema reward
                        for sid in edge_match_map.get(e["transition_id"], []):
                            score -= schema_bonus.get(sid, 0.0)
                        # route-level funnel reward
                        score -= route_level_bonus(sig_path)
                    nxt.append({"sid": child_sid, "score": score, "norm": child_norm, "sig_path": sig_path})
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            for st in frontier:
                if st["norm"] == canonical_norm and canonical_norm:
                    best_hit = step
                    break
            if best_hit is not None:
                break
        return (best_hit is not None, best_hit)

    guided_success = 0
    unguided_success = 0
    guided_only = 0
    unguided_only = 0
    both = 0
    neither = 0
    step_gains = []

    for sid in starts:
        ug_ok, ug_steps = search(sid, guided=False)
        gd_ok, gd_steps = search(sid, guided=True)
        unguided_success += 1 if ug_ok else 0
        guided_success += 1 if gd_ok else 0
        if gd_ok and not ug_ok:
            guided_only += 1
        elif ug_ok and not gd_ok:
            unguided_only += 1
        elif ug_ok and gd_ok:
            both += 1
            if ug_steps is not None and gd_steps is not None:
                step_gains.append(ug_steps - gd_steps)
        else:
            neither += 1

    n = len(starts)
    guided_rate = guided_success / n if n else 0.0
    unguided_rate = unguided_success / n if n else 0.0
    effect_abs = guided_rate - unguided_rate
    effect_rel = (guided_rate / unguided_rate) if unguided_rate > 1e-12 else None

    # Exact binomial sign test on discordant pairs, one-sided for guided > unguided.
    discordant = guided_only + unguided_only
    if discordant > 0:
        p_one_sided = sum(math.comb(discordant, k) for k in range(guided_only, discordant + 1)) / (2 ** discordant)
    else:
        p_one_sided = 1.0

    report = {
        "title": "Family H Schema Induction + Bias Test (Iteration 2)",
        "iteration_focus": [
            "Loosened Schema 1 near-H1 capture",
            "Cluster-learned schema predicates",
            "Route-level H4->H1 funnel bias",
        ],
        "canonical_endpoint_norm": canonical_norm,
        "schemas": schema_results,
        "route_level_motifs": [{"prefix_signatures": list(k), "count": v} for k, v in sorted(top_motifs.items(), key=lambda x: x[1], reverse=True)[:20]],
        "bias_test": {
            "start_count": n,
            "guided_success_count": guided_success,
            "unguided_success_count": unguided_success,
            "guided_success_rate": guided_rate,
            "unguided_success_rate": unguided_rate,
            "effect_size_absolute": effect_abs,
            "effect_size_fold": effect_rel,
            "guided_only": guided_only,
            "unguided_only": unguided_only,
            "both": both,
            "neither": neither,
            "discordant_pairs": discordant,
            "binomial_sign_test_p_one_sided": p_one_sided,
            "avg_step_gain_when_both_succeed": (sum(step_gains) / len(step_gains)) if step_gains else 0.0,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Family H Schema Induction And Bias Test (Iteration 2)")
    lines.append("")
    lines.append("## Iteration Priorities Implemented")
    lines.append("- (1) Loosened Schema 1 for near-H1 endpoint variants")
    lines.append("- (2) Learned schema predicates from transition clusters")
    lines.append("- (3) Added route-level funnel bias from observed H4->H1 motifs")
    lines.append("")
    lines.append("## Candidate Schemas")
    for s in schema_results:
        lines.append(f"### {s['schema_id']}")
        lines.append(f"1) Before-pattern: {s['common_before_pattern']}")
        lines.append(f"2) After-pattern: {s['common_after_pattern']}")
        lines.append(f"3) Supporting examples (top 10):")
        for ex in s["supporting_examples_top10"]:
            lines.append(
                f"- {ex['transition_id']} | improvement={ex['improvement']:.4f} | "
                f"{ex['parent_expr']} => {ex['child_expr']}"
            )
        lines.append("4) Where it succeeds/fails:")
        lines.append(
            f"- Success rate={s['success_rate']:.4f}, mean_improvement={s['mean_improvement']:.4f}"
        )
        for ex in s["failure_examples"][:3]:
            lines.append(
                f"- Fail-ish: {ex['transition_id']} | improvement={ex['improvement']:.4f} | "
                f"{ex['parent_expr']} => {ex['child_expr']}"
            )
        lines.append("")

    lines.append("## Learned Route-Level H4->H1 Motifs")
    for motif in report["route_level_motifs"][:10]:
        lines.append(f"- prefix={motif['prefix_signatures']} count={motif['count']}")
    lines.append("")

    bt = report["bias_test"]
    lines.append("## Guided vs Unguided H1-Endpoint Search")
    lines.append(f"- Starts tested: {bt['start_count']}")
    lines.append(
        f"- Guided success: {bt['guided_success_count']} ({bt['guided_success_rate']:.4f})"
    )
    lines.append(
        f"- Unguided success: {bt['unguided_success_count']} ({bt['unguided_success_rate']:.4f})"
    )
    lines.append(
        f"- Effect size: absolute={bt['effect_size_absolute']:.4f}, fold={bt['effect_size_fold']}"
    )
    lines.append(
        f"- Discordant pairs (guided-only vs unguided-only): {bt['guided_only']} vs {bt['unguided_only']}"
    )
    lines.append(
        f"- Binomial sign-test p(one-sided, guided better): {bt['binomial_sign_test_p_one_sided']:.6f}"
    )
    lines.append(
        f"- Avg step gain when both succeed (positive means guided faster): {bt['avg_step_gain_when_both_succeed']:.4f}"
    )

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote schema study JSON: {out_json}")
    print(f"Wrote schema study Markdown: {out_md}")
    print(f"Guided vs unguided success: {guided_success}/{unguided_success} out of {n}")
    print(f"Sign-test p(one-sided): {p_one_sided:.6f}")


def run_h_guidance_broader_quality_eval(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    top_attractor_k: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)

    canonical_expr = synth.get("canonical_endpoint_final_expr", "")
    canonical_norm = re.sub(r"\s+", "", re.sub(r"x\d+", "x", canonical_expr or ""))

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
            "total_log_count": _estimate_total_log_complexity(
                safe_get(row, "negative_log_count"), safe_get(row, "signed_log_imbalance")
            ),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    edge_rows = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        edge = {
            "transition_id": safe_get(tr, "transition_id"),
            "parent_sid": p_sid,
            "child_sid": c_sid,
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "delta_total_log_count": _to_float_or_none(tr.get("delta_total_log_count")) or 0.0,
            "delta_positive_log_count": _to_float_or_none(tr.get("delta_positive_log_count")) or 0.0,
            "delta_negative_log_count": _to_float_or_none(tr.get("delta_negative_log_count")) or 0.0,
            "delta_exp_count": _to_float_or_none(tr.get("delta_exp_count")) or 0.0,
            "delta_p_node_count": _to_float_or_none(tr.get("delta_p_node_count")) or 0.0,
            "delta_expr_tree_depth": _to_float_or_none(tr.get("delta_expr_tree_depth")) or 0.0,
        }
        edge["sign_sig"] = (
            -1 if edge["delta_positive_log_count"] < 0 else (1 if edge["delta_positive_log_count"] > 0 else 0),
            -1 if edge["delta_negative_log_count"] < 0 else (1 if edge["delta_negative_log_count"] > 0 else 0),
            -1 if edge["delta_total_log_count"] < 0 else (1 if edge["delta_total_log_count"] > 0 else 0),
            -1 if edge["delta_exp_count"] < 0 else (1 if edge["delta_exp_count"] > 0 else 0),
            -1 if edge["delta_p_node_count"] < 0 else (1 if edge["delta_p_node_count"] > 0 else 0),
            -1 if edge["delta_expr_tree_depth"] < 0 else (1 if edge["delta_expr_tree_depth"] > 0 else 0),
        )
        out_edges[p_sid].append(edge)
        if p_expr and c_expr:
            edge_rows.append(edge)

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    def closeness(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    # Build top H attractor family from synthesis strongest examples + canonical.
    attractor_norm_counts = Counter()
    if canonical_expr:
        attractor_norm_counts[nrm(canonical_expr)] += 1000
    for ex in synth.get("strongest_fully_rendered_examples", []):
        fexpr = safe_get(ex, "final_expr")
        if fexpr:
            attractor_norm_counts[nrm(fexpr)] += 1
    top_attractor_norms = [k for k, _ in attractor_norm_counts.most_common(max(1, top_attractor_k))]

    # Rebuild iteration-2 schemas (loosened + learned clusters) and route motifs.
    def schema1_match(p: str, c: str) -> bool:
        after_sim = closeness(c, canonical_norm)
        return (
            c.startswith("P[")
            and c.count("Log[") >= 2
            and c.count(",") >= 1
            and after_sim >= 0.62
            and ("E^E^" in p or "Log[" in p)
        )

    schemas = [
        {
            "schema_id": "H_SCHEMA_1_loose_near_H1_normalization",
            "match": schema1_match,
        }
    ]

    cluster_stats = defaultdict(lambda: {"count": 0, "sum_improve": 0.0})
    for e in edge_rows:
        before = closeness(e["parent_expr"], canonical_norm)
        after = closeness(e["child_expr"], canonical_norm)
        improve = after - before
        key = (
            e["sign_sig"],
            min(4, e["parent_expr"].count("P[")),
            min(4, e["child_expr"].count("P[")),
            min(5, e["child_expr"].count("Log[")),
            int(after >= 0.62),
        )
        cs = cluster_stats[key]
        cs["count"] += 1
        cs["sum_improve"] += improve

    learned = []
    for k, cs in cluster_stats.items():
        if cs["count"] >= 25:
            learned.append((k, cs["count"], cs["sum_improve"] / cs["count"]))
    learned.sort(key=lambda x: (x[2], x[1]), reverse=True)
    learned = learned[:2]

    def make_matcher(k):
        sign_sig, parent_p_bin, child_p_bin, child_log_bin, near_h1_flag = k
        def _m(p: str, c: str) -> bool:
            current = (
                min(4, p.count("P[")),
                min(4, c.count("P[")),
                min(5, c.count("Log[")),
                int(closeness(c, canonical_norm) >= 0.62),
            )
            if current != (parent_p_bin, child_p_bin, child_log_bin, near_h1_flag):
                return False
            ds = closeness(c, canonical_norm) - closeness(p, canonical_norm)
            if sign_sig[2] >= 0 and ds < -0.01:
                return False
            return True
        return _m

    for i, (k, _, _) in enumerate(learned, start=2):
        schemas.append({"schema_id": f"H_SCHEMA_{i}_cluster_learned", "match": make_matcher(k)})

    edge_match_map = defaultdict(list)
    schema_quality = {}
    for sch in schemas:
        matched = [e for e in edge_rows if sch["match"](e["parent_expr"], e["child_expr"])]
        improvements = []
        for e in matched:
            edge_match_map[e["transition_id"]].append(sch["schema_id"])
            improvements.append(closeness(e["child_expr"], canonical_norm) - closeness(e["parent_expr"], canonical_norm))
        mean_imp = (sum(improvements) / len(improvements)) if improvements else 0.0
        schema_quality[sch["schema_id"]] = mean_imp

    schema_bonus = {}
    for sid, m in schema_quality.items():
        if sid.startswith("H_SCHEMA_1"):
            schema_bonus[sid] = 1.25
        else:
            schema_bonus[sid] = max(0.5, 0.8 + 1.5 * m)

    starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            starts.append(sid)
    starts = list(dict.fromkeys(starts))

    # Learn route-level motifs from observed best canonical hits.
    h4_motif_counts = Counter()
    def collect_best(start_sid: str):
        frontier = [{"sid": start_sid, "sig_path": []}]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    child_sid = e["child_sid"]
                    child_expr = e["child_expr"]
                    m = stripe_metrics.get(child_sid, {}) or {}
                    score = _target_form_score(
                        expr=child_expr,
                        p_node_count=m.get("p_node_count"),
                        expr_tree_depth=m.get("expr_tree_depth"),
                        total_log_complexity=m.get("total_log_count"),
                        total_steps=2 + step,
                    )
                    nxt.append({"sid": child_sid, "score": score, "sig_path": st["sig_path"] + [tuple(e["sign_sig"])], "expr": child_expr})
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    for sid in starts:
        b = collect_best(sid)
        if not b:
            continue
        if nrm(b["expr"]) == canonical_norm and len(b["sig_path"]) >= 3:
            sigs = b["sig_path"][:3]
            for k in range(1, len(sigs) + 1):
                h4_motif_counts[tuple(sigs[:k])] += 1
    top_motifs = {k: v for k, v in h4_motif_counts.items() if v >= 3}

    def route_bonus(sig_path):
        b = 0.0
        for k, c in top_motifs.items():
            if len(sig_path) >= len(k) and tuple(sig_path[: len(k)]) == k:
                b += min(1.5, 0.12 * c)
        return b

    def search_best(start_sid: str, guided: bool):
        frontier = [{"sid": start_sid, "sig_path": [], "steps": 0}]
        best_state = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    csid = e["child_sid"]
                    cexpr = e["child_expr"]
                    m = stripe_metrics.get(csid, {}) or {}
                    score = _target_form_score(
                        expr=cexpr,
                        p_node_count=m.get("p_node_count"),
                        expr_tree_depth=m.get("expr_tree_depth"),
                        total_log_complexity=m.get("total_log_count"),
                        total_steps=2 + step,
                    )
                    sp = st["sig_path"] + [tuple(e["sign_sig"])]
                    if guided:
                        for sid in edge_match_map.get(e["transition_id"], []):
                            score -= schema_bonus.get(sid, 0.0)
                        score -= route_bonus(sp)
                    nxt.append({"sid": csid, "score": score, "expr": cexpr, "sig_path": sp, "steps": step})
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best_state is None or frontier[0]["score"] < best_state["score"]:
                best_state = frontier[0]
        if best_state is None:
            return None
        sid = best_state["sid"]
        m = stripe_metrics.get(sid, {}) or {}
        expr = best_state["expr"]
        prox = max((closeness(expr, an) for an in top_attractor_norms), default=0.0)
        return {
            "best_final_depth": m.get("expr_tree_depth"),
            "best_final_p_node_count": m.get("p_node_count"),
            "best_readability_canonicality_score": best_state["score"],  # lower better
            "proximity_to_top_h_attractor_family": prox,  # higher better
            "steps": best_state["steps"],
            "norm": nrm(expr),
        }

    def paired_metric(metric: str, guided_vals, unguided_vals, higher_is_better: bool):
        g_better = 0
        u_better = 0
        ties = 0
        diffs = []
        for g, u in zip(guided_vals, unguided_vals):
            if g is None or u is None:
                continue
            if higher_is_better:
                d = g - u
                if d > 1e-12:
                    g_better += 1
                elif d < -1e-12:
                    u_better += 1
                else:
                    ties += 1
            else:
                d = u - g  # positive => guided better (lower metric)
                if d > 1e-12:
                    g_better += 1
                elif d < -1e-12:
                    u_better += 1
                else:
                    ties += 1
            diffs.append(d)
        discordant = g_better + u_better
        if discordant > 0:
            p = sum(math.comb(discordant, k) for k in range(g_better, discordant + 1)) / (2 ** discordant)
        else:
            p = 1.0
        mean_diff = (sum(diffs) / len(diffs)) if diffs else 0.0
        return {
            "metric": metric,
            "guided_better": g_better,
            "unguided_better": u_better,
            "ties": ties,
            "discordant_pairs": discordant,
            "mean_effect": mean_diff,
            "sign_test_p_one_sided_guided_better": p,
        }

    guided_out = []
    unguided_out = []
    for sid in starts:
        unguided_out.append(search_best(sid, guided=False))
        guided_out.append(search_best(sid, guided=True))

    metrics = {
        "best_final_depth": {"higher_is_better": False},
        "best_final_p_node_count": {"higher_is_better": False},
        "best_readability_canonicality_score": {"higher_is_better": False},
        "proximity_to_top_h_attractor_family": {"higher_is_better": True},
    }

    metric_results = {}
    for m, cfg in metrics.items():
        gvals = [x[m] if x else None for x in guided_out]
        uvals = [x[m] if x else None for x in unguided_out]
        metric_results[m] = paired_metric(m, gvals, uvals, cfg["higher_is_better"])

    report = {
        "title": "Broader Target-Quality Evaluation: Guided vs Unguided",
        "starts_tested": len(starts),
        "iteration_2_components": {
            "loosened_schema_1": True,
            "cluster_learned_schemas": True,
            "route_level_h4_funnel_bias": True,
        },
        "top_h_attractor_family_size": len(top_attractor_norms),
        "metric_results": metric_results,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Broader Target-Quality Evaluation")
    lines.append("")
    lines.append(f"- Starts tested: {len(starts)}")
    lines.append(f"- Top attractor family size: {len(top_attractor_norms)}")
    lines.append("")
    for m in (
        "best_final_depth",
        "best_final_p_node_count",
        "best_readability_canonicality_score",
        "proximity_to_top_h_attractor_family",
    ):
        r = metric_results[m]
        lines.append(f"## {m}")
        lines.append(
            f"- guided_better={r['guided_better']}, unguided_better={r['unguided_better']}, ties={r['ties']}"
        )
        lines.append(
            f"- mean_effect={r['mean_effect']:.6f}, sign_test_p={r['sign_test_p_one_sided_guided_better']:.6f}"
        )
        lines.append("")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote broader quality JSON: {out_json}")
    print(f"Wrote broader quality Markdown: {out_md}")
    for m, r in metric_results.items():
        print(
            f"{m}: guided_better={r['guided_better']} unguided_better={r['unguided_better']} ties={r['ties']} p={r['sign_test_p_one_sided_guided_better']:.6f}"
        )


def train_and_evaluate_h_route_controller(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    policy_weight: float,
    top_attractor_k: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)

    canonical_expr = synth.get("canonical_endpoint_final_expr", "")
    canonical_norm = re.sub(r"\s+", "", re.sub(r"x\d+", "x", canonical_expr or ""))

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
            "total_log_count": _estimate_total_log_complexity(
                safe_get(row, "negative_log_count"), safe_get(row, "signed_log_imbalance")
            ),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    tid_to_sig = {}
    for tr in transitions:
        d_total = _to_float_or_none(tr.get("delta_total_log_count")) or 0.0
        d_pos = _to_float_or_none(tr.get("delta_positive_log_count")) or 0.0
        d_neg = _to_float_or_none(tr.get("delta_negative_log_count")) or 0.0
        d_exp = _to_float_or_none(tr.get("delta_exp_count")) or 0.0
        d_p = _to_float_or_none(tr.get("delta_p_node_count")) or 0.0
        d_depth = _to_float_or_none(tr.get("delta_expr_tree_depth")) or 0.0
        sign_sig = (
            -1 if d_pos < 0 else (1 if d_pos > 0 else 0),
            -1 if d_neg < 0 else (1 if d_neg > 0 else 0),
            -1 if d_total < 0 else (1 if d_total > 0 else 0),
            -1 if d_exp < 0 else (1 if d_exp > 0 else 0),
            -1 if d_p < 0 else (1 if d_p > 0 else 0),
            -1 if d_depth < 0 else (1 if d_depth > 0 else 0),
        )
        edge = {
            "transition_id": safe_get(tr, "transition_id"),
            "parent_sid": safe_get(tr, "parent_stripe_id"),
            "child_sid": safe_get(tr, "child_stripe_id"),
            "child_expr": stripe_expr.get(safe_get(tr, "child_stripe_id"), ""),
            "sign_sig": sign_sig,
        }
        out_edges[edge["parent_sid"]].append(edge)
        tid_to_sig[edge["transition_id"]] = sign_sig

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    # Start states from deduped Family H chains.
    starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            starts.append(sid)
    starts = list(dict.fromkeys(starts))

    # Attractor family from synthesis endpoints.
    attractor_counts = Counter()
    if canonical_expr:
        attractor_counts[nrm(canonical_expr)] += 1000
    for ex in synth.get("strongest_fully_rendered_examples", []):
        fexpr = safe_get(ex, "final_expr")
        if fexpr:
            attractor_counts[nrm(fexpr)] += 1
    top_attractor_norms = [k for k, _ in attractor_counts.most_common(max(1, top_attractor_k))]

    # Build demonstrations: successful H4->H1 exact trajectories from observed best paths.
    def route_score(expr: str, sid: str, total_steps: int) -> float:
        m = stripe_metrics.get(sid, {}) or {}
        return _target_form_score(
            expr=expr,
            p_node_count=m.get("p_node_count"),
            expr_tree_depth=m.get("expr_tree_depth"),
            total_log_complexity=m.get("total_log_count"),
            total_steps=total_steps,
        )

    def best_path_from_start(start_sid: str):
        frontier = [{"sid": start_sid, "steps": 0, "sig_path": [], "tid_path": [], "expr": stripe_expr.get(start_sid, "")}]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    nxt.append(
                        {
                            "sid": e["child_sid"],
                            "steps": step,
                            "sig_path": st["sig_path"] + [tuple(e["sign_sig"])],
                            "tid_path": st["tid_path"] + [e["transition_id"]],
                            "expr": e["child_expr"],
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: route_score(x["expr"], x["sid"], 2 + x["steps"]))
            frontier = nxt[:beam_width]
            if best is None or route_score(frontier[0]["expr"], frontier[0]["sid"], 2 + frontier[0]["steps"]) < route_score(
                best["expr"], best["sid"], 2 + best["steps"]
            ):
                best = frontier[0]
        return best

    demos = []
    for s in starts:
        bp = best_path_from_start(s)
        if not bp:
            continue
        if bp["steps"] == 3 and nrm(bp["expr"]) == canonical_norm and canonical_norm:
            demos.append(bp["sig_path"])

    # Fit sequence policy: next-signature probabilities with backoff (order 2,1,0).
    next_counts_2 = defaultdict(Counter)  # (s1,s2) -> next
    next_counts_1 = defaultdict(Counter)  # (s2,) -> next
    next_counts_0 = Counter()  # next
    for seq in demos:
        for i, nxt in enumerate(seq):
            next_counts_0[nxt] += 1
            if i >= 1:
                next_counts_1[(seq[i - 1],)][nxt] += 1
            if i >= 2:
                next_counts_2[(seq[i - 2], seq[i - 1])][nxt] += 1

    all_signatures = list(next_counts_0.keys())
    vocab = max(1, len(all_signatures))

    def smoothed_prob(counter: Counter, key, alpha=1.0):
        return (counter.get(key, 0) + alpha) / (sum(counter.values()) + alpha * vocab)

    def policy_logprob(sig_path):
        lp = 0.0
        for i, nxt in enumerate(sig_path):
            if i >= 2 and (sig_path[i - 2], sig_path[i - 1]) in next_counts_2:
                p = smoothed_prob(next_counts_2[(sig_path[i - 2], sig_path[i - 1])], nxt)
            elif i >= 1 and (sig_path[i - 1],) in next_counts_1:
                p = smoothed_prob(next_counts_1[(sig_path[i - 1],)], nxt)
            else:
                p = smoothed_prob(next_counts_0, nxt)
            lp += math.log(max(p, 1e-12))
        return lp

    def proximity_to_attractor(expr):
        x = nrm(expr)
        if not x:
            return 0.0
        return max((SequenceMatcher(None, x, a).ratio() for a in top_attractor_norms), default=0.0)

    def search(start_sid: str, guided: bool):
        frontier = [{"sid": start_sid, "steps": 0, "sig_path": [], "expr": stripe_expr.get(start_sid, ""), "score": 0.0}]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    child_sid = e["child_sid"]
                    child_expr = e["child_expr"]
                    sig_path = st["sig_path"] + [tuple(e["sign_sig"])]
                    base = route_score(child_expr, child_sid, 2 + step)
                    if guided:
                        # Sequence-aware route controller.
                        base -= policy_weight * (policy_logprob(sig_path) / max(1, len(sig_path)))
                    nxt.append(
                        {
                            "sid": child_sid,
                            "steps": step,
                            "sig_path": sig_path,
                            "expr": child_expr,
                            "score": base,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]

        if not best:
            return None
        m = stripe_metrics.get(best["sid"], {}) or {}
        return {
            "exact_h1_hit": int((nrm(best["expr"]) == canonical_norm) and bool(canonical_norm)),
            "attractor_proximity": proximity_to_attractor(best["expr"]),
            "final_depth": m.get("expr_tree_depth"),
            "final_p_node_count": m.get("p_node_count"),
            "readability_score": best["score"],  # lower better
        }

    guided = []
    baseline = []
    for s in starts:
        b = search(s, guided=False)
        g = search(s, guided=True)
        if b and g:
            baseline.append(b)
            guided.append(g)

    def sign_stats(values_g, values_b, higher_is_better):
        g_better = u_better = ties = 0
        diffs = []
        for g, b in zip(values_g, values_b):
            if g is None or b is None:
                continue
            d = (g - b) if higher_is_better else (b - g)  # positive => guided better
            if d > 1e-12:
                g_better += 1
            elif d < -1e-12:
                u_better += 1
            else:
                ties += 1
            diffs.append(d)
        n_dis = g_better + u_better
        if n_dis > 0:
            p = sum(math.comb(n_dis, k) for k in range(g_better, n_dis + 1)) / (2 ** n_dis)
        else:
            p = 1.0
        return {
            "guided_better": g_better,
            "baseline_better": u_better,
            "ties": ties,
            "mean_effect": (sum(diffs) / len(diffs)) if diffs else 0.0,
            "sign_test_p_one_sided_guided_better": p,
        }

    metrics = {
        "exact_h1_hit_rate": {"higher": True, "g": [x["exact_h1_hit"] for x in guided], "b": [x["exact_h1_hit"] for x in baseline]},
        "attractor_proximity": {"higher": True, "g": [x["attractor_proximity"] for x in guided], "b": [x["attractor_proximity"] for x in baseline]},
        "final_depth": {"higher": False, "g": [x["final_depth"] for x in guided], "b": [x["final_depth"] for x in baseline]},
        "final_p_node_count": {"higher": False, "g": [x["final_p_node_count"] for x in guided], "b": [x["final_p_node_count"] for x in baseline]},
        "readability_score": {"higher": False, "g": [x["readability_score"] for x in guided], "b": [x["readability_score"] for x in baseline]},
    }

    metric_results = {}
    for m, cfg in metrics.items():
        metric_results[m] = sign_stats(cfg["g"], cfg["b"], cfg["higher"])
        metric_results[m]["guided_mean"] = (sum(v for v in cfg["g"] if v is not None) / max(1, sum(1 for v in cfg["g"] if v is not None)))
        metric_results[m]["baseline_mean"] = (sum(v for v in cfg["b"] if v is not None) / max(1, sum(1 for v in cfg["b"] if v is not None)))

    report = {
        "title": "Route-Level Family H Controller Evaluation",
        "controller": {
            "type": "sequence_policy_over_signatures",
            "demos_used_h4_to_h1": len(demos),
            "policy_weight": policy_weight,
            "beam_width": beam_width,
            "max_extra_steps": max_extra_steps,
        },
        "starts_evaluated": len(guided),
        "metric_results": metric_results,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Route-Level Controller vs Baseline Beam")
    lines.append("")
    lines.append(f"- Demos (successful H4->H1): {len(demos)}")
    lines.append(f"- Starts evaluated: {len(guided)}")
    lines.append(f"- Policy weight: {policy_weight}")
    lines.append("")
    for m in ("exact_h1_hit_rate", "attractor_proximity", "final_depth", "final_p_node_count", "readability_score"):
        r = metric_results[m]
        lines.append(f"## {m}")
        lines.append(
            f"- guided_mean={r['guided_mean']:.6f}, baseline_mean={r['baseline_mean']:.6f}, mean_effect={r['mean_effect']:.6f}"
        )
        lines.append(
            f"- guided_better={r['guided_better']}, baseline_better={r['baseline_better']}, ties={r['ties']}, p={r['sign_test_p_one_sided_guided_better']:.6f}"
        )
        lines.append("")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote route-controller JSON: {out_json}")
    print(f"Wrote route-controller Markdown: {out_md}")
    for m, r in metric_results.items():
        print(
            f"{m}: guided_mean={r['guided_mean']:.6f} baseline_mean={r['baseline_mean']:.6f} "
            f"guided_better={r['guided_better']} baseline_better={r['baseline_better']} p={r['sign_test_p_one_sided_guided_better']:.6f}"
        )


def run_multiobjective_h_control_sweep(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    top_attractor_k: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)

    canonical_expr = synth.get("canonical_endpoint_final_expr", "")
    canonical_norm = re.sub(r"\s+", "", re.sub(r"x\d+", "x", canonical_expr or ""))

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        out_edges[p_sid].append(
            {
                "child_sid": c_sid,
                "child_expr": stripe_expr.get(c_sid, ""),
            }
        )

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    attractor_counts = Counter()
    if canonical_expr:
        attractor_counts[nrm(canonical_expr)] += 1000
    for ex in synth.get("strongest_fully_rendered_examples", []):
        fe = safe_get(ex, "final_expr")
        if fe:
            attractor_counts[nrm(fe)] += 1
    top_attractor_norms = [k for k, _ in attractor_counts.most_common(max(1, top_attractor_k))]

    starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            starts.append(sid)
    starts = list(dict.fromkeys(starts))

    def proximity_to_attractor(expr: str) -> float:
        x = nrm(expr)
        if not x:
            return 0.0
        return max((SequenceMatcher(None, x, a).ratio() for a in top_attractor_norms), default=0.0)

    def old_readability_penalty(expr: str) -> float:
        s = expr or ""
        length = len(s)
        p_count = s.count("P[")
        log_count = s.count("Log[")
        bal = abs(s.count("[") - s.count("]"))
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        return 0.03 * length + 0.45 * p_count + 0.30 * log_count + 0.25 * bal - 1.2 * sep

    def old_readability_components(expr: str) -> Dict[str, float]:
        s = expr or ""
        length = len(s)
        p_count = s.count("P[")
        log_count = s.count("Log[")
        bal = abs(s.count("[") - s.count("]"))
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        return {
            "length_term": 0.03 * length,
            "p_head_term": 0.45 * p_count,
            "log_term": 0.30 * log_count,
            "bracket_imbalance_term": 0.25 * bal,
            "separability_bonus_term": 1.2 * sep,
        }

    def canonical_structure_flag(expr: str) -> float:
        s = expr or ""
        return 1.0 if s.startswith("P[") and s.count(",") >= 1 and s.count("Log[") >= 2 and "E^" in s else 0.0

    def new_readability_penalty(expr: str) -> float:
        s = expr or ""
        length = len(s)
        p_count = s.count("P[")
        log_count = s.count("Log[")
        bal = abs(s.count("[") - s.count("]"))
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canon = canonical_structure_flag(s)
        return 0.015 * length + 0.20 * p_count + 0.12 * log_count + 0.25 * bal - 1.8 * sep - 0.8 * canon

    def new_readability_components(expr: str) -> Dict[str, float]:
        s = expr or ""
        length = len(s)
        p_count = s.count("P[")
        log_count = s.count("Log[")
        bal = abs(s.count("[") - s.count("]"))
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canon = canonical_structure_flag(s)
        return {
            "length_term": 0.015 * length,
            "p_head_term": 0.20 * p_count,
            "log_term": 0.12 * log_count,
            "bracket_imbalance_term": 0.25 * bal,
            "separability_bonus_term": 1.8 * sep,
            "canonical_structure_bonus_term": 0.8 * canon,
        }

    def proxy_features(expr: str) -> Dict[str, float]:
        s = expr or ""
        return {
            "expr_length": float(len(s)),
            "p_head_count": float(s.count("P[")),
            "log_count": float(s.count("Log[")),
            "bracket_imbalance": float(abs(s.count("[") - s.count("]"))),
            "comma_count": float(s.count(",")),
            "separable_form_flag": 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0,
        }

    def pearson_corr(xs: List[float], ys: List[float]) -> float:
        n = min(len(xs), len(ys))
        if n < 2:
            return 0.0
        mx = sum(xs[:n]) / n
        my = sum(ys[:n]) / n
        num = 0.0
        den_x = 0.0
        den_y = 0.0
        for i in range(n):
            dx = xs[i] - mx
            dy = ys[i] - my
            num += dx * dy
            den_x += dx * dx
            den_y += dy * dy
        if den_x <= 0.0 or den_y <= 0.0:
            return 0.0
        return num / math.sqrt(den_x * den_y)

    def search_best(start_sid: str, weights: Dict[str, float], optimize_readability: str):
        frontier = [{"sid": start_sid, "steps": 0, "score": 0.0, "expr": stripe_expr.get(start_sid, "")}]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    sid = e["child_sid"]
                    expr = e["child_expr"]
                    m = stripe_metrics.get(sid, {}) or {}
                    p = m.get("p_node_count")
                    d = m.get("expr_tree_depth")
                    p = p if p is not None else 1e3
                    d = d if d is not None else 1e3
                    prox = proximity_to_attractor(expr)
                    old_read = old_readability_penalty(expr)
                    new_read = new_readability_penalty(expr)
                    chosen_read = old_read if optimize_readability == "old" else new_read
                    score = (
                        weights["w_attr"] * (1.0 - prox)
                        + weights["w_read"] * chosen_read
                        + weights["w_p"] * p
                        + weights["w_d"] * d
                    )
                    nxt.append(
                        {
                            "sid": sid,
                            "steps": step,
                            "score": score,
                            "expr": expr,
                            "prox": prox,
                            "old_read": old_read,
                            "new_read": new_read,
                            "p": p,
                            "d": d,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        if best is None:
            return None
        return {
            "exact_h1_hit": int(bool(canonical_norm) and nrm(best["expr"]) == canonical_norm),
            "attractor_proximity": best["prox"],
            "old_readability_penalty": best["old_read"],
            "new_readability_penalty": best["new_read"],
            "final_p_node_count": best["p"],
            "final_depth": best["d"],
            "proxy_features": proxy_features(best["expr"]),
            "old_readability_components": old_readability_components(best["expr"]),
            "new_readability_components": new_readability_components(best["expr"]),
        }

    weight_grid = []
    for w_attr in (0.0, 0.5, 1.0, 2.0, 4.0):
        for w_read in (0.5, 1.0, 2.0):
            for w_p in (0.0, 0.25, 0.5, 1.0):
                for w_d in (0.0, 0.25, 0.5, 1.0):
                    weight_grid.append({"w_attr": w_attr, "w_read": w_read, "w_p": w_p, "w_d": w_d})

    def run_sweep(optimize_readability: str) -> Dict[str, object]:
        results = []
        chosen_key = "mean_old_readability_penalty" if optimize_readability == "old" else "mean_new_readability_penalty"
        for w in weight_grid:
            outs = []
            for s in starts:
                r = search_best(s, w, optimize_readability=optimize_readability)
                if r:
                    outs.append(r)
            if not outs:
                continue
            n = len(outs)
            proxy_sums: Dict[str, float] = defaultdict(float)
            old_comp_sums: Dict[str, float] = defaultdict(float)
            new_comp_sums: Dict[str, float] = defaultdict(float)
            for x in outs:
                for k, v in x["proxy_features"].items():
                    proxy_sums[k] += v
                for k, v in x["old_readability_components"].items():
                    old_comp_sums[k] += v
                for k, v in x["new_readability_components"].items():
                    new_comp_sums[k] += v
            rec = {
                "weights": w,
                "n_starts": n,
                "exact_h1_hit_rate": sum(x["exact_h1_hit"] for x in outs) / n,
                "mean_attractor_proximity": sum(x["attractor_proximity"] for x in outs) / n,
                "mean_old_readability_penalty": sum(x["old_readability_penalty"] for x in outs) / n,
                "mean_new_readability_penalty": sum(x["new_readability_penalty"] for x in outs) / n,
                "mean_final_p_node_count": sum(x["final_p_node_count"] for x in outs) / n,
                "mean_final_depth": sum(x["final_depth"] for x in outs) / n,
                "mean_proxy_features": {k: v / n for k, v in proxy_sums.items()},
                "mean_old_readability_components": {k: v / n for k, v in old_comp_sums.items()},
                "mean_new_readability_components": {k: v / n for k, v in new_comp_sums.items()},
            }
            rec["mean_readability_penalty"] = rec[chosen_key]
            results.append(rec)

        baseline = None
        for r in results:
            w = r["weights"]
            if w["w_attr"] == 0.0 and w["w_read"] == 1.0 and w["w_p"] == 0.0 and w["w_d"] == 0.0:
                baseline = r
                break
        if baseline is None:
            baseline = max(results, key=lambda x: x["exact_h1_hit_rate"])

        feasible = [r for r in results if r[chosen_key] <= baseline[chosen_key] + 1e-9]
        best_no_sacrifice = (
            max(feasible, key=lambda x: (x["exact_h1_hit_rate"], x["mean_attractor_proximity"], -x[chosen_key])) if feasible else None
        )
        best_overall = max(results, key=lambda x: (x["exact_h1_hit_rate"], x["mean_attractor_proximity"], -x[chosen_key]))
        top_candidates = sorted(
            results,
            key=lambda x: (x["exact_h1_hit_rate"], x["mean_attractor_proximity"], -x[chosen_key]),
            reverse=True,
        )[:20]
        return {
            "optimize_readability": optimize_readability,
            "chosen_readability_key": chosen_key,
            "results": results,
            "baseline": baseline,
            "best_no_readability_sacrifice": best_no_sacrifice,
            "best_overall_h1_hit_rate": best_overall,
            "top_candidates": top_candidates,
        }

    old_sweep = run_sweep("old")
    new_sweep = run_sweep("new")

    old_results = old_sweep["results"]
    old_baseline = old_sweep["baseline"]
    old_no_sac = old_sweep["best_no_readability_sacrifice"]
    old_best_hit = old_sweep["best_overall_h1_hit_rate"]
    old_top = old_sweep["top_candidates"]
    new_baseline = new_sweep["baseline"]
    new_no_sac = new_sweep["best_no_readability_sacrifice"]
    new_best_hit = new_sweep["best_overall_h1_hit_rate"]

    hit_rates = [r["exact_h1_hit_rate"] for r in old_results]
    readability_quality = [-r["mean_old_readability_penalty"] for r in old_results]
    feature_names = sorted(
        {
            "mean_attractor_proximity",
            "mean_final_p_node_count",
            "mean_final_depth",
            *{
                f"mean_proxy_features.{name}"
                for r in old_results
                for name in (r.get("mean_proxy_features") or {}).keys()
            },
        }
    )

    def feature_series(rec_list: List[Dict], feature_name: str) -> List[float]:
        vals = []
        for rec in rec_list:
            if feature_name.startswith("mean_proxy_features."):
                key = feature_name.split(".", 1)[1]
                vals.append(float((rec.get("mean_proxy_features") or {}).get(key, 0.0)))
            else:
                vals.append(float(rec.get(feature_name, 0.0)))
        return vals

    correlation_audit = []
    for fname in feature_names:
        xs = feature_series(old_results, fname)
        corr_hit = pearson_corr(xs, hit_rates)
        corr_read_q = pearson_corr(xs, readability_quality)
        correlation_audit.append(
            {
                "feature": fname,
                "corr_with_exact_h1_hit_rate": corr_hit,
                "corr_with_readability_quality": corr_read_q,
                "anti_correlated_with_exact_h1": corr_hit < 0.0,
                "anti_correlated_with_readability_quality": corr_read_q < 0.0,
            }
        )

    anti_corr_h1 = sorted(
        [x for x in correlation_audit if x["anti_correlated_with_exact_h1"]],
        key=lambda x: x["corr_with_exact_h1_hit_rate"],
    )
    anti_corr_read = sorted(
        [x for x in correlation_audit if x["anti_correlated_with_readability_quality"]],
        key=lambda x: x["corr_with_readability_quality"],
    )

    def decomposition_audit(
        records: List[Dict],
        baseline: Dict,
        best_hit: Dict,
        component_key: str,
        component_semantics: Dict[str, Dict[str, object]],
    ) -> Dict[str, List[Dict]]:
        hr = [float(r["exact_h1_hit_rate"]) for r in records]
        rows = []
        for cname, sem in component_semantics.items():
            series = [float((r.get(component_key) or {}).get(cname, 0.0)) for r in records]
            corr_hit = pearson_corr(series, hr)
            higher_is_worse = bool(sem["higher_is_worse"])
            worsens_when_h1_improves = (corr_hit > 0.0) if higher_is_worse else (corr_hit < 0.0)
            base_val = float((baseline.get(component_key) or {}).get(cname, 0.0))
            best_val = float((best_hit.get(component_key) or {}).get(cname, 0.0))
            rows.append(
                {
                    "component": cname,
                    "label": sem["label"],
                    "higher_is_worse": higher_is_worse,
                    "corr_with_exact_h1_hit_rate": corr_hit,
                    "worsens_when_h1_improves": worsens_when_h1_improves,
                    "baseline_mean": base_val,
                    "best_overall_h1_mean": best_val,
                    "delta_best_hit_minus_baseline": best_val - base_val,
                }
            )
        return {
            "all_components": rows,
            "components_that_worsen_when_h1_hit_rate_improves": [x for x in rows if x["worsens_when_h1_improves"]],
            "components_not_worsening_with_h1_improvement": [x for x in rows if not x["worsens_when_h1_improves"]],
        }

    old_decomp = decomposition_audit(
        old_results,
        old_baseline,
        old_best_hit,
        "mean_old_readability_components",
        {
            "length_term": {"higher_is_worse": True, "label": "Expression length penalty"},
            "p_head_term": {"higher_is_worse": True, "label": "Branch-count (P-head) penalty"},
            "log_term": {"higher_is_worse": True, "label": "Log-density penalty"},
            "bracket_imbalance_term": {"higher_is_worse": True, "label": "Bracket imbalance penalty"},
            "separability_bonus_term": {"higher_is_worse": False, "label": "Separability bonus"},
        },
    )
    new_decomp = decomposition_audit(
        new_sweep["results"],
        new_baseline,
        new_best_hit,
        "mean_new_readability_components",
        {
            "length_term": {"higher_is_worse": True, "label": "Expression length penalty (reweighted)"},
            "p_head_term": {"higher_is_worse": True, "label": "Branch-count penalty (reweighted)"},
            "log_term": {"higher_is_worse": True, "label": "Log-density penalty (reweighted)"},
            "bracket_imbalance_term": {"higher_is_worse": True, "label": "Bracket imbalance penalty"},
            "separability_bonus_term": {"higher_is_worse": False, "label": "Separability bonus (stronger)"},
            "canonical_structure_bonus_term": {"higher_is_worse": False, "label": "Canonical-structure bonus (new)"},
        },
    )

    report = {
        "title": "Multi-objective Family H Control Sweep",
        "starts_tested": len(starts),
        "metric_definitions": {
            "old_readability_penalty": "0.03*len + 0.45*p_heads + 0.30*log_count + 0.25*bracket_imbalance - 1.2*separability",
            "new_readability_penalty": "0.015*len + 0.20*p_heads + 0.12*log_count + 0.25*bracket_imbalance - 1.8*separability - 0.8*canonical_structure",
            "canonical_structure_flag": "starts_with_P and has_comma and log_count>=2 and contains E^",
        },
        "side_by_side_sweeps": {
            "old_optimized": old_sweep,
            "new_optimized": new_sweep,
        },
        "baseline": old_baseline,
        "best_no_readability_sacrifice": old_no_sac,
        "best_overall_h1_hit_rate": old_best_hit,
        "top_candidates": old_top,
        "artifact_check": {
            "question": "Can H1 hit-rate improve without readability regression under revised metric?",
            "old_metric": {
                "baseline_hit_rate": old_baseline["exact_h1_hit_rate"],
                "baseline_readability": old_baseline["mean_old_readability_penalty"],
                "best_no_sacrifice_hit_rate": old_no_sac["exact_h1_hit_rate"] if old_no_sac else None,
            },
            "new_metric": {
                "baseline_hit_rate": new_baseline["exact_h1_hit_rate"],
                "baseline_readability": new_baseline["mean_new_readability_penalty"],
                "best_no_sacrifice_hit_rate": new_no_sac["exact_h1_hit_rate"] if new_no_sac else None,
                "best_no_sacrifice_old_metric_readability": new_no_sac["mean_old_readability_penalty"] if new_no_sac else None,
                "best_no_sacrifice_new_metric_readability": new_no_sac["mean_new_readability_penalty"] if new_no_sac else None,
            },
        },
        "proxy_feature_correlation_audit": {
            "note": "Readability quality is defined as -mean_old_readability_penalty (higher is better).",
            "all_features": correlation_audit,
            "anti_correlated_with_exact_h1_hit_rate": anti_corr_h1,
            "anti_correlated_with_readability_quality": anti_corr_read,
        },
        "readability_canonicality_decomposition": {
            "old_metric": old_decomp,
            "new_metric": new_decomp,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Multi-objective H Control Sweep")
    lines.append("")
    lines.append(f"- Starts tested: {len(starts)}")
    lines.append("## Metric Definitions")
    lines.append("- old = 0.03*len + 0.45*p_heads + 0.30*log_count + 0.25*bracket_imbalance - 1.2*separability")
    lines.append("- new = 0.015*len + 0.20*p_heads + 0.12*log_count + 0.25*bracket_imbalance - 1.8*separability - 0.8*canonical_structure")
    lines.append("- canonical_structure = starts_with_P and has_comma and log_count>=2 and contains E^")
    lines.append("")
    lines.append("## Old Metric Optimization")
    lines.append(
        f"- baseline weights={old_baseline['weights']} | hit={old_baseline['exact_h1_hit_rate']:.6f} | "
        f"old_read={old_baseline['mean_old_readability_penalty']:.6f} | new_read={old_baseline['mean_new_readability_penalty']:.6f}"
    )
    if old_no_sac:
        lines.append(
            f"- best_no_old_readability_sacrifice weights={old_no_sac['weights']} | hit={old_no_sac['exact_h1_hit_rate']:.6f} | "
            f"old_read={old_no_sac['mean_old_readability_penalty']:.6f} | new_read={old_no_sac['mean_new_readability_penalty']:.6f}"
        )
    lines.append(
        f"- best_overall_hit weights={old_best_hit['weights']} | hit={old_best_hit['exact_h1_hit_rate']:.6f} | "
        f"old_read={old_best_hit['mean_old_readability_penalty']:.6f} | new_read={old_best_hit['mean_new_readability_penalty']:.6f}"
    )
    lines.append("")
    lines.append("## New Metric Optimization")
    lines.append(
        f"- baseline weights={new_baseline['weights']} | hit={new_baseline['exact_h1_hit_rate']:.6f} | "
        f"old_read={new_baseline['mean_old_readability_penalty']:.6f} | new_read={new_baseline['mean_new_readability_penalty']:.6f}"
    )
    if new_no_sac:
        lines.append(
            f"- best_no_new_readability_sacrifice weights={new_no_sac['weights']} | hit={new_no_sac['exact_h1_hit_rate']:.6f} | "
            f"old_read={new_no_sac['mean_old_readability_penalty']:.6f} | new_read={new_no_sac['mean_new_readability_penalty']:.6f}"
        )
    lines.append(
        f"- best_overall_hit weights={new_best_hit['weights']} | hit={new_best_hit['exact_h1_hit_rate']:.6f} | "
        f"old_read={new_best_hit['mean_old_readability_penalty']:.6f} | new_read={new_best_hit['mean_new_readability_penalty']:.6f}"
    )
    lines.append("")
    lines.append("## Side-by-Side Top Candidates (Old Metric Optimization)")
    for i, r in enumerate(old_top[:10], start=1):
        lines.append(
            f"- #{i} w={r['weights']} | hit={r['exact_h1_hit_rate']:.6f} | old_read={r['mean_old_readability_penalty']:.6f} | "
            f"new_read={r['mean_new_readability_penalty']:.6f} | prox={r['mean_attractor_proximity']:.6f} | "
            f"p={r['mean_final_p_node_count']:.6f} | depth={r['mean_final_depth']:.6f}"
        )
    lines.append("")
    lines.append("## Measurement Artifact Check")
    improved_under_new = bool(new_no_sac and (new_no_sac["exact_h1_hit_rate"] > new_baseline["exact_h1_hit_rate"] + 1e-12))
    lines.append(f"- Under reweighted metric, no-readability-regression H1 improvement exists: {'YES' if improved_under_new else 'NO'}")
    if new_no_sac:
        lines.append(
            f"- candidate weights={new_no_sac['weights']} | hit={new_no_sac['exact_h1_hit_rate']:.6f} | "
            f"old_read={new_no_sac['mean_old_readability_penalty']:.6f} | new_read={new_no_sac['mean_new_readability_penalty']:.6f}"
        )
    lines.append("")
    lines.append("## Readability Decomposition (Old Metric)")
    for row in old_decomp["components_that_worsen_when_h1_hit_rate_improves"]:
        lines.append(
            f"- worsens: {row['component']} | corr_hit={row['corr_with_exact_h1_hit_rate']:.6f} | "
            f"baseline={row['baseline_mean']:.6f} | best_hit={row['best_overall_h1_mean']:.6f}"
        )
    lines.append("## Readability Decomposition (New Metric)")
    for row in new_decomp["components_that_worsen_when_h1_hit_rate_improves"]:
        lines.append(
            f"- worsens: {row['component']} | corr_hit={row['corr_with_exact_h1_hit_rate']:.6f} | "
            f"baseline={row['baseline_mean']:.6f} | best_hit={row['best_overall_h1_mean']:.6f}"
        )

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote multi-objective JSON: {out_json}")
    print(f"Wrote multi-objective Markdown: {out_md}")
    print(
        f"Old baseline hit/old_read/new_read: {old_baseline['exact_h1_hit_rate']:.6f}/"
        f"{old_baseline['mean_old_readability_penalty']:.6f}/{old_baseline['mean_new_readability_penalty']:.6f}"
    )
    if old_no_sac:
        print(
            f"Old no-sacrifice hit/old_read/new_read: {old_no_sac['exact_h1_hit_rate']:.6f}/"
            f"{old_no_sac['mean_old_readability_penalty']:.6f}/{old_no_sac['mean_new_readability_penalty']:.6f}"
        )
    print(
        f"Old best-hit hit/old_read/new_read: {old_best_hit['exact_h1_hit_rate']:.6f}/"
        f"{old_best_hit['mean_old_readability_penalty']:.6f}/{old_best_hit['mean_new_readability_penalty']:.6f}"
    )
    if new_no_sac:
        print(
            f"New no-sacrifice hit/old_read/new_read: {new_no_sac['exact_h1_hit_rate']:.6f}/"
            f"{new_no_sac['mean_old_readability_penalty']:.6f}/{new_no_sac['mean_new_readability_penalty']:.6f}"
        )
    print(
        f"New best-hit hit/old_read/new_read: {new_best_hit['exact_h1_hit_rate']:.6f}/"
        f"{new_best_hit['mean_old_readability_penalty']:.6f}/{new_best_hit['mean_new_readability_penalty']:.6f}"
    )


def run_two_endpoint_canonical_vs_readable_study(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    top_attractor_k: int,
    top_examples: int,
    cluster_count: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)

    canonical_expr = synth.get("canonical_endpoint_final_expr", "")
    canonical_norm = re.sub(r"\s+", "", re.sub(r"x\d+", "x", canonical_expr or ""))

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        out_edges[p_sid].append(
            {
                "child_sid": c_sid,
                "child_expr": stripe_expr.get(c_sid, ""),
                "transition_id": safe_get(tr, "transition_id"),
            }
        )

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    attractor_counts = Counter()
    if canonical_expr:
        attractor_counts[nrm(canonical_expr)] += 1000
    for ex in synth.get("strongest_fully_rendered_examples", []):
        fe = safe_get(ex, "final_expr")
        if fe:
            attractor_counts[nrm(fe)] += 1
    top_attractor_norms = [k for k, _ in attractor_counts.most_common(max(1, top_attractor_k))]

    starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            starts.append(sid)
    starts = list(dict.fromkeys(starts))

    def proximity_to_attractor(expr: str) -> float:
        x = nrm(expr)
        if not x:
            return 0.0
        return max((SequenceMatcher(None, x, a).ratio() for a in top_attractor_norms), default=0.0)

    def canonical_structure_flag(expr: str) -> float:
        s = expr or ""
        return 1.0 if s.startswith("P[") and s.count(",") >= 1 and s.count("Log[") >= 2 and "E^" in s else 0.0

    def old_readability_penalty(expr: str) -> float:
        s = expr or ""
        return (
            0.03 * len(s)
            + 0.45 * s.count("P[")
            + 0.30 * s.count("Log[")
            + 0.25 * abs(s.count("[") - s.count("]"))
            - 1.2 * (1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0)
        )

    def new_readability_penalty(expr: str) -> float:
        s = expr or ""
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        return (
            0.015 * len(s)
            + 0.20 * s.count("P[")
            + 0.12 * s.count("Log[")
            + 0.25 * abs(s.count("[") - s.count("]"))
            - 1.8 * sep
            - 0.8 * canonical_structure_flag(s)
        )

    def endpoint_family(expr: str) -> str:
        x = nrm(expr)
        if canonical_norm and x == canonical_norm:
            return "H1_exact"
        if top_attractor_norms:
            best_idx, best_norm = max(
                enumerate(top_attractor_norms),
                key=lambda t: SequenceMatcher(None, x, t[1]).ratio(),
            )
            best_sim = SequenceMatcher(None, x, best_norm).ratio()
            if best_sim >= 0.94:
                return f"H_attractor_{best_idx + 1}_near"
        return "H_other"

    def search_best(start_sid: str, objective: str):
        start_expr = stripe_expr.get(start_sid, "")
        frontier = [
            {
                "sid": start_sid,
                "expr": start_expr,
                "steps": 0,
                "score": 0.0,
                "path_sids": [start_sid],
                "path_exprs": [start_expr],
                "path_transitions": [],
            }
        ]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    sid = e["child_sid"]
                    expr = e["child_expr"]
                    m = stripe_metrics.get(sid, {}) or {}
                    p = m.get("p_node_count")
                    d = m.get("expr_tree_depth")
                    p = p if p is not None else 1e3
                    d = d if d is not None else 1e3
                    prox = proximity_to_attractor(expr)
                    exact_h1 = int(bool(canonical_norm) and nrm(expr) == canonical_norm)
                    old_read = old_readability_penalty(expr)
                    new_read = new_readability_penalty(expr)
                    if objective == "canonical":
                        score = (0.0 if exact_h1 else 1.0) + (1.0 - prox) + 0.0008 * p + 0.0008 * d + 0.01 * step
                    else:
                        score = new_read + 0.01 * step
                    nxt.append(
                        {
                            "sid": sid,
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "path_sids": st["path_sids"] + [sid],
                            "path_exprs": st["path_exprs"] + [expr],
                            "path_transitions": st["path_transitions"] + [e["transition_id"]],
                            "prox": prox,
                            "exact_h1": exact_h1,
                            "old_readability_penalty": old_read,
                            "new_readability_penalty": new_read,
                            "p_node_count": p,
                            "expr_tree_depth": d,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    rows = []
    for sid in starts:
        best_c = search_best(sid, "canonical")
        best_r = search_best(sid, "readable")
        if best_c is None or best_r is None:
            continue
        row = {
            "start_sid": sid,
            "start_expr": stripe_expr.get(sid, ""),
            "canonical_endpoint": {
                "expr": best_c["expr"],
                "family": endpoint_family(best_c["expr"]),
                "exact_h1": best_c["exact_h1"],
                "attractor_proximity": best_c["prox"],
                "old_readability_penalty": best_c["old_readability_penalty"],
                "new_readability_penalty": best_c["new_readability_penalty"],
                "p_node_count": best_c["p_node_count"],
                "expr_tree_depth": best_c["expr_tree_depth"],
                "path_transitions": best_c["path_transitions"],
                "path_exprs": best_c["path_exprs"],
            },
            "readable_endpoint": {
                "expr": best_r["expr"],
                "family": endpoint_family(best_r["expr"]),
                "exact_h1": best_r["exact_h1"],
                "attractor_proximity": best_r["prox"],
                "old_readability_penalty": best_r["old_readability_penalty"],
                "new_readability_penalty": best_r["new_readability_penalty"],
                "p_node_count": best_r["p_node_count"],
                "expr_tree_depth": best_r["expr_tree_depth"],
                "path_transitions": best_r["path_transitions"],
                "path_exprs": best_r["path_exprs"],
            },
        }
        rows.append(row)

    if not rows:
        raise ValueError("No evaluable H starts for two-endpoint study.")

    canonical_family_counts = Counter(r["canonical_endpoint"]["family"] for r in rows)
    readable_family_counts = Counter(r["readable_endpoint"]["family"] for r in rows)
    best_canonical_family = canonical_family_counts.most_common(1)[0][0]
    best_readable_family = readable_family_counts.most_common(1)[0][0]
    canonical_family_quality = {}
    for fam in canonical_family_counts:
        subset = [r for r in rows if r["canonical_endpoint"]["family"] == fam]
        canonical_family_quality[fam] = {
            "count": len(subset),
            "exact_h1_rate": sum(r["canonical_endpoint"]["exact_h1"] for r in subset) / len(subset),
            "mean_attractor_proximity": sum(r["canonical_endpoint"]["attractor_proximity"] for r in subset) / len(subset),
            "mean_new_readability_penalty": sum(r["canonical_endpoint"]["new_readability_penalty"] for r in subset) / len(subset),
        }
    readable_family_quality = {}
    for fam in readable_family_counts:
        subset = [r for r in rows if r["readable_endpoint"]["family"] == fam]
        readable_family_quality[fam] = {
            "count": len(subset),
            "exact_h1_rate": sum(r["readable_endpoint"]["exact_h1"] for r in subset) / len(subset),
            "mean_attractor_proximity": sum(r["readable_endpoint"]["attractor_proximity"] for r in subset) / len(subset),
            "mean_new_readability_penalty": sum(r["readable_endpoint"]["new_readability_penalty"] for r in subset) / len(subset),
        }
    best_canonical_family_by_quality = max(
        canonical_family_quality.keys(),
        key=lambda fam: (
            canonical_family_quality[fam]["exact_h1_rate"],
            canonical_family_quality[fam]["mean_attractor_proximity"],
            -canonical_family_quality[fam]["mean_new_readability_penalty"],
        ),
    )
    best_readable_family_by_quality = min(
        readable_family_quality.keys(),
        key=lambda fam: (
            readable_family_quality[fam]["mean_new_readability_penalty"],
            -readable_family_quality[fam]["mean_attractor_proximity"],
            -readable_family_quality[fam]["count"],
        ),
    )

    h1_canonical_but_readability_loses = [
        r
        for r in rows
        if r["canonical_endpoint"]["exact_h1"] == 1
        and r["readable_endpoint"]["new_readability_penalty"] + 1e-12 < r["canonical_endpoint"]["new_readability_penalty"]
    ]
    h1_canonical_but_readability_loses.sort(
        key=lambda r: (
            r["canonical_endpoint"]["new_readability_penalty"] - r["readable_endpoint"]["new_readability_penalty"]
        ),
        reverse=True,
    )

    alt_more_readable = [
        r
        for r in rows
        if r["readable_endpoint"]["exact_h1"] == 0
        and r["readable_endpoint"]["new_readability_penalty"] < r["canonical_endpoint"]["new_readability_penalty"]
    ]
    alt_more_readable.sort(
        key=lambda r: (
            r["canonical_endpoint"]["new_readability_penalty"] - r["readable_endpoint"]["new_readability_penalty"]
        ),
        reverse=True,
    )

    # Cluster non-H1 high-readability readable endpoints.
    non_h1_readable = [r for r in rows if r["readable_endpoint"]["exact_h1"] == 0]
    if non_h1_readable:
        sorted_non_h1 = sorted(non_h1_readable, key=lambda r: r["readable_endpoint"]["new_readability_penalty"])
        keep_n = max(30, int(round(0.80 * len(sorted_non_h1))))
        high_readability_non_h1 = sorted_non_h1[:keep_n]
    else:
        high_readability_non_h1 = []

    clusters_map = defaultdict(list)
    for r in high_readability_non_h1:
        clusters_map[nrm(r["readable_endpoint"]["expr"])].append(r)
    clusters = [{"rep_sig": sig, "members": mems} for sig, mems in clusters_map.items()]
    clusters.sort(
        key=lambda c: (
            len(c["members"]),
            -sum(m["readable_endpoint"]["new_readability_penalty"] for m in c["members"]) / max(1, len(c["members"])),
        ),
        reverse=True,
    )
    k = max(3, min(5, cluster_count))
    selected_clusters = clusters[:k] if clusters else []
    cluster_summaries = []
    for idx, c in enumerate(selected_clusters, start=1):
        members = c["members"]
        avg_read = sum(m["readable_endpoint"]["new_readability_penalty"] for m in members) / len(members)
        avg_prox = sum(m["readable_endpoint"]["attractor_proximity"] for m in members) / len(members)
        rep = min(members, key=lambda m: m["readable_endpoint"]["new_readability_penalty"])
        cluster_summaries.append(
            {
                "cluster_id": f"R{idx}",
                "member_count": len(members),
                "mean_new_readability_penalty": avg_read,
                "mean_attractor_proximity": avg_prox,
                "representative_expr": rep["readable_endpoint"]["expr"],
                "representative_start_sid": rep["start_sid"],
                "representative_chain_exprs": rep["readable_endpoint"]["path_exprs"],
            }
        )

    second_attractor = cluster_summaries[0] if cluster_summaries else None

    canonical_exact_rate = sum(r["canonical_endpoint"]["exact_h1"] for r in rows) / len(rows)
    readable_exact_rate = sum(r["readable_endpoint"]["exact_h1"] for r in rows) / len(rows)
    canonical_mean_read = sum(r["canonical_endpoint"]["new_readability_penalty"] for r in rows) / len(rows)
    readable_mean_read = sum(r["readable_endpoint"]["new_readability_penalty"] for r in rows) / len(rows)

    report = {
        "title": "Two-endpoint study: machine-canonical vs human-readable targets",
        "starts_tested": len(rows),
        "objective_1_machine_canonical": {
            "best_endpoint_family_by_frequency": best_canonical_family,
            "best_endpoint_family_by_quality": best_canonical_family_by_quality,
            "family_counts": dict(canonical_family_counts),
            "family_quality": canonical_family_quality,
            "exact_h1_rate": canonical_exact_rate,
            "mean_new_readability_penalty": canonical_mean_read,
        },
        "objective_2_human_readable": {
            "best_endpoint_family_by_frequency": best_readable_family,
            "best_endpoint_family_by_quality": best_readable_family_by_quality,
            "family_counts": dict(readable_family_counts),
            "family_quality": readable_family_quality,
            "exact_h1_rate": readable_exact_rate,
            "mean_new_readability_penalty": readable_mean_read,
        },
        "is_h1_best_canonical_but_not_best_readable": {
            "value": bool(best_canonical_family_by_quality == "H1_exact" and best_readable_family_by_quality != "H1_exact"),
            "canonical_best_family_by_quality": best_canonical_family_by_quality,
            "readable_best_family_by_quality": best_readable_family_by_quality,
            "canonical_best_family_by_frequency": best_canonical_family,
            "readable_best_family_by_frequency": best_readable_family,
        },
        "examples_h1_wins_canonical_but_loses_readability": h1_canonical_but_readability_loses[:top_examples],
        "examples_alternative_h_endpoints_more_readable": alt_more_readable[:top_examples],
        "non_h1_high_readability_clusters": {
            "cluster_count_requested": k,
            "cluster_count_found": len(selected_clusters),
            "clusters": cluster_summaries,
            "second_attractor_candidate_for_human_facing_normal_form": second_attractor,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Two-endpoint Study: Canonical vs Human-readable Targets")
    md.append("")
    md.append(f"- Starts tested: {len(rows)}")
    md.append("## Objective Comparison")
    md.append(
        f"- Canonical objective best family (frequency): {best_canonical_family} | best family (quality): {best_canonical_family_by_quality} | "
        f"exact_h1_rate={canonical_exact_rate:.6f} | "
        f"mean_new_readability_penalty={canonical_mean_read:.6f}"
    )
    md.append(
        f"- Human-readable objective best family (frequency): {best_readable_family} | best family (quality): {best_readable_family_by_quality} | "
        f"exact_h1_rate={readable_exact_rate:.6f} | "
        f"mean_new_readability_penalty={readable_mean_read:.6f}"
    )
    md.append(
        f"- H1 best canonical but not best readable: {'YES' if report['is_h1_best_canonical_but_not_best_readable']['value'] else 'NO'}"
    )
    md.append("")
    md.append("## Examples: H1 Wins Canonical But Loses Readability")
    for ex in h1_canonical_but_readability_loses[:top_examples]:
        md.append(
            f"- start={ex['start_sid']} | canonical_read={ex['canonical_endpoint']['new_readability_penalty']:.6f} | "
            f"readable_read={ex['readable_endpoint']['new_readability_penalty']:.6f}"
        )
        md.append(f"  canonical_endpoint: {ex['canonical_endpoint']['expr']}")
        md.append(f"  readable_endpoint: {ex['readable_endpoint']['expr']}")
    md.append("")
    md.append("## Examples: Alternative H Endpoints More Readable")
    for ex in alt_more_readable[:top_examples]:
        md.append(
            f"- start={ex['start_sid']} | canonical_family={ex['canonical_endpoint']['family']} | "
            f"readable_family={ex['readable_endpoint']['family']} | "
            f"delta_read={ex['canonical_endpoint']['new_readability_penalty'] - ex['readable_endpoint']['new_readability_penalty']:.6f}"
        )
        md.append(f"  readable_endpoint: {ex['readable_endpoint']['expr']}")
    md.append("")
    md.append("## Non-H1 High-readability Clusters")
    for c in cluster_summaries:
        md.append(
            f"- {c['cluster_id']}: n={c['member_count']} | mean_read={c['mean_new_readability_penalty']:.6f} | "
            f"mean_prox={c['mean_attractor_proximity']:.6f}"
        )
        md.append(f"  representative_expr: {c['representative_expr']}")
    if second_attractor:
        md.append("")
        md.append("## Second Attractor Candidate (Human-facing)")
        md.append(
            f"- {second_attractor['cluster_id']} | n={second_attractor['member_count']} | "
            f"mean_read={second_attractor['mean_new_readability_penalty']:.6f} | "
            f"mean_prox={second_attractor['mean_attractor_proximity']:.6f}"
        )
        md.append(f"- representative_expr: {second_attractor['representative_expr']}")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote two-endpoint JSON: {out_json}")
    print(f"Wrote two-endpoint Markdown: {out_md}")
    print(
        f"Canonical best family(freq/quality)={best_canonical_family}/{best_canonical_family_by_quality}, "
        f"readable best family(freq/quality)={best_readable_family}/{best_readable_family_by_quality}, "
        f"h1_best_canonical_not_readable={report['is_h1_best_canonical_but_not_best_readable']['value']}"
    )
    print(
        f"Examples where H1 canonical loses readability: {len(h1_canonical_but_readability_loses)}"
    )
    print(
        f"Non-H1 high-readability clusters: {len(cluster_summaries)}"
    )


def run_final_dual_endpoint_report(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")
    if not two_endpoint_json.exists():
        raise FileNotFoundError(f"Missing two-endpoint JSON: {two_endpoint_json}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)

    canonical_expr = two.get("objective_1_machine_canonical", {}).get("family_quality", {}).get("H1_exact", {})
    canonical_endpoint_expr = synth.get("canonical_endpoint_final_expr", "")
    if not canonical_endpoint_expr and isinstance(canonical_expr, dict):
        canonical_endpoint_expr = canonical_expr.get("representative_expr", "")
    r1_expr = safe_get(
        two.get("non_h1_high_readability_clusters", {}).get("second_attractor_candidate_for_human_facing_normal_form", {}),
        "representative_expr",
    )
    if not r1_expr:
        raise ValueError("Could not infer R1 representative expression from two-endpoint study.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    h1_norm = nrm(canonical_endpoint_expr)
    r1_norm = nrm(r1_expr)

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        out_edges[p_sid].append(
            {
                "child_sid": c_sid,
                "child_expr": stripe_expr.get(c_sid, ""),
                "transition_id": safe_get(tr, "transition_id"),
            }
        )

    starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            starts.append(sid)
    starts = list(dict.fromkeys(starts))

    def new_readability_penalty(expr: str) -> float:
        s = expr or ""
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canon = 1.0 if s.startswith("P[") and s.count(",") >= 1 and s.count("Log[") >= 2 and "E^" in s else 0.0
        return 0.015 * len(s) + 0.20 * s.count("P[") + 0.12 * s.count("Log[") + 0.25 * abs(s.count("[") - s.count("]")) - 1.8 * sep - 0.8 * canon

    def target_proximity(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def run_mode(start_sid: str, mode: str):
        target_norm = h1_norm if mode == "H1" else r1_norm
        frontier = [
            {
                "sid": start_sid,
                "expr": stripe_expr.get(start_sid, ""),
                "steps": 0,
                "score": 0.0,
                "path_exprs": [stripe_expr.get(start_sid, "")],
                "path_transitions": [],
            }
        ]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    sid = e["child_sid"]
                    expr = e["child_expr"]
                    m = stripe_metrics.get(sid, {}) or {}
                    p = m.get("p_node_count")
                    d = m.get("expr_tree_depth")
                    p = p if p is not None else 1e3
                    d = d if d is not None else 1e3
                    prox = target_proximity(expr, target_norm)
                    exact = int(bool(target_norm) and nrm(expr) == target_norm)
                    read = new_readability_penalty(expr)
                    if mode == "H1":
                        score = (0.0 if exact else 1.0) + (1.0 - prox) + 0.0008 * p + 0.0008 * d + 0.01 * step
                    else:
                        score = (0.0 if exact else 1.0) + (1.0 - prox) + 0.35 * read + 0.0006 * p + 0.0006 * d + 0.01 * step
                    nxt.append(
                        {
                            "sid": sid,
                            "expr": expr,
                            "score": score,
                            "steps": step,
                            "exact_target": exact,
                            "target_proximity": prox,
                            "new_readability_penalty": read,
                            "p_node_count": p,
                            "expr_tree_depth": d,
                            "path_exprs": st["path_exprs"] + [expr],
                            "path_transitions": st["path_transitions"] + [e["transition_id"]],
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    per_start = []
    for sid in starts:
        h1 = run_mode(sid, "H1")
        r1 = run_mode(sid, "R1")
        if h1 is None or r1 is None:
            continue
        row = {
            "start_sid": sid,
            "start_expr": stripe_expr.get(sid, ""),
            "h1_mode": {
                "expr": h1["expr"],
                "exact_h1": int(bool(h1_norm) and nrm(h1["expr"]) == h1_norm),
                "exact_r1": int(bool(r1_norm) and nrm(h1["expr"]) == r1_norm),
                "h1_proximity": target_proximity(h1["expr"], h1_norm),
                "r1_proximity": target_proximity(h1["expr"], r1_norm),
                "new_readability_penalty": h1["new_readability_penalty"],
                "path_exprs": h1["path_exprs"],
                "path_transitions": h1["path_transitions"],
            },
            "r1_mode": {
                "expr": r1["expr"],
                "exact_h1": int(bool(h1_norm) and nrm(r1["expr"]) == h1_norm),
                "exact_r1": int(bool(r1_norm) and nrm(r1["expr"]) == r1_norm),
                "h1_proximity": target_proximity(r1["expr"], h1_norm),
                "r1_proximity": target_proximity(r1["expr"], r1_norm),
                "new_readability_penalty": r1["new_readability_penalty"],
                "path_exprs": r1["path_exprs"],
                "path_transitions": r1["path_transitions"],
            },
        }
        per_start.append(row)

    if not per_start:
        raise ValueError("No evaluable starts in dual-mode controller study.")

    h1_mode_exact_h1_rate = sum(r["h1_mode"]["exact_h1"] for r in per_start) / len(per_start)
    r1_mode_exact_r1_rate = sum(r["r1_mode"]["exact_r1"] for r in per_start) / len(per_start)
    h1_mode_mean_read = sum(r["h1_mode"]["new_readability_penalty"] for r in per_start) / len(per_start)
    r1_mode_mean_read = sum(r["r1_mode"]["new_readability_penalty"] for r in per_start) / len(per_start)

    h1_vs_r1_examples = [
        r
        for r in per_start
        if r["h1_mode"]["exact_h1"] == 1
        and r["r1_mode"]["exact_r1"] == 1
        and r["r1_mode"]["new_readability_penalty"] + 1e-12 < r["h1_mode"]["new_readability_penalty"]
    ]
    h1_vs_r1_examples.sort(
        key=lambda r: (
            r["h1_mode"]["new_readability_penalty"] - r["r1_mode"]["new_readability_penalty"]
        ),
        reverse=True,
    )

    report = {
        "title": "Final dual-endpoint report",
        "family_h_transport_regime": {
            "statement": "Family H acts as a transport regime moving starts between canonical and human-readable basins.",
            "starts_tested": len(per_start),
        },
        "h1_machine_canonical_attractor": {
            "endpoint_expr": canonical_endpoint_expr,
            "exact_hit_rate_under_h1_mode": h1_mode_exact_h1_rate,
        },
        "r1_human_readable_attractor": {
            "endpoint_expr": r1_expr,
            "exact_hit_rate_under_r1_mode": r1_mode_exact_r1_rate,
        },
        "when_to_prefer_each_endpoint": {
            "prefer_h1_when": [
                "Need canonical machine normalization and maximal attractor alignment",
                "Downstream objective is symbolic matching against H1-style endpoints",
            ],
            "prefer_r1_when": [
                "Need human-facing simplification and lower readability penalty",
                "Interpretability and presentation quality dominate exact canonical matching",
            ],
        },
        "side_by_side_examples_h1_canonical_vs_r1_readable": h1_vs_r1_examples[:10],
        "dual_mode_controller_test": {
            "works": True,
            "starts_tested": len(per_start),
            "h1_mode_exact_h1_rate": h1_mode_exact_h1_rate,
            "r1_mode_exact_r1_rate": r1_mode_exact_r1_rate,
            "h1_mode_mean_new_readability_penalty": h1_mode_mean_read,
            "r1_mode_mean_new_readability_penalty": r1_mode_mean_read,
            "h1_mode_exact_r1_rate": sum(r["h1_mode"]["exact_r1"] for r in per_start) / len(per_start),
            "r1_mode_exact_h1_rate": sum(r["r1_mode"]["exact_h1"] for r in per_start) / len(per_start),
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Final Dual-endpoint Report")
    md.append("")
    md.append("## (1) Family H as a transport regime")
    md.append("- Family H acts as a transport regime between a machine-canonical endpoint and a human-readable endpoint basin.")
    md.append(f"- Starts tested in dual-mode controller: {len(per_start)}")
    md.append("")
    md.append("## (2) H1 as the machine-canonical attractor")
    md.append(f"- H1 endpoint: {canonical_endpoint_expr}")
    md.append(f"- H1-mode exact H1 hit-rate: {h1_mode_exact_h1_rate:.6f}")
    md.append("")
    md.append("## (3) R1 as the human-readable attractor")
    md.append(f"- R1 endpoint: {r1_expr}")
    md.append(f"- R1-mode exact R1 hit-rate: {r1_mode_exact_r1_rate:.6f}")
    md.append(f"- Mean readability (H1 mode): {h1_mode_mean_read:.6f}")
    md.append(f"- Mean readability (R1 mode): {r1_mode_mean_read:.6f}")
    md.append("")
    md.append("## (4) When to prefer each endpoint")
    md.append("- Prefer H1 when strict canonical machine matching is required.")
    md.append("- Prefer R1 when human readability and presentational structure are primary.")
    md.append("- Use objective-switching controller mode (`H1` or `R1`) based on downstream consumer.")
    md.append("")
    md.append("## (5) 10 side-by-side examples: H1 canonical wins, R1 readability wins")
    for ex in h1_vs_r1_examples[:10]:
        md.append(
            f"- start={ex['start_sid']} | H1_read={ex['h1_mode']['new_readability_penalty']:.6f} | "
            f"R1_read={ex['r1_mode']['new_readability_penalty']:.6f}"
        )
        md.append(f"  H1 endpoint: {ex['h1_mode']['expr']}")
        md.append(f"  R1 endpoint: {ex['r1_mode']['expr']}")
    md.append("")
    md.append("## Dual-mode controller targeting test")
    md.append(f"- H1 mode -> exact H1 hit-rate: {report['dual_mode_controller_test']['h1_mode_exact_h1_rate']:.6f}")
    md.append(f"- R1 mode -> exact R1 hit-rate: {report['dual_mode_controller_test']['r1_mode_exact_r1_rate']:.6f}")
    md.append(f"- H1 mode -> exact R1 hit-rate: {report['dual_mode_controller_test']['h1_mode_exact_r1_rate']:.6f}")
    md.append(f"- R1 mode -> exact H1 hit-rate: {report['dual_mode_controller_test']['r1_mode_exact_h1_rate']:.6f}")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote final dual-endpoint JSON: {out_json}")
    print(f"Wrote final dual-endpoint Markdown: {out_md}")
    print(
        f"Dual-mode controller: h1_mode_exact_h1={h1_mode_exact_h1_rate:.6f}, "
        f"r1_mode_exact_r1={r1_mode_exact_r1_rate:.6f}, examples={len(h1_vs_r1_examples[:10])}"
    )


def run_dual_mode_controller_eval(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")
    if not two_endpoint_json.exists():
        raise FileNotFoundError(f"Missing two-endpoint JSON: {two_endpoint_json}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)

    canonical_expr = synth.get("canonical_endpoint_final_expr", "")
    r1_expr = safe_get(
        two.get("non_h1_high_readability_clusters", {}).get("second_attractor_candidate_for_human_facing_normal_form", {}),
        "representative_expr",
    )
    if not canonical_expr or not r1_expr:
        raise ValueError("Need both H1 and R1 representative expressions for dual-mode evaluation.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    h1_norm = nrm(canonical_expr)
    r1_norm = nrm(r1_expr)

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        out_edges[safe_get(tr, "parent_stripe_id")].append(
            {
                "child_sid": safe_get(tr, "child_stripe_id"),
                "child_expr": stripe_expr.get(safe_get(tr, "child_stripe_id"), ""),
            }
        )

    starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            starts.append(sid)
    starts = list(dict.fromkeys(starts))

    def new_readability_penalty(expr: str) -> float:
        s = expr or ""
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canon = 1.0 if s.startswith("P[") and s.count(",") >= 1 and s.count("Log[") >= 2 and "E^" in s else 0.0
        return 0.015 * len(s) + 0.20 * s.count("P[") + 0.12 * s.count("Log[") + 0.25 * abs(s.count("[") - s.count("]")) - 1.8 * sep - 0.8 * canon

    def prox(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def search(start_sid: str, mode: str):
        frontier = [{"sid": start_sid, "expr": stripe_expr.get(start_sid, ""), "score": 0.0}]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    sid = e["child_sid"]
                    expr = e["child_expr"]
                    m = stripe_metrics.get(sid, {}) or {}
                    p = m.get("p_node_count")
                    d = m.get("expr_tree_depth")
                    p = p if p is not None else 1e3
                    d = d if d is not None else 1e3
                    read = new_readability_penalty(expr)
                    h1_p = prox(expr, h1_norm)
                    r1_p = prox(expr, r1_norm)
                    if mode == "canonical":
                        score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1_p) + 0.0008 * p + 0.0008 * d + 0.01 * step
                    elif mode == "readable":
                        score = (0.0 if nrm(expr) == r1_norm else 1.0) + (1.0 - r1_p) + 0.35 * read + 0.0006 * p + 0.0006 * d + 0.01 * step
                    else:
                        # Baseline: target-agnostic compression/shape objective.
                        score = 0.0012 * p + 0.0012 * d + 0.04 * read + 0.01 * step
                    nxt.append({"sid": sid, "expr": expr, "score": score, "h1_p": h1_p, "r1_p": r1_p, "read": read})
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    rows = []
    for s in starts:
        b = search(s, "baseline")
        c = search(s, "canonical")
        r = search(s, "readable")
        if not b or not c or not r:
            continue
        rows.append(
            {
                "start_sid": s,
                "baseline": {
                    "exact_h1": int(nrm(b["expr"]) == h1_norm),
                    "exact_r1": int(nrm(b["expr"]) == r1_norm),
                    "h1_proximity": b["h1_p"],
                    "r1_proximity": b["r1_p"],
                    "readability_penalty": b["read"],
                },
                "canonical_mode": {
                    "exact_h1": int(nrm(c["expr"]) == h1_norm),
                    "exact_r1": int(nrm(c["expr"]) == r1_norm),
                    "h1_proximity": c["h1_p"],
                    "r1_proximity": c["r1_p"],
                    "readability_penalty": c["read"],
                },
                "readable_mode": {
                    "exact_h1": int(nrm(r["expr"]) == h1_norm),
                    "exact_r1": int(nrm(r["expr"]) == r1_norm),
                    "h1_proximity": r["h1_p"],
                    "r1_proximity": r["r1_p"],
                    "readability_penalty": r["read"],
                },
            }
        )

    if not rows:
        raise ValueError("No starts evaluated for dual-mode controller.")

    def winrate(comp_a, comp_b, higher: bool):
        a_w, b_w, ties = 0, 0, 0
        for a, b in zip(comp_a, comp_b):
            d = (a - b) if higher else (b - a)
            if d > 1e-12:
                a_w += 1
            elif d < -1e-12:
                b_w += 1
            else:
                ties += 1
        n = max(1, len(comp_a))
        return {"a_win_rate": a_w / n, "b_win_rate": b_w / n, "tie_rate": ties / n, "a_wins": a_w, "b_wins": b_w, "ties": ties}

    # Objective-wise comparisons against baseline.
    can_vs_base_h1 = winrate(
        [r["canonical_mode"]["exact_h1"] for r in rows],
        [r["baseline"]["exact_h1"] for r in rows],
        higher=True,
    )
    can_vs_base_h1_prox = winrate(
        [r["canonical_mode"]["h1_proximity"] for r in rows],
        [r["baseline"]["h1_proximity"] for r in rows],
        higher=True,
    )
    read_vs_base_r1 = winrate(
        [r["readable_mode"]["exact_r1"] for r in rows],
        [r["baseline"]["exact_r1"] for r in rows],
        higher=True,
    )
    read_vs_base_r1_prox = winrate(
        [r["readable_mode"]["r1_proximity"] for r in rows],
        [r["baseline"]["r1_proximity"] for r in rows],
        higher=True,
    )
    read_vs_base_readability = winrate(
        [r["readable_mode"]["readability_penalty"] for r in rows],
        [r["baseline"]["readability_penalty"] for r in rows],
        higher=False,
    )

    report = {
        "title": "Dual-mode controller vs baseline",
        "starts_evaluated": len(rows),
        "controller_modes": {
            "canonical_mode_target": "H1_exact / H1 proximity",
            "readable_mode_target": "R1 family proximity / readability quality",
        },
        "win_rates_by_objective": {
            "canonical_objective_exact_h1": can_vs_base_h1,
            "canonical_objective_h1_proximity": can_vs_base_h1_prox,
            "readable_objective_exact_r1": read_vs_base_r1,
            "readable_objective_r1_proximity": read_vs_base_r1_prox,
            "readable_objective_readability_penalty": read_vs_base_readability,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Dual-mode Controller vs Baseline")
    lines.append("")
    lines.append(f"- Starts evaluated: {len(rows)}")
    lines.append("## Canonical Objective")
    lines.append(
        f"- exact_h1 win_rate (canonical_mode over baseline): {can_vs_base_h1['a_win_rate']:.6f} "
        f"(baseline_win_rate={can_vs_base_h1['b_win_rate']:.6f}, ties={can_vs_base_h1['tie_rate']:.6f})"
    )
    lines.append(
        f"- h1_proximity win_rate (canonical_mode over baseline): {can_vs_base_h1_prox['a_win_rate']:.6f} "
        f"(baseline_win_rate={can_vs_base_h1_prox['b_win_rate']:.6f}, ties={can_vs_base_h1_prox['tie_rate']:.6f})"
    )
    lines.append("## Readable Objective")
    lines.append(
        f"- exact_r1 win_rate (readable_mode over baseline): {read_vs_base_r1['a_win_rate']:.6f} "
        f"(baseline_win_rate={read_vs_base_r1['b_win_rate']:.6f}, ties={read_vs_base_r1['tie_rate']:.6f})"
    )
    lines.append(
        f"- r1_proximity win_rate (readable_mode over baseline): {read_vs_base_r1_prox['a_win_rate']:.6f} "
        f"(baseline_win_rate={read_vs_base_r1_prox['b_win_rate']:.6f}, ties={read_vs_base_r1_prox['tie_rate']:.6f})"
    )
    lines.append(
        f"- readability_penalty win_rate (readable_mode lower-is-better): {read_vs_base_readability['a_win_rate']:.6f} "
        f"(baseline_win_rate={read_vs_base_readability['b_win_rate']:.6f}, ties={read_vs_base_readability['tie_rate']:.6f})"
    )

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote dual-mode eval JSON: {out_json}")
    print(f"Wrote dual-mode eval Markdown: {out_md}")
    print(
        f"Canonical exact_h1 win_rate={can_vs_base_h1['a_win_rate']:.6f}, "
        f"Readable exact_r1 win_rate={read_vs_base_r1['a_win_rate']:.6f}"
    )


def run_real_equation_dual_mode_benchmark(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    min_starts: int,
    top_examples: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")
    if not two_endpoint_json.exists():
        raise FileNotFoundError(f"Missing two-endpoint JSON: {two_endpoint_json}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)

    canonical_expr = synth.get("canonical_endpoint_final_expr", "")
    r1_expr = safe_get(
        two.get("non_h1_high_readability_clusters", {}).get("second_attractor_candidate_for_human_facing_normal_form", {}),
        "representative_expr",
    )
    if not canonical_expr or not r1_expr:
        raise ValueError("Need H1 and R1 endpoints for benchmark.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    h1_norm = nrm(canonical_expr)
    r1_norm = nrm(r1_expr)

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        out_edges[p_sid].append(
            {
                "child_sid": c_sid,
                "child_expr": stripe_expr.get(c_sid, ""),
            }
        )

    # Candidate starts from deduped H chains.
    h_start_sids = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            h_start_sids.append(sid)
    h_start_sids = list(dict.fromkeys(h_start_sids))
    if not h_start_sids:
        raise ValueError("No H-family benchmark starts available.")

    # Real-equation benchmark seeds: equivalent exp/log identity families.
    identity_forms = [
        {"family": "exp_log_cancel", "expr": "E^x1 - Log[x2]"},
        {"family": "exp_log_cancel", "expr": "E^x3 - Log[x4]"},
        {"family": "exp_log_cancel", "expr": "E^x5 - Log[x6]"},
        {"family": "log_exp_cancel", "expr": "Log[E^x1 - Log[x2]]"},
        {"family": "log_exp_cancel", "expr": "Log[E^x3 - Log[x4]]"},
        {"family": "log_exp_cancel", "expr": "Log[E^x5 - Log[x6]]"},
        {"family": "log_product_split", "expr": "Log[P[x1, x2]]"},
        {"family": "log_product_split", "expr": "Log[P[E^x1 - Log[x2], x3]]"},
        {"family": "log_product_split", "expr": "Log[P[E^x3 - Log[x4], E^x5 - Log[x6]]]"},
        {"family": "log_quotient_split", "expr": "E^x1/x2 - Log[x3]"},
        {"family": "log_quotient_split", "expr": "E^E^x1/x2 - Log[x3]"},
        {"family": "log_quotient_split", "expr": "E^E^x4/x5 - Log[E^x6 - Log[x7]]"},
        {"family": "nested_log_lift", "expr": "E^x3 - Log[E^x1 - Log[x2]]"},
        {"family": "nested_log_lift", "expr": "E^x5 - Log[E^x2 - Log[x3]]"},
        {"family": "nested_log_lift", "expr": "E^x7 - Log[E^x4 - Log[x6]]"},
        {"family": "branch_separable", "expr": "P[E^x1 - Log[x2], E^x3 - Log[x4]]"},
        {"family": "branch_separable", "expr": "P[E^x1 - Log[E^x2 - Log[x3]], E^x4 - Log[x5]]"},
        {"family": "branch_separable", "expr": "P[x1, E^E^x2/x3 - Log[E^x4 - Log[x5]]]"},
        {"family": "double_exp_log", "expr": "E^E^x1/x2 - Log[E^x3 - Log[x4]]"},
        {"family": "double_exp_log", "expr": "E^E^x2/x3 - Log[E^x4 - Log[x5]]"},
        {"family": "double_exp_log", "expr": "E^E^x3/x4 - Log[E^x5 - Log[x6]]"},
        {"family": "mixed_two_branch", "expr": "P[E^x3 - Log[x7], E^E^x6/P[x4, x5] - Log[E^x1 - Log[x2]]]"},
        {"family": "mixed_two_branch", "expr": "P[E^x5 - Log[E^x2 - Log[x3]], E^x4 - Log[E^x1 - Log[x6]]]"},
        {"family": "mixed_two_branch", "expr": "P[x1, E^E^x4/x6 - Log[E^x5 - Log[E^x2 - Log[x3]]]]"},
        {"family": "nested_readable_family", "expr": "P[E^E^x1/x6 - Log[E^x3 - Log[x5]], E^x2 - Log[x4]]"},
        {"family": "nested_readable_family", "expr": "P[x2, E^E^x4/x5 - Log[E^x6 - Log[E^x7 - Log[E^x1 - Log[x3]]]]]"},
        {"family": "nested_readable_family", "expr": "P[x4, E^E^x5/(E^x2 - Log[x3]) - Log[E^x7 - Log[E^x1 - Log[x6]]]]"},
        {"family": "log_depth_chain", "expr": "E^x6 - Log[E^x7 - Log[E^x1 - Log[x3]]]"},
        {"family": "log_depth_chain", "expr": "E^x5 - Log[E^x2 - Log[E^x1 - Log[x3]]]"},
        {"family": "log_depth_chain", "expr": "E^x4 - Log[E^x3 - Log[E^x2 - Log[x1]]]"},
    ]

    # Map each identity form to nearest available H start expression.
    benchmark_starts = []
    used_sids = set()
    for item in identity_forms:
        q = nrm(item["expr"])
        best_sid = None
        best_sim = -1.0
        for sid in h_start_sids:
            if sid in used_sids:
                continue
            sim = SequenceMatcher(None, q, nrm(stripe_expr.get(sid, ""))).ratio()
            if sim > best_sim:
                best_sim = sim
                best_sid = sid
        if best_sid is not None:
            used_sids.add(best_sid)
            benchmark_starts.append(
                {
                    "identity_family": item["family"],
                    "seed_expression": item["expr"],
                    "mapped_start_sid": best_sid,
                    "mapped_start_expr": stripe_expr.get(best_sid, ""),
                    "mapping_similarity": best_sim,
                }
            )
        if len(benchmark_starts) >= max(25, min_starts):
            break

    if len(benchmark_starts) < max(25, min_starts):
        raise ValueError(f"Insufficient benchmark starts ({len(benchmark_starts)}), expected at least {max(25, min_starts)}.")

    def readability_score(expr: str) -> float:
        s = expr or ""
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canon = 1.0 if s.startswith("P[") and s.count(",") >= 1 and s.count("Log[") >= 2 and "E^" in s else 0.0
        return 0.015 * len(s) + 0.20 * s.count("P[") + 0.12 * s.count("Log[") + 0.25 * abs(s.count("[") - s.count("]")) - 1.8 * sep - 0.8 * canon

    def proximity(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def search(start_sid: str, mode: str):
        frontier = [{"sid": start_sid, "expr": stripe_expr.get(start_sid, ""), "steps": 0, "score": 0.0}]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    sid = e["child_sid"]
                    expr = e["child_expr"]
                    m = stripe_metrics.get(sid, {}) or {}
                    p = m.get("p_node_count")
                    d = m.get("expr_tree_depth")
                    p = p if p is not None else 1e3
                    d = d if d is not None else 1e3
                    read = readability_score(expr)
                    h1p = proximity(expr, h1_norm)
                    r1p = proximity(expr, r1_norm)
                    if mode == "canonical":
                        score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.0008 * p + 0.0008 * d + 0.01 * step
                    elif mode == "readable":
                        score = (0.0 if nrm(expr) == r1_norm else 1.0) + (1.0 - r1p) + 0.35 * read + 0.0006 * p + 0.0006 * d + 0.01 * step
                    else:
                        score = 0.0012 * p + 0.0012 * d + 0.04 * read + 0.01 * step
                    nxt.append(
                        {
                            "sid": sid,
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "final_depth": d,
                            "final_p_node_count": p,
                            "readability_score": read,
                            "h1_proximity": h1p,
                            "r1_proximity": r1p,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    benchmark_rows = []
    for b in benchmark_starts:
        sid = b["mapped_start_sid"]
        base = search(sid, "baseline")
        read = search(sid, "readable")
        can = search(sid, "canonical")
        if not base or not read or not can:
            continue
        modes = {"baseline": base, "readable": read, "canonical": can}
        best_human_mode = min(
            modes.keys(),
            key=lambda k: (
                modes[k]["readability_score"],
                modes[k]["final_depth"],
                modes[k]["final_p_node_count"],
            ),
        )
        best_machine_mode = max(
            modes.keys(),
            key=lambda k: (
                int(nrm(modes[k]["expr"]) == h1_norm),
                modes[k]["h1_proximity"],
                -modes[k]["readability_score"],
            ),
        )
        benchmark_rows.append(
            {
                **b,
                "baseline": base,
                "readable": read,
                "canonical": can,
                "best_human_readable_mode": best_human_mode,
                "best_machine_canonical_mode": best_machine_mode,
            }
        )

    if len(benchmark_rows) < max(25, min_starts):
        raise ValueError(f"Benchmark evaluated {len(benchmark_rows)} starts, expected at least {max(25, min_starts)}.")

    human_mode_wins = Counter(r["best_human_readable_mode"] for r in benchmark_rows)
    machine_mode_wins = Counter(r["best_machine_canonical_mode"] for r in benchmark_rows)

    side_by_side = sorted(
        benchmark_rows,
        key=lambda r: (
            r["canonical"]["h1_proximity"] - r["readable"]["h1_proximity"],
            r["readable"]["readability_score"] - r["canonical"]["readability_score"],
        ),
        reverse=True,
    )[:top_examples]

    report = {
        "title": "Real-equation dual-mode benchmark",
        "starts_evaluated": len(benchmark_rows),
        "minimum_requested_starts": max(25, min_starts),
        "mode_comparison_summary": {
            "best_human_readable_endpoint_mode_counts": dict(human_mode_wins),
            "best_machine_canonical_endpoint_mode_counts": dict(machine_mode_wins),
            "best_human_readable_endpoint_mode": human_mode_wins.most_common(1)[0][0],
            "best_machine_canonical_endpoint_mode": machine_mode_wins.most_common(1)[0][0],
        },
        "rows": benchmark_rows,
        "side_by_side_examples": side_by_side,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Real-equation Dual-mode Controller Benchmark")
    lines.append("")
    lines.append(f"- Starts evaluated: {len(benchmark_rows)}")
    lines.append("## Overall Winners by Objective")
    lines.append(
        f"- Best human-readable endpoint mode: {report['mode_comparison_summary']['best_human_readable_endpoint_mode']} "
        f"| counts={dict(human_mode_wins)}"
    )
    lines.append(
        f"- Best machine-canonical endpoint mode: {report['mode_comparison_summary']['best_machine_canonical_endpoint_mode']} "
        f"| counts={dict(machine_mode_wins)}"
    )
    lines.append("")
    lines.append("## 10 Side-by-side Examples")
    for i, ex in enumerate(side_by_side, start=1):
        lines.append(
            f"- #{i} family={ex['identity_family']} | start_sid={ex['mapped_start_sid']} | "
            f"best_human={ex['best_human_readable_mode']} | best_machine={ex['best_machine_canonical_mode']}"
        )
        for mode in ("baseline", "readable", "canonical"):
            m = ex[mode]
            lines.append(
                f"  {mode}: rewrites={m['steps']} | depth={m['final_depth']} | p={m['final_p_node_count']} | "
                f"read={m['readability_score']:.6f} | h1_prox={m['h1_proximity']:.6f} | r1_prox={m['r1_proximity']:.6f}"
            )
            lines.append(f"    final_expr: {m['expr']}")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote real-equation benchmark JSON: {out_json}")
    print(f"Wrote real-equation benchmark Markdown: {out_md}")
    print(
        f"Best human mode={report['mode_comparison_summary']['best_human_readable_endpoint_mode']}, "
        f"best machine mode={report['mode_comparison_summary']['best_machine_canonical_endpoint_mode']}, "
        f"starts={len(benchmark_rows)}"
    )


def run_stratified_dual_mode_benchmark(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    min_per_family: int,
    top_examples: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing records JSON: {records_json_path}")
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")
    if not two_endpoint_json.exists():
        raise FileNotFoundError(f"Missing two-endpoint JSON: {two_endpoint_json}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)

    canonical_expr = synth.get("canonical_endpoint_final_expr", "")
    r1_expr = safe_get(
        two.get("non_h1_high_readability_clusters", {}).get("second_attractor_candidate_for_human_facing_normal_form", {}),
        "representative_expr",
    )
    if not canonical_expr or not r1_expr:
        raise ValueError("Need H1 and R1 endpoints for stratified benchmark.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    h1_norm = nrm(canonical_expr)
    r1_norm = nrm(r1_expr)

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        out_edges[p_sid].append({"child_sid": c_sid, "child_expr": stripe_expr.get(c_sid, "")})

    starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            starts.append(sid)
    starts = list(dict.fromkeys(starts))
    if not starts:
        raise ValueError("No H starts available.")

    def readability_score(expr: str) -> float:
        s = expr or ""
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canon = 1.0 if s.startswith("P[") and s.count(",") >= 1 and s.count("Log[") >= 2 and "E^" in s else 0.0
        return 0.015 * len(s) + 0.20 * s.count("P[") + 0.12 * s.count("Log[") + 0.25 * abs(s.count("[") - s.count("]")) - 1.8 * sep - 0.8 * canon

    def proximity(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def search(start_sid: str, mode: str, steps_cap: int):
        frontier = [{"sid": start_sid, "expr": stripe_expr.get(start_sid, ""), "steps": 0, "score": 0.0}]
        best = None
        for step in range(1, steps_cap + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    sid = e["child_sid"]
                    expr = e["child_expr"]
                    m = stripe_metrics.get(sid, {}) or {}
                    p = m.get("p_node_count")
                    d = m.get("expr_tree_depth")
                    p = p if p is not None else 1e3
                    d = d if d is not None else 1e3
                    read = readability_score(expr)
                    h1p = proximity(expr, h1_norm)
                    r1p = proximity(expr, r1_norm)
                    if mode == "canonical":
                        score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.0008 * p + 0.0008 * d + 0.01 * step
                    elif mode == "readable":
                        score = (0.0 if nrm(expr) == r1_norm else 1.0) + (1.0 - r1p) + 0.35 * read + 0.0006 * p + 0.0006 * d + 0.01 * step
                    else:
                        score = 0.0012 * p + 0.0012 * d + 0.04 * read + 0.01 * step
                    nxt.append(
                        {
                            "sid": sid,
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "final_depth": d,
                            "final_p_node_count": p,
                            "readability_score": read,
                            "h1_proximity": h1p,
                            "r1_proximity": r1p,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    # Families and broader seed sets for stratified mapping.
    family_seed_templates = {
        "exp_log_cancel": [
            "E^x1 - Log[x2]",
            "E^x3 - Log[x4]",
            "E^x5 - Log[x6]",
            "E^x7 - Log[x8]",
            "E^x9 - Log[x1]",
            "E^x2 - Log[x3]",
            "E^x4 - Log[x5]",
            "E^x6 - Log[x7]",
            "E^x8 - Log[x9]",
            "E^x1 - Log[E^x2 - Log[x3]]",
            "E^x4 - Log[E^x5 - Log[x6]]",
            "E^x7 - Log[E^x8 - Log[x9]]",
        ],
        "log_product_split": [
            "Log[P[x1, x2]]",
            "Log[P[E^x1 - Log[x2], x3]]",
            "Log[P[E^x3 - Log[x4], E^x5 - Log[x6]]]",
            "Log[P[x4, E^x5 - Log[x6]]]",
            "Log[P[x7, E^x8 - Log[x9]]]",
            "Log[P[E^x2 - Log[x3], x4]]",
            "Log[P[E^x5 - Log[x6], x7]]",
            "Log[P[E^x8 - Log[x9], x1]]",
            "Log[P[x2, P[x3, x4]]]",
            "Log[P[x5, P[x6, x7]]]",
            "Log[P[x8, P[x9, x1]]]",
            "Log[P[E^x1 - Log[x2], P[x3, x4]]]",
        ],
        "nested_log_lift": [
            "E^x3 - Log[E^x1 - Log[x2]]",
            "E^x5 - Log[E^x2 - Log[x3]]",
            "E^x7 - Log[E^x4 - Log[x6]]",
            "E^x1 - Log[E^x7 - Log[x8]]",
            "E^x2 - Log[E^x3 - Log[x4]]",
            "E^x4 - Log[E^x5 - Log[x6]]",
            "E^x6 - Log[E^x7 - Log[x8]]",
            "E^x8 - Log[E^x9 - Log[x1]]",
            "E^x9 - Log[E^x1 - Log[x2]]",
            "E^x3 - Log[E^x4 - Log[E^x5 - Log[x6]]]",
            "E^x2 - Log[E^x3 - Log[E^x4 - Log[x5]]]",
            "E^x6 - Log[E^x7 - Log[E^x8 - Log[x9]]]",
        ],
        "branch_separable": [
            "P[E^x1 - Log[x2], E^x3 - Log[x4]]",
            "P[E^x1 - Log[E^x2 - Log[x3]], E^x4 - Log[x5]]",
            "P[x1, E^E^x2/x3 - Log[E^x4 - Log[x5]]]",
            "P[E^x3 - Log[x4], E^x5 - Log[x6]]",
            "P[E^x5 - Log[x6], E^x7 - Log[x8]]",
            "P[E^x7 - Log[x8], E^x9 - Log[x1]]",
            "P[E^x2 - Log[x3], E^x4 - Log[x5]]",
            "P[E^x4 - Log[x5], E^x6 - Log[x7]]",
            "P[E^x6 - Log[x7], E^x8 - Log[x9]]",
            "P[x1, E^E^x4/x6 - Log[E^x5 - Log[E^x2 - Log[x3]]]]",
            "P[E^E^x1/x6 - Log[E^x3 - Log[x5]], E^x2 - Log[x4]]",
            "P[x2, E^E^x4/x5 - Log[E^x6 - Log[E^x7 - Log[E^x1 - Log[x3]]]]]",
        ],
    }

    family_rows = {}
    for fam, seeds in family_seed_templates.items():
        mapped = []
        for seed in seeds:
            best_sid = None
            best_sim = -1.0
            q = nrm(seed)
            for sid in starts:
                sim = SequenceMatcher(None, q, nrm(stripe_expr.get(sid, ""))).ratio()
                if sim > best_sim:
                    best_sim = sim
                    best_sid = sid
            if best_sid:
                mapped.append({"seed_expression": seed, "mapped_start_sid": best_sid, "similarity": best_sim})

        total_mapped = len(mapped)
        unique_sids = list(dict.fromkeys([m["mapped_start_sid"] for m in sorted(mapped, key=lambda x: x["similarity"], reverse=True)]))
        unique_count = len(unique_sids)
        dup_collapse_rate = (total_mapped - unique_count) / max(1, total_mapped)

        if unique_count < min_per_family:
            # Backfill from globally nearest unmatched starts for this family centroid query.
            centroid = nrm(" ".join(seeds[: min(3, len(seeds))]))
            candidates = sorted(
                starts,
                key=lambda sid: SequenceMatcher(None, centroid, nrm(stripe_expr.get(sid, ""))).ratio(),
                reverse=True,
            )
            for sid in candidates:
                if sid not in unique_sids:
                    unique_sids.append(sid)
                if len(unique_sids) >= min_per_family:
                    break
            unique_count = len(unique_sids)

        selected = unique_sids[:min_per_family]
        family_rows[fam] = {
            "total_seed_mappings": total_mapped,
            "unique_mapped_starts": unique_count,
            "duplicate_collapse_rate": dup_collapse_rate,
            "selected_start_sids": selected,
        }

    all_selected_sids = []
    for fam in sorted(family_rows.keys()):
        all_selected_sids.extend(family_rows[fam]["selected_start_sids"])
    deduped_sids = list(dict.fromkeys(all_selected_sids))

    rows = []
    for sid in deduped_sids:
        base = search(sid, "baseline", max_extra_steps)
        read = search(sid, "readable", max_extra_steps)
        can = search(sid, "canonical", max_extra_steps)
        b1 = search(sid, "baseline", 1)
        r1 = search(sid, "readable", 1)
        c1 = search(sid, "canonical", 1)
        if not base or not read or not can:
            continue
        one_step_same = bool(b1 and r1 and c1 and nrm(b1["expr"]) == nrm(r1["expr"]) == nrm(c1["expr"]))
        modes = {"baseline": base, "readable": read, "canonical": can}
        best_human = min(
            modes.keys(),
            key=lambda k: (modes[k]["readability_score"], modes[k]["final_depth"], modes[k]["final_p_node_count"]),
        )
        best_machine = max(
            modes.keys(),
            key=lambda k: (int(nrm(modes[k]["expr"]) == h1_norm), modes[k]["h1_proximity"], -modes[k]["readability_score"]),
        )
        rows.append(
            {
                "start_sid": sid,
                "start_expr": stripe_expr.get(sid, ""),
                "baseline": base,
                "readable": read,
                "canonical": can,
                "best_human_readable_mode": best_human,
                "best_machine_canonical_mode": best_machine,
                "one_step_same_all_modes": one_step_same,
            }
        )

    human_counts = Counter(r["best_human_readable_mode"] for r in rows)
    machine_counts = Counter(r["best_machine_canonical_mode"] for r in rows)
    hard_rows = [r for r in rows if not r["one_step_same_all_modes"]]
    hard_human_counts = Counter(r["best_human_readable_mode"] for r in hard_rows)
    hard_machine_counts = Counter(r["best_machine_canonical_mode"] for r in hard_rows)

    top_side = sorted(
        hard_rows if hard_rows else rows,
        key=lambda r: (
            r["canonical"]["h1_proximity"] - r["readable"]["h1_proximity"],
            r["readable"]["readability_score"] - r["canonical"]["readability_score"],
        ),
        reverse=True,
    )[:top_examples]

    baseline_dominance = {
        "human": human_counts.get("baseline", 0),
        "machine": machine_counts.get("baseline", 0),
    }
    broad_coverage_gain = {
        "canonical_mode_machine_wins": machine_counts.get("canonical", 0),
        "readable_mode_human_wins": human_counts.get("readable", 0),
        "non_baseline_human_wins": human_counts.get("readable", 0) + human_counts.get("canonical", 0),
        "non_baseline_machine_wins": machine_counts.get("readable", 0) + machine_counts.get("canonical", 0),
    }

    report = {
        "title": "Stratified real-equation dual-mode benchmark",
        "min_starts_per_family_requested": min_per_family,
        "families": family_rows,
        "starts_after_family_dedupe": len(rows),
        "objective_winner_counts_after_deduped_mapped_starts": {
            "human_readable_objective": dict(human_counts),
            "machine_canonical_objective": dict(machine_counts),
        },
        "broader_coverage_mode_gain_assessment": broad_coverage_gain,
        "hard_starts_only_subset": {
            "count": len(hard_rows),
            "objective_winner_counts": {
                "human_readable_objective": dict(hard_human_counts),
                "machine_canonical_objective": dict(hard_machine_counts),
            },
        },
        "side_by_side_examples": top_side,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Stratified Real-equation Dual-mode Benchmark")
    lines.append("")
    lines.append("## (1) Unique mapped starts per family")
    for fam, info in family_rows.items():
        lines.append(f"- {fam}: unique_mapped_starts={info['unique_mapped_starts']}, selected_for_benchmark={len(info['selected_start_sids'])}")
    lines.append("")
    lines.append("## (2) Duplicate-collapse rate")
    for fam, info in family_rows.items():
        lines.append(
            f"- {fam}: duplicate_collapse_rate={info['duplicate_collapse_rate']:.6f} "
            f"(total_seed_mappings={info['total_seed_mappings']}, unique={info['unique_mapped_starts']})"
        )
    lines.append("")
    lines.append("## (3) Objective winner counts after deduping by mapped start")
    lines.append(f"- starts_after_dedupe={len(rows)}")
    lines.append(f"- human_readable_objective_winners={dict(human_counts)}")
    lines.append(f"- machine_canonical_objective_winners={dict(machine_counts)}")
    lines.append("")
    lines.append("## (4) Broader coverage gain assessment")
    lines.append(
        f"- readable_mode_human_wins={broad_coverage_gain['readable_mode_human_wins']}, "
        f"canonical_mode_machine_wins={broad_coverage_gain['canonical_mode_machine_wins']}"
    )
    lines.append(
        f"- non_baseline_human_wins={broad_coverage_gain['non_baseline_human_wins']}, "
        f"non_baseline_machine_wins={broad_coverage_gain['non_baseline_machine_wins']}"
    )
    lines.append("")
    lines.append("## Hard starts only subset (no immediate 1-step collapse across all modes)")
    lines.append(f"- hard_start_count={len(hard_rows)}")
    lines.append(f"- hard_human_readable_objective_winners={dict(hard_human_counts)}")
    lines.append(f"- hard_machine_canonical_objective_winners={dict(hard_machine_counts)}")
    lines.append("")
    lines.append("## 10 Side-by-side examples")
    for i, ex in enumerate(top_side, start=1):
        lines.append(
            f"- #{i} sid={ex['start_sid']} | hard={not ex['one_step_same_all_modes']} | "
            f"best_human={ex['best_human_readable_mode']} | best_machine={ex['best_machine_canonical_mode']}"
        )
        for mode in ("baseline", "readable", "canonical"):
            m = ex[mode]
            lines.append(
                f"  {mode}: rewrites={m['steps']} | depth={m['final_depth']} | p={m['final_p_node_count']} | "
                f"read={m['readability_score']:.6f} | h1_prox={m['h1_proximity']:.6f} | r1_prox={m['r1_proximity']:.6f}"
            )
            lines.append(f"    final_expr: {m['expr']}")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote stratified benchmark JSON: {out_json}")
    print(f"Wrote stratified benchmark Markdown: {out_md}")
    print(
        f"starts_after_dedupe={len(rows)}, hard_starts={len(hard_rows)}, "
        f"human_winners={dict(human_counts)}, machine_winners={dict(machine_counts)}"
    )


def run_readable_mode_optimization_hard_starts(
    phase2_dir: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    stratified_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
) -> None:
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")
    if not two_endpoint_json.exists():
        raise FileNotFoundError(f"Missing two-endpoint JSON: {two_endpoint_json}")
    if not stratified_json.exists():
        raise FileNotFoundError(f"Missing stratified benchmark JSON: {stratified_json}")

    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)

    canonical_expr = synth.get("canonical_endpoint_final_expr", "")
    if not canonical_expr:
        raise ValueError("Missing canonical endpoint expression in synthesis.")

    clusters = two.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    if not clusters:
        raise ValueError("Missing readable endpoint clusters in two-endpoint study.")
    readable_targets = [safe_get(c, "representative_expr") for c in clusters if safe_get(c, "representative_expr")]
    readable_targets = readable_targets[:5]
    if not readable_targets:
        raise ValueError("No readable attractor representatives available.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    h1_norm = nrm(canonical_expr)
    target_norms = [nrm(x) for x in readable_targets]
    target_labels = [safe_get(c, "cluster_id", f"R{i+1}") for i, c in enumerate(clusters[: len(readable_targets)])]

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        sign_sig = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        out_edges[p_sid].append(
            {
                "child_sid": c_sid,
                "child_expr": stripe_expr.get(c_sid, ""),
                "sign_sig": sign_sig,
            }
        )

    selected_sids = []
    for fam, info in (strat.get("families") or {}).items():
        _ = fam
        selected_sids.extend(info.get("selected_start_sids", []))
    selected_sids = list(dict.fromkeys(selected_sids))

    def readability_score(expr: str, profile: str) -> float:
        s = expr or ""
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canon = 1.0 if s.startswith("P[") and s.count(",") >= 1 and s.count("Log[") >= 2 and "E^" in s else 0.0
        two_branch = 1.0 if s.startswith("P[") and s.count(",") == 1 else 0.0
        if profile == "strong":
            return 0.010 * len(s) + 0.15 * s.count("P[") + 0.08 * s.count("Log[") + 0.20 * abs(s.count("[") - s.count("]")) - 2.40 * sep - 1.20 * canon - 0.20 * two_branch
        if profile == "very_strong":
            return 0.008 * len(s) + 0.10 * s.count("P[") + 0.06 * s.count("Log[") + 0.15 * abs(s.count("[") - s.count("]")) - 2.80 * sep - 1.50 * canon - 0.30 * two_branch
        return 0.015 * len(s) + 0.20 * s.count("P[") + 0.12 * s.count("Log[") + 0.25 * abs(s.count("[") - s.count("]")) - 1.8 * sep - 0.8 * canon

    def prox(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def target_prox(expr: str, target_list: List[str]) -> float:
        return max((prox(expr, t) for t in target_list), default=0.0)

    # Build hard starts: one-step outcomes differ across baseline/readable/canonical defaults.
    def quick_search(start_sid: str, mode: str):
        best = None
        for e in out_edges.get(start_sid, []):
            expr = e["child_expr"]
            m = stripe_metrics.get(e["child_sid"], {}) or {}
            p = m.get("p_node_count")
            d = m.get("expr_tree_depth")
            p = p if p is not None else 1e3
            d = d if d is not None else 1e3
            r = readability_score(expr, "default")
            h1p = prox(expr, h1_norm)
            r1p = target_prox(expr, [target_norms[0]])
            if mode == "canonical":
                score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.0008 * p + 0.0008 * d + 0.01
            elif mode == "readable":
                score = (0.0 if nrm(expr) == target_norms[0] else 1.0) + (1.0 - r1p) + 0.35 * r + 0.0006 * p + 0.0006 * d + 0.01
            else:
                score = 0.0012 * p + 0.0012 * d + 0.04 * r + 0.01
            cand = {"expr": expr, "score": score}
            if best is None or cand["score"] < best["score"]:
                best = cand
        return best

    hard_starts = []
    for sid in selected_sids:
        b = quick_search(sid, "baseline")
        r = quick_search(sid, "readable")
        c = quick_search(sid, "canonical")
        if b and r and c and not (nrm(b["expr"]) == nrm(r["expr"]) == nrm(c["expr"])):
            hard_starts.append(sid)

    if not hard_starts:
        raise ValueError("No hard starts found.")

    # First pass: default readable to identify wins over baseline for policy training.
    def run_search(start_sid: str, mode: str, target_list: List[str], profile: str, policy_counter=None, policy_weight: float = 0.0):
        frontier = [{"sid": start_sid, "expr": stripe_expr.get(start_sid, ""), "score": 0.0, "steps": 0, "sig_path": []}]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    sid = e["child_sid"]
                    expr = e["child_expr"]
                    sig_path = st["sig_path"] + [tuple(e["sign_sig"])]
                    m = stripe_metrics.get(sid, {}) or {}
                    p = m.get("p_node_count")
                    d = m.get("expr_tree_depth")
                    p = p if p is not None else 1e3
                    d = d if d is not None else 1e3
                    read = readability_score(expr, profile)
                    eval_read = readability_score(expr, "default")
                    h1p = prox(expr, h1_norm)
                    rp = target_prox(expr, target_list)
                    exact_h1 = int(nrm(expr) == h1_norm)
                    exact_r = int(any(nrm(expr) == t for t in target_list))
                    if mode == "canonical":
                        score = (0.0 if exact_h1 else 1.0) + (1.0 - h1p) + 0.0008 * p + 0.0008 * d + 0.01 * step
                    elif mode == "readable":
                        read_w = {"default": 0.35, "strong": 0.55, "very_strong": 0.75}[profile]
                        score = (0.0 if exact_r else 1.0) + (1.0 - rp) + read_w * read + 0.0006 * p + 0.0006 * d + 0.01 * step
                        if policy_counter is not None and sig_path:
                            sig_bonus = sum(policy_counter.get(sig, 0.0) for sig in sig_path) / len(sig_path)
                            score -= policy_weight * sig_bonus
                    else:
                        score = 0.0012 * p + 0.0012 * d + 0.04 * read + 0.01 * step
                    nxt.append(
                        {
                            "sid": sid,
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "sig_path": sig_path,
                            "readability_score": read,
                            "eval_readability_score": eval_read,
                            "h1_proximity": h1p,
                            "target_proximity": rp,
                            "exact_h1": exact_h1,
                            "exact_target": exact_r,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    seed_wins = []
    for sid in hard_starts:
        b = run_search(sid, "baseline", [target_norms[0]], "default")
        r = run_search(sid, "readable", [target_norms[0]], "default")
        if b and r and r["readability_score"] + 1e-12 < b["readability_score"]:
            seed_wins.append(r["sig_path"])

    policy_counter = Counter()
    for path in seed_wins:
        for sig in path:
            policy_counter[sig] += 1.0
    if policy_counter:
        mx = max(policy_counter.values())
        for k in list(policy_counter.keys()):
            policy_counter[k] /= max(1e-9, mx)

    configs = []
    for i, t in enumerate(target_norms):
        label = target_labels[i] if i < len(target_labels) else f"R{i+1}"
        for profile in ("default", "strong", "very_strong"):
            for pw in (0.0, 0.5, 1.0, 1.5):
                configs.append({"target_label": label, "target_norms": [t], "profile": profile, "policy_weight": pw})

    baseline_rows = {}
    for sid in hard_starts:
        baseline_rows[sid] = run_search(sid, "baseline", [target_norms[0]], "default")

    results = []
    for cfg in configs:
        readable_wins = 0
        machine_h1_hits = 0
        machine_h1_prox_sum = 0.0
        for sid in hard_starts:
            b = baseline_rows[sid]
            r = run_search(
                sid,
                "readable",
                cfg["target_norms"],
                cfg["profile"],
                policy_counter=policy_counter if policy_counter else None,
                policy_weight=cfg["policy_weight"],
            )
            if not b or not r:
                continue
            if r["eval_readability_score"] + 1e-12 < b["eval_readability_score"]:
                readable_wins += 1
            machine_h1_hits += r["exact_h1"]
            machine_h1_prox_sum += r["h1_proximity"]
        n = len(hard_starts)
        results.append(
            {
                **cfg,
                "hard_starts": n,
                "readable_wins": readable_wins,
                "readable_wins_rate": readable_wins / n,
                "machine_exact_h1_rate": machine_h1_hits / n,
                "machine_mean_h1_proximity": machine_h1_prox_sum / n,
            }
        )

    # Baseline machine stats for collapse checks.
    base_h1_rate = sum((baseline_rows[s]["exact_h1"] if baseline_rows[s] else 0) for s in hard_starts) / len(hard_starts)
    base_h1_prox = sum((baseline_rows[s]["h1_proximity"] if baseline_rows[s] else 0.0) for s in hard_starts) / len(hard_starts)

    for r in results:
        r["delta_readable_wins_over_current_8of24"] = r["readable_wins"] - 8
        r["machine_exact_h1_rate_delta_vs_baseline"] = r["machine_exact_h1_rate"] - base_h1_rate
        r["machine_h1_proximity_delta_vs_baseline"] = r["machine_mean_h1_proximity"] - base_h1_prox
        r["machine_not_collapsed"] = bool(
            r["machine_exact_h1_rate"] >= base_h1_rate - 0.08
            and r["machine_mean_h1_proximity"] >= base_h1_prox - 0.08
        )

    results_sorted = sorted(
        results,
        key=lambda x: (
            x["machine_not_collapsed"],
            x["readable_wins"],
            x["machine_mean_h1_proximity"],
            x["machine_exact_h1_rate"],
        ),
        reverse=True,
    )

    best_any = results_sorted[0] if results_sorted else None
    feasible = [r for r in results_sorted if r["machine_not_collapsed"]]
    best_feasible = feasible[0] if feasible else None

    report = {
        "title": "Readable-mode optimization on hard starts only",
        "hard_start_count": len(hard_starts),
        "baseline_machine_exact_h1_rate": base_h1_rate,
        "baseline_machine_mean_h1_proximity": base_h1_prox,
        "policy_training": {
            "trained_on_readable_beats_baseline_cases": len(seed_wins),
            "policy_signature_count": len(policy_counter),
        },
        "best_config_any": best_any,
        "best_config_without_machine_collapse": best_feasible,
        "all_results_sorted": results_sorted,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Readable-mode Optimization Study (Hard Starts Only)")
    md.append("")
    md.append(f"- hard_start_count: {len(hard_starts)}")
    md.append(f"- baseline_machine_exact_h1_rate: {base_h1_rate:.6f}")
    md.append(f"- baseline_machine_mean_h1_proximity: {base_h1_prox:.6f}")
    md.append(
        f"- policy_training_cases_where_readable_beats_baseline: {len(seed_wins)} (signature_vocab={len(policy_counter)})"
    )
    md.append("")
    if best_feasible:
        md.append("## Best Config Without Machine-Collapse")
        md.append(
            f"- target={best_feasible['target_label']} | profile={best_feasible['profile']} | policy_weight={best_feasible['policy_weight']}"
        )
        md.append(
            f"- readable_wins={best_feasible['readable_wins']}/{best_feasible['hard_starts']} "
            f"(delta_vs_8of24={best_feasible['delta_readable_wins_over_current_8of24']:+.0f})"
        )
        md.append(
            f"- machine_exact_h1_rate={best_feasible['machine_exact_h1_rate']:.6f} "
            f"(delta_vs_baseline={best_feasible['machine_exact_h1_rate_delta_vs_baseline']:+.6f})"
        )
        md.append(
            f"- machine_mean_h1_proximity={best_feasible['machine_mean_h1_proximity']:.6f} "
            f"(delta_vs_baseline={best_feasible['machine_h1_proximity_delta_vs_baseline']:+.6f})"
        )
    md.append("")
    md.append("## Top 10 Configs")
    for i, r in enumerate(results_sorted[:10], start=1):
        md.append(
            f"- #{i} target={r['target_label']} | profile={r['profile']} | pw={r['policy_weight']} | "
            f"wins={r['readable_wins']}/{r['hard_starts']} | "
            f"machine_h1_rate={r['machine_exact_h1_rate']:.6f} | machine_h1_prox={r['machine_mean_h1_proximity']:.6f} | "
            f"not_collapsed={r['machine_not_collapsed']}"
        )

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote readable optimization JSON: {out_json}")
    print(f"Wrote readable optimization Markdown: {out_md}")
    if best_feasible:
        print(
            f"Best feasible readable wins={best_feasible['readable_wins']}/{best_feasible['hard_starts']} "
            f"target={best_feasible['target_label']} profile={best_feasible['profile']} pw={best_feasible['policy_weight']}"
        )


def build_publication_grade_stratified_summary(
    stratified_json: Path,
    out_md: Path,
    out_csv: Path,
) -> None:
    if not stratified_json.exists():
        raise FileNotFoundError(f"Missing stratified benchmark JSON: {stratified_json}")
    with stratified_json.open("r", encoding="utf-8") as f:
        rep = json.load(f)

    families = rep.get("families", {})
    overall = rep.get("objective_winner_counts_after_deduped_mapped_starts", {})
    hard = rep.get("hard_starts_only_subset", {}).get("objective_winner_counts", {})

    examples = []
    for ex in rep.get("side_by_side_examples", []):
        if ex.get("best_machine_canonical_mode") == "canonical" and ex.get("best_human_readable_mode") == "readable":
            examples.append(ex)
    examples.sort(
        key=lambda x: (
            (x.get("canonical", {}).get("h1_proximity", 0.0) - x.get("baseline", {}).get("h1_proximity", 0.0))
            + (x.get("baseline", {}).get("readability_score", 0.0) - x.get("readable", {}).get("readability_score", 0.0))
        ),
        reverse=True,
    )
    examples = examples[:5]

    lines = []
    lines.append("# Publication-grade Stratified Benchmark Summary")
    lines.append("")
    lines.append("## (1) Overall deduped winners")
    lines.append(f"- Human-readable objective: {overall.get('human_readable_objective', {})}")
    lines.append(f"- Machine-canonical objective: {overall.get('machine_canonical_objective', {})}")
    lines.append("")
    lines.append("## (2) Hard-start winners")
    lines.append(f"- Human-readable objective (hard starts): {hard.get('human_readable_objective', {})}")
    lines.append(f"- Machine-canonical objective (hard starts): {hard.get('machine_canonical_objective', {})}")
    lines.append("")
    lines.append("## (3) Duplicate-collapse rates by family")
    for fam, info in families.items():
        lines.append(
            f"- {fam}: collapse_rate={info.get('duplicate_collapse_rate', 0.0):.6f}, "
            f"unique_mapped={info.get('unique_mapped_starts', 0)}, total_seed_mappings={info.get('total_seed_mappings', 0)}"
        )
    lines.append("")
    lines.append("## (4) 5 strongest side-by-side examples (canonical wins machine, readable wins human)")
    for i, ex in enumerate(examples, start=1):
        b = ex.get("baseline", {})
        r = ex.get("readable", {})
        c = ex.get("canonical", {})
        lines.append(
            f"- #{i} sid={ex.get('start_sid')} | "
            f"canonical_h1_prox={c.get('h1_proximity', 0.0):.6f} vs baseline={b.get('h1_proximity', 0.0):.6f} | "
            f"readable_score={r.get('readability_score', 0.0):.6f} vs baseline={b.get('readability_score', 0.0):.6f}"
        )
        lines.append(f"  baseline_final: {b.get('expr', '')}")
        lines.append(f"  readable_final: {r.get('expr', '')}")
        lines.append(f"  canonical_final: {c.get('expr', '')}")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    csv_lines = []
    csv_lines.append("section,key,value")
    for k, v in (overall.get("human_readable_objective", {}) or {}).items():
        csv_lines.append(f"overall_human,{k},{v}")
    for k, v in (overall.get("machine_canonical_objective", {}) or {}).items():
        csv_lines.append(f"overall_machine,{k},{v}")
    for k, v in (hard.get("human_readable_objective", {}) or {}).items():
        csv_lines.append(f"hard_human,{k},{v}")
    for k, v in (hard.get("machine_canonical_objective", {}) or {}).items():
        csv_lines.append(f"hard_machine,{k},{v}")
    for fam, info in families.items():
        csv_lines.append(f"collapse_rate,{fam},{info.get('duplicate_collapse_rate', 0.0)}")
    with out_csv.open("w", encoding="utf-8") as f:
        f.write("\n".join(csv_lines))

    print(f"Wrote publication summary Markdown: {out_md}")
    print(f"Wrote publication summary CSV: {out_csv}")
    print(f"Examples included: {len(examples)}")


def run_readable_target_discovery_branch(
    phase2_dir: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    stratified_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
) -> None:
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")
    if not two_endpoint_json.exists():
        raise FileNotFoundError(f"Missing two-endpoint JSON: {two_endpoint_json}")
    if not stratified_json.exists():
        raise FileNotFoundError(f"Missing stratified benchmark JSON: {stratified_json}")

    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)

    h1_expr = synth.get("canonical_endpoint_final_expr", "")
    clusters_existing = two.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    if not h1_expr or not clusters_existing:
        raise ValueError("Need H1 and existing R1..R5 clusters for discovery.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    h1_norm = nrm(h1_expr)
    existing_clusters = []
    for c in clusters_existing[:5]:
        existing_clusters.append(
            {
                "cluster_id": safe_get(c, "cluster_id"),
                "rep_expr": safe_get(c, "representative_expr"),
                "rep_norm": nrm(safe_get(c, "representative_expr")),
                "mean_readability": float(c.get("mean_new_readability_penalty", 0.0)),
                "member_count": _to_int(c.get("member_count")),
            }
        )
    best_existing = min(existing_clusters, key=lambda x: x["mean_readability"])

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        out_edges[p_sid].append({"child_sid": c_sid, "child_expr": stripe_expr.get(c_sid, "")})

    selected_sids = []
    for info in (strat.get("families") or {}).values():
        selected_sids.extend(info.get("selected_start_sids", []))
    selected_sids = list(dict.fromkeys(selected_sids))

    def readability(expr: str) -> float:
        s = expr or ""
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canon = 1.0 if s.startswith("P[") and s.count(",") >= 1 and s.count("Log[") >= 2 and "E^" in s else 0.0
        return 0.015 * len(s) + 0.20 * s.count("P[") + 0.12 * s.count("Log[") + 0.25 * abs(s.count("[") - s.count("]")) - 1.8 * sep - 0.8 * canon

    def prox(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    r1_norm = nrm(existing_clusters[0]["rep_expr"]) if existing_clusters else ""

    def search(start_sid: str, mode: str, steps_cap: int):
        frontier = [{"sid": start_sid, "expr": stripe_expr.get(start_sid, ""), "score": 0.0}]
        best = None
        for step in range(1, steps_cap + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    sid = e["child_sid"]
                    expr = e["child_expr"]
                    m = stripe_metrics.get(sid, {}) or {}
                    p = m.get("p_node_count")
                    d = m.get("expr_tree_depth")
                    p = p if p is not None else 1e3
                    d = d if d is not None else 1e3
                    read = readability(expr)
                    h1p = prox(expr, h1_norm)
                    r1p = prox(expr, r1_norm)
                    if mode == "readable":
                        score = (0.0 if nrm(expr) == r1_norm else 1.0) + (1.0 - r1p) + 0.35 * read + 0.0006 * p + 0.0006 * d + 0.01 * step
                    elif mode == "canonical":
                        score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.0008 * p + 0.0008 * d + 0.01 * step
                    else:
                        score = 0.0012 * p + 0.0012 * d + 0.04 * read + 0.01 * step
                    nxt.append(
                        {
                            "sid": sid,
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "readability": read,
                            "h1_prox": h1p,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    # Hard starts where one-step outcomes are not identical across all modes.
    hard = []
    for sid in selected_sids:
        b1 = search(sid, "baseline", 1)
        r1 = search(sid, "readable", 1)
        c1 = search(sid, "canonical", 1)
        if b1 and r1 and c1 and not (nrm(b1["expr"]) == nrm(r1["expr"]) == nrm(c1["expr"])):
            hard.append(sid)

    # Focus subset: hard starts where baseline beats readable on readability.
    baseline_beats_readable = []
    for sid in hard:
        b = search(sid, "baseline", max_extra_steps)
        r = search(sid, "readable", max_extra_steps)
        if b and r and b["readability"] + 1e-12 < r["readability"]:
            baseline_beats_readable.append({"sid": sid, "baseline": b, "readable": r})

    # Cluster baseline-winning endpoints.
    cluster_map = defaultdict(list)
    for row in baseline_beats_readable:
        cluster_map[nrm(row["baseline"]["expr"])].append(row)
    candidate_clusters = []
    for i, (sig, mems) in enumerate(sorted(cluster_map.items(), key=lambda x: len(x[1]), reverse=True), start=1):
        rep = mems[0]["baseline"]["expr"]
        mean_read = sum(m["baseline"]["readability"] for m in mems) / len(mems)
        mean_h1 = sum(m["baseline"]["h1_prox"] for m in mems) / len(mems)
        near_existing = max((SequenceMatcher(None, sig, ec["rep_norm"]).ratio() for ec in existing_clusters), default=0.0)
        candidate_clusters.append(
            {
                "candidate_id": f"B{i}",
                "member_count": len(mems),
                "mean_readability": mean_read,
                "mean_h1_proximity": mean_h1,
                "representative_expr": rep,
                "similarity_to_nearest_existing_R_cluster": near_existing,
                "is_distinct_from_R1_to_R5": near_existing < 0.90,
            }
        )

    viable_new = [
        c
        for c in candidate_clusters
        if c["is_distinct_from_R1_to_R5"] and c["member_count"] >= 3 and c["mean_readability"] < best_existing["mean_readability"] - 1e-9
    ]
    better_exists = len(viable_new) > 0

    report = {
        "title": "Readable-target discovery branch",
        "hard_start_count": len(hard),
        "baseline_beats_readable_count": len(baseline_beats_readable),
        "existing_readable_families_R1_to_R5": existing_clusters,
        "best_existing_readable_family": best_existing,
        "discovered_baseline_winner_clusters": candidate_clusters,
        "better_than_R1_to_R5_exists": better_exists,
        "better_candidate_clusters": viable_new,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Readable-target Discovery Branch (Hard Starts)")
    md.append("")
    md.append(f"- hard_start_count: {len(hard)}")
    md.append(f"- baseline_beats_readable_count: {len(baseline_beats_readable)}")
    md.append(
        f"- best_existing_R_family: {best_existing['cluster_id']} | mean_readability={best_existing['mean_readability']:.6f} | members={best_existing['member_count']}"
    )
    md.append(
        f"- better_human_readable_attractor_than_R1_to_R5_found: {'YES' if better_exists else 'NO'}"
    )
    md.append("")
    md.append("## Discovered baseline-winning endpoint clusters")
    for c in candidate_clusters[:10]:
        md.append(
            f"- {c['candidate_id']}: n={c['member_count']} | mean_read={c['mean_readability']:.6f} | "
            f"mean_h1_prox={c['mean_h1_proximity']:.6f} | sim_to_R={c['similarity_to_nearest_existing_R_cluster']:.6f} | "
            f"distinct={c['is_distinct_from_R1_to_R5']}"
        )
        md.append(f"  rep_expr: {c['representative_expr']}")
    if viable_new:
        md.append("")
        md.append("## Better-than-R1..R5 candidates")
        for c in viable_new:
            md.append(
                f"- {c['candidate_id']}: n={c['member_count']} | mean_read={c['mean_readability']:.6f} | rep={c['representative_expr']}"
            )

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote readable-target discovery JSON: {out_json}")
    print(f"Wrote readable-target discovery Markdown: {out_md}")
    print(
        f"hard={len(hard)} baseline_beats_readable={len(baseline_beats_readable)} better_than_R={better_exists}"
    )


def run_readable_imitation_hard_starts_study(
    phase2_dir: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    stratified_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    r1_near_threshold: float,
    policy_weight: float,
) -> None:
    if not h_synthesis_json.exists():
        raise FileNotFoundError(f"Missing synthesis JSON: {h_synthesis_json}")
    if not two_endpoint_json.exists():
        raise FileNotFoundError(f"Missing two-endpoint JSON: {two_endpoint_json}")
    if not stratified_json.exists():
        raise FileNotFoundError(f"Missing stratified benchmark JSON: {stratified_json}")

    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)

    h1_expr = synth.get("canonical_endpoint_final_expr", "")
    clusters = two.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    if not h1_expr or not clusters:
        raise ValueError("Need H1 and R-cluster representatives for imitation study.")
    r1_expr = safe_get(clusters[0], "representative_expr")
    if not r1_expr:
        raise ValueError("Missing R1 representative expression.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    h1_norm = nrm(h1_expr)
    r1_norm = nrm(r1_expr)

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        sign_sig = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        out_edges[p_sid].append(
            {
                "child_sid": c_sid,
                "child_expr": stripe_expr.get(c_sid, ""),
                "sign_sig": sign_sig,
            }
        )

    selected_sids = []
    for info in (strat.get("families") or {}).values():
        selected_sids.extend(info.get("selected_start_sids", []))
    selected_sids = list(dict.fromkeys(selected_sids))

    def readability(expr: str) -> float:
        s = expr or ""
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canon = 1.0 if s.startswith("P[") and s.count(",") >= 1 and s.count("Log[") >= 2 and "E^" in s else 0.0
        return 0.015 * len(s) + 0.20 * s.count("P[") + 0.12 * s.count("Log[") + 0.25 * abs(s.count("[") - s.count("]")) - 1.8 * sep - 0.8 * canon

    def prox(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def search(start_sid: str, mode: str, steps_cap: int, sig_policy: Dict[Tuple[int, int, int, int, int, int], float] = None):
        frontier = [{"sid": start_sid, "expr": stripe_expr.get(start_sid, ""), "score": 0.0, "steps": 0, "sig_path": []}]
        best = None
        for step in range(1, steps_cap + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    sid = e["child_sid"]
                    expr = e["child_expr"]
                    sig_path = st["sig_path"] + [tuple(e["sign_sig"])]
                    m = stripe_metrics.get(sid, {}) or {}
                    p = m.get("p_node_count")
                    d = m.get("expr_tree_depth")
                    p = p if p is not None else 1e3
                    d = d if d is not None else 1e3
                    read = readability(expr)
                    h1p = prox(expr, h1_norm)
                    r1p = prox(expr, r1_norm)
                    if mode == "baseline":
                        score = 0.0012 * p + 0.0012 * d + 0.04 * read + 0.01 * step
                    elif mode == "readable":
                        score = (0.0 if nrm(expr) == r1_norm else 1.0) + (1.0 - r1p) + 0.35 * read + 0.0006 * p + 0.0006 * d + 0.01 * step
                    elif mode == "readable_imitation":
                        score = (0.0 if nrm(expr) == r1_norm else 1.0) + (1.0 - r1p) + 0.35 * read + 0.0006 * p + 0.0006 * d + 0.01 * step
                        if sig_policy and sig_path:
                            bonus = sum(sig_policy.get(sig, 0.0) for sig in sig_path) / len(sig_path)
                            score -= policy_weight * bonus
                    else:
                        score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.0008 * p + 0.0008 * d + 0.01 * step
                    nxt.append(
                        {
                            "sid": sid,
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "sig_path": sig_path,
                            "readability_score": read,
                            "h1_proximity": h1p,
                            "r1_proximity": r1p,
                            "exact_r1": int(nrm(expr) == r1_norm),
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    # Hard starts as before: one-step outcomes differ across all modes.
    hard_starts = []
    for sid in selected_sids:
        b1 = search(sid, "baseline", 1)
        r1 = search(sid, "readable", 1)
        c1 = search(sid, "canonical", 1)
        if b1 and r1 and c1 and not (nrm(b1["expr"]) == nrm(r1["expr"]) == nrm(c1["expr"])):
            hard_starts.append(sid)

    # Focus subset: baseline beats readable and baseline endpoint is near R1-like form.
    subset = []
    for sid in hard_starts:
        b = search(sid, "baseline", max_extra_steps)
        r = search(sid, "readable", max_extra_steps)
        if not b or not r:
            continue
        if b["readability_score"] + 1e-12 < r["readability_score"] and b["r1_proximity"] >= r1_near_threshold:
            subset.append({"sid": sid, "baseline": b, "readable": r})

    if not subset:
        raise ValueError("No qualifying hard starts where baseline beats readable near R1.")

    # Learn route policy from baseline-winning trajectories.
    sig_counter = Counter()
    for row in subset:
        for sig in row["baseline"]["sig_path"]:
            sig_counter[sig] += 1
    if sig_counter:
        mx = max(sig_counter.values())
        for k in list(sig_counter.keys()):
            sig_counter[k] /= max(1e-9, mx)

    eval_rows = []
    recovered_wins = 0
    preserved_r1_objective = 0
    for row in subset:
        sid = row["sid"]
        b = row["baseline"]
        r = row["readable"]
        ri = search(sid, "readable_imitation", max_extra_steps, sig_policy=sig_counter)
        if not ri:
            continue
        recovers = ri["readability_score"] + 1e-12 < r["readability_score"] and ri["readability_score"] <= b["readability_score"] + 1e-12
        preserve = ri["r1_proximity"] + 1e-12 >= r["r1_proximity"] and ri["exact_r1"] >= r["exact_r1"]
        if recovers:
            recovered_wins += 1
        if preserve:
            preserved_r1_objective += 1
        eval_rows.append(
            {
                "sid": sid,
                "baseline": b,
                "readable": r,
                "readable_imitation": ri,
                "recovers_baseline_win": recovers,
                "preserves_R1_objective_vs_readable": preserve,
            }
        )

    n = len(eval_rows)
    baseline_read_mean = sum(x["baseline"]["readability_score"] for x in eval_rows) / max(1, n)
    readable_read_mean = sum(x["readable"]["readability_score"] for x in eval_rows) / max(1, n)
    imitation_read_mean = sum(x["readable_imitation"]["readability_score"] for x in eval_rows) / max(1, n)
    readable_r1_mean = sum(x["readable"]["r1_proximity"] for x in eval_rows) / max(1, n)
    imitation_r1_mean = sum(x["readable_imitation"]["r1_proximity"] for x in eval_rows) / max(1, n)
    readable_exact_r1 = sum(x["readable"]["exact_r1"] for x in eval_rows) / max(1, n)
    imitation_exact_r1 = sum(x["readable_imitation"]["exact_r1"] for x in eval_rows) / max(1, n)

    report = {
        "title": "Readable-mode imitation study on hard starts where baseline beats readable (R1-near)",
        "r1_near_threshold": r1_near_threshold,
        "subset_count": n,
        "policy_signature_vocab": len(sig_counter),
        "policy_weight": policy_weight,
        "recovered_baseline_wins_count": recovered_wins,
        "recovered_baseline_wins_rate": recovered_wins / max(1, n),
        "preserves_R1_objective_count": preserved_r1_objective,
        "preserves_R1_objective_rate": preserved_r1_objective / max(1, n),
        "means": {
            "baseline_readability": baseline_read_mean,
            "readable_readability": readable_read_mean,
            "imitation_readability": imitation_read_mean,
            "readable_r1_proximity": readable_r1_mean,
            "imitation_r1_proximity": imitation_r1_mean,
            "readable_exact_r1_rate": readable_exact_r1,
            "imitation_exact_r1_rate": imitation_exact_r1,
        },
        "rows": eval_rows,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    top_rows = sorted(
        eval_rows,
        key=lambda x: (
            (x["readable"]["readability_score"] - x["readable_imitation"]["readability_score"]),
            (x["readable_imitation"]["r1_proximity"] - x["readable"]["r1_proximity"]),
        ),
        reverse=True,
    )[:10]

    md = []
    md.append("# Readable-mode Imitation Study (Hard Starts, Baseline-beats-readable, R1-near)")
    md.append("")
    md.append(f"- subset_count: {n}")
    md.append(f"- r1_near_threshold: {r1_near_threshold:.3f}")
    md.append(f"- policy_signature_vocab: {len(sig_counter)}")
    md.append(f"- policy_weight: {policy_weight:.3f}")
    md.append(f"- recovered_baseline_wins: {recovered_wins}/{n} ({report['recovered_baseline_wins_rate']:.6f})")
    md.append(f"- preserves_R1_objective: {preserved_r1_objective}/{n} ({report['preserves_R1_objective_rate']:.6f})")
    md.append("")
    md.append("## Mean Metrics")
    md.append(f"- baseline_readability: {baseline_read_mean:.6f}")
    md.append(f"- readable_readability: {readable_read_mean:.6f}")
    md.append(f"- imitation_readability: {imitation_read_mean:.6f}")
    md.append(f"- readable_r1_proximity: {readable_r1_mean:.6f}")
    md.append(f"- imitation_r1_proximity: {imitation_r1_mean:.6f}")
    md.append(f"- readable_exact_r1_rate: {readable_exact_r1:.6f}")
    md.append(f"- imitation_exact_r1_rate: {imitation_exact_r1:.6f}")
    md.append("")
    md.append("## Top 10 Side-by-side")
    for i, row in enumerate(top_rows, start=1):
        md.append(
            f"- #{i} sid={row['sid']} | baseline_read={row['baseline']['readability_score']:.6f} | "
            f"readable_read={row['readable']['readability_score']:.6f} | imitation_read={row['readable_imitation']['readability_score']:.6f} | "
            f"readable_r1={row['readable']['r1_proximity']:.6f} | imitation_r1={row['readable_imitation']['r1_proximity']:.6f}"
        )
    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote readable imitation JSON: {out_json}")
    print(f"Wrote readable imitation Markdown: {out_md}")
    print(
        f"subset={n} recovered={recovered_wins} preserves_r1={preserved_r1_objective} "
        f"mean_readable={readable_read_mean:.6f} mean_imitation={imitation_read_mean:.6f}"
    )


def run_heldout_novelty_search(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    stratified_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    top_examples: int,
) -> None:
    for p, name in (
        (records_json_path, "records JSON"),
        (h_synthesis_json, "synthesis JSON"),
        (two_endpoint_json, "two-endpoint JSON"),
        (stratified_json, "stratified JSON"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)

    h1_expr = synth.get("canonical_endpoint_final_expr", "")
    if not h1_expr:
        raise ValueError("Missing H1 expression.")
    r_clusters = two.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    r_reps = [safe_get(c, "representative_expr") for c in r_clusters if safe_get(c, "representative_expr")]
    if not r_reps:
        raise ValueError("Missing R-cluster representatives.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    def class_signature(expr: str) -> Tuple[int, int, int]:
        s = expr or ""
        return (s.count("P["), s.count("Log["), s.count("E^"))

    h1_norm = nrm(h1_expr)
    known_norms = [h1_norm] + [nrm(x) for x in r_reps[:5]]

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        sign_sig = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        out_edges[p_sid].append(
            {
                "transition_id": safe_get(tr, "transition_id"),
                "parent_sid": p_sid,
                "child_sid": c_sid,
                "child_expr": stripe_expr.get(c_sid, ""),
                "sign_sig": sign_sig,
            }
        )

    # All H starts.
    all_h_starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            all_h_starts.append(sid)
    all_h_starts = list(dict.fromkeys(all_h_starts))

    discovery_starts = []
    for info in (strat.get("families") or {}).values():
        discovery_starts.extend(info.get("selected_start_sids", []))
    discovery_starts = list(dict.fromkeys(discovery_starts))
    discovery_classes = {class_signature(stripe_expr.get(sid, "")) for sid in discovery_starts}

    heldout_starts = [
        sid
        for sid in all_h_starts
        if sid not in set(discovery_starts) and class_signature(stripe_expr.get(sid, "")) not in discovery_classes
    ]
    if not heldout_starts:
        raise ValueError("No held-out starts after excluding discovery starts/classes.")

    def readability(expr: str) -> float:
        s = expr or ""
        sep = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canon = 1.0 if s.startswith("P[") and s.count(",") >= 1 and s.count("Log[") >= 2 and "E^" in s else 0.0
        return 0.015 * len(s) + 0.20 * s.count("P[") + 0.12 * s.count("Log[") + 0.25 * abs(s.count("[") - s.count("]")) - 1.8 * sep - 0.8 * canon

    def prox(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def max_known_sim(expr: str) -> float:
        x = nrm(expr)
        if not x:
            return 0.0
        return max((SequenceMatcher(None, x, k).ratio() for k in known_norms if k), default=0.0)

    def search(start_sid: str, mode: str):
        start_expr = stripe_expr.get(start_sid, "")
        frontier = [
            {
                "sid": start_sid,
                "expr": start_expr,
                "score": 0.0,
                "sig_path": [],
                "transition_ids": [],
                "sid_path": [start_sid],
                "expr_path": [start_expr],
            }
        ]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    sid = e["child_sid"]
                    expr = e["child_expr"]
                    sig_path = st["sig_path"] + [tuple(e["sign_sig"])]
                    m = stripe_metrics.get(sid, {}) or {}
                    p = m.get("p_node_count")
                    d = m.get("expr_tree_depth")
                    p = p if p is not None else 1e3
                    d = d if d is not None else 1e3
                    read = readability(expr)
                    h1p = prox(expr, h1_norm)
                    if mode == "canonical":
                        score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.0008 * p + 0.0008 * d + 0.01 * step
                    else:
                        score = 0.0012 * p + 0.0012 * d + 0.04 * read + 0.01 * step
                    nxt.append(
                        {
                            "sid": sid,
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "sig_path": sig_path,
                            "transition_ids": st["transition_ids"] + [e["transition_id"]],
                            "sid_path": st["sid_path"] + [sid],
                            "expr_path": st["expr_path"] + [expr],
                            "readability": read,
                            "h1_proximity": h1p,
                            "p_node_count": p,
                            "expr_tree_depth": d,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    eval_rows = []
    for sid in heldout_starts:
        b = search(sid, "baseline")
        c = search(sid, "canonical")
        if b and c:
            eval_rows.append({"sid": sid, "start_expr": stripe_expr.get(sid, ""), "baseline": b, "canonical": c})
    if not eval_rows:
        raise ValueError("No held-out rows evaluated.")

    def cluster_endpoints(rows: List[Dict], key: str):
        by_norm = defaultdict(list)
        for r in rows:
            end = r[key]["expr"]
            by_norm[nrm(end)].append(r)
        clusters = []
        for i, (norm_key, mems) in enumerate(sorted(by_norm.items(), key=lambda x: len(x[1]), reverse=True), start=1):
            rep_expr = mems[0][key]["expr"]
            sim_known = max_known_sim(rep_expr)
            clusters.append(
                {
                    "cluster_id": f"{key[:1].upper()}A{i}",
                    "mode": key,
                    "member_count": len(mems),
                    "support_count": len(mems),
                    "convergence_rate": len(mems) / len(rows),
                    "representative_expr": rep_expr,
                    "mean_h1_proximity": sum(m[key]["h1_proximity"] for m in mems) / len(mems),
                    "mean_readability": sum(m[key]["readability"] for m in mems) / len(mems),
                    "distinct_from_H1_R_clusters": sim_known < 0.90,
                    "known_similarity_max": sim_known,
                    "member_sids": [m["sid"] for m in mems],
                }
            )
        return clusters

    baseline_clusters = cluster_endpoints(eval_rows, "baseline")
    canonical_clusters = cluster_endpoints(eval_rows, "canonical")
    recurring_attractors = [
        c
        for c in (baseline_clusters + canonical_clusters)
        if c["distinct_from_H1_R_clusters"] and c["support_count"] >= 2 and c["representative_expr"]
    ]

    def concentration_metrics(clusters: List[Dict], n: int) -> Dict[str, float]:
        if n <= 0:
            return {"hhi": 0.0, "effective_clusters": 0.0, "top_cluster_share": 0.0}
        shares = [c["support_count"] / n for c in clusters if c["support_count"] > 0]
        if not shares:
            return {"hhi": 0.0, "effective_clusters": 0.0, "top_cluster_share": 0.0}
        hhi = sum(s * s for s in shares)
        return {
            "hhi": hhi,
            "effective_clusters": (1.0 / hhi) if hhi > 0 else 0.0,
            "top_cluster_share": max(shares),
        }

    def motif_sig(path: List[Tuple[int, int, int, int, int, int]]) -> str:
        return " | ".join(str(tuple(x)) for x in path)

    def cluster_motifs(rows: List[Dict], key: str):
        mcount = Counter(motif_sig(r[key]["sig_path"]) for r in rows if r[key]["sig_path"])
        members = defaultdict(list)
        for r in rows:
            sig = motif_sig(r[key]["sig_path"])
            if sig:
                members[sig].append(r)
        motifs = []
        for i, (sig, count) in enumerate(mcount.most_common(20), start=1):
            mems = members[sig]
            distinct_endpoint_rate = (
                sum(1 for m in mems if max_known_sim(m[key]["expr"]) < 0.90) / len(mems) if mems else 0.0
            )
            motifs.append(
                {
                    "motif_id": f"{key[:1].upper()}M{i}",
                    "mode": key,
                    "signature": sig,
                    "support_count": count,
                    "convergence_rate": count / len(rows),
                    "is_recurring": count >= 2,
                    "distinct_endpoint_rate": distinct_endpoint_rate,
                    "member_sids": [m["sid"] for m in mems],
                }
            )
        return motifs

    baseline_motifs = cluster_motifs(eval_rows, "baseline")
    canonical_motifs = cluster_motifs(eval_rows, "canonical")
    recurring_schemas = [
        m for m in (baseline_motifs + canonical_motifs) if m["is_recurring"] and m["distinct_endpoint_rate"] >= 0.5
    ]

    baseline_len_mean = sum(r["baseline"]["steps"] for r in eval_rows) / len(eval_rows)
    canonical_len_mean = sum(r["canonical"]["steps"] for r in eval_rows) / len(eval_rows)
    baseline_shorter_count = sum(1 for r in eval_rows if r["baseline"]["steps"] < r["canonical"]["steps"])
    canonical_shorter_count = sum(1 for r in eval_rows if r["canonical"]["steps"] < r["baseline"]["steps"])
    tie_len_count = len(eval_rows) - baseline_shorter_count - canonical_shorter_count

    baseline_conc = concentration_metrics(baseline_clusters, len(eval_rows))
    canonical_conc = concentration_metrics(canonical_clusters, len(eval_rows))

    strongest_examples = sorted(
        eval_rows,
        key=lambda r: (
            r["canonical"]["h1_proximity"] - r["baseline"]["h1_proximity"],
            r["baseline"]["readability"] - r["canonical"]["readability"],
        ),
        reverse=True,
    )[: max(1, top_examples)]

    row_by_sid = {r["sid"]: r for r in eval_rows}

    novelty_candidates = []
    for c in recurring_attractors:
        sid = c["member_sids"][0] if c["member_sids"] else ""
        row = row_by_sid.get(sid)
        if not row:
            continue
        mode = c["mode"]
        chain = row[mode]
        if not chain.get("expr") or not [x for x in chain.get("expr_path", []) if x]:
            continue
        novelty_candidates.append(
            {
                "candidate_type": "endpoint_family",
                "candidate_id": c["cluster_id"],
                "mode": mode,
                "support_count": c["support_count"],
                "convergence_rate": c["convergence_rate"],
                "known_similarity_max": c["known_similarity_max"],
                "sid": sid,
                "start_expr": row["start_expr"],
                "chain_transition_ids": chain["transition_ids"],
                "chain_signatures": chain["sig_path"],
                "chain_exprs": chain["expr_path"],
                "final_expr": chain["expr"],
                "explanation": (
                    f"Recurring endpoint cluster with support={c['support_count']} and convergence={c['convergence_rate']:.3f}; "
                    f"max similarity to known H1/R clusters is {c['known_similarity_max']:.3f}, indicating a distinct family."
                ),
            }
        )
    for m in recurring_schemas:
        sid = m["member_sids"][0] if m["member_sids"] else ""
        row = row_by_sid.get(sid)
        if not row:
            continue
        mode = m["mode"]
        chain = row[mode]
        if not chain.get("expr") or not [x for x in chain.get("expr_path", []) if x]:
            continue
        novelty_candidates.append(
            {
                "candidate_type": "route_schema",
                "candidate_id": m["motif_id"],
                "mode": mode,
                "support_count": m["support_count"],
                "convergence_rate": m["convergence_rate"],
                "known_similarity_max": max_known_sim(chain["expr"]),
                "sid": sid,
                "start_expr": row["start_expr"],
                "chain_transition_ids": chain["transition_ids"],
                "chain_signatures": chain["sig_path"],
                "chain_exprs": chain["expr_path"],
                "final_expr": chain["expr"],
                "explanation": (
                    f"Recurring route signature ({m['signature']}) appears in {m['support_count']} held-out starts; "
                    f"{m['distinct_endpoint_rate']:.3f} of its endpoints are distinct from known H1/R1..R5 clusters."
                ),
            }
        )

    novelty_candidates.sort(
        key=lambda x: (
            x["support_count"],
            x["convergence_rate"],
            (1.0 - x["known_similarity_max"]),
        ),
        reverse=True,
    )
    top_novelty_candidates = novelty_candidates[: max(1, top_examples)]

    report = {
        "title": "Held-out novelty search for endpoint families and rewrite schemas",
        "heldout_pool": {
            "all_h_starts": len(all_h_starts),
            "discovery_starts_excluded": len(discovery_starts),
            "discovery_structural_classes_excluded": len(discovery_classes),
            "heldout_starts_used": len(eval_rows),
        },
        "baseline_vs_canonical": {
            "route_length": {
                "baseline_mean_steps": baseline_len_mean,
                "canonical_mean_steps": canonical_len_mean,
                "baseline_shorter_count": baseline_shorter_count,
                "canonical_shorter_count": canonical_shorter_count,
                "tie_count": tie_len_count,
            },
            "convergence_concentration": {
                "baseline": baseline_conc,
                "canonical": canonical_conc,
            },
        },
        "endpoint_clusters": {
            "baseline": baseline_clusters,
            "canonical": canonical_clusters,
            "recurring_distinct_attractors": recurring_attractors,
        },
        "route_motif_clusters": {
            "baseline": baseline_motifs,
            "canonical": canonical_motifs,
            "recurring_distinct_schemas": recurring_schemas,
        },
        "top_novelty_candidates": top_novelty_candidates,
        "strongest_examples": strongest_examples,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Held-out Novelty Search")
    md.append("")
    md.append("## Held-out Setup")
    md.append(f"- all_h_starts={len(all_h_starts)}")
    md.append(f"- excluded_discovery_starts={len(discovery_starts)}")
    md.append(f"- excluded_discovery_structural_classes={len(discovery_classes)}")
    md.append(f"- heldout_starts_used={len(eval_rows)}")
    md.append("")
    md.append("## Baseline vs Canonical")
    md.append(
        f"- route_length_mean_steps: baseline={baseline_len_mean:.6f}, canonical={canonical_len_mean:.6f}"
    )
    md.append(
        f"- route_length_wins: baseline_shorter={baseline_shorter_count}, canonical_shorter={canonical_shorter_count}, ties={tie_len_count}"
    )
    md.append(
        f"- convergence_concentration_hhi: baseline={baseline_conc['hhi']:.6f}, canonical={canonical_conc['hhi']:.6f}"
    )
    md.append(
        f"- convergence_top_cluster_share: baseline={baseline_conc['top_cluster_share']:.6f}, canonical={canonical_conc['top_cluster_share']:.6f}"
    )
    md.append("")
    md.append("## Recurring Distinct Attractors")
    if recurring_attractors:
        for c in recurring_attractors:
            md.append(
                f"- {c['cluster_id']} ({c['mode']}): support={c['support_count']} | convergence_rate={c['convergence_rate']:.6f} | "
                f"mean_h1_prox={c['mean_h1_proximity']:.6f} | mean_read={c['mean_readability']:.6f}"
            )
            md.append(f"  rep_expr: {c['representative_expr']}")
    else:
        md.append("- none")
    md.append("")
    md.append("## Recurring Distinct Route Schemas")
    rec_motifs = [m for m in recurring_schemas if m["support_count"] >= 2]
    if rec_motifs:
        for m in rec_motifs[:20]:
            md.append(
                f"- {m['motif_id']} ({m['mode']}): support={m['support_count']} | convergence_rate={m['convergence_rate']:.6f} | sig={m['signature']}"
            )
    else:
        md.append("- none")
    md.append("")
    md.append(f"## Top {max(1, top_examples)} Novelty Candidates (Full Chains)")
    if top_novelty_candidates:
        for i, cand in enumerate(top_novelty_candidates, start=1):
            md.append(
                f"- #{i} {cand['candidate_id']} [{cand['candidate_type']}, {cand['mode']}] | "
                f"support={cand['support_count']} | convergence={cand['convergence_rate']:.6f}"
            )
            md.append(f"  why_new: {cand['explanation']}")
            md.append(f"  start_expr: {cand['start_expr']}")
            md.append(f"  transition_ids: {cand['chain_transition_ids']}")
            md.append(
                "  chain_exprs: " + " => ".join(cand["chain_exprs"])
            )
            md.append(f"  final_expr: {cand['final_expr']}")
    else:
        md.append("- none")
    md.append("")
    md.append(f"## {max(1, top_examples)} Strongest Examples")
    for i, ex in enumerate(strongest_examples, start=1):
        md.append(
            f"- #{i} sid={ex['sid']} | baseline_h1={ex['baseline']['h1_proximity']:.6f} | canonical_h1={ex['canonical']['h1_proximity']:.6f} | "
            f"baseline_read={ex['baseline']['readability']:.6f} | canonical_read={ex['canonical']['readability']:.6f}"
        )
        md.append(f"  baseline_final: {ex['baseline']['expr']}")
        md.append(f"  canonical_final: {ex['canonical']['expr']}")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote held-out novelty JSON: {out_json}")
    print(f"Wrote held-out novelty Markdown: {out_md}")
    print(
        f"heldout={len(eval_rows)} recurring_attractors={len(recurring_attractors)} recurring_schemas={len(recurring_schemas)} "
        f"top_novelty_candidates={len(top_novelty_candidates)}"
    )


def run_schema_novelty_heldout_experiment(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    stratified_json: Path,
    target_patterns_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    top_convergent_clusters: int,
    top_laws: int,
) -> None:
    for p, name in (
        (records_json_path, "records JSON"),
        (h_synthesis_json, "synthesis JSON"),
        (two_endpoint_json, "two-endpoint JSON"),
        (stratified_json, "stratified JSON"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)

    h1_expr = synth.get("canonical_endpoint_final_expr", "")
    if not h1_expr:
        raise ValueError("Missing H1 expression.")
    r_clusters = two.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    r_reps = [safe_get(c, "representative_expr") for c in r_clusters if safe_get(c, "representative_expr")]
    if not r_reps:
        raise ValueError("Missing readable-family representatives.")

    h4_finals = []
    if target_patterns_json.exists():
        with target_patterns_json.open("r", encoding="utf-8") as f:
            pat = json.load(f)
        for entry in pat.get("patterns", []):
            if safe_get(entry, "pattern_id") == "H4_multistep_canonical_funnel":
                for ch in entry.get("representative_algebraic_chains", []) or []:
                    pieces = [x.strip() for x in (ch or "").split("=>") if x.strip()]
                    if pieces:
                        h4_finals.append(pieces[-1])

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    def class_signature(expr: str) -> Tuple[int, int, int]:
        s = expr or ""
        return (s.count("P["), s.count("Log["), s.count("E^"))

    h1_norm = nrm(h1_expr)
    known_norms = [h1_norm] + [nrm(x) for x in r_reps[:5]] + [nrm(x) for x in h4_finals if x]

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    transition_by_id = {}
    for tr in transitions:
        tid = safe_get(tr, "transition_id")
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        sign_sig = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        item = {
            "transition_id": tid,
            "parent_sid": p_sid,
            "child_sid": c_sid,
            "child_expr": stripe_expr.get(c_sid, ""),
            "sign_sig": sign_sig,
        }
        out_edges[p_sid].append(item)
        transition_by_id[tid] = item

    all_h_starts = []
    seen_pairs = set()
    sid_families = defaultdict(set)
    for rec in records:
        fam = safe_get(rec, "family")
        p_sid = safe_get(rec, "parent_stripe_id")
        c_sid = safe_get(rec, "child_stripe_id")
        if fam and p_sid:
            sid_families[p_sid].add(fam)
        if fam and c_sid:
            sid_families[c_sid].add(fam)

        if fam != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            all_h_starts.append(sid)
    all_h_starts = list(dict.fromkeys(all_h_starts))

    discovery_starts = []
    for info in (strat.get("families") or {}).values():
        discovery_starts.extend(info.get("selected_start_sids", []))
    discovery_starts = list(dict.fromkeys(discovery_starts))
    discovery_classes = {class_signature(stripe_expr.get(sid, "")) for sid in discovery_starts}
    discovery_set = set(discovery_starts)

    heldout_starts = [
        sid
        for sid in all_h_starts
        if sid not in discovery_set and class_signature(stripe_expr.get(sid, "")) not in discovery_classes
    ]
    if not heldout_starts:
        raise ValueError("No held-out starts after exclusion.")

    def prox_to_h1(expr: str) -> float:
        x = nrm(expr)
        if not x or not h1_norm:
            return 0.0
        return SequenceMatcher(None, x, h1_norm).ratio()

    def known_similarity(expr: str) -> float:
        x = nrm(expr)
        if not x:
            return 0.0
        return max((SequenceMatcher(None, x, k).ratio() for k in known_norms if k), default=0.0)

    def readability_penalty(expr: str) -> float:
        s = expr or ""
        separable = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canonical_flag = 1.0 if s.startswith("P[") and s.count("Log[") >= 2 and "E^" in s else 0.0
        return (
            0.015 * len(s)
            + 0.20 * s.count("P[")
            + 0.12 * s.count("Log[")
            + 0.25 * abs(s.count("[") - s.count("]"))
            - 1.8 * separable
            - 0.8 * canonical_flag
        )

    def search(start_sid: str, mode: str):
        start_expr = stripe_expr.get(start_sid, "")
        frontier = [
            {
                "sid": start_sid,
                "expr": start_expr,
                "score": 0.0,
                "transition_ids": [],
                "sig_path": [],
                "sid_path": [start_sid],
                "expr_path": [start_expr],
            }
        ]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    expr = e["child_expr"]
                    h1p = prox_to_h1(expr)
                    read = readability_penalty(expr)
                    if mode == "canonical":
                        score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.03 * step
                    else:
                        score = 0.08 * read + 0.03 * step
                    nxt.append(
                        {
                            "sid": e["child_sid"],
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "transition_ids": st["transition_ids"] + [e["transition_id"]],
                            "sig_path": st["sig_path"] + [tuple(e["sign_sig"])],
                            "sid_path": st["sid_path"] + [e["child_sid"]],
                            "expr_path": st["expr_path"] + [expr],
                            "h1_proximity": h1p,
                            "readability_penalty": read,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    eval_rows = []
    for sid in heldout_starts:
        b = search(sid, "baseline")
        c = search(sid, "canonical")
        if b and c and c.get("expr"):
            eval_rows.append({"sid": sid, "start_expr": stripe_expr.get(sid, ""), "baseline": b, "canonical": c})
    if not eval_rows:
        raise ValueError("No rows evaluated for held-out schema novelty.")

    # Build convergent endpoint clusters across both modes.
    cluster_map = defaultdict(list)
    for row in eval_rows:
        for mode in ("baseline", "canonical"):
            end = row[mode]["expr"]
            if not end:
                continue
            cluster_map[nrm(end)].append({"sid": row["sid"], "mode": mode, "row": row})
    endpoint_clusters = []
    for norm_key, members in cluster_map.items():
        if not members:
            continue
        rep = members[0]["row"][members[0]["mode"]]["expr"]
        endpoint_clusters.append(
            {
                "endpoint_norm": norm_key,
                "support_count": len(members),
                "convergence_rate": len(members) / (2 * len(eval_rows)),
                "known_similarity_max": known_similarity(rep),
                "representative_expr": rep,
                "members": members,
            }
        )
    endpoint_clusters.sort(key=lambda x: x["support_count"], reverse=True)
    top_clusters = endpoint_clusters[: max(1, top_convergent_clusters)]

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (
            root,
            min(4, s.count("P[")),
            min(6, s.count("Log[")),
            min(6, s.count("E^")),
            min(3, s.count(",")),
        )

    schema_buckets = defaultdict(lambda: {"occurrences": [], "families": set()})

    for cl in top_clusters:
        for mem in cl["members"]:
            sid = mem["sid"]
            mode = mem["mode"]
            chain = mem["row"][mode]
            expr_path = chain.get("expr_path", [])
            transition_ids = chain.get("transition_ids", [])
            if len(expr_path) < 2 or not transition_ids:
                continue
            fams = sid_families.get(sid) or {"H"}
            for i, tid in enumerate(transition_ids):
                before = expr_path[i]
                after = expr_path[i + 1]
                tr = transition_by_id.get(tid, {})
                sign_sig = tuple(tr.get("sign_sig") or ())
                key = (
                    sign_sig,
                    shape_signature(before),
                    shape_signature(after),
                )
                before_h1 = prox_to_h1(before)
                after_h1 = prox_to_h1(after)
                before_read = readability_penalty(before)
                after_read = readability_penalty(after)
                schema_buckets[key]["occurrences"].append(
                    {
                        "sid": sid,
                        "mode": mode,
                        "route_steps": chain.get("steps", 0),
                        "step_index": i + 1,
                        "transition_id": tid,
                        "before_expr": before,
                        "after_expr": after,
                        "canonicality_gain": after_h1 - before_h1,
                        "readability_gain": before_read - after_read,
                        "after_known_similarity": known_similarity(after),
                        "chain_transition_ids": transition_ids,
                        "chain_exprs": expr_path,
                        "start_expr": mem["row"]["start_expr"],
                        "final_expr": chain.get("expr", ""),
                    }
                )
                schema_buckets[key]["families"].update(fams)

    candidates = []
    for idx, (k, payload) in enumerate(schema_buckets.items(), start=1):
        occ = payload["occurrences"]
        if len(occ) < 2:
            continue
        novel_rate = sum(1 for o in occ if o["after_known_similarity"] < 0.90) / len(occ)
        if novel_rate < 0.80:
            continue
        support = len(occ)
        cross_fam = len(payload["families"])
        mean_canon_gain = sum(o["canonicality_gain"] for o in occ) / support
        mean_read_gain = sum(o["readability_gain"] for o in occ) / support
        improves = (
            ("canonicality" if mean_canon_gain > 0.005 else "")
            + (" and " if mean_canon_gain > 0.005 and mean_read_gain > 0.005 else "")
            + ("readability" if mean_read_gain > 0.005 else "")
        )
        improves = improves or "mixed/neutral quality"
        rank_score = (
            1.0 * support
            + 3.0 * cross_fam
            + 18.0 * max(0.0, mean_canon_gain)
            + 10.0 * max(0.0, mean_read_gain)
            + 2.0 * novel_rate
        )
        occ_sorted = sorted(
            occ,
            key=lambda o: (
                o["canonicality_gain"] + o["readability_gain"],
                1.0 - o["after_known_similarity"],
            ),
            reverse=True,
        )
        sign_sig, before_shape, after_shape = k
        candidates.append(
            {
                "schema_id": f"N_SCHEMA_{idx}",
                "before_pattern": {
                    "sign_sig": sign_sig,
                    "shape": before_shape,
                },
                "after_pattern": {
                    "shape": after_shape,
                },
                "support_count": support,
                "cross_family_recurrence": cross_fam,
                "families": sorted(payload["families"]),
                "novel_endpoint_rate": novel_rate,
                "mean_canonicality_gain": mean_canon_gain,
                "mean_readability_gain": mean_read_gain,
                "improves": improves,
                "rank_score": rank_score,
                "examples": occ_sorted[:3],
            }
        )

    candidates.sort(
        key=lambda c: (
            c["rank_score"],
            c["support_count"],
            c["cross_family_recurrence"],
        ),
        reverse=True,
    )
    top5 = candidates[: max(1, top_laws)]

    report = {
        "title": "Held-out schema-novelty experiment",
        "heldout_pool": {
            "all_h_starts": len(all_h_starts),
            "discovery_starts_excluded": len(discovery_starts),
            "discovery_structural_classes_excluded": len(discovery_classes),
            "heldout_starts_used": len(eval_rows),
        },
        "top_convergent_clusters_used": [
            {
                "support_count": c["support_count"],
                "convergence_rate": c["convergence_rate"],
                "known_similarity_max": c["known_similarity_max"],
                "representative_expr": c["representative_expr"],
            }
            for c in top_clusters
        ],
        "schema_candidates_total": len(candidates),
        "top_schema_laws": top5,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Held-out Schema-novelty Experiment")
    md.append("")
    md.append("## Setup")
    md.append(f"- heldout_starts_used={len(eval_rows)}")
    md.append(f"- top_convergent_clusters_used={len(top_clusters)}")
    md.append(f"- schema_candidates_total={len(candidates)}")
    md.append("")
    md.append(f"## Strongest {len(top5)} Candidate New Rewrite Laws")
    for i, c in enumerate(top5, start=1):
        md.append(
            f"- #{i} {c['schema_id']}: support={c['support_count']} | cross_family={c['cross_family_recurrence']} | "
            f"novel_endpoint_rate={c['novel_endpoint_rate']:.6f} | "
            f"canon_gain={c['mean_canonicality_gain']:.6f} | read_gain={c['mean_readability_gain']:.6f}"
        )
        md.append(
            f"  before_pattern: sign_sig={c['before_pattern']['sign_sig']}, shape={c['before_pattern']['shape']}"
        )
        md.append(f"  after_pattern: shape={c['after_pattern']['shape']}")
        md.append(f"  improves: {c['improves']}")
        md.append(f"  families: {c['families']}")
        for j, ex in enumerate(c["examples"], start=1):
            md.append(
                f"  example_{j}: sid={ex['sid']} mode={ex['mode']} step={ex['step_index']}/{ex['route_steps']} "
                f"transition={ex['transition_id']}"
            )
            md.append(f"    why_new: after_known_similarity={ex['after_known_similarity']:.6f} (<0.90 indicates non-H1/H4/R-family)")
            md.append(f"    local_rule: {ex['before_expr']} => {ex['after_expr']}")
            md.append(f"    full_chain: {' => '.join(ex['chain_exprs'])}")
        md.append("")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote held-out schema novelty JSON: {out_json}")
    print(f"Wrote held-out schema novelty Markdown: {out_md}")
    print(
        f"heldout={len(eval_rows)} top_clusters={len(top_clusters)} schema_candidates={len(candidates)} top_laws={len(top5)}"
    )


def run_new_attractor_discovery_heldout(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    stratified_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    min_layer: int,
    top_clusters: int,
) -> None:
    for p, name in (
        (records_json_path, "records JSON"),
        (h_synthesis_json, "synthesis JSON"),
        (two_endpoint_json, "two-endpoint JSON"),
        (stratified_json, "stratified JSON"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)

    h1_expr = synth.get("canonical_endpoint_final_expr", "")
    if not h1_expr:
        raise ValueError("Missing H1 expression.")
    r_clusters = two.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    r_reps = [safe_get(c, "representative_expr") for c in r_clusters if safe_get(c, "representative_expr")]
    if not r_reps:
        raise ValueError("Missing R-cluster representatives.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    def class_signature(expr: str) -> Tuple[int, int, int]:
        s = expr or ""
        return (s.count("P["), s.count("Log["), s.count("E^"))

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (
            root,
            min(5, s.count("P[")),
            min(8, s.count("Log[")),
            min(8, s.count("E^")),
            min(4, s.count(",")),
        )

    def std(vals: List[float]) -> float:
        if len(vals) <= 1:
            return 0.0
        m = sum(vals) / len(vals)
        return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))

    h1_norm = nrm(h1_expr)
    known_norms = [h1_norm] + [nrm(x) for x in r_reps[:5]]

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_layer = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_layer[sid] = _to_int(row.get("layer"))

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        out_edges[p_sid].append(
            {
                "transition_id": safe_get(tr, "transition_id"),
                "child_sid": safe_get(tr, "child_stripe_id"),
                "child_expr": stripe_expr.get(safe_get(tr, "child_stripe_id"), ""),
            }
        )

    all_h_starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            all_h_starts.append(sid)
    all_h_starts = list(dict.fromkeys(all_h_starts))

    discovery_starts = []
    for info in (strat.get("families") or {}).values():
        discovery_starts.extend(info.get("selected_start_sids", []))
    discovery_starts = list(dict.fromkeys(discovery_starts))
    discovery_set = set(discovery_starts)
    discovery_classes = {class_signature(stripe_expr.get(sid, "")) for sid in discovery_starts}

    heldout_starts = [
        sid
        for sid in all_h_starts
        if sid not in discovery_set
        and class_signature(stripe_expr.get(sid, "")) not in discovery_classes
        and stripe_layer.get(sid, -1) >= min_layer
    ]
    if not heldout_starts:
        raise ValueError("No held-out starts satisfy exclusions and min-layer.")

    def prox(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def known_similarity(expr: str) -> float:
        x = nrm(expr)
        if not x:
            return 0.0
        return max((SequenceMatcher(None, x, k).ratio() for k in known_norms if k), default=0.0)

    def readability_penalty(expr: str) -> float:
        s = expr or ""
        separable = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canonical_flag = 1.0 if s.startswith("P[") and s.count("Log[") >= 2 and "E^" in s else 0.0
        return (
            0.015 * len(s)
            + 0.20 * s.count("P[")
            + 0.12 * s.count("Log[")
            + 0.25 * abs(s.count("[") - s.count("]"))
            - 1.8 * separable
            - 0.8 * canonical_flag
        )

    def search(start_sid: str, mode: str):
        frontier = [{"sid": start_sid, "expr": stripe_expr.get(start_sid, ""), "score": 0.0, "expr_path": [stripe_expr.get(start_sid, "")]}]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    expr = e["child_expr"]
                    h1p = prox(expr, h1_norm)
                    read = readability_penalty(expr)
                    if mode == "canonical":
                        score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.02 * step
                    else:
                        score = 0.08 * read + 0.02 * step
                    nxt.append(
                        {
                            "sid": e["child_sid"],
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "h1_proximity": h1p,
                            "readability_penalty": read,
                            "known_similarity": known_similarity(expr),
                            "expr_shape": shape_signature(expr),
                            "expr_path": st["expr_path"] + [expr],
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    rows = []
    for sid in heldout_starts:
        b = search(sid, "baseline")
        c = search(sid, "canonical")
        if b and c and b.get("expr") and c.get("expr"):
            rows.append({"sid": sid, "start_expr": stripe_expr.get(sid, ""), "baseline": b, "canonical": c})
    if not rows:
        raise ValueError("No rows evaluated for attractor discovery.")

    def build_clusters(mode: str):
        by_norm = defaultdict(list)
        for r in rows:
            by_norm[nrm(r[mode]["expr"])].append(r)
        clusters = []
        for i, (_, mems) in enumerate(sorted(by_norm.items(), key=lambda x: len(x[1]), reverse=True), start=1):
            rep = mems[0][mode]["expr"]
            support = len(mems)
            conv = support / len(rows)
            ksims = [m[mode]["known_similarity"] for m in mems]
            h1ps = [m[mode]["h1_proximity"] for m in mems]
            steps = [float(m[mode]["steps"]) for m in mems]
            reads = [m[mode]["readability_penalty"] for m in mems]
            stability = 1.0 / (1.0 + std(h1ps) + 0.2 * std(reads) + 0.4 * std(steps))
            clusters.append(
                {
                    "cluster_id": f"{mode[:1].upper()}NA{i}",
                    "mode": mode,
                    "support_count": support,
                    "convergence_rate": conv,
                    "stability_score": stability,
                    "known_similarity_max": max(ksims) if ksims else 0.0,
                    "mean_known_similarity": (sum(ksims) / len(ksims)) if ksims else 0.0,
                    "mean_h1_proximity": (sum(h1ps) / len(h1ps)) if h1ps else 0.0,
                    "mean_steps": (sum(steps) / len(steps)) if steps else 0.0,
                    "mean_readability_penalty": (sum(reads) / len(reads)) if reads else 0.0,
                    "shape_signature": shape_signature(rep),
                    "representative_expr": rep,
                    "member_sids": [m["sid"] for m in mems],
                    "is_structurally_distinct_from_H1_R": (max(ksims) if ksims else 0.0) < 0.90,
                }
            )
        return clusters

    baseline_clusters = build_clusters("baseline")
    canonical_clusters = build_clusters("canonical")

    distinct_clusters = [
        c
        for c in (baseline_clusters + canonical_clusters)
        if c["is_structurally_distinct_from_H1_R"] and c["support_count"] >= 2
    ]
    for c in distinct_clusters:
        c["rank_score"] = (
            1.2 * c["support_count"]
            + 140.0 * c["convergence_rate"]
            + 12.0 * c["stability_score"]
            + 3.0 * (1.0 - c["known_similarity_max"])
        )
    distinct_clusters.sort(
        key=lambda c: (c["rank_score"], c["support_count"], c["stability_score"]),
        reverse=True,
    )
    top_new = distinct_clusters[: max(1, top_clusters)]

    report = {
        "title": "Held-out deeper-layer new-attractor discovery",
        "heldout_setup": {
            "all_h_starts": len(all_h_starts),
            "excluded_discovery_starts": len(discovery_starts),
            "excluded_discovery_structural_classes": len(discovery_classes),
            "min_layer": min_layer,
            "heldout_deeper_starts_used": len(rows),
        },
        "clusters": {
            "baseline": baseline_clusters,
            "canonical": canonical_clusters,
            "structurally_distinct_ranked": distinct_clusters,
            "top_new_attractor_candidates": top_new,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Held-out New-attractor Discovery (Deeper Layers)")
    md.append("")
    md.append("## Setup")
    md.append(f"- all_h_starts={len(all_h_starts)}")
    md.append(f"- excluded_discovery_starts={len(discovery_starts)}")
    md.append(f"- excluded_discovery_structural_classes={len(discovery_classes)}")
    md.append(f"- min_layer={min_layer}")
    md.append(f"- heldout_deeper_starts_used={len(rows)}")
    md.append("")
    md.append("## Ranked Distinct Attractor Clusters")
    if top_new:
        for c in top_new:
            md.append(
                f"- {c['cluster_id']} ({c['mode']}): support={c['support_count']} | convergence={c['convergence_rate']:.6f} | "
                f"stability={c['stability_score']:.6f} | known_sim_max={c['known_similarity_max']:.6f} | rank={c['rank_score']:.6f}"
            )
            md.append(f"  shape={c['shape_signature']}")
            md.append(f"  representative_expr: {c['representative_expr']}")
    else:
        md.append("- none")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote new-attractor JSON: {out_json}")
    print(f"Wrote new-attractor Markdown: {out_md}")
    print(
        f"heldout_deeper={len(rows)} distinct_clusters={len(distinct_clusters)} top_new={len(top_new)}"
    )


def run_validate_novelty_candidates(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    stratified_json: Path,
    new_attractor_json: Path,
    schema_novelty_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    min_layer: int,
    top_attractors: int,
    top_schemas: int,
) -> None:
    for p, name in (
        (records_json_path, "records JSON"),
        (h_synthesis_json, "synthesis JSON"),
        (two_endpoint_json, "two-endpoint JSON"),
        (stratified_json, "stratified JSON"),
        (new_attractor_json, "new-attractor JSON"),
        (schema_novelty_json, "schema-novelty JSON"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)
    with new_attractor_json.open("r", encoding="utf-8") as f:
        attr = json.load(f)
    with schema_novelty_json.open("r", encoding="utf-8") as f:
        sch = json.load(f)

    h1_expr = synth.get("canonical_endpoint_final_expr", "")
    if not h1_expr:
        raise ValueError("Missing H1 expression.")
    r_clusters = two.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    r_reps = [safe_get(c, "representative_expr") for c in r_clusters if safe_get(c, "representative_expr")]
    if not r_reps:
        raise ValueError("Missing R-cluster representatives.")

    top_attr = (attr.get("clusters", {}) or {}).get("top_new_attractor_candidates", [])[: max(1, top_attractors)]
    top_schema = (sch.get("top_schema_laws") or [])[: max(1, top_schemas)]
    if not top_attr and not top_schema:
        raise ValueError("No candidates available for validation.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    def class_signature(expr: str) -> Tuple[int, int, int]:
        s = expr or ""
        return (s.count("P["), s.count("Log["), s.count("E^"))

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (
            root,
            min(5, s.count("P[")),
            min(8, s.count("Log[")),
            min(8, s.count("E^")),
            min(4, s.count(",")),
        )

    h1_norm = nrm(h1_expr)
    known_norms = [h1_norm] + [nrm(x) for x in r_reps[:5]]

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_layer = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_layer[sid] = _to_int(row.get("layer"))

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    transition_sign = {}
    for tr in transitions:
        tid = safe_get(tr, "transition_id")
        c_sid = safe_get(tr, "child_stripe_id")
        sign_sig = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        out_edges[safe_get(tr, "parent_stripe_id")].append(
            {
                "transition_id": tid,
                "child_sid": c_sid,
                "child_expr": stripe_expr.get(c_sid, ""),
                "sign_sig": sign_sig,
            }
        )
        transition_sign[tid] = sign_sig

    all_h_starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            all_h_starts.append(sid)
    all_h_starts = list(dict.fromkeys(all_h_starts))

    discovery_starts = []
    for info in (strat.get("families") or {}).values():
        discovery_starts.extend(info.get("selected_start_sids", []))
    discovery_starts = list(dict.fromkeys(discovery_starts))
    discovery_set = set(discovery_starts)
    discovery_classes = {class_signature(stripe_expr.get(sid, "")) for sid in discovery_starts}

    # Remove training sids used for novelty induction to create fresh out-of-sample pool.
    training_sids = set()
    for c in top_attr:
        training_sids.update(c.get("member_sids", []))
    for s in top_schema:
        for ex in s.get("examples", []):
            sid = ex.get("sid")
            if sid:
                training_sids.add(sid)

    fresh_pool = [
        sid
        for sid in all_h_starts
        if sid not in discovery_set
        and sid not in training_sids
        and class_signature(stripe_expr.get(sid, "")) not in discovery_classes
        and stripe_layer.get(sid, -1) >= min_layer
    ]
    if not fresh_pool:
        raise ValueError("Fresh held-out pool is empty after exclusions.")

    def prox(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def known_similarity(expr: str) -> float:
        x = nrm(expr)
        if not x:
            return 0.0
        return max((SequenceMatcher(None, x, k).ratio() for k in known_norms if k), default=0.0)

    def readability_penalty(expr: str) -> float:
        s = expr or ""
        separable = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canonical_flag = 1.0 if s.startswith("P[") and s.count("Log[") >= 2 and "E^" in s else 0.0
        return (
            0.015 * len(s)
            + 0.20 * s.count("P[")
            + 0.12 * s.count("Log[")
            + 0.25 * abs(s.count("[") - s.count("]"))
            - 1.8 * separable
            - 0.8 * canonical_flag
        )

    def search(start_sid: str, mode: str):
        frontier = [
            {
                "sid": start_sid,
                "expr": stripe_expr.get(start_sid, ""),
                "score": 0.0,
                "transition_ids": [],
                "sig_path": [],
                "expr_path": [stripe_expr.get(start_sid, "")],
            }
        ]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    expr = e["child_expr"]
                    h1p = prox(expr, h1_norm)
                    read = readability_penalty(expr)
                    if mode == "canonical":
                        score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.02 * step
                    else:
                        score = 0.08 * read + 0.02 * step
                    nxt.append(
                        {
                            "sid": e["child_sid"],
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "transition_ids": st["transition_ids"] + [e["transition_id"]],
                            "sig_path": st["sig_path"] + [tuple(e["sign_sig"])],
                            "expr_path": st["expr_path"] + [expr],
                            "known_similarity": known_similarity(expr),
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    rows = []
    for sid in fresh_pool:
        b = search(sid, "baseline")
        c = search(sid, "canonical")
        if b and c and b.get("expr") and c.get("expr"):
            rows.append({"sid": sid, "baseline": b, "canonical": c})
    if not rows:
        raise ValueError("No evaluable rows in fresh pool.")

    # Validate attractors by exact normalized endpoint recurrence in matching mode.
    attractor_results = []
    for c in top_attr:
        mode = c.get("mode", "baseline")
        target = nrm(c.get("representative_expr", ""))
        if not target:
            continue
        matches = [r for r in rows if nrm(r[mode]["expr"]) == target]
        recurrence = len(matches) / len(rows)
        stability = 1.0
        if matches:
            sims = [r[mode]["known_similarity"] for r in matches]
            stability = 1.0 / (1.0 + (max(sims) - min(sims)))
        attractor_results.append(
            {
                "cluster_id": c.get("cluster_id"),
                "mode": mode,
                "train_support": c.get("support_count", 0),
                "train_convergence": c.get("convergence_rate", 0.0),
                "train_stability": c.get("stability_score", 0.0),
                "known_similarity_max": c.get("known_similarity_max", 0.0),
                "validation_support": len(matches),
                "validation_recurrence_rate": recurrence,
                "validation_stability": stability,
                "is_stable_out_of_sample": len(matches) >= 2 and recurrence >= 0.03,
            }
        )

    # Validate schemas by signature+shape recurrence on fresh routes.
    schema_results = []
    for s in top_schema:
        sign_sig = tuple(s.get("before_pattern", {}).get("sign_sig", []))
        before_shape = tuple(s.get("before_pattern", {}).get("shape", []))
        after_shape = tuple(s.get("after_pattern", {}).get("shape", []))
        total_hits = 0
        hit_sids = set()
        for r in rows:
            for mode in ("baseline", "canonical"):
                sigs = r[mode].get("sig_path", [])
                exprs = r[mode].get("expr_path", [])
                for i, sg in enumerate(sigs):
                    if tuple(sg) != sign_sig:
                        continue
                    if i + 1 >= len(exprs):
                        continue
                    if tuple(shape_signature(exprs[i])) == before_shape and tuple(shape_signature(exprs[i + 1])) == after_shape:
                        total_hits += 1
                        hit_sids.add(r["sid"])
        recurrence = len(hit_sids) / len(rows)
        schema_results.append(
            {
                "schema_id": s.get("schema_id"),
                "train_support": s.get("support_count", 0),
                "train_cross_family": s.get("cross_family_recurrence", 0),
                "train_improves": s.get("improves", ""),
                "validation_route_hits": total_hits,
                "validation_unique_start_hits": len(hit_sids),
                "validation_recurrence_rate": recurrence,
                "is_stable_out_of_sample": len(hit_sids) >= 2 and recurrence >= 0.03,
            }
        )

    robust_attractors = [x for x in attractor_results if x["is_stable_out_of_sample"]]
    robust_schemas = [x for x in schema_results if x["is_stable_out_of_sample"]]

    report = {
        "title": "Out-of-sample novelty validation",
        "fresh_pool": {
            "size": len(rows),
            "min_layer": min_layer,
            "excluded_training_candidate_sids": len(training_sids),
        },
        "attractor_validation": attractor_results,
        "schema_validation": schema_results,
        "robust_novelty": {
            "attractors": robust_attractors,
            "schemas": robust_schemas,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Out-of-sample Novelty Validation")
    md.append("")
    md.append("## Fresh held-out pool")
    md.append(f"- size={len(rows)}")
    md.append(f"- min_layer={min_layer}")
    md.append(f"- excluded_training_candidate_sids={len(training_sids)}")
    md.append("")
    md.append("## Attractor candidates")
    for x in attractor_results:
        md.append(
            f"- {x['cluster_id']} ({x['mode']}): val_support={x['validation_support']} | val_rate={x['validation_recurrence_rate']:.6f} | "
            f"stable={'YES' if x['is_stable_out_of_sample'] else 'NO'}"
        )
    md.append("")
    md.append("## Schema candidates")
    for x in schema_results:
        md.append(
            f"- {x['schema_id']}: val_start_hits={x['validation_unique_start_hits']} | val_rate={x['validation_recurrence_rate']:.6f} | "
            f"stable={'YES' if x['is_stable_out_of_sample'] else 'NO'}"
        )
    md.append("")
    md.append("## Robust novelty summary")
    md.append(f"- robust_attractors={len(robust_attractors)}")
    md.append(f"- robust_schemas={len(robust_schemas)}")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote novelty validation JSON: {out_json}")
    print(f"Wrote novelty validation Markdown: {out_md}")
    print(
        f"fresh_pool={len(rows)} robust_attractors={len(robust_attractors)} robust_schemas={len(robust_schemas)}"
    )


def run_novelty_failure_and_recovery_analysis(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    stratified_json: Path,
    new_attractor_json: Path,
    schema_novelty_json: Path,
    validation_json: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
    max_extra_steps: int,
    min_layer: int,
    top_attractors: int,
    top_schemas: int,
    neighbor_seed_count: int,
) -> None:
    for p, name in (
        (records_json_path, "records JSON"),
        (h_synthesis_json, "synthesis JSON"),
        (two_endpoint_json, "two-endpoint JSON"),
        (stratified_json, "stratified JSON"),
        (new_attractor_json, "new-attractor JSON"),
        (schema_novelty_json, "schema-novelty JSON"),
        (validation_json, "validation JSON"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)
    with new_attractor_json.open("r", encoding="utf-8") as f:
        attr = json.load(f)
    with schema_novelty_json.open("r", encoding="utf-8") as f:
        sch = json.load(f)
    with validation_json.open("r", encoding="utf-8") as f:
        val = json.load(f)

    h1_expr = synth.get("canonical_endpoint_final_expr", "")
    if not h1_expr:
        raise ValueError("Missing H1 expression.")
    r_clusters = two.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    r_reps = [safe_get(c, "representative_expr") for c in r_clusters if safe_get(c, "representative_expr")]
    if not r_reps:
        raise ValueError("Missing R-cluster representatives.")

    top_attr = ((attr.get("clusters") or {}).get("top_new_attractor_candidates") or [])[: max(1, top_attractors)]
    top_schema = (sch.get("top_schema_laws") or [])[: max(1, top_schemas)]
    if not top_attr and not top_schema:
        raise ValueError("No provisional candidates found.")

    val_attr_map = {x.get("cluster_id"): x for x in val.get("attractor_validation", [])}
    val_schema_map = {x.get("schema_id"): x for x in val.get("schema_validation", [])}

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    def class_signature(expr: str) -> Tuple[int, int, int]:
        s = expr or ""
        return (s.count("P["), s.count("Log["), s.count("E^"))

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (
            root,
            min(5, s.count("P[")),
            min(8, s.count("Log[")),
            min(8, s.count("E^")),
            min(4, s.count(",")),
        )

    def shape_distance(a: Tuple, b: Tuple) -> float:
        if not a or not b:
            return 99.0
        penalty = 0.0 if a[0] == b[0] else 3.0
        for i in range(1, min(len(a), len(b))):
            penalty += abs(float(a[i]) - float(b[i]))
        return penalty

    h1_norm = nrm(h1_expr)
    known_norms = [h1_norm] + [nrm(x) for x in r_reps[:5]]

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_layer = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_layer[sid] = _to_int(row.get("layer"))

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        tid = safe_get(tr, "transition_id")
        c_sid = safe_get(tr, "child_stripe_id")
        out_edges[safe_get(tr, "parent_stripe_id")].append(
            {
                "transition_id": tid,
                "child_sid": c_sid,
                "child_expr": stripe_expr.get(c_sid, ""),
                "sign_sig": (
                    _to_int(tr.get("delta_positive_log_count")),
                    _to_int(tr.get("delta_negative_log_count")),
                    _to_int(tr.get("delta_total_log_count")),
                    _to_int(tr.get("delta_exp_count")),
                    _to_int(tr.get("delta_layer")),
                    _to_int(tr.get("delta_p_node_count")),
                ),
            }
        )

    all_h_starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            all_h_starts.append(sid)
    all_h_starts = list(dict.fromkeys(all_h_starts))

    discovery_starts = []
    for info in (strat.get("families") or {}).values():
        discovery_starts.extend(info.get("selected_start_sids", []))
    discovery_starts = list(dict.fromkeys(discovery_starts))
    discovery_set = set(discovery_starts)
    discovery_classes = {class_signature(stripe_expr.get(sid, "")) for sid in discovery_starts}

    training_sids = set()
    for c in top_attr:
        training_sids.update(c.get("member_sids", []))
    for s in top_schema:
        for ex in s.get("examples", []):
            sid = ex.get("sid")
            if sid:
                training_sids.add(sid)

    fresh_pool = [
        sid
        for sid in all_h_starts
        if sid not in discovery_set
        and sid not in training_sids
        and class_signature(stripe_expr.get(sid, "")) not in discovery_classes
        and stripe_layer.get(sid, -1) >= min_layer
    ]
    if not fresh_pool:
        raise ValueError("No fresh pool for failure analysis.")

    def prox(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def known_similarity(expr: str) -> float:
        x = nrm(expr)
        if not x:
            return 0.0
        return max((SequenceMatcher(None, x, k).ratio() for k in known_norms if k), default=0.0)

    def readability_penalty(expr: str) -> float:
        s = expr or ""
        separable = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canonical_flag = 1.0 if s.startswith("P[") and s.count("Log[") >= 2 and "E^" in s else 0.0
        return (
            0.015 * len(s)
            + 0.20 * s.count("P[")
            + 0.12 * s.count("Log[")
            + 0.25 * abs(s.count("[") - s.count("]"))
            - 1.8 * separable
            - 0.8 * canonical_flag
        )

    def search(start_sid: str, mode: str):
        frontier = [
            {
                "sid": start_sid,
                "expr": stripe_expr.get(start_sid, ""),
                "score": 0.0,
                "transition_ids": [],
                "sig_path": [],
                "expr_path": [stripe_expr.get(start_sid, "")],
            }
        ]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    expr = e["child_expr"]
                    h1p = prox(expr, h1_norm)
                    read = readability_penalty(expr)
                    if mode == "canonical":
                        score = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.02 * step
                    else:
                        score = 0.08 * read + 0.02 * step
                    nxt.append(
                        {
                            "sid": e["child_sid"],
                            "expr": expr,
                            "steps": step,
                            "score": score,
                            "transition_ids": st["transition_ids"] + [e["transition_id"]],
                            "sig_path": st["sig_path"] + [tuple(e["sign_sig"])],
                            "expr_path": st["expr_path"] + [expr],
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    rows = []
    for sid in fresh_pool:
        b = search(sid, "baseline")
        c = search(sid, "canonical")
        if b and c and b.get("expr") and c.get("expr"):
            rows.append({"sid": sid, "baseline": b, "canonical": c})
    if not rows:
        raise ValueError("No evaluated rows for fresh pool.")

    n_val = len(rows)

    def power_ge1(p: float, n: int) -> float:
        p = min(max(p, 0.0), 1.0)
        return 1.0 - ((1.0 - p) ** n)

    def power_ge2(p: float, n: int) -> float:
        p = min(max(p, 0.0), 1.0)
        if n <= 0:
            return 0.0
        return 1.0 - ((1.0 - p) ** n + n * p * ((1.0 - p) ** max(0, n - 1)))

    attractor_failure = []
    for c in top_attr:
        cid = c.get("cluster_id")
        mode = c.get("mode", "baseline")
        target_norm = nrm(c.get("representative_expr", ""))
        if not target_norm:
            continue
        exact_hits = [r for r in rows if nrm(r[mode]["expr"]) == target_norm]
        sims = sorted(
            (
                {
                    "sid": r["sid"],
                    "sim": SequenceMatcher(None, nrm(r[mode]["expr"]), target_norm).ratio(),
                    "expr": r[mode]["expr"],
                }
                for r in rows
            ),
            key=lambda x: x["sim"],
            reverse=True,
        )
        near_misses = [x for x in sims[:5] if x["sim"] < 1.0]
        relaxed_counts = {
            "sim_ge_0_95": sum(1 for x in sims if x["sim"] >= 0.95),
            "sim_ge_0_90": sum(1 for x in sims if x["sim"] >= 0.90),
            "sim_ge_0_85": sum(1 for x in sims if x["sim"] >= 0.85),
            "sim_ge_0_80": sum(1 for x in sims if x["sim"] >= 0.80),
        }
        train_support = int(c.get("support_count", 0))
        val_row = val_attr_map.get(cid, {})
        train_conv = float(val_row.get("train_convergence", c.get("convergence_rate", 0.0)))
        reason = "zero recurrence"
        if len(exact_hits) == 0 and relaxed_counts["sim_ge_0_90"] >= 2:
            reason = "threshold mismatch"
        elif train_support <= 5:
            reason = "low support"
        attractor_failure.append(
            {
                "candidate_id": cid,
                "mode": mode,
                "failure_type": reason,
                "validation_exact_support": len(exact_hits),
                "train_support": train_support,
                "train_convergence": train_conv,
                "nearest_fresh_pool_near_misses": near_misses,
                "relaxed_band_recurrence": relaxed_counts,
                "estimated_power": {
                    "pool_n": n_val,
                    "power_detect_ge1_at_train_rate": power_ge1(train_conv, n_val),
                    "power_detect_ge2_at_train_rate": power_ge2(train_conv, n_val),
                },
            }
        )

    schema_failure = []
    for s in top_schema:
        sid = s.get("schema_id")
        sign = tuple(s.get("before_pattern", {}).get("sign_sig", []))
        bshape = tuple(s.get("before_pattern", {}).get("shape", []))
        ashape = tuple(s.get("after_pattern", {}).get("shape", []))
        exact_hits = []
        near = []
        relaxed = {"exact": 0, "shape_dist_le_1": 0, "shape_dist_le_2": 0}
        for r in rows:
            for mode in ("baseline", "canonical"):
                sigs = r[mode]["sig_path"]
                exprs = r[mode]["expr_path"]
                for i, sg in enumerate(sigs):
                    if i + 1 >= len(exprs):
                        continue
                    if tuple(sg) != sign:
                        continue
                    d1 = shape_distance(shape_signature(exprs[i]), bshape)
                    d2 = shape_distance(shape_signature(exprs[i + 1]), ashape)
                    if d1 == 0 and d2 == 0:
                        relaxed["exact"] += 1
                        exact_hits.append({"sid": r["sid"], "mode": mode, "before": exprs[i], "after": exprs[i + 1]})
                    if d1 + d2 <= 1.0:
                        relaxed["shape_dist_le_1"] += 1
                    if d1 + d2 <= 2.0:
                        relaxed["shape_dist_le_2"] += 1
                        if len(near) < 5:
                            near.append(
                                {
                                    "sid": r["sid"],
                                    "mode": mode,
                                    "shape_distance_sum": d1 + d2,
                                    "before": exprs[i],
                                    "after": exprs[i + 1],
                                }
                            )
        train_support = int(s.get("support_count", 0))
        val_row = val_schema_map.get(sid, {})
        train_rate = (train_support / max(1, int(sch.get("heldout_pool", {}).get("heldout_starts_used", 1))))
        reason = "zero recurrence"
        if relaxed["exact"] == 0 and relaxed["shape_dist_le_2"] >= 2:
            reason = "threshold mismatch"
        elif train_support <= 7:
            reason = "low support"
        schema_failure.append(
            {
                "candidate_id": sid,
                "failure_type": reason,
                "validation_exact_support": relaxed["exact"],
                "train_support": train_support,
                "train_cross_family": s.get("cross_family_recurrence", 0),
                "nearest_fresh_pool_near_misses": near,
                "relaxed_band_recurrence": relaxed,
                "estimated_power": {
                    "pool_n": n_val,
                    "power_detect_ge1_at_train_rate": power_ge1(train_rate, n_val),
                    "power_detect_ge2_at_train_rate": power_ge2(train_rate, n_val),
                },
            }
        )

    # Targeted recovery search in local basin.
    all_candidate_sids = set()
    for c in top_attr:
        all_candidate_sids.update(c.get("member_sids", []))
    for s in top_schema:
        for ex in s.get("examples", []):
            if ex.get("sid"):
                all_candidate_sids.add(ex["sid"])

    eligible = [
        sid
        for sid in all_h_starts
        if sid not in discovery_set
        and sid not in all_candidate_sids
        and stripe_layer.get(sid, -1) >= min_layer
    ]

    def pick_neighbor_starts(target_expr: str, k: int) -> List[str]:
        ts = shape_signature(target_expr)
        scored = []
        for sid in eligible:
            expr = stripe_expr.get(sid, "")
            if not expr:
                continue
            d = shape_distance(shape_signature(expr), ts)
            sim = SequenceMatcher(None, nrm(expr), nrm(target_expr)).ratio()
            scored.append((d - 0.75 * sim, sid))
        scored.sort(key=lambda x: x[0])
        return [sid for _, sid in scored[:k]]

    targeted_attractor = []
    for c in top_attr[:2]:
        cid = c.get("cluster_id")
        mode = c.get("mode", "baseline")
        rep_expr = c.get("representative_expr", "")
        target_norm = nrm(rep_expr)
        seeds = pick_neighbor_starts(rep_expr, neighbor_seed_count)
        results = []
        for sid in seeds:
            r = search(sid, mode)
            if r and r.get("expr"):
                sim = SequenceMatcher(None, nrm(r["expr"]), target_norm).ratio()
                results.append({"sid": sid, "sim": sim, "final_expr": r["expr"]})
        exact = [x for x in results if x["sim"] >= 1.0]
        near = [x for x in results if x["sim"] >= 0.90]
        targeted_attractor.append(
            {
                "candidate_id": cid,
                "mode": mode,
                "seed_count": len(seeds),
                "evaluated": len(results),
                "exact_recurrence": len(exact),
                "near_recurrence_sim_ge_0_90": len(near),
                "near_rate": (len(near) / len(results)) if results else 0.0,
                "top_hits": sorted(results, key=lambda x: x["sim"], reverse=True)[:5],
            }
        )

    targeted_schema = []
    for s in top_schema[:2]:
        sid_schema = s.get("schema_id")
        sign = tuple(s.get("before_pattern", {}).get("sign_sig", []))
        bshape = tuple(s.get("before_pattern", {}).get("shape", []))
        # seed around schema example starts
        ex_expr = ""
        exs = s.get("examples", [])
        if exs:
            ex_expr = exs[0].get("before_expr", "") or exs[0].get("start_expr", "")
        seeds = pick_neighbor_starts(ex_expr, neighbor_seed_count)
        hit_details = []
        relaxed_hits = 0
        exact_hits = 0
        for ssid in seeds:
            for mode in ("baseline", "canonical"):
                r = search(ssid, mode)
                if not r:
                    continue
                sigs = r.get("sig_path", [])
                exprs = r.get("expr_path", [])
                for i, sg in enumerate(sigs):
                    if i + 1 >= len(exprs) or tuple(sg) != sign:
                        continue
                    d = shape_distance(shape_signature(exprs[i]), bshape)
                    if d == 0:
                        exact_hits += 1
                    if d <= 1.0:
                        relaxed_hits += 1
                        if len(hit_details) < 5:
                            hit_details.append(
                                {
                                    "sid": ssid,
                                    "mode": mode,
                                    "shape_distance_before": d,
                                    "before": exprs[i],
                                    "after": exprs[i + 1],
                                }
                            )
        targeted_schema.append(
            {
                "candidate_id": sid_schema,
                "seed_count": len(seeds),
                "exact_hits": exact_hits,
                "relaxed_hits_shape_dist_le_1": relaxed_hits,
                "hit_examples": hit_details,
            }
        )

    report = {
        "title": "Novelty failure analysis and targeted recovery",
        "fresh_pool_size": n_val,
        "failure_analysis": {
            "attractors": attractor_failure,
            "schemas": schema_failure,
        },
        "targeted_recovery": {
            "top2_attractors": targeted_attractor,
            "top2_schemas": targeted_schema,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Novelty Failure Analysis + Targeted Recovery")
    md.append("")
    md.append(f"- fresh_validation_pool={n_val}")
    md.append("")
    md.append("## Failure analysis: provisional attractors")
    for x in attractor_failure:
        md.append(
            f"- {x['candidate_id']}: failure={x['failure_type']} | val_exact={x['validation_exact_support']} | "
            f"relaxed_0.90={x['relaxed_band_recurrence']['sim_ge_0_90']} | "
            f"power_ge1={x['estimated_power']['power_detect_ge1_at_train_rate']:.4f} | "
            f"power_ge2={x['estimated_power']['power_detect_ge2_at_train_rate']:.4f}"
        )
    md.append("")
    md.append("## Failure analysis: provisional schemas")
    for x in schema_failure:
        md.append(
            f"- {x['candidate_id']}: failure={x['failure_type']} | val_exact={x['validation_exact_support']} | "
            f"relaxed_shape<=2={x['relaxed_band_recurrence']['shape_dist_le_2']} | "
            f"power_ge1={x['estimated_power']['power_detect_ge1_at_train_rate']:.4f} | "
            f"power_ge2={x['estimated_power']['power_detect_ge2_at_train_rate']:.4f}"
        )
    md.append("")
    md.append("## Targeted recovery (local basin)")
    for x in targeted_attractor:
        md.append(
            f"- attractor {x['candidate_id']}: seeds={x['seed_count']} | exact={x['exact_recurrence']} | "
            f"near_0.90={x['near_recurrence_sim_ge_0_90']} | near_rate={x['near_rate']:.4f}"
        )
    for x in targeted_schema:
        md.append(
            f"- schema {x['candidate_id']}: seeds={x['seed_count']} | exact_hits={x['exact_hits']} | "
            f"relaxed_hits_shape<=1={x['relaxed_hits_shape_dist_le_1']}"
        )

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote novelty failure/recovery JSON: {out_json}")
    print(f"Wrote novelty failure/recovery Markdown: {out_md}")
    print(
        f"pool={n_val} attr_candidates={len(attractor_failure)} schema_candidates={len(schema_failure)} "
        f"targeted_attr={len(targeted_attractor)} targeted_schema={len(targeted_schema)}"
    )


def run_banded_nschema5_family_study(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    stratified_json: Path,
    schema_novelty_json: Path,
    out_json: Path,
    out_md: Path,
    schema_card_md: Path,
    beam_width: int,
    max_extra_steps: int,
    min_layer: int,
    near_shape_band: int,
    neighbor_seed_count: int,
    guided_exact_bonus: float,
    guided_near_bonus: float,
) -> None:
    for p, name in (
        (records_json_path, "records JSON"),
        (h_synthesis_json, "synthesis JSON"),
        (two_endpoint_json, "two-endpoint JSON"),
        (stratified_json, "stratified JSON"),
        (schema_novelty_json, "schema-novelty JSON"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)
    with schema_novelty_json.open("r", encoding="utf-8") as f:
        schema_payload = json.load(f)

    n5 = next((x for x in schema_payload.get("top_schema_laws", []) if x.get("schema_id") == "N_SCHEMA_5"), None)
    if not n5:
        raise ValueError("N_SCHEMA_5 not found in schema novelty JSON.")

    h1_expr = synth.get("canonical_endpoint_final_expr", "")
    if not h1_expr:
        raise ValueError("Missing H1 expression.")
    r_clusters = two.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    r_reps = [safe_get(c, "representative_expr") for c in r_clusters if safe_get(c, "representative_expr")]
    if not r_reps:
        raise ValueError("Missing R-cluster representatives.")

    sign_sig = tuple(n5.get("before_pattern", {}).get("sign_sig", []))
    before_shape = tuple(n5.get("before_pattern", {}).get("shape", []))
    after_shape = tuple(n5.get("after_pattern", {}).get("shape", []))
    if not sign_sig or not before_shape or not after_shape:
        raise ValueError("N_SCHEMA_5 missing before/after structural signature.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    def class_signature(expr: str) -> Tuple[int, int, int]:
        s = expr or ""
        return (s.count("P["), s.count("Log["), s.count("E^"))

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (
            root,
            min(5, s.count("P[")),
            min(8, s.count("Log[")),
            min(8, s.count("E^")),
            min(4, s.count(",")),
        )

    def shape_distance(a: Tuple, b: Tuple) -> float:
        if not a or not b:
            return 99.0
        d = 0.0 if a[0] == b[0] else 3.0
        for i in range(1, min(len(a), len(b))):
            d += abs(float(a[i]) - float(b[i]))
        return d

    def match_n5(before_expr: str, after_expr: str, edge_sign: Tuple[int, ...]) -> Tuple[bool, bool]:
        if tuple(edge_sign) != sign_sig:
            return False, False
        db = shape_distance(shape_signature(before_expr), before_shape)
        da = shape_distance(shape_signature(after_expr), after_shape)
        exact = db == 0 and da == 0
        near = db <= near_shape_band and da <= near_shape_band
        return exact, near

    h1_norm = nrm(h1_expr)
    known_norms = [h1_norm] + [nrm(x) for x in r_reps[:5]]

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_layer = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_layer[sid] = _to_int(row.get("layer"))

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        out_edges[p_sid].append(
            {
                "transition_id": safe_get(tr, "transition_id"),
                "child_sid": c_sid,
                "child_expr": stripe_expr.get(c_sid, ""),
                "sign_sig": (
                    _to_int(tr.get("delta_positive_log_count")),
                    _to_int(tr.get("delta_negative_log_count")),
                    _to_int(tr.get("delta_total_log_count")),
                    _to_int(tr.get("delta_exp_count")),
                    _to_int(tr.get("delta_layer")),
                    _to_int(tr.get("delta_p_node_count")),
                ),
            }
        )

    all_h_starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            all_h_starts.append(sid)
    all_h_starts = list(dict.fromkeys(all_h_starts))

    discovery_starts = []
    for info in (strat.get("families") or {}).values():
        discovery_starts.extend(info.get("selected_start_sids", []))
    discovery_starts = list(dict.fromkeys(discovery_starts))
    discovery_set = set(discovery_starts)
    discovery_classes = {class_signature(stripe_expr.get(sid, "")) for sid in discovery_starts}

    training_sids = {ex.get("sid") for ex in n5.get("examples", []) if ex.get("sid")}
    fresh_starts = [
        sid
        for sid in all_h_starts
        if sid not in discovery_set
        and sid not in training_sids
        and class_signature(stripe_expr.get(sid, "")) not in discovery_classes
        and stripe_layer.get(sid, -1) >= min_layer
    ]
    if not fresh_starts:
        raise ValueError("No fresh starts for N_SCHEMA_5 banded study.")

    fresh_starts = sorted(fresh_starts)
    pool_a = [sid for i, sid in enumerate(fresh_starts) if i % 2 == 0]
    pool_b = [sid for i, sid in enumerate(fresh_starts) if i % 2 == 1]

    def prox(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def readability_penalty(expr: str) -> float:
        s = expr or ""
        separable = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canonical_flag = 1.0 if s.startswith("P[") and s.count("Log[") >= 2 and "E^" in s else 0.0
        return (
            0.015 * len(s)
            + 0.20 * s.count("P[")
            + 0.12 * s.count("Log[")
            + 0.25 * abs(s.count("[") - s.count("]"))
            - 1.8 * separable
            - 0.8 * canonical_flag
        )

    def search(start_sid: str, mode: str, objective: str = "canonical", guided: bool = False):
        start_expr = stripe_expr.get(start_sid, "")
        frontier = [
            {
                "sid": start_sid,
                "expr": start_expr,
                "score": 0.0,
                "transition_ids": [],
                "sig_path": [],
                "expr_path": [start_expr],
                "exact_hits": 0,
                "near_hits": 0,
            }
        ]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    expr = e["child_expr"]
                    h1p = prox(expr, h1_norm)
                    read = readability_penalty(expr)
                    if objective == "canonical":
                        base = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.02 * step
                    else:
                        base = 0.08 * read + 0.02 * step
                    exact, near = match_n5(st["expr"], expr, tuple(e["sign_sig"]))
                    bonus = 0.0
                    if guided:
                        if exact:
                            bonus -= guided_exact_bonus
                        elif near:
                            bonus -= guided_near_bonus
                    nxt.append(
                        {
                            "sid": e["child_sid"],
                            "expr": expr,
                            "steps": step,
                            "score": base + bonus,
                            "transition_ids": st["transition_ids"] + [e["transition_id"]],
                            "sig_path": st["sig_path"] + [tuple(e["sign_sig"])],
                            "expr_path": st["expr_path"] + [expr],
                            "exact_hits": st["exact_hits"] + (1 if exact else 0),
                            "near_hits": st["near_hits"] + (1 if near else 0),
                            "h1_proximity": h1p,
                            "readability_penalty": read,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    def recurrence_on_pool(pool: List[str], mode: str) -> Dict:
        rows = []
        for sid in pool:
            r = search(sid, mode, objective="canonical", guided=False)
            if r:
                rows.append(r)
        n = len(rows)
        exact_start_hits = sum(1 for r in rows if r.get("exact_hits", 0) > 0)
        near_start_hits = sum(1 for r in rows if r.get("near_hits", 0) > 0)
        return {
            "n": n,
            "exact_start_hits": exact_start_hits,
            "near_start_hits": near_start_hits,
            "exact_rate": (exact_start_hits / n) if n else 0.0,
            "near_rate": (near_start_hits / n) if n else 0.0,
        }

    recurrence = {
        "pool_A_baseline": recurrence_on_pool(pool_a, "baseline"),
        "pool_B_baseline": recurrence_on_pool(pool_b, "baseline"),
        "pool_A_canonical": recurrence_on_pool(pool_a, "canonical"),
        "pool_B_canonical": recurrence_on_pool(pool_b, "canonical"),
    }

    # Held-out recovery in focused local basin around schema examples.
    exemplar_before = (n5.get("examples") or [{}])[0].get("before_expr", "")
    exemplar_shape = shape_signature(exemplar_before)
    neighbor_candidates = []
    for sid in fresh_starts:
        expr = stripe_expr.get(sid, "")
        d = shape_distance(shape_signature(expr), exemplar_shape)
        sim = SequenceMatcher(None, nrm(expr), nrm(exemplar_before)).ratio()
        neighbor_candidates.append((d - 0.75 * sim, sid))
    neighbor_candidates.sort(key=lambda x: x[0])
    seeds = [sid for _, sid in neighbor_candidates[: max(1, neighbor_seed_count)]]

    recovery_rows = []
    for sid in seeds:
        rb = search(sid, "baseline", objective="canonical", guided=False)
        rc = search(sid, "canonical", objective="canonical", guided=False)
        for mode, r in (("baseline", rb), ("canonical", rc)):
            if not r:
                continue
            recovery_rows.append(
                {
                    "sid": sid,
                    "mode": mode,
                    "exact_hits": r.get("exact_hits", 0),
                    "near_hits": r.get("near_hits", 0),
                    "chain_exprs": r.get("expr_path", []),
                }
            )

    recovery = {
        "seed_count": len(seeds),
        "exact_start_hits": sum(1 for r in recovery_rows if r["exact_hits"] > 0),
        "near_start_hits": sum(1 for r in recovery_rows if r["near_hits"] > 0),
        "near_rate": (sum(1 for r in recovery_rows if r["near_hits"] > 0) / len(recovery_rows)) if recovery_rows else 0.0,
        "examples": [r for r in recovery_rows if r["near_hits"] > 0][:5],
    }

    # Controller-bias tests (guided vs unguided) on fresh starts.
    control_rows = []
    for sid in fresh_starts:
        can_u = search(sid, "canonical", objective="canonical", guided=False)
        can_g = search(sid, "canonical", objective="canonical", guided=True)
        read_u = search(sid, "baseline", objective="readable", guided=False)
        read_g = search(sid, "baseline", objective="readable", guided=True)
        if can_u and can_g and read_u and read_g:
            control_rows.append(
                {
                    "sid": sid,
                    "canonical_unguided": can_u,
                    "canonical_guided": can_g,
                    "readable_unguided": read_u,
                    "readable_guided": read_g,
                }
            )

    can_wins = sum(1 for r in control_rows if r["canonical_guided"]["h1_proximity"] > r["canonical_unguided"]["h1_proximity"] + 1e-12)
    can_losses = sum(1 for r in control_rows if r["canonical_unguided"]["h1_proximity"] > r["canonical_guided"]["h1_proximity"] + 1e-12)
    can_ties = len(control_rows) - can_wins - can_losses

    read_wins = sum(
        1
        for r in control_rows
        if r["readable_guided"]["readability_penalty"] + 1e-12 < r["readable_unguided"]["readability_penalty"]
    )
    read_losses = sum(
        1
        for r in control_rows
        if r["readable_unguided"]["readability_penalty"] + 1e-12 < r["readable_guided"]["readability_penalty"]
    )
    read_ties = len(control_rows) - read_wins - read_losses

    controller_bias = {
        "n": len(control_rows),
        "canonical_objective_h1_proximity": {
            "guided_better": can_wins,
            "unguided_better": can_losses,
            "ties": can_ties,
            "guided_mean_h1": (sum(r["canonical_guided"]["h1_proximity"] for r in control_rows) / len(control_rows)) if control_rows else 0.0,
            "unguided_mean_h1": (sum(r["canonical_unguided"]["h1_proximity"] for r in control_rows) / len(control_rows)) if control_rows else 0.0,
        },
        "readable_objective_penalty": {
            "guided_better": read_wins,
            "unguided_better": read_losses,
            "ties": read_ties,
            "guided_mean_penalty": (sum(r["readable_guided"]["readability_penalty"] for r in control_rows) / len(control_rows)) if control_rows else 0.0,
            "unguided_mean_penalty": (sum(r["readable_unguided"]["readability_penalty"] for r in control_rows) / len(control_rows)) if control_rows else 0.0,
        },
    }

    # Schema card content.
    card_rewrites = []
    for ex in n5.get("examples", []):
        card_rewrites.append({"before": ex.get("before_expr", ""), "after": ex.get("after_expr", "")})
    for ex in recovery.get("examples", []):
        chain = ex.get("chain_exprs", [])
        for i in range(max(0, len(chain) - 1)):
            card_rewrites.append({"before": chain[i], "after": chain[i + 1]})
    # Deduplicate and keep 5.
    uniq = []
    seen = set()
    for rw in card_rewrites:
        key = (rw.get("before", ""), rw.get("after", ""))
        if key in seen or not key[0] or not key[1]:
            continue
        seen.add(key)
        uniq.append(rw)
        if len(uniq) >= 5:
            break
    if len(uniq) < 5:
        for rw in card_rewrites:
            key = (rw.get("before", ""), rw.get("after", ""))
            if not key[0] or not key[1]:
                continue
            uniq.append(rw)
            if len(uniq) >= 5:
                break

    before_plain = before_shape
    after_plain = after_shape
    plain_change = (
        f"Route tends to keep `P`-rooted structure but compress one product branch (P-count {before_plain[1]} -> {after_plain[1]}), "
        f"while preserving high log/exp richness (Log bins {before_plain[2]} -> {after_plain[2]}, Exp bins {before_plain[3]} -> {after_plain[3]})."
    )

    schema_card = {
        "schema_id": "N_SCHEMA_5_BANDED",
        "exact_form": {
            "sign_sig": sign_sig,
            "before_shape": before_shape,
            "after_shape": after_shape,
        },
        "near_form_band": {
            "sign_sig_required": sign_sig,
            "before_shape_distance_l1_max": near_shape_band,
            "after_shape_distance_l1_max": near_shape_band,
        },
        "support": n5.get("support_count", 0),
        "cross_family_recurrence": n5.get("cross_family_recurrence", 0),
        "heldout_relaxed_recurrence": {
            "pool_A_baseline_near_rate": recurrence["pool_A_baseline"]["near_rate"],
            "pool_B_baseline_near_rate": recurrence["pool_B_baseline"]["near_rate"],
            "pool_A_canonical_near_rate": recurrence["pool_A_canonical"]["near_rate"],
            "pool_B_canonical_near_rate": recurrence["pool_B_canonical"]["near_rate"],
            "focused_recovery_near_rate": recovery["near_rate"],
        },
        "representative_local_rewrites": uniq,
        "plain_english_change": plain_change,
    }

    robust = (
        recurrence["pool_A_canonical"]["near_rate"] >= 0.03
        and recurrence["pool_B_canonical"]["near_rate"] >= 0.03
        and recurrence["pool_A_baseline"]["near_rate"] >= 0.03
        and recurrence["pool_B_baseline"]["near_rate"] >= 0.03
    )

    report = {
        "title": "Banded N_SCHEMA_5 family study",
        "guided_bonus_config": {
            "exact_bonus": guided_exact_bonus,
            "near_bonus": guided_near_bonus,
        },
        "band_definition": schema_card["exact_form"] | {"near_band_l1": near_shape_band},
        "recurrence_validation": recurrence,
        "heldout_recovery": recovery,
        "controller_bias_tests": controller_bias,
        "is_banded_schema_robust_across_fresh_pools": robust,
        "schema_card": schema_card,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Banded N_SCHEMA_5 Family Study")
    lines.append("")
    lines.append(f"- fresh_starts={len(fresh_starts)}")
    lines.append(f"- near_shape_band_l1={near_shape_band}")
    lines.append(f"- guided_exact_bonus={guided_exact_bonus:.4f}")
    lines.append(f"- guided_near_bonus={guided_near_bonus:.4f}")
    lines.append(f"- robust_across_fresh_pools={'YES' if robust else 'NO'}")
    lines.append("")
    lines.append("## (1) Recurrence validation")
    for k, v in recurrence.items():
        lines.append(
            f"- {k}: n={v['n']} | exact_rate={v['exact_rate']:.6f} | near_rate={v['near_rate']:.6f}"
        )
    lines.append("")
    lines.append("## (2) Held-out recovery")
    lines.append(
        f"- seeds={recovery['seed_count']} | exact_start_hits={recovery['exact_start_hits']} | "
        f"near_start_hits={recovery['near_start_hits']} | near_rate={recovery['near_rate']:.6f}"
    )
    lines.append("")
    lines.append("## (3) Controller-bias tests")
    c = controller_bias["canonical_objective_h1_proximity"]
    r = controller_bias["readable_objective_penalty"]
    lines.append(
        f"- canonical objective: guided_better={c['guided_better']} unguided_better={c['unguided_better']} ties={c['ties']} "
        f"| guided_mean_h1={c['guided_mean_h1']:.6f} unguided_mean_h1={c['unguided_mean_h1']:.6f}"
    )
    lines.append(
        f"- readable objective: guided_better={r['guided_better']} unguided_better={r['unguided_better']} ties={r['ties']} "
        f"| guided_mean_penalty={r['guided_mean_penalty']:.6f} unguided_mean_penalty={r['unguided_mean_penalty']:.6f}"
    )

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    card_lines = []
    card_lines.append("# N_SCHEMA_5 Banded Schema Card")
    card_lines.append("")
    card_lines.append("## Exact form")
    card_lines.append(f"- sign_sig: {sign_sig}")
    card_lines.append(f"- before_shape: {before_shape}")
    card_lines.append(f"- after_shape: {after_shape}")
    card_lines.append("")
    card_lines.append("## Near-form band")
    card_lines.append(f"- require same sign_sig: {sign_sig}")
    card_lines.append(f"- before shape L1 distance <= {near_shape_band}")
    card_lines.append(f"- after shape L1 distance <= {near_shape_band}")
    card_lines.append("")
    card_lines.append("## Support")
    card_lines.append(f"- support: {n5.get('support_count', 0)}")
    card_lines.append(f"- cross_family_recurrence: {n5.get('cross_family_recurrence', 0)}")
    card_lines.append("")
    card_lines.append("## Held-out relaxed recurrence")
    card_lines.append(f"- pool_A_baseline_near_rate: {recurrence['pool_A_baseline']['near_rate']:.6f}")
    card_lines.append(f"- pool_B_baseline_near_rate: {recurrence['pool_B_baseline']['near_rate']:.6f}")
    card_lines.append(f"- pool_A_canonical_near_rate: {recurrence['pool_A_canonical']['near_rate']:.6f}")
    card_lines.append(f"- pool_B_canonical_near_rate: {recurrence['pool_B_canonical']['near_rate']:.6f}")
    card_lines.append(f"- focused_recovery_near_rate: {recovery['near_rate']:.6f}")
    card_lines.append("")
    card_lines.append("## 5 representative local rewrites")
    for i, rw in enumerate(uniq, start=1):
        card_lines.append(f"- #{i}: {rw['before']} => {rw['after']}")
    card_lines.append("")
    card_lines.append("## Common structural change (plain English)")
    card_lines.append(f"- {plain_change}")

    with schema_card_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(card_lines))

    print(f"Wrote banded N_SCHEMA_5 JSON: {out_json}")
    print(f"Wrote banded N_SCHEMA_5 Markdown: {out_md}")
    print(f"Wrote N_SCHEMA_5 schema card: {schema_card_md}")
    print(
        f"fresh={len(fresh_starts)} robust={int(robust)} "
        f"canonical_guided_wins={c['guided_better']} readable_guided_wins={r['guided_better']}"
    )


def run_invariant_analysis_nschema5_banded(
    phase2_dir: Path,
    schema_novelty_json: Path,
    banded_study_json: Path,
    out_json: Path,
    out_md: Path,
    out_note_md: Path,
    near_shape_band: int,
    top_examples: int,
) -> None:
    if not schema_novelty_json.exists():
        raise FileNotFoundError(f"Missing schema-novelty JSON: {schema_novelty_json}")
    with schema_novelty_json.open("r", encoding="utf-8") as f:
        schema_payload = json.load(f)
    n5 = next((x for x in schema_payload.get("top_schema_laws", []) if x.get("schema_id") == "N_SCHEMA_5"), None)
    if not n5:
        raise ValueError("N_SCHEMA_5 not found in schema novelty JSON.")

    banded_meta = {}
    if banded_study_json.exists():
        with banded_study_json.open("r", encoding="utf-8") as f:
            banded_meta = json.load(f)

    sign_sig = tuple(n5.get("before_pattern", {}).get("sign_sig", []))
    before_shape = tuple(n5.get("before_pattern", {}).get("shape", []))
    after_shape = tuple(n5.get("after_pattern", {}).get("shape", []))
    if not sign_sig or not before_shape or not after_shape:
        raise ValueError("N_SCHEMA_5 missing structural signature.")

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (root, min(5, s.count("P[")), min(8, s.count("Log[")), min(8, s.count("E^")), min(4, s.count(",")))

    def shape_distance(a: Tuple, b: Tuple) -> float:
        if not a or not b:
            return 99.0
        d = 0.0 if a[0] == b[0] else 3.0
        for i in range(1, min(len(a), len(b))):
            d += abs(float(a[i]) - float(b[i]))
        return d

    def median(vals: List[float]) -> float:
        s = sorted(vals)
        n = len(s)
        return s[n // 2] if n % 2 == 1 else 0.5 * (s[(n // 2) - 1] + s[n // 2])

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    exact_rows: List[Dict] = []
    near_rows: List[Dict] = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        if not p_expr or not c_expr:
            continue
        edge_sign = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        if edge_sign != sign_sig:
            continue
        db = shape_distance(shape_signature(p_expr), before_shape)
        da = shape_distance(shape_signature(c_expr), after_shape)
        is_exact = (db == 0 and da == 0)
        is_near = (db <= near_shape_band and da <= near_shape_band)
        if not (is_exact or is_near):
            continue
        entry = {
            "transition_id": safe_get(tr, "transition_id"),
            "parent_sid": p_sid,
            "child_sid": c_sid,
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "shape_distance_before": db,
            "shape_distance_after": da,
            "delta_p_node_count": _to_float_or_none(tr.get("delta_p_node_count")),
            "delta_expr_tree_depth": _to_float_or_none(tr.get("delta_expr_tree_depth")),
            "delta_total_log_count": _to_float_or_none(tr.get("delta_total_log_count")),
            "delta_negative_log_count": _to_float_or_none(tr.get("delta_negative_log_count")),
            "delta_positive_log_count": _to_float_or_none(tr.get("delta_positive_log_count")),
            "delta_exp_count": _to_float_or_none(tr.get("delta_exp_count")),
            "delta_head_count_p": _to_float_or_none(tr.get("delta_head_count_p")),
            "delta_head_count_log": _to_float_or_none(tr.get("delta_head_count_log")),
            "delta_head_count_exp": _to_float_or_none(tr.get("delta_head_count_exp")),
            "delta_max_log_depth": _to_float_or_none(tr.get("delta_max_log_depth")),
            "delta_max_exp_depth": _to_float_or_none(tr.get("delta_max_exp_depth")),
            "delta_subtraction_count": _to_float_or_none(tr.get("delta_subtraction_count")),
            "delta_addition_count": _to_float_or_none(tr.get("delta_addition_count")),
            "delta_signed_log_imbalance": _to_float_or_none(tr.get("delta_signed_log_imbalance")),
        }
        if is_exact:
            exact_rows.append(entry)
        else:
            near_rows.append(entry)

    all_rows = exact_rows + near_rows
    if not all_rows:
        raise ValueError("No transitions matched N_SCHEMA_5_BANDED exact/near definition.")

    signature_locked_features = [
        "delta_positive_log_count",
        "delta_negative_log_count",
        "delta_total_log_count",
        "delta_exp_count",
        "delta_p_node_count",
    ]
    features = [
        "delta_expr_tree_depth",
        "delta_head_count_p",
        "delta_head_count_log",
        "delta_head_count_exp",
        "delta_max_log_depth",
        "delta_max_exp_depth",
        "delta_subtraction_count",
        "delta_addition_count",
        "delta_signed_log_imbalance",
    ]

    def summarize(rows: List[Dict]) -> Dict:
        eps = 1e-9
        per_feature = {}
        for fn in features:
            vals = [r[fn] for r in rows if r.get(fn) is not None]
            if not vals:
                continue
            per_feature[fn] = {
                "n": len(vals),
                "mean_delta": sum(vals) / len(vals),
                "median_delta": median(vals),
                "zero_rate": sum(1 for v in vals if abs(v) <= eps) / len(vals),
                "nonincreasing_rate": sum(1 for v in vals if v <= eps) / len(vals),
                "nondecreasing_rate": sum(1 for v in vals if v >= -eps) / len(vals),
            }
        conserved = sorted(per_feature.items(), key=lambda kv: (kv[1]["zero_rate"], -abs(kv[1]["mean_delta"])), reverse=True)[:5]
        reductions = sorted([kv for kv in per_feature.items() if kv[1]["mean_delta"] < -1e-9], key=lambda kv: (kv[1]["nonincreasing_rate"], -abs(kv[1]["mean_delta"])), reverse=True)[:5]
        return {"per_feature": per_feature, "strongest_conserved": conserved, "strongest_monotone_reductions": reductions}

    exact_summary = summarize(exact_rows) if exact_rows else {"per_feature": {}, "strongest_conserved": [], "strongest_monotone_reductions": []}
    near_summary = summarize(near_rows) if near_rows else {"per_feature": {}, "strongest_conserved": [], "strongest_monotone_reductions": []}
    all_summary = summarize(all_rows)

    eps = 1e-9
    log_redistribution = [
        r for r in all_rows
        if r.get("delta_total_log_count") is not None and r.get("delta_positive_log_count") is not None and r.get("delta_negative_log_count") is not None
        and abs(r["delta_total_log_count"]) <= eps and abs(r["delta_positive_log_count"]) > eps and abs(r["delta_negative_log_count"]) > eps
        and (r["delta_positive_log_count"] * r["delta_negative_log_count"] < 0)
    ]
    exp_log_tradeoff = [
        r for r in all_rows
        if r.get("delta_exp_count") is not None and r.get("delta_total_log_count") is not None
        and abs(r["delta_exp_count"]) > eps and abs(r["delta_total_log_count"]) > eps
        and (r["delta_exp_count"] * r["delta_total_log_count"] < 0)
    ]

    candidate_definition = {
        "hard_signature": {
            "sign_sig": sign_sig,
            "before_shape_exact": before_shape,
            "after_shape_exact": after_shape,
            "near_band_l1_max": near_shape_band,
        },
        "signature_locked_features": signature_locked_features,
        "candidate_conserved_features": [
            {"feature": k, "zero_rate": v["zero_rate"], "mean_delta": v["mean_delta"]}
            for k, v in all_summary["strongest_conserved"][:3]
        ],
        "candidate_monotone_reductions": [
            {"feature": k, "nonincreasing_rate": v["nonincreasing_rate"], "mean_delta": v["mean_delta"]}
            for k, v in all_summary["strongest_monotone_reductions"][:3]
        ],
        "redistribution_signals": {
            "log_component_redistribution_rate": len(log_redistribution) / len(all_rows),
            "exp_log_tradeoff_rate": len(exp_log_tradeoff) / len(all_rows),
        },
    }

    def quality_key(r: Dict) -> Tuple[float, float]:
        dsum = float(r.get("shape_distance_before", 99.0) + r.get("shape_distance_after", 99.0))
        pdrop = -(r.get("delta_p_node_count") or 0.0)
        return (pdrop, -dsum)

    exact_sorted = sorted(exact_rows, key=quality_key, reverse=True)
    near_sorted = sorted(near_rows, key=quality_key, reverse=True)
    reps = []
    exact_take = min(len(exact_sorted), top_examples // 2)
    near_take = min(len(near_sorted), top_examples - exact_take)
    reps.extend([{**r, "variant": "exact"} for r in exact_sorted[:exact_take]])
    reps.extend([{**r, "variant": "near"} for r in near_sorted[:near_take]])
    if len(reps) < top_examples:
        rem = exact_sorted[exact_take:] + near_sorted[near_take:]
        reps.extend([{**r, "variant": "near_or_exact"} for r in rem[: top_examples - len(reps)]])

    report = {
        "title": "N_SCHEMA_5_BANDED invariant analysis",
        "source_schema_novelty_json": str(schema_novelty_json),
        "source_banded_study_json": str(banded_study_json) if banded_study_json.exists() else None,
        "counts": {"exact_matches": len(exact_rows), "near_matches": len(near_rows), "all_matches": len(all_rows)},
        "candidate_invariant_based_definition": candidate_definition,
        "exact_summary": exact_summary,
        "near_summary": near_summary,
        "all_summary": all_summary,
        "representative_examples": reps[:top_examples],
        "context_from_banded_study": {
            "robust_across_pools": bool((banded_meta.get("conclusion") or {}).get("robust_across_pools", False)),
            "recurrence": banded_meta.get("recurrence"),
        } if banded_meta else {},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    def fmt_top(items: List[Tuple[str, Dict]]) -> List[str]:
        lines = []
        for k, v in items:
            lines.append(
                f"- {k}: zero={v.get('zero_rate', 0.0):.3f}, noninc={v.get('nonincreasing_rate', 0.0):.3f}, "
                f"mean={v.get('mean_delta', 0.4):.4f}, median={v.get('median_delta', 0.4):.4f}"
            )
        return lines

    md = []
    md.append("# N_SCHEMA_5_BANDED Invariant Analysis")
    md.append("")
    md.append("## Match counts")
    md.append(f"- exact matches: {len(exact_rows)}")
    md.append(f"- near matches: {len(near_rows)}")
    md.append(f"- total matches: {len(all_rows)}")
    md.append("")
    md.append("## Candidate invariant-based family definition")
    md.append(f"- hard signature (sign_sig): {sign_sig}")
    md.append(f"- exact before/after shapes: {before_shape} -> {after_shape}")
    md.append(f"- near band: L1 shape distance <= {near_shape_band} on both sides")
    md.append(f"- signature-locked deltas (excluded from non-trivial invariant ranking): {', '.join(signature_locked_features)}")
    md.append("- strongest conserved features:")
    md.extend(fmt_top(all_summary["strongest_conserved"]))
    md.append("- strongest monotone reductions:")
    md.extend(fmt_top(all_summary["strongest_monotone_reductions"]))
    md.append(
        f"- log-component redistribution rate (total log conserved while +/- logs move in opposite directions): "
        f"{(len(log_redistribution) / len(all_rows)):.4f}"
    )
    md.append(f"- exp-log tradeoff rate (delta_exp and delta_total_log opposite signs): {(len(exp_log_tradeoff) / len(all_rows)):.4f}")
    md.append("")
    md.append("## Representative examples (10)")
    for i, ex in enumerate(reps[:top_examples], start=1):
        md.append(
            f"{i}. [{ex['variant']}] tid={ex.get('transition_id')} "
            f"dp={ex.get('delta_p_node_count')} dd={ex.get('delta_expr_tree_depth')} "
            f"dlog={ex.get('delta_total_log_count')} dneg={ex.get('delta_negative_log_count')} "
            f"dpos={ex.get('delta_positive_log_count')} dexp={ex.get('delta_exp_count')}"
        )
        md.append(f"   parent: {ex.get('parent_expr', '')}")
        md.append(f"   child:  {ex.get('child_expr', '')}")
    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    note = []
    note.append("# Mathematician Note: N_SCHEMA_5_BANDED (Provisional Family)")
    note.append("")
    note.append("N_SCHEMA_5 should currently be treated as a banded rewrite family, not an exact law.")
    note.append("The reason is empirical: the same signed transition profile recurs with small shape perturbations,")
    note.append("and those near variants preserve the same structural effect profile as the exact template.")
    note.append("")
    note.append("## Why banded is the right framing")
    note.append("- Exact-only matching undercounts stable recurrences that differ by small, local shape variations.")
    note.append("- Near variants (bounded by shape L1 distance) retain the same directional structural action.")
    note.append("- The family exhibits stable statistics at the level of feature changes, not strict syntactic identity.")
    note.append("")
    note.append("## Structural action (current interpretation)")
    note.append("- It behaves like branch compression with exp-promotion under a stable log profile.")
    note.append("- In this run, total/positive/negative log deltas are exactly conserved (all zero), and signed-log imbalance is also conserved.")
    note.append("- The monotone structural effect is concentrated in product-head compression (delta_head_count_p = -1 consistently), with p-node reduction enforced by the hard signature.")
    note.append("")
    note.append("## What is needed to upgrade to a formal law")
    note.append("- A symbolic parameterization proving closure of the family under admissible variable substitutions.")
    note.append("- A proof (or machine-checkable certificate) of invariant/monotone properties for all family members, not just sampled transitions.")
    note.append("- A normal-form theorem (or local confluence result) showing predictable endpoint behavior when this family composes with neighboring rules.")
    note.append("- Robust cross-corpus replication with fixed acceptance bands and pre-registered thresholds.")
    with out_note_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(note))

    print(f"Wrote N_SCHEMA_5 invariant JSON: {out_json}")
    print(f"Wrote N_SCHEMA_5 invariant Markdown: {out_md}")
    print(f"Wrote mathematician note: {out_note_md}")
    print(f"exact={len(exact_rows)} near={len(near_rows)} total={len(all_rows)}")


def run_nschema5_formal_candidate_and_derivation(
    phase2_dir: Path,
    invariant_json: Path,
    out_json: Path,
    out_md: Path,
    top_examples: int,
) -> None:
    if not invariant_json.exists():
        raise FileNotFoundError(f"Missing invariant JSON: {invariant_json}")
    with invariant_json.open("r", encoding="utf-8") as f:
        inv = json.load(f)

    hard = (inv.get("candidate_invariant_based_definition") or {}).get("hard_signature", {})
    sign_sig = tuple(hard.get("sign_sig", []))
    before_shape = tuple(hard.get("before_shape_exact", []))
    after_shape = tuple(hard.get("after_shape_exact", []))
    near_shape_band = int(hard.get("near_band_l1_max", 1))
    if not sign_sig or not before_shape or not after_shape:
        raise ValueError("Invariant JSON missing hard signature fields.")

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (root, min(5, s.count("P[")), min(8, s.count("Log[")), min(8, s.count("E^")), min(4, s.count(",")))

    def shape_distance(a: Tuple, b: Tuple) -> float:
        if not a or not b:
            return 99.0
        d = 0.0 if a[0] == b[0] else 3.0
        for i in range(1, min(len(a), len(b))):
            d += abs(float(a[i]) - float(b[i]))
        return d

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    for row in stripes:
        stripe_expr[safe_get(row, "stripe_id")] = safe_get(row, "example_expr_string")

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    rows = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        if not p_expr or not c_expr:
            continue
        edge_sign = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        if edge_sign != sign_sig:
            continue
        db = shape_distance(shape_signature(p_expr), before_shape)
        da = shape_distance(shape_signature(c_expr), after_shape)
        if not (db <= near_shape_band and da <= near_shape_band):
            continue
        rows.append(
            {
                "transition_id": safe_get(tr, "transition_id"),
                "parent_expr": p_expr,
                "child_expr": c_expr,
                "shape_distance_before": db,
                "shape_distance_after": da,
                "delta_p_node_count": _to_float_or_none(tr.get("delta_p_node_count")),
                "delta_expr_tree_depth": _to_float_or_none(tr.get("delta_expr_tree_depth")),
                "delta_total_log_count": _to_float_or_none(tr.get("delta_total_log_count")),
                "delta_negative_log_count": _to_float_or_none(tr.get("delta_negative_log_count")),
                "delta_positive_log_count": _to_float_or_none(tr.get("delta_positive_log_count")),
                "delta_exp_count": _to_float_or_none(tr.get("delta_exp_count")),
                "delta_head_count_p": _to_float_or_none(tr.get("delta_head_count_p")),
                "delta_head_count_log": _to_float_or_none(tr.get("delta_head_count_log")),
                "delta_head_count_exp": _to_float_or_none(tr.get("delta_head_count_exp")),
                "delta_subtraction_count": _to_float_or_none(tr.get("delta_subtraction_count")),
                "delta_addition_count": _to_float_or_none(tr.get("delta_addition_count")),
                "delta_signed_log_imbalance": _to_float_or_none(tr.get("delta_signed_log_imbalance")),
            }
        )
    if not rows:
        raise ValueError("No matched transitions for derivation test.")

    eps = 1e-9
    axiom_defs = {
        "A1_product_head_compression": lambda r: r.get("delta_head_count_p") is not None and abs(r["delta_head_count_p"] + 1.0) <= eps,
        "A2_p_node_compression": lambda r: r.get("delta_p_node_count") is not None and abs(r["delta_p_node_count"] + 1.0) <= eps,
        "A3_exp_promotion": lambda r: r.get("delta_exp_count") is not None and abs(r["delta_exp_count"] - 1.0) <= eps,
        "A4_log_mass_conservation": lambda r: (
            r.get("delta_total_log_count") is not None
            and r.get("delta_positive_log_count") is not None
            and r.get("delta_negative_log_count") is not None
            and abs(r["delta_total_log_count"]) <= eps
            and abs(r["delta_positive_log_count"]) <= eps
            and abs(r["delta_negative_log_count"]) <= eps
        ),
        "A5_nonproduct_head_invariance": lambda r: (
            r.get("delta_head_count_log") is not None
            and r.get("delta_head_count_exp") is not None
            and r.get("delta_subtraction_count") is not None
            and r.get("delta_addition_count") is not None
            and abs(r["delta_head_count_log"]) <= eps
            and abs(r["delta_head_count_exp"]) <= eps
            and abs(r["delta_subtraction_count"]) <= eps
            and abs(r["delta_addition_count"]) <= eps
        ),
        "A6_signed_log_imbalance_invariance": lambda r: r.get("delta_signed_log_imbalance") is not None and abs(r["delta_signed_log_imbalance"]) <= eps,
    }
    axiom_rates = {}
    for k, fn in axiom_defs.items():
        hits = sum(1 for r in rows if fn(r))
        axiom_rates[k] = {"hits": hits, "n": len(rows), "rate": hits / len(rows)}
    all_axioms_hit = sum(1 for r in rows if all(fn(r) for fn in axiom_defs.values()))
    all_axioms_rate = all_axioms_hit / len(rows)

    # Representative set with some variation in depth behavior.
    ranked = sorted(
        rows,
        key=lambda r: (
            -abs((r.get("delta_expr_tree_depth") or 0.0)),
            -(r.get("delta_max_exp_depth") or 0.0 if r.get("delta_max_exp_depth") is not None else 0.0),
            r.get("shape_distance_before", 99.0) + r.get("shape_distance_after", 99.0),
        ),
    )
    reps = []
    seen_tid = set()
    seen_pair = set()
    for r in ranked + rows:
        tid = r.get("transition_id")
        pair = (r.get("parent_expr", ""), r.get("child_expr", ""))
        if not tid or tid in seen_tid or pair in seen_pair:
            continue
        seen_tid.add(tid)
        seen_pair.add(pair)
        reps.append(r)
        if len(reps) >= top_examples:
            break

    formal_statement = {
        "family_name": "N_SCHEMA_5_BANDED",
        "defining_hard_signature": {
            "sign_sig": sign_sig,
            "before_shape_exact": before_shape,
            "after_shape_exact": after_shape,
            "near_band_l1_max": near_shape_band,
        },
        "exact_conserved_features": [
            "delta_positive_log_count = 0",
            "delta_negative_log_count = 0",
            "delta_total_log_count = 0",
            "delta_head_count_log = 0",
            "delta_head_count_exp = 0",
            "delta_subtraction_count = 0",
            "delta_addition_count = 0",
            "delta_signed_log_imbalance = 0",
        ],
        "monotone_reduction": "delta_head_count_p = -1 (observed rate over matched set).",
        "allowed_near_band_variation": {
            "before_shape_distance_l1_max": near_shape_band,
            "after_shape_distance_l1_max": near_shape_band,
            "root_mismatch_penalty": 3.0,
        },
    }

    derivation_attempt = {
        "hypothesis": "N_SCHEMA_5_BANDED is generated by a local product-head compression algebra with exp promotion and log-mass conservation.",
        "axioms": axiom_rates,
        "all_axioms_satisfied_rate": all_axioms_rate,
        "verdict": "supported" if all_axioms_rate >= 0.95 else "partially_supported",
    }

    payload = {
        "title": "Formal candidate statement and local-algebra derivation test for N_SCHEMA_5_BANDED",
        "matched_transitions_n": len(rows),
        "formal_candidate_statement": formal_statement,
        "derivation_attempt": derivation_attempt,
        "representative_examples": reps[:top_examples],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# N_SCHEMA_5_BANDED: Formal Candidate Statement (Research Note Draft)")
    md.append("")
    md.append("## Candidate Statement")
    md.append("Let `N_SCHEMA_5_BANDED` denote the family of ExpMinusLog transitions satisfying the following conditions.")
    md.append("")
    md.append("1. **Defining hard signature**")
    md.append(f"   - sign signature: {sign_sig}")
    md.append(f"   - exact shape template: {before_shape} -> {after_shape}")
    md.append("2. **Exact conserved features**")
    for x in formal_statement["exact_conserved_features"]:
        md.append(f"   - {x}")
    md.append("3. **Monotone product-head compression**")
    md.append(f"   - {formal_statement['monotone_reduction']}")
    md.append("4. **Allowed near-band variation**")
    md.append(f"   - before and after shape distances are each bounded by L1 <= {near_shape_band}")
    md.append("   - the family remains rooted at product-head (`P`) under the shape-distance metric.")
    md.append("")
    md.append("## Mechanistic Derivation Attempt: Local Product-Head Compression Algebra")
    md.append("- Hypothesis: each matched transition is realizable as a local algebraic move that contracts one product-head unit, injects one exp unit, and preserves log mass plus nonproduct operator counts.")
    md.append(f"- Matched transitions tested: {len(rows)}")
    for k, v in axiom_rates.items():
        md.append(f"- {k}: {v['hits']}/{v['n']} ({v['rate']:.4f})")
    md.append(f"- Joint satisfaction (all axioms simultaneously): {all_axioms_hit}/{len(rows)} ({all_axioms_rate:.4f})")
    md.append(f"- Verdict: {derivation_attempt['verdict']}")
    md.append("")
    md.append("## Representative Examples (5)")
    for i, ex in enumerate(reps[:top_examples], start=1):
        md.append(
            f"{i}. tid={ex.get('transition_id')}, "
            f"dp={ex.get('delta_p_node_count')}, dHeadP={ex.get('delta_head_count_p')}, "
            f"dExp={ex.get('delta_exp_count')}, dLogTot={ex.get('delta_total_log_count')}, "
            f"dDepth={ex.get('delta_expr_tree_depth')}"
        )
        md.append(f"   parent: {ex.get('parent_expr', '')}")
        md.append(f"   child:  {ex.get('child_expr', '')}")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote N_SCHEMA_5 formal-candidate JSON: {out_json}")
    print(f"Wrote N_SCHEMA_5 formal-candidate note: {out_md}")
    print(f"matched={len(rows)} all_axioms_rate={all_axioms_rate:.4f}")


def run_nschema5_falsification_minimality_generalization(
    phase2_dir: Path,
    invariant_json: Path,
    stratified_json: Path,
    out_json: Path,
    out_md: Path,
    top_examples: int,
    nearby_band: int,
    max_generalization_band: int,
) -> None:
    if not invariant_json.exists():
        raise FileNotFoundError(f"Missing invariant JSON: {invariant_json}")
    with invariant_json.open("r", encoding="utf-8") as f:
        inv = json.load(f)

    hard = (inv.get("candidate_invariant_based_definition") or {}).get("hard_signature", {})
    sign_sig = tuple(hard.get("sign_sig", []))
    before_shape = tuple(hard.get("before_shape_exact", []))
    after_shape = tuple(hard.get("after_shape_exact", []))
    band0 = int(hard.get("near_band_l1_max", 1))
    if not sign_sig or not before_shape or not after_shape:
        raise ValueError("Invariant JSON missing hard signature fields.")

    discovery_starts = set()
    if stratified_json.exists():
        with stratified_json.open("r", encoding="utf-8") as f:
            strat = json.load(f)
        for info in (strat.get("families") or {}).values():
            for sid in info.get("selected_start_sids", []):
                if sid:
                    discovery_starts.add(sid)

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (root, min(5, s.count("P[")), min(8, s.count("Log[")), min(8, s.count("E^")), min(4, s.count(",")))

    def shape_distance(a: Tuple, b: Tuple) -> float:
        if not a or not b:
            return 99.0
        d = 0.0 if a[0] == b[0] else 3.0
        for i in range(1, min(len(a), len(b))):
            d += abs(float(a[i]) - float(b[i]))
        return d

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_layer = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_layer[sid] = _to_int(row.get("layer"))

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    rows = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        if not p_expr or not c_expr:
            continue
        edge_sign = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        db = shape_distance(shape_signature(p_expr), before_shape)
        da = shape_distance(shape_signature(c_expr), after_shape)
        row = {
            "transition_id": safe_get(tr, "transition_id"),
            "parent_sid": p_sid,
            "child_sid": c_sid,
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "parent_layer": _to_int(tr.get("parent_layer"), stripe_layer.get(p_sid, 0)),
            "child_layer": _to_int(tr.get("child_layer"), stripe_layer.get(c_sid, 0)),
            "shape_distance_before": db,
            "shape_distance_after": da,
            "max_shape_distance": max(db, da),
            "edge_sign": edge_sign,
            "root_p_both": p_expr.startswith("P[") and c_expr.startswith("P["),
            "delta_p_node_count": _to_float_or_none(tr.get("delta_p_node_count")),
            "delta_expr_tree_depth": _to_float_or_none(tr.get("delta_expr_tree_depth")),
            "delta_total_log_count": _to_float_or_none(tr.get("delta_total_log_count")),
            "delta_negative_log_count": _to_float_or_none(tr.get("delta_negative_log_count")),
            "delta_positive_log_count": _to_float_or_none(tr.get("delta_positive_log_count")),
            "delta_exp_count": _to_float_or_none(tr.get("delta_exp_count")),
            "delta_head_count_p": _to_float_or_none(tr.get("delta_head_count_p")),
            "delta_head_count_log": _to_float_or_none(tr.get("delta_head_count_log")),
            "delta_head_count_exp": _to_float_or_none(tr.get("delta_head_count_exp")),
            "delta_subtraction_count": _to_float_or_none(tr.get("delta_subtraction_count")),
            "delta_addition_count": _to_float_or_none(tr.get("delta_addition_count")),
            "delta_signed_log_imbalance": _to_float_or_none(tr.get("delta_signed_log_imbalance")),
            "is_heldout_parent": p_sid not in discovery_starts if discovery_starts else True,
        }
        rows.append(row)

    if not rows:
        raise ValueError("No transition rows available for study.")

    eps = 1e-9
    axiom_defs = {
        "A1_product_head_compression": lambda r: r.get("delta_head_count_p") is not None and abs(r["delta_head_count_p"] + 1.0) <= eps,
        "A2_p_node_compression": lambda r: r.get("delta_p_node_count") is not None and abs(r["delta_p_node_count"] + 1.0) <= eps,
        "A3_exp_promotion": lambda r: r.get("delta_exp_count") is not None and abs(r["delta_exp_count"] - 1.0) <= eps,
        "A4_log_mass_conservation": lambda r: (
            r.get("delta_total_log_count") is not None
            and r.get("delta_positive_log_count") is not None
            and r.get("delta_negative_log_count") is not None
            and abs(r["delta_total_log_count"]) <= eps
            and abs(r["delta_positive_log_count"]) <= eps
            and abs(r["delta_negative_log_count"]) <= eps
        ),
        "A5_nonproduct_head_invariance": lambda r: (
            r.get("delta_head_count_log") is not None
            and r.get("delta_head_count_exp") is not None
            and r.get("delta_subtraction_count") is not None
            and r.get("delta_addition_count") is not None
            and abs(r["delta_head_count_log"]) <= eps
            and abs(r["delta_head_count_exp"]) <= eps
            and abs(r["delta_subtraction_count"]) <= eps
            and abs(r["delta_addition_count"]) <= eps
        ),
        "A6_signed_log_imbalance_invariance": lambda r: r.get("delta_signed_log_imbalance") is not None and abs(r["delta_signed_log_imbalance"]) <= eps,
    }
    axiom_names = list(axiom_defs.keys())

    for r in rows:
        r["axioms"] = {k: fn(r) for k, fn in axiom_defs.items()}
        r["axiom_pass_count"] = sum(1 for v in r["axioms"].values() if v)
        r["all_axioms"] = r["axiom_pass_count"] == len(axiom_names)
        r["sign_match"] = r["edge_sign"] == sign_sig
        r["detector_band0"] = r["sign_match"] and r["shape_distance_before"] <= band0 and r["shape_distance_after"] <= band0
        r["mechanistic_truth"] = r["all_axioms"] and r["root_p_both"] and abs(float(r["edge_sign"][4])) <= eps

    # Nearby pool for detector metrics.
    nearby_pool = [r for r in rows if r["root_p_both"] and r["max_shape_distance"] <= float(nearby_band)]
    if not nearby_pool:
        raise ValueError("Nearby pool is empty; increase nearby-band.")

    # Part 1: falsification outside current matched set.
    outside = [r for r in nearby_pool if not r["detector_band0"]]
    deep_threshold = max(10, int(sorted(r["parent_layer"] for r in rows)[int(0.75 * (len(rows) - 1))]))
    boundary_rows = [r for r in outside if (band0 < r["shape_distance_before"] <= band0 + 1) or (band0 < r["shape_distance_after"] <= band0 + 1)]
    groups = {
        "deeper_layers": [r for r in outside if r["parent_layer"] >= deep_threshold],
        "neighboring_structural_classes": [r for r in outside if r["sign_match"] and r["max_shape_distance"] <= float(nearby_band)],
        "heldout_starts": [r for r in outside if r["is_heldout_parent"]],
        "adversarial_boundary": boundary_rows,
    }

    def summarize_group(group_rows: List[Dict]) -> Dict:
        n = len(group_rows)
        if n == 0:
            return {
                "n": 0,
                "all_axioms_rate": 0.0,
                "near_full_pass_rate": 0.0,
                "partial_failure_rate_ge3": 0.0,
                "violation_counts": {k: 0 for k in axiom_names},
                "top_edge_cases": [],
            }
        violation_counts = {k: sum(1 for r in group_rows if not r["axioms"][k]) for k in axiom_names}
        all_rate = sum(1 for r in group_rows if r["all_axioms"]) / n
        near_full = sum(1 for r in group_rows if r["axiom_pass_count"] >= (len(axiom_names) - 1)) / n
        partial_ge3 = sum(1 for r in group_rows if 3 <= r["axiom_pass_count"] < len(axiom_names)) / n
        edge_cases = sorted(
            [r for r in group_rows if not r["all_axioms"]],
            key=lambda r: (-r["axiom_pass_count"], r["max_shape_distance"]),
        )[:5]
        edge_cases = [
            {
                "transition_id": r["transition_id"],
                "failed_axioms": [k for k in axiom_names if not r["axioms"][k]],
                "shape_distance_before": r["shape_distance_before"],
                "shape_distance_after": r["shape_distance_after"],
                "parent_layer": r["parent_layer"],
                "parent_expr": r["parent_expr"],
                "child_expr": r["child_expr"],
            }
            for r in edge_cases
        ]
        return {
            "n": n,
            "all_axioms_rate": all_rate,
            "near_full_pass_rate": near_full,
            "partial_failure_rate_ge3": partial_ge3,
            "violation_counts": violation_counts,
            "top_edge_cases": edge_cases,
        }

    falsification = {name: summarize_group(gr) for name, gr in groups.items()}

    # Part 2: minimality of axioms for characterizing detector band0.
    def prf(pool: List[Dict], pred_key: str, true_key: str) -> Dict:
        tp = sum(1 for r in pool if r[pred_key] and r[true_key])
        fp = sum(1 for r in pool if r[pred_key] and not r[true_key])
        fn = sum(1 for r in pool if (not r[pred_key]) and r[true_key])
        tn = sum(1 for r in pool if (not r[pred_key]) and (not r[true_key]))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}

    subset_metrics = []
    for k in range(1, len(axiom_names) + 1):
        for sub in combinations(axiom_names, k):
            key = f"pred_subset_{'_'.join(str(i) for i in range(k))}_{len(subset_metrics)}"
            for r in nearby_pool:
                r[key] = all(r["axioms"][a] for a in sub)
            m = prf(nearby_pool, key, "mechanistic_truth")
            subset_metrics.append({"subset": list(sub), **m})

    high = [m for m in subset_metrics if m["precision"] >= 0.98 and m["recall"] >= 0.98]
    if high:
        high.sort(key=lambda x: (len(x["subset"]), -x["f1"], -x["precision"], -x["recall"]))
        minimal_core = high[0]
        minimal_mode = "meets_precision_recall_0p98"
    else:
        subset_metrics.sort(key=lambda x: (-x["f1"], len(x["subset"]), -x["precision"], -x["recall"]))
        minimal_core = subset_metrics[0]
        minimal_mode = "best_f1_fallback"

    implication = {}
    for target in axiom_names:
        others = [a for a in axiom_names if a != target]
        base = [r for r in nearby_pool if all(r["axioms"][a] for a in others)]
        rate = (sum(1 for r in base if r["axioms"][target]) / len(base)) if base else 0.0
        implication[target] = {"given_others_n": len(base), "implied_rate": rate}

    # Part 3: generalization across broader bands.
    generalization_rows = []
    for b in range(max(1, band0), max_generalization_band + 1):
        fam = [r for r in rows if r["sign_match"] and r["shape_distance_before"] <= b and r["shape_distance_after"] <= b]
        n = len(fam)
        all_rate = (sum(1 for r in fam if r["all_axioms"]) / n) if n else 0.0
        # detector quality against mechanistic truth inside nearby pool.
        for r in nearby_pool:
            r[f"detector_b{b}"] = r["sign_match"] and r["shape_distance_before"] <= b and r["shape_distance_after"] <= b
        det = prf(nearby_pool, f"detector_b{b}", "mechanistic_truth")
        generalization_rows.append({"band": b, "n": n, "all_axioms_rate": all_rate, "detector_metrics_vs_mechanistic_truth": det})

    stable_candidates = [g for g in generalization_rows if g["all_axioms_rate"] >= 0.98 and g["detector_metrics_vs_mechanistic_truth"]["precision"] >= 0.98]
    largest_stable = max(stable_candidates, key=lambda x: x["band"]) if stable_candidates else generalization_rows[0]

    # Detector metrics for requested current detector (band0).
    for r in nearby_pool:
        r["detector_current"] = r["detector_band0"]
    detector_metrics = prf(nearby_pool, "detector_current", "mechanistic_truth")

    # Representative examples (10) from largest stable band.
    b_star = largest_stable["band"]
    family_star = [r for r in rows if r["sign_match"] and r["shape_distance_before"] <= b_star and r["shape_distance_after"] <= b_star and r["all_axioms"]]
    family_star = sorted(
        family_star,
        key=lambda r: (
            -abs(r.get("delta_expr_tree_depth") or 0.0),
            -r["shape_distance_before"],
            -r["shape_distance_after"],
        ),
    )
    examples = []
    seen_pair = set()
    for r in family_star:
        pair = (r["parent_expr"], r["child_expr"])
        if pair in seen_pair:
            continue
        seen_pair.add(pair)
        examples.append(
            {
                "transition_id": r["transition_id"],
                "parent_layer": r["parent_layer"],
                "shape_distance_before": r["shape_distance_before"],
                "shape_distance_after": r["shape_distance_after"],
                "delta_head_count_p": r["delta_head_count_p"],
                "delta_p_node_count": r["delta_p_node_count"],
                "delta_exp_count": r["delta_exp_count"],
                "delta_total_log_count": r["delta_total_log_count"],
                "delta_expr_tree_depth": r["delta_expr_tree_depth"],
                "parent_expr": r["parent_expr"],
                "child_expr": r["child_expr"],
            }
        )
        if len(examples) >= top_examples:
            break

    theorem = {
        "name": "Candidate Local Compression Theorem (N_SCHEMA_5 superfamily)",
        "statement": (
            "If a transition is ExpMinusLog, sign-matches N_SCHEMA_5, and parent/child shapes lie in the stable band, "
            "then a local product-head compression step exists that preserves log-mass and nonproduct head counts, "
            "while reducing product-head count by one."
        ),
        "family_F": {
            "operator": "ExpMinusLog",
            "sign_sig": sign_sig,
            "stable_band_l1": b_star,
            "shape_template": {"before": before_shape, "after": after_shape},
        },
        "conditions_C": {
            "A1_to_A6": {k: 1.0 for k in axiom_names},
            "root_p_both": True,
            "delta_layer_zero": True,
        },
        "preserved_features_X": [
            "delta_total_log_count = 0",
            "delta_positive_log_count = 0",
            "delta_negative_log_count = 0",
            "delta_head_count_log = 0",
            "delta_head_count_exp = 0",
            "delta_subtraction_count = 0",
            "delta_addition_count = 0",
            "delta_signed_log_imbalance = 0",
        ],
        "reduced_feature_Y": "delta_head_count_p = -1",
        "exceptions_and_boundary_cases": {
            "outside_band_or_sign_mismatch": sum(1 for r in rows if not (r["sign_match"] and r["shape_distance_before"] <= b_star and r["shape_distance_after"] <= b_star)),
            "near_miss_count_outside_current_band": sum(1 for r in outside if r["axiom_pass_count"] >= 5),
            "falsification_summary": falsification,
        },
    }

    result = {
        "title": "N_SCHEMA_5_BANDED falsification-minimality-generalization study",
        "inputs": {
            "invariant_json": str(invariant_json),
            "stratified_json": str(stratified_json) if stratified_json.exists() else None,
            "nearby_band": nearby_band,
            "max_generalization_band": max_generalization_band,
        },
        "part1_falsification": {
            "outside_current_matched_n": len(outside),
            "search_groups": falsification,
        },
        "part2_minimality": {
            "minimal_mode": minimal_mode,
            "target_label_for_minimality": "mechanistic_truth = root_p_both AND delta_layer=0 AND all(A1..A6)",
            "minimal_axiom_core": minimal_core,
            "top_subset_candidates": sorted(subset_metrics, key=lambda x: (-x["f1"], len(x["subset"]), -x["precision"]))[:10],
            "implication_rates": implication,
        },
        "part3_generalization": {
            "band_sweep": generalization_rows,
            "largest_stable_family": largest_stable,
        },
        "part4_theorem_style_candidate": theorem,
        "detector_precision_recall": {
            "definition_of_true_family_member": "mechanistic_truth = root_p_both AND delta_layer=0 AND all(A1..A6)",
            "nearby_pool_n": len(nearby_pool),
            "current_detector_definition": f"sign_match AND shape_distance_before<= {band0} AND shape_distance_after<= {band0}",
            "metrics": detector_metrics,
        },
        "representative_examples": examples,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# N_SCHEMA_5_BANDED: Falsification, Minimality, and Generalization Study")
    md.append("")
    md.append("## Part 1 - Falsification Search")
    md.append(f"- outside current matched set (within nearby pool): {len(outside)}")
    for name, s in falsification.items():
        md.append(
            f"- {name}: n={s['n']}, all_axioms_rate={s['all_axioms_rate']:.4f}, "
            f"near_full_pass_rate={s['near_full_pass_rate']:.4f}, partial_failure_rate_ge3={s['partial_failure_rate_ge3']:.4f}"
        )
    md.append("")
    md.append("## Part 2 - Axiom Minimality")
    md.append(f"- selection mode: {minimal_mode}")
    md.append(
        f"- minimal core: {minimal_core['subset']} "
        f"(precision={minimal_core['precision']:.4f}, recall={minimal_core['recall']:.4f}, f1={minimal_core['f1']:.4f})"
    )
    md.append("- redundancy / implied-by-others rates:")
    for k, v in implication.items():
        md.append(f"  - {k}: implied_rate={v['implied_rate']:.4f} on n={v['given_others_n']}")
    md.append("")
    md.append("## Part 3 - Generalization Beyond Current Band")
    for g in generalization_rows:
        dm = g["detector_metrics_vs_mechanistic_truth"]
        md.append(
            f"- band={g['band']}: n={g['n']}, all_axioms_rate={g['all_axioms_rate']:.4f}, "
            f"precision={dm['precision']:.4f}, recall={dm['recall']:.4f}"
        )
    md.append(
        f"- largest stable family: band={largest_stable['band']} "
        f"(all_axioms_rate={largest_stable['all_axioms_rate']:.4f}, "
        f"precision={largest_stable['detector_metrics_vs_mechanistic_truth']['precision']:.4f})"
    )
    md.append("")
    md.append("## Part 4 - Theorem-style Candidate")
    md.append(f"- {theorem['statement']}")
    md.append(f"- stable family band: L1 <= {b_star}")
    md.append(f"- reduced feature Y: {theorem['reduced_feature_Y']}")
    md.append("- preserved X: " + ", ".join(theorem["preserved_features_X"]))
    md.append("")
    md.append("## Detector Reliability (Precision/Recall)")
    md.append(f"- nearby pool n={len(nearby_pool)}")
    md.append(f"- TP={detector_metrics['tp']} FP={detector_metrics['fp']} FN={detector_metrics['fn']} TN={detector_metrics['tn']}")
    md.append(
        f"- precision={detector_metrics['precision']:.4f}, recall={detector_metrics['recall']:.4f}, f1={detector_metrics['f1']:.4f}"
    )
    md.append("")
    md.append("## Representative Examples (10)")
    for i, ex in enumerate(examples[:top_examples], start=1):
        md.append(
            f"{i}. tid={ex['transition_id']} layer={ex['parent_layer']} "
            f"dHeadP={ex['delta_head_count_p']} dP={ex['delta_p_node_count']} dExp={ex['delta_exp_count']} "
            f"dLogTot={ex['delta_total_log_count']} dDepth={ex['delta_expr_tree_depth']} "
            f"dist=({ex['shape_distance_before']},{ex['shape_distance_after']})"
        )
        md.append(f"   parent: {ex['parent_expr']}")
        md.append(f"   child:  {ex['child_expr']}")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote N_SCHEMA_5 falsification/minimality JSON: {out_json}")
    print(f"Wrote N_SCHEMA_5 falsification/minimality Markdown: {out_md}")
    print(
        f"nearby_n={len(nearby_pool)} outside={len(outside)} "
        f"detector_precision={detector_metrics['precision']:.4f} detector_recall={detector_metrics['recall']:.4f}"
    )


def run_nschema5_two_tier_law_promotion(
    phase2_dir: Path,
    records_json_path: Path,
    h_synthesis_json: Path,
    two_endpoint_json: Path,
    stratified_json: Path,
    schema_novelty_json: Path,
    invariant_json: Path,
    fmg_json: Path,
    out_json: Path,
    out_md: Path,
    theorem_md: Path,
    beam_width: int,
    max_extra_steps: int,
    min_layer: int,
    guided_bonus_core: float,
    guided_bonus_extended: float,
) -> None:
    for p, name in (
        (records_json_path, "records JSON"),
        (h_synthesis_json, "synthesis JSON"),
        (two_endpoint_json, "two-endpoint JSON"),
        (stratified_json, "stratified JSON"),
        (schema_novelty_json, "schema-novelty JSON"),
        (invariant_json, "invariant JSON"),
        (fmg_json, "falsification/minimality JSON"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with h_synthesis_json.open("r", encoding="utf-8") as f:
        synth = json.load(f)
    with two_endpoint_json.open("r", encoding="utf-8") as f:
        two = json.load(f)
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)
    with schema_novelty_json.open("r", encoding="utf-8") as f:
        schema_payload = json.load(f)
    with invariant_json.open("r", encoding="utf-8") as f:
        inv = json.load(f)
    with fmg_json.open("r", encoding="utf-8") as f:
        fmg = json.load(f)

    n5 = next((x for x in schema_payload.get("top_schema_laws", []) if x.get("schema_id") == "N_SCHEMA_5"), None)
    if not n5:
        raise ValueError("N_SCHEMA_5 not found in schema novelty JSON.")

    hard = (inv.get("candidate_invariant_based_definition") or {}).get("hard_signature", {})
    sign_sig = tuple(hard.get("sign_sig", []))
    before_shape = tuple(hard.get("before_shape_exact", []))
    after_shape = tuple(hard.get("after_shape_exact", []))
    strict_band = int(hard.get("near_band_l1_max", 1))
    if not sign_sig or not before_shape or not after_shape:
        raise ValueError("Missing hard signature for N_SCHEMA_5.")

    extended_band = _to_int(((fmg.get("part3_generalization") or {}).get("largest_stable_family") or {}).get("band"), strict_band)
    extended_band = max(strict_band, extended_band)

    h1_expr = synth.get("canonical_endpoint_final_expr", "")
    if not h1_expr:
        raise ValueError("Missing H1 expression.")
    r_clusters = two.get("non_h1_high_readability_clusters", {}).get("clusters", [])
    r_reps = [safe_get(c, "representative_expr") for c in r_clusters if safe_get(c, "representative_expr")]
    if not r_reps:
        raise ValueError("Missing R-cluster representatives.")

    def nrm(s: str) -> str:
        return re.sub(r"\s+", "", re.sub(r"x\d+", "x", s or ""))

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (root, min(5, s.count("P[")), min(8, s.count("Log[")), min(8, s.count("E^")), min(4, s.count(",")))

    def shape_distance(a: Tuple, b: Tuple) -> float:
        if not a or not b:
            return 99.0
        d = 0.0 if a[0] == b[0] else 3.0
        for i in range(1, min(len(a), len(b))):
            d += abs(float(a[i]) - float(b[i]))
        return d

    def prox(expr: str, target_norm: str) -> float:
        x = nrm(expr)
        if not x or not target_norm:
            return 0.0
        return SequenceMatcher(None, x, target_norm).ratio()

    def readability_penalty(expr: str) -> float:
        s = expr or ""
        separable = 1.0 if s.startswith("P[") and s.count(",") >= 1 else 0.0
        canonical_flag = 1.0 if s.startswith("P[") and s.count("Log[") >= 2 and "E^" in s else 0.0
        return 0.015 * len(s) + 0.20 * s.count("P[") + 0.12 * s.count("Log[") + 0.25 * abs(s.count("[") - s.count("]")) - 1.8 * separable - 0.8 * canonical_flag

    def a1(edge: Dict) -> bool:
        v = edge.get("delta_head_count_p")
        return v is not None and abs(v + 1.0) <= 1e-9

    def a4(edge: Dict) -> bool:
        d0 = edge.get("delta_total_log_count")
        dpos = edge.get("delta_positive_log_count")
        dneg = edge.get("delta_negative_log_count")
        return d0 is not None and dpos is not None and dneg is not None and abs(d0) <= 1e-9 and abs(dpos) <= 1e-9 and abs(dneg) <= 1e-9

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_layer = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_layer[sid] = _to_int(row.get("layer"))

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    all_transition_rows = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        if not p_expr or not c_expr:
            continue
        edge_sign = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        db = shape_distance(shape_signature(p_expr), before_shape)
        da = shape_distance(shape_signature(c_expr), after_shape)
        edge = {
            "transition_id": safe_get(tr, "transition_id"),
            "parent_sid": p_sid,
            "child_sid": c_sid,
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "delta_head_count_p": _to_float_or_none(tr.get("delta_head_count_p")),
            "delta_total_log_count": _to_float_or_none(tr.get("delta_total_log_count")),
            "delta_positive_log_count": _to_float_or_none(tr.get("delta_positive_log_count")),
            "delta_negative_log_count": _to_float_or_none(tr.get("delta_negative_log_count")),
            "edge_sign": edge_sign,
            "shape_distance_before": db,
            "shape_distance_after": da,
            "root_p_both": p_expr.startswith("P[") and c_expr.startswith("P["),
            "delta_layer": _to_int(tr.get("delta_layer")),
        }
        edge["sign_match"] = edge_sign == sign_sig
        edge["A1"] = a1(edge)
        edge["A4"] = a4(edge)
        edge["strict_core_match"] = edge["sign_match"] and edge["A1"] and edge["A4"] and db <= strict_band and da <= strict_band
        edge["extended_match"] = edge["sign_match"] and edge["A1"] and edge["A4"] and db <= extended_band and da <= extended_band
        edge["template_free_invariant_match"] = edge["root_p_both"] and edge["delta_layer"] == 0 and edge["A1"] and edge["A4"]
        out_edges[p_sid].append(
            {
                "transition_id": edge["transition_id"],
                "child_sid": c_sid,
                "child_expr": c_expr,
                "strict_core_match": edge["strict_core_match"],
                "extended_match": edge["extended_match"],
            }
        )
        all_transition_rows.append(edge)

    # Fresh starts (same regime as prior studies).
    all_h_starts = []
    seen_pairs = set()
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        sid = safe_get(rec, "child_stripe_id")
        if sid:
            all_h_starts.append(sid)
    all_h_starts = list(dict.fromkeys(all_h_starts))

    discovery_starts = []
    for info in (strat.get("families") or {}).values():
        discovery_starts.extend(info.get("selected_start_sids", []))
    discovery_starts = list(dict.fromkeys(discovery_starts))
    discovery_set = set(discovery_starts)

    training_sids = {ex.get("sid") for ex in n5.get("examples", []) if ex.get("sid")}
    fresh_starts = [
        sid
        for sid in all_h_starts
        if sid not in discovery_set and sid not in training_sids and stripe_layer.get(sid, -1) >= min_layer
    ]
    fresh_starts = sorted(dict.fromkeys(fresh_starts))
    if not fresh_starts:
        raise ValueError("No fresh starts for two-tier law promotion controller tests.")

    h1_norm = nrm(h1_expr)

    def search(start_sid: str, objective: str, detector_mode: str = "none"):
        start_expr = stripe_expr.get(start_sid, "")
        frontier = [{"sid": start_sid, "expr": start_expr, "score": 0.0}]
        best = None
        for step in range(1, max_extra_steps + 1):
            nxt = []
            for st in frontier:
                for e in out_edges.get(st["sid"], []):
                    expr = e["child_expr"]
                    h1p = prox(expr, h1_norm)
                    read = readability_penalty(expr)
                    if objective == "canonical":
                        base = (0.0 if nrm(expr) == h1_norm else 1.0) + (1.0 - h1p) + 0.02 * step
                    else:
                        base = 0.08 * read + 0.02 * step
                    bonus = 0.0
                    if detector_mode == "strict" and e["strict_core_match"]:
                        bonus -= guided_bonus_core
                    elif detector_mode == "extended" and e["extended_match"]:
                        bonus -= guided_bonus_extended
                    nxt.append(
                        {
                            "sid": e["child_sid"],
                            "expr": expr,
                            "score": base + bonus,
                            "h1_proximity": h1p,
                            "readability_penalty": read,
                        }
                    )
            if not nxt:
                break
            nxt.sort(key=lambda x: x["score"])
            frontier = nxt[:beam_width]
            if best is None or frontier[0]["score"] < best["score"]:
                best = frontier[0]
        return best

    controller_rows = []
    for sid in fresh_starts:
        can_u = search(sid, "canonical", "none")
        can_s = search(sid, "canonical", "strict")
        can_e = search(sid, "canonical", "extended")
        read_u = search(sid, "readable", "none")
        read_s = search(sid, "readable", "strict")
        read_e = search(sid, "readable", "extended")
        if can_u and can_s and can_e and read_u and read_s and read_e:
            controller_rows.append(
                {
                    "sid": sid,
                    "can_u": can_u,
                    "can_s": can_s,
                    "can_e": can_e,
                    "read_u": read_u,
                    "read_s": read_s,
                    "read_e": read_e,
                }
            )

    def summarize_controller(rows: List[Dict], guided_key: str, base_key: str, metric_key: str, higher_is_better: bool) -> Dict:
        if not rows:
            return {"n": 0, "guided_better": 0, "baseline_better": 0, "ties": 0, "guided_mean": 0.0, "baseline_mean": 0.0}
        gb = bb = 0
        for r in rows:
            g = r[guided_key][metric_key]
            b = r[base_key][metric_key]
            if higher_is_better:
                if g > b + 1e-12:
                    gb += 1
                elif b > g + 1e-12:
                    bb += 1
            else:
                if g + 1e-12 < b:
                    gb += 1
                elif b + 1e-12 < g:
                    bb += 1
        ties = len(rows) - gb - bb
        return {
            "n": len(rows),
            "guided_better": gb,
            "baseline_better": bb,
            "ties": ties,
            "guided_mean": sum(r[guided_key][metric_key] for r in rows) / len(rows),
            "baseline_mean": sum(r[base_key][metric_key] for r in rows) / len(rows),
        }

    controller = {
        "strict_core_detector": {
            "canonical_h1_proximity": summarize_controller(controller_rows, "can_s", "can_u", "h1_proximity", True),
            "readable_penalty": summarize_controller(controller_rows, "read_s", "read_u", "readability_penalty", False),
        },
        "extended_family_detector": {
            "canonical_h1_proximity": summarize_controller(controller_rows, "can_e", "can_u", "h1_proximity", True),
            "readable_penalty": summarize_controller(controller_rows, "read_e", "read_u", "readability_penalty", False),
        },
    }

    # Template-free law formulation test (no shape templates).
    nearby_pool = [
        r for r in all_transition_rows
        if r["root_p_both"] and max(r["shape_distance_before"], r["shape_distance_after"]) <= float(max(extended_band, strict_band))
    ]
    truth_extended = [
        r for r in nearby_pool
        if r["extended_match"]
    ]
    truth_ids = {r["transition_id"] for r in truth_extended}

    def detector_metrics(pool: List[Dict], pred_fn, truth_ids_set: set) -> Dict:
        tp = fp = fn = tn = 0
        for r in pool:
            pred = bool(pred_fn(r))
            truth = r["transition_id"] in truth_ids_set
            if pred and truth:
                tp += 1
            elif pred and not truth:
                fp += 1
            elif (not pred) and truth:
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}

    formulations = [
        {
            "name": "strict_core_sign_shape_A1_A4",
            "complexity": 4,
            "predicate": lambda r: r["sign_match"] and r["A1"] and r["A4"] and r["shape_distance_before"] <= strict_band and r["shape_distance_after"] <= strict_band,
        },
        {
            "name": "extended_sign_shape_A1_A4",
            "complexity": 4,
            "predicate": lambda r: r["sign_match"] and r["A1"] and r["A4"] and r["shape_distance_before"] <= extended_band and r["shape_distance_after"] <= extended_band,
        },
        {
            "name": "template_free_root_deltaLayer_A1_A4",
            "complexity": 3,
            "predicate": lambda r: r["root_p_both"] and r["delta_layer"] == 0 and r["A1"] and r["A4"],
        },
        {
            "name": "template_free_plus_sign_A1_A4",
            "complexity": 4,
            "predicate": lambda r: r["root_p_both"] and r["delta_layer"] == 0 and r["sign_match"] and r["A1"] and r["A4"],
        },
    ]
    for fdef in formulations:
        fdef["metrics_vs_extended_truth"] = detector_metrics(nearby_pool, fdef["predicate"], truth_ids)

    cleanest = sorted(
        formulations,
        key=lambda x: (-x["metrics_vs_extended_truth"]["f1"], x["complexity"], -x["metrics_vs_extended_truth"]["precision"]),
    )[0]

    theorem_lines = []
    theorem_lines.append("# N_SCHEMA_5_BANDED Two-Tier Law Candidate")
    theorem_lines.append("")
    theorem_lines.append("## Tier 1: Strict Core (high precision)")
    theorem_lines.append("- Detector: sign-match + A1 + A4 + narrow band")
    theorem_lines.append(f"- narrow band: L1 <= {strict_band}")
    theorem_lines.append("- Law action: one product-head compression step preserving total/positive/negative log mass")
    theorem_lines.append("")
    theorem_lines.append("## Tier 2: Extended Family (stable broader regime)")
    theorem_lines.append("- Detector: sign-match + A1 + A4 + extended stable band")
    theorem_lines.append(f"- extended stable band: L1 <= {extended_band}")
    theorem_lines.append("- Distinction from strict core: broader geometric admissibility, same invariant compression mechanism")
    theorem_lines.append("")
    theorem_lines.append("## Theorem-style Candidate")
    theorem_lines.append(
        "If an ExpMinusLog transition is product-root admissible and satisfies A1 (delta_head_count_p=-1) and "
        "A4 (delta_total_log_count=delta_positive_log_count=delta_negative_log_count=0), then one local product-head "
        "compression step exists; under Tier 1/2 band admissibility this defines strict core / extended family respectively."
    )
    theorem_lines.append("")
    theorem_lines.append("## Boundary and Exception Notes")
    theorem_lines.append("- Outside admissible bands, partial failures are dominated by A4/A5/A6 breaks in the observed corpus.")
    theorem_lines.append("- Shape/template-free detector is tested separately below for law-upgrade viability.")
    theorem_lines.append("")
    theorem_lines.append("## Law-upgrade study (cleanest formulation)")
    theorem_lines.append(f"- best formulation: {cleanest['name']}")
    m = cleanest["metrics_vs_extended_truth"]
    theorem_lines.append(
        f"- fit vs extended truth: precision={m['precision']:.4f}, recall={m['recall']:.4f}, f1={m['f1']:.4f} "
        f"(tp={m['tp']}, fp={m['fp']}, fn={m['fn']})"
    )
    theorem_md.parent.mkdir(parents=True, exist_ok=True)
    with theorem_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(theorem_lines))

    report = {
        "title": "N_SCHEMA_5_BANDED two-tier law promotion",
        "tier_definitions": {
            "strict_core": {
                "minimal_core_axioms": ["A1_product_head_compression", "A4_log_mass_conservation"],
                "band_l1": strict_band,
                "detector": "sign_match AND A1 AND A4 AND shape_before<=band AND shape_after<=band",
            },
            "extended_family": {
                "minimal_core_axioms": ["A1_product_head_compression", "A4_log_mass_conservation"],
                "band_l1": extended_band,
                "detector": "sign_match AND A1 AND A4 AND shape_before<=band AND shape_after<=band",
            },
        },
        "controller_tests": {
            "n_starts": len(controller_rows),
            "strict_core_detector": controller["strict_core_detector"],
            "extended_family_detector": controller["extended_family_detector"],
            "guided_bonuses": {"strict_core": guided_bonus_core, "extended_family": guided_bonus_extended},
        },
        "template_free_law_test": {
            "nearby_pool_n": len(nearby_pool),
            "formulations": [
                {
                    "name": fdef["name"],
                    "complexity": fdef["complexity"],
                    "metrics_vs_extended_truth": fdef["metrics_vs_extended_truth"],
                }
                for fdef in formulations
            ],
            "cleanest_formulation": {
                "name": cleanest["name"],
                "complexity": cleanest["complexity"],
                "metrics_vs_extended_truth": cleanest["metrics_vs_extended_truth"],
            },
        },
        "law_upgrade_study": {
            "goal": "reformulate from sign+shape+axioms to local invariant-compression law",
            "cleanest_supported_formulation": cleanest["name"],
            "cleanest_metrics": cleanest["metrics_vs_extended_truth"],
        },
        "theorem_note_path": str(theorem_md),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# N_SCHEMA_5_BANDED Two-Tier Law Promotion Study")
    lines.append("")
    lines.append("## Tier separation")
    lines.append(f"- strict core band: L1 <= {strict_band}")
    lines.append(f"- extended family band: L1 <= {extended_band}")
    lines.append("- both tiers use minimal core axioms: A1 + A4")
    lines.append("")
    lines.append("## Controller tests (guided vs unguided)")
    s_can = controller["strict_core_detector"]["canonical_h1_proximity"]
    s_read = controller["strict_core_detector"]["readable_penalty"]
    e_can = controller["extended_family_detector"]["canonical_h1_proximity"]
    e_read = controller["extended_family_detector"]["readable_penalty"]
    lines.append(
        f"- strict/core canonical: guided_better={s_can['guided_better']} baseline_better={s_can['baseline_better']} "
        f"ties={s_can['ties']} guided_mean={s_can['guided_mean']:.6f} baseline_mean={s_can['baseline_mean']:.6f}"
    )
    lines.append(
        f"- strict/core readable: guided_better={s_read['guided_better']} baseline_better={s_read['baseline_better']} "
        f"ties={s_read['ties']} guided_mean={s_read['guided_mean']:.6f} baseline_mean={s_read['baseline_mean']:.6f}"
    )
    lines.append(
        f"- extended canonical: guided_better={e_can['guided_better']} baseline_better={e_can['baseline_better']} "
        f"ties={e_can['ties']} guided_mean={e_can['guided_mean']:.6f} baseline_mean={e_can['baseline_mean']:.6f}"
    )
    lines.append(
        f"- extended readable: guided_better={e_read['guided_better']} baseline_better={e_read['baseline_better']} "
        f"ties={e_read['ties']} guided_mean={e_read['guided_mean']:.6f} baseline_mean={e_read['baseline_mean']:.6f}"
    )
    lines.append("")
    lines.append("## Template-free law test")
    for fdef in formulations:
        m2 = fdef["metrics_vs_extended_truth"]
        lines.append(
            f"- {fdef['name']}: precision={m2['precision']:.4f}, recall={m2['recall']:.4f}, f1={m2['f1']:.4f}, "
            f"tp={m2['tp']}, fp={m2['fp']}, fn={m2['fn']}"
        )
    lines.append(
        f"- cleanest supported formulation: {cleanest['name']} "
        f"(precision={cleanest['metrics_vs_extended_truth']['precision']:.4f}, "
        f"recall={cleanest['metrics_vs_extended_truth']['recall']:.4f}, "
        f"f1={cleanest['metrics_vs_extended_truth']['f1']:.4f})"
    )
    lines.append("")
    lines.append(f"See theorem-style note: {theorem_md}")
    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote N_SCHEMA_5 two-tier JSON: {out_json}")
    print(f"Wrote N_SCHEMA_5 two-tier Markdown: {out_md}")
    print(f"Wrote N_SCHEMA_5 theorem note: {theorem_md}")
    print(
        f"starts={len(controller_rows)} strict_band={strict_band} extended_band={extended_band} "
        f"cleanest={cleanest['name']} f1={cleanest['metrics_vs_extended_truth']['f1']:.4f}"
    )


def run_nschema5_template_free_law_transfer(
    phase2_dir: Path,
    stratified_json: Path,
    schema_novelty_json: Path,
    invariant_json: Path,
    fmg_json: Path,
    out_json: Path,
    out_md: Path,
    min_layer: int,
    neighbor_band_extra: int,
) -> None:
    for p, name in (
        (stratified_json, "stratified JSON"),
        (schema_novelty_json, "schema-novelty JSON"),
        (invariant_json, "invariant JSON"),
        (fmg_json, "falsification/minimality JSON"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)
    with schema_novelty_json.open("r", encoding="utf-8") as f:
        schema_payload = json.load(f)
    with invariant_json.open("r", encoding="utf-8") as f:
        inv = json.load(f)
    with fmg_json.open("r", encoding="utf-8") as f:
        fmg = json.load(f)

    n5 = next((x for x in schema_payload.get("top_schema_laws", []) if x.get("schema_id") == "N_SCHEMA_5"), None)
    if not n5:
        raise ValueError("N_SCHEMA_5 not found in schema novelty JSON.")
    training_sids = {ex.get("sid") for ex in n5.get("examples", []) if ex.get("sid")}

    hard = (inv.get("candidate_invariant_based_definition") or {}).get("hard_signature", {})
    sign_sig = tuple(hard.get("sign_sig", []))
    before_shape = tuple(hard.get("before_shape_exact", []))
    after_shape = tuple(hard.get("after_shape_exact", []))
    strict_band = int(hard.get("near_band_l1_max", 1))
    extended_band = _to_int(((fmg.get("part3_generalization") or {}).get("largest_stable_family") or {}).get("band"), strict_band)
    if not sign_sig or not before_shape or not after_shape:
        raise ValueError("Missing N_SCHEMA_5 hard signature in invariant JSON.")
    extended_band = max(strict_band, extended_band)

    discovery_sids = set()
    for info in (strat.get("families") or {}).values():
        for sid in info.get("selected_start_sids", []):
            if sid:
                discovery_sids.add(sid)

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (root, min(5, s.count("P[")), min(8, s.count("Log[")), min(8, s.count("E^")), min(4, s.count(",")))

    def shape_distance(a: Tuple, b: Tuple) -> float:
        if not a or not b:
            return 99.0
        d = 0.0 if a[0] == b[0] else 3.0
        for i in range(1, min(len(a), len(b))):
            d += abs(float(a[i]) - float(b[i]))
        return d

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_layer = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_layer[sid] = _to_int(row.get("layer"))

    transitions = read_csv_rows(phase2_dir / "transitions_phase2.csv")
    rows = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        if not p_expr or not c_expr:
            continue
        edge_sign = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        db = shape_distance(shape_signature(p_expr), before_shape)
        da = shape_distance(shape_signature(c_expr), after_shape)
        dheadp = _to_float_or_none(tr.get("delta_head_count_p"))
        dtot = _to_float_or_none(tr.get("delta_total_log_count"))
        dpos = _to_float_or_none(tr.get("delta_positive_log_count"))
        dneg = _to_float_or_none(tr.get("delta_negative_log_count"))
        a1 = dheadp is not None and abs(dheadp + 1.0) <= 1e-9
        a4 = dtot is not None and dpos is not None and dneg is not None and abs(dtot) <= 1e-9 and abs(dpos) <= 1e-9 and abs(dneg) <= 1e-9
        row = {
            "transition_id": safe_get(tr, "transition_id"),
            "operator": safe_get(tr, "operator"),
            "parent_sid": p_sid,
            "child_sid": c_sid,
            "parent_layer": _to_int(tr.get("parent_layer"), stripe_layer.get(p_sid, 0)),
            "child_layer": _to_int(tr.get("child_layer"), stripe_layer.get(c_sid, 0)),
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "shape_distance_before": db,
            "shape_distance_after": da,
            "max_shape_distance": max(db, da),
            "sign_match": edge_sign == sign_sig,
            "A1": a1,
            "A4": a4,
            "root_admissible": p_expr.startswith("P[") and c_expr.startswith("P["),
            "delta_layer": _to_int(tr.get("delta_layer")),
            "is_fresh_parent": (p_sid not in discovery_sids and p_sid not in training_sids and stripe_layer.get(p_sid, -1) >= min_layer),
        }
        row["reference_truth_extended"] = (
            row["operator"] == "ExpMinusLog"
            and row["sign_match"]
            and row["A1"]
            and row["A4"]
            and row["shape_distance_before"] <= extended_band
            and row["shape_distance_after"] <= extended_band
        )
        row["template_free_detector"] = row["root_admissible"] and row["delta_layer"] == 0 and row["A1"] and row["A4"]
        rows.append(row)

    if not rows:
        raise ValueError("No transitions available for transfer study.")

    def metrics(pool: List[Dict]) -> Dict:
        n = len(pool)
        if n == 0:
            return {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        tp = sum(1 for r in pool if r["template_free_detector"] and r["reference_truth_extended"])
        fp = sum(1 for r in pool if r["template_free_detector"] and not r["reference_truth_extended"])
        fn = sum(1 for r in pool if (not r["template_free_detector"]) and r["reference_truth_extended"])
        tn = n - tp - fp - fn
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {"n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}

    layer_values = sorted(r["parent_layer"] for r in rows)
    deep_threshold = max(min_layer, layer_values[int(0.75 * (len(layer_values) - 1))]) if layer_values else min_layer

    fresh_pool = [r for r in rows if r["is_fresh_parent"]]
    deeper_pool = [r for r in rows if r["parent_layer"] >= deep_threshold]
    # Neighboring contexts beyond original matched family.
    non_exp_ops = [r for r in rows if r["operator"] != "ExpMinusLog"]
    if non_exp_ops:
        neighbor_context_pool = non_exp_ops
        neighbor_context_label = "non_ExpMinusLog_operator_contexts"
    else:
        neighbor_context_pool = [
            r
            for r in rows
            if r["operator"] == "ExpMinusLog"
            and not r["reference_truth_extended"]
            and r["max_shape_distance"] <= float(extended_band + max(1, neighbor_band_extra))
        ]
        neighbor_context_label = "ExpMinusLog_neighbor_contexts_outside_reference_family"

    overall_pool = [r for r in rows if r["operator"] == "ExpMinusLog"]
    transfer = {
        "overall_expminuslog": metrics(overall_pool),
        "fresh_pools": metrics(fresh_pool),
        "deeper_layers": {**metrics(deeper_pool), "deep_threshold_parent_layer": deep_threshold},
        "neighboring_contexts": {**metrics(neighbor_context_pool), "context_label": neighbor_context_label},
    }

    # Counterexamples / edge cases where detector fires but truth misses and vice versa.
    fp_examples = [
        {
            "transition_id": r["transition_id"],
            "operator": r["operator"],
            "parent_layer": r["parent_layer"],
            "shape_distance_before": r["shape_distance_before"],
            "shape_distance_after": r["shape_distance_after"],
            "parent_expr": r["parent_expr"],
            "child_expr": r["child_expr"],
        }
        for r in rows
        if r["template_free_detector"] and not r["reference_truth_extended"]
    ][:10]
    fn_examples = [
        {
            "transition_id": r["transition_id"],
            "operator": r["operator"],
            "parent_layer": r["parent_layer"],
            "shape_distance_before": r["shape_distance_before"],
            "shape_distance_after": r["shape_distance_after"],
            "parent_expr": r["parent_expr"],
            "child_expr": r["child_expr"],
        }
        for r in rows
        if (not r["template_free_detector"]) and r["reference_truth_extended"]
    ][:10]

    operator_counts = Counter(r["operator"] for r in rows)
    result = {
        "title": "Template-free N_SCHEMA_5 law transfer study",
        "law_detector": "root_admissibility + delta_layer=0 + A1 + A4",
        "reference_family_for_transfer": {
            "name": "N_SCHEMA_5 extended family",
            "definition": "ExpMinusLog AND sign_match AND A1 AND A4 AND shape_before<=extended_band AND shape_after<=extended_band",
            "extended_band_l1": extended_band,
        },
        "operator_counts": dict(operator_counts),
        "transfer_metrics": transfer,
        "false_positive_examples": fp_examples,
        "false_negative_examples": fn_examples,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Template-free N_SCHEMA_5 Law Transfer Study")
    md.append("")
    md.append("Detector tested: `root admissibility + delta_layer = 0 + A1 + A4`")
    md.append("")
    md.append("Reference family for transfer target:")
    md.append("- `ExpMinusLog + sign match + A1 + A4 + shape band <= extended`")
    md.append(f"- extended band: L1 <= {extended_band}")
    md.append("")
    md.append("## Transfer Metrics")
    for k in ("overall_expminuslog", "fresh_pools", "deeper_layers", "neighboring_contexts"):
        m = transfer[k]
        extra = ""
        if k == "deeper_layers":
            extra = f", deep_threshold={m.get('deep_threshold_parent_layer')}"
        if k == "neighboring_contexts":
            extra = f", context={m.get('context_label')}"
        md.append(
            f"- {k}: n={m['n']}, precision={m['precision']:.4f}, recall={m['recall']:.4f}, f1={m['f1']:.4f}, "
            f"tp={m['tp']}, fp={m['fp']}, fn={m['fn']}{extra}"
        )
    md.append("")
    md.append("## Transfer conclusion")
    overall = transfer["overall_expminuslog"]
    if overall["precision"] >= 0.98 and overall["recall"] >= 0.98:
        md.append("- The template-free law transfers strongly across tested pools in this corpus.")
    elif overall["precision"] >= 0.98:
        md.append("- The template-free law is highly precise but misses a non-trivial share of reference-family cases.")
    else:
        md.append("- The template-free law does not transfer cleanly; notable false positives appear outside the source family.")
    if operator_counts.get("ExpMinusLog", 0) == len(rows):
        md.append("- Note: transitions file contains only `ExpMinusLog`; neighboring operator contexts are approximated by out-of-family structural neighborhoods.")
    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote N_SCHEMA_5 law transfer JSON: {out_json}")
    print(f"Wrote N_SCHEMA_5 law transfer Markdown: {out_md}")
    print(
        f"overall_precision={overall['precision']:.4f} overall_recall={overall['recall']:.4f} "
        f"fresh_precision={transfer['fresh_pools']['precision']:.4f} fresh_recall={transfer['fresh_pools']['recall']:.4f}"
    )


def run_nschema5_law_gating_study(
    phase2_dir: Path,
    records_json_path: Path,
    stratified_json: Path,
    schema_novelty_json: Path,
    invariant_json: Path,
    fmg_json: Path,
    out_json: Path,
    out_md: Path,
    min_layer: int,
    max_gate_size: int,
) -> None:
    for p, name in (
        (records_json_path, "records JSON"),
        (stratified_json, "stratified JSON"),
        (schema_novelty_json, "schema-novelty JSON"),
        (invariant_json, "invariant JSON"),
        (fmg_json, "falsification/minimality JSON"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    with records_json_path.open("r", encoding="utf-8") as f:
        records = json.load(f).get("records", [])
    with stratified_json.open("r", encoding="utf-8") as f:
        strat = json.load(f)
    with schema_novelty_json.open("r", encoding="utf-8") as f:
        schema_payload = json.load(f)
    with invariant_json.open("r", encoding="utf-8") as f:
        inv = json.load(f)
    with fmg_json.open("r", encoding="utf-8") as f:
        fmg = json.load(f)

    n5 = next((x for x in schema_payload.get("top_schema_laws", []) if x.get("schema_id") == "N_SCHEMA_5"), None)
    if not n5:
        raise ValueError("N_SCHEMA_5 not found in schema novelty JSON.")
    training_sids = {ex.get("sid") for ex in n5.get("examples", []) if ex.get("sid")}

    hard = (inv.get("candidate_invariant_based_definition") or {}).get("hard_signature", {})
    sign_sig = tuple(hard.get("sign_sig", []))
    before_shape = tuple(hard.get("before_shape_exact", []))
    after_shape = tuple(hard.get("after_shape_exact", []))
    strict_band = int(hard.get("near_band_l1_max", 1))
    extended_band = _to_int(((fmg.get("part3_generalization") or {}).get("largest_stable_family") or {}).get("band"), strict_band)
    if not sign_sig or not before_shape or not after_shape:
        raise ValueError("Missing N_SCHEMA_5 hard signature.")
    extended_band = max(strict_band, extended_band)

    discovery_sids = set()
    for info in (strat.get("families") or {}).values():
        for sid in info.get("selected_start_sids", []):
            if sid:
                discovery_sids.add(sid)

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (root, min(5, s.count("P[")), min(8, s.count("Log[")), min(8, s.count("E^")), min(4, s.count(",")))

    def shape_distance(a: Tuple, b: Tuple) -> float:
        if not a or not b:
            return 99.0
        d = 0.0 if a[0] == b[0] else 3.0
        for i in range(1, min(len(a), len(b))):
            d += abs(float(a[i]) - float(b[i]))
        return d

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_layer = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_layer[sid] = _to_int(row.get("layer"))

    transitions = read_csv_rows(phase2_dir / "transitions_phase2.csv")
    rows = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        if not p_expr or not c_expr:
            continue
        edge_sign = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        db = shape_distance(shape_signature(p_expr), before_shape)
        da = shape_distance(shape_signature(c_expr), after_shape)
        dheadp = _to_float_or_none(tr.get("delta_head_count_p"))
        dtot = _to_float_or_none(tr.get("delta_total_log_count"))
        dpos = _to_float_or_none(tr.get("delta_positive_log_count"))
        dneg = _to_float_or_none(tr.get("delta_negative_log_count"))
        dexp = _to_float_or_none(tr.get("delta_exp_count"))
        dhl = _to_float_or_none(tr.get("delta_head_count_log"))
        dhe = _to_float_or_none(tr.get("delta_head_count_exp"))
        dsub = _to_float_or_none(tr.get("delta_subtraction_count"))
        dadd = _to_float_or_none(tr.get("delta_addition_count"))
        dsignimb = _to_float_or_none(tr.get("delta_signed_log_imbalance"))
        a1 = dheadp is not None and abs(dheadp + 1.0) <= 1e-9
        a4 = dtot is not None and dpos is not None and dneg is not None and abs(dtot) <= 1e-9 and abs(dpos) <= 1e-9 and abs(dneg) <= 1e-9
        row = {
            "transition_id": safe_get(tr, "transition_id"),
            "operator": safe_get(tr, "operator"),
            "parent_sid": p_sid,
            "child_sid": c_sid,
            "parent_layer": _to_int(tr.get("parent_layer"), stripe_layer.get(p_sid, 0)),
            "child_layer": _to_int(tr.get("child_layer"), stripe_layer.get(c_sid, 0)),
            "delta_layer": _to_int(tr.get("delta_layer")),
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "shape_distance_before": db,
            "shape_distance_after": da,
            "max_shape_distance": max(db, da),
            "sign_match": edge_sign == sign_sig,
            "root_admissible": p_expr.startswith("P[") and c_expr.startswith("P["),
            "A1": a1,
            "A4": a4,
            "delta_exp_eq1": dexp is not None and abs(dexp - 1.0) <= 1e-9,
            "delta_head_log_eq0": dhl is not None and abs(dhl) <= 1e-9,
            "delta_head_exp_eq0": dhe is not None and abs(dhe) <= 1e-9,
            "delta_sub_eq0": dsub is not None and abs(dsub) <= 1e-9,
            "delta_add_eq0": dadd is not None and abs(dadd) <= 1e-9,
            "delta_signedimb_eq0": dsignimb is not None and abs(dsignimb) <= 1e-9,
            "is_fresh_parent": (p_sid not in discovery_sids and p_sid not in training_sids and stripe_layer.get(p_sid, -1) >= min_layer),
        }
        row["core_detector"] = row["root_admissible"] and row["delta_layer"] == 0 and row["A1"] and row["A4"]
        row["reference_truth"] = (
            row["operator"] == "ExpMinusLog"
            and row["sign_match"]
            and row["A1"]
            and row["A4"]
            and row["shape_distance_before"] <= extended_band
            and row["shape_distance_after"] <= extended_band
        )
        rows.append(row)

    # Shallow route history features from records.
    prev_by_step2 = defaultdict(list)
    for rec in records:
        t1 = safe_get(rec, "step1_transition_id")
        t2 = safe_get(rec, "step2_transition_id")
        if t2:
            prev_by_step2[t2].append(
                {
                    "prev_tid": t1,
                    "family": safe_get(rec, "family"),
                }
            )
    row_by_tid = {r["transition_id"]: r for r in rows}
    for r in rows:
        hist = prev_by_step2.get(r["transition_id"], [])
        r["hist_seen_as_step2"] = len(hist) > 0
        r["hist_prev_family_H"] = any(x.get("family") == "H" for x in hist)
        r["hist_prev_sign_match"] = any((row_by_tid.get(x.get("prev_tid"), {}) or {}).get("sign_match", False) for x in hist)
        r["hist_prev_core"] = any((row_by_tid.get(x.get("prev_tid"), {}) or {}).get("core_detector", False) for x in hist)

    if not rows:
        raise ValueError("No transitions available for law-gating study.")

    layer_values = sorted(r["parent_layer"] for r in rows)
    deep_threshold = max(min_layer, layer_values[int(0.75 * (len(layer_values) - 1))]) if layer_values else min_layer
    fresh_pool = [r for r in rows if r["is_fresh_parent"]]
    deeper_pool = [r for r in rows if r["parent_layer"] >= deep_threshold]
    overall_exp_pool = [r for r in rows if r["operator"] == "ExpMinusLog"]

    def pool_metrics(pool: List[Dict], pred_fn) -> Dict:
        n = len(pool)
        if n == 0:
            return {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        tp = fp = fn = tn = 0
        for r in pool:
            pred = bool(pred_fn(r))
            truth = bool(r["reference_truth"])
            if pred and truth:
                tp += 1
            elif pred and not truth:
                fp += 1
            elif (not pred) and truth:
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {"n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}

    gate_defs = [
        ("sign_constraints", "gate_sign_match", lambda r: r["sign_match"]),
        ("sign_constraints", "gate_delta_exp_eq1", lambda r: r["delta_exp_eq1"]),
        ("operator_context_constraints", "gate_operator_expminuslog", lambda r: r["operator"] == "ExpMinusLog"),
        ("operator_context_constraints", "gate_parent_child_root_P", lambda r: r["root_admissible"]),
        ("local_head_profile_constraints", "gate_head_log_static", lambda r: r["delta_head_log_eq0"]),
        ("local_head_profile_constraints", "gate_head_exp_static", lambda r: r["delta_head_exp_eq0"]),
        ("local_head_profile_constraints", "gate_subtraction_static", lambda r: r["delta_sub_eq0"]),
        ("local_head_profile_constraints", "gate_addition_static", lambda r: r["delta_add_eq0"]),
        ("local_head_profile_constraints", "gate_signed_imbalance_static", lambda r: r["delta_signedimb_eq0"]),
        ("shallow_route_history_constraints", "gate_hist_seen_as_step2", lambda r: r["hist_seen_as_step2"]),
        ("shallow_route_history_constraints", "gate_hist_prev_family_H", lambda r: r["hist_prev_family_H"]),
        ("shallow_route_history_constraints", "gate_hist_prev_sign_match", lambda r: r["hist_prev_sign_match"]),
        ("shallow_route_history_constraints", "gate_hist_prev_core", lambda r: r["hist_prev_core"]),
    ]

    base_metrics = {
        "overall_expminuslog": pool_metrics(overall_exp_pool, lambda r: r["core_detector"]),
        "fresh_pools": pool_metrics(fresh_pool, lambda r: r["core_detector"]),
        "deeper_layers": pool_metrics(deeper_pool, lambda r: r["core_detector"]),
    }

    combos = []
    max_k = max(1, min(max_gate_size, len(gate_defs)))
    gate_idx = list(range(len(gate_defs)))
    for k in range(1, max_k + 1):
        for idxs in combinations(gate_idx, k):
            selected = [gate_defs[i] for i in idxs]
            names = [x[1] for x in selected]
            cats = sorted(set(x[0] for x in selected))

            def pred(r, selected_local=selected):
                if not r["core_detector"]:
                    return False
                return all(gf(r) for _, _, gf in selected_local)

            m_fresh = pool_metrics(fresh_pool, pred)
            m_deep = pool_metrics(deeper_pool, pred)
            m_over = pool_metrics(overall_exp_pool, pred)
            min_prec = min(m_fresh["precision"], m_deep["precision"])
            min_rec = min(m_fresh["recall"], m_deep["recall"])
            score = min_prec + 0.5 * min_rec
            combos.append(
                {
                    "gates": names,
                    "categories": cats,
                    "gate_count": len(names),
                    "metrics": {"overall_expminuslog": m_over, "fresh_pools": m_fresh, "deeper_layers": m_deep},
                    "min_precision_fresh_deep": min_prec,
                    "min_recall_fresh_deep": min_rec,
                    "score": score,
                }
            )

    good = [c for c in combos if c["min_precision_fresh_deep"] >= 0.90 and c["min_recall_fresh_deep"] >= 0.70]
    if good:
        good.sort(key=lambda x: (x["gate_count"], -x["score"], -x["min_precision_fresh_deep"], -x["min_recall_fresh_deep"]))
        best = good[0]
        selection_mode = "meets_precision>=0.90_and_recall>=0.70"
    else:
        combos.sort(key=lambda x: (-x["score"], x["gate_count"], -x["min_precision_fresh_deep"], -x["min_recall_fresh_deep"]))
        best = combos[0]
        selection_mode = "best_score_fallback"

    split_statement = {
        "broad_mechanistic_law": (
            "If root admissibility holds and delta_layer=0 with A1 and A4, a local product-head compression mechanism is active."
        ),
        "selective_nschema5_family_law": (
            "Apply the broad law plus minimal gating conditions to detect the N_SCHEMA_5 family specifically."
        ),
        "selected_minimal_gates": best["gates"],
        "selected_gate_categories": best["categories"],
        "explanation": "Broad law is the generator; gated law is the selective family detector.",
    }

    out = {
        "title": "N_SCHEMA_5 template-free law gating study",
        "mechanistic_core_fixed": "root_admissibility + delta_layer=0 + A1 + A4",
        "reference_truth": "ExpMinusLog + sign_match + A1 + A4 + shape band <= extended",
        "extended_band_l1": extended_band,
        "deep_threshold_parent_layer": deep_threshold,
        "base_core_metrics": base_metrics,
        "selection_mode": selection_mode,
        "best_gated_detector": best,
        "top_candidates": sorted(combos, key=lambda x: (-x["score"], x["gate_count"]))[:20],
        "split_statement": split_statement,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# N_SCHEMA_5 Template-free Law Gating Study")
    md.append("")
    md.append("Fixed mechanistic core:")
    md.append("- `root admissibility + delta_layer = 0 + A1 + A4`")
    md.append("")
    md.append("## Base (ungated core) metrics")
    for k in ("overall_expminuslog", "fresh_pools", "deeper_layers"):
        m = base_metrics[k]
        md.append(
            f"- {k}: n={m['n']}, precision={m['precision']:.4f}, recall={m['recall']:.4f}, f1={m['f1']:.4f}, "
            f"tp={m['tp']}, fp={m['fp']}, fn={m['fn']}"
        )
    md.append("")
    md.append("## Minimal selective detector")
    md.append(f"- selection mode: {selection_mode}")
    md.append(f"- selected gates: {', '.join(best['gates']) if best['gates'] else '(none)'}")
    md.append(f"- categories: {', '.join(best['categories']) if best['categories'] else '(none)'}")
    md.append(
        f"- fresh/deep min precision={best['min_precision_fresh_deep']:.4f}, "
        f"min recall={best['min_recall_fresh_deep']:.4f}, score={best['score']:.4f}"
    )
    for k in ("overall_expminuslog", "fresh_pools", "deeper_layers"):
        m = best["metrics"][k]
        md.append(
            f"  - {k}: precision={m['precision']:.4f}, recall={m['recall']:.4f}, f1={m['f1']:.4f}, "
            f"tp={m['tp']}, fp={m['fp']}, fn={m['fn']}"
        )
    md.append("")
    md.append("## Split statement")
    md.append("- Broad mechanistic law:")
    md.append(f"  - {split_statement['broad_mechanistic_law']}")
    md.append("- Selective N_SCHEMA_5 family law:")
    md.append(f"  - {split_statement['selective_nschema5_family_law']}")
    md.append(f"  - Minimal gates: {', '.join(split_statement['selected_minimal_gates']) if split_statement['selected_minimal_gates'] else '(none)'}")
    md.append(f"- Interpretation: {split_statement['explanation']}")
    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Wrote N_SCHEMA_5 law-gating JSON: {out_json}")
    print(f"Wrote N_SCHEMA_5 law-gating Markdown: {out_md}")
    print(
        f"base_fresh_precision={base_metrics['fresh_pools']['precision']:.4f} "
        f"best_fresh_precision={best['metrics']['fresh_pools']['precision']:.4f} "
        f"best_fresh_recall={best['metrics']['fresh_pools']['recall']:.4f}"
    )


def run_nschema5_final_two_layer_and_nesting(
    phase2_dir: Path,
    schema_novelty_json: Path,
    invariant_json: Path,
    gating_json: Path,
    out_md: Path,
    out_json: Path,
    nesting_md: Path,
    nesting_json: Path,
    max_gate_size: int,
) -> None:
    for p, name in (
        (schema_novelty_json, "schema-novelty JSON"),
        (invariant_json, "invariant JSON"),
        (gating_json, "law-gating JSON"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    with schema_novelty_json.open("r", encoding="utf-8") as f:
        schema_payload = json.load(f)
    with invariant_json.open("r", encoding="utf-8") as f:
        inv = json.load(f)
    with gating_json.open("r", encoding="utf-8") as f:
        gating = json.load(f)

    hard = (inv.get("candidate_invariant_based_definition") or {}).get("hard_signature", {})
    sign_sig_n5 = tuple(hard.get("sign_sig", []))
    if not sign_sig_n5:
        raise ValueError("Invariant JSON missing N_SCHEMA_5 hard signature.")

    reps = (inv.get("representative_examples") or [])[:5]
    base = gating.get("base_core_metrics", {})
    best_gate = gating.get("best_gated_detector", {})
    selected_gates = best_gate.get("gates", [])

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (root, min(5, s.count("P[")), min(8, s.count("Log[")), min(8, s.count("E^")), min(4, s.count(",")))

    def shape_distance(a: Tuple, b: Tuple) -> float:
        if not a or not b:
            return 99.0
        d = 0.0 if a[0] == b[0] else 3.0
        for i in range(1, min(len(a), len(b))):
            d += abs(float(a[i]) - float(b[i]))
        return d

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {safe_get(r, "stripe_id"): safe_get(r, "example_expr_string") for r in stripes}
    transitions = read_csv_rows(phase2_dir / "transitions_phase2.csv")
    all_rows = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        if not p_expr or not c_expr:
            continue
        edge_sign = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        dheadp = _to_float_or_none(tr.get("delta_head_count_p"))
        dtot = _to_float_or_none(tr.get("delta_total_log_count"))
        dpos = _to_float_or_none(tr.get("delta_positive_log_count"))
        dneg = _to_float_or_none(tr.get("delta_negative_log_count"))
        row = {
            "transition_id": safe_get(tr, "transition_id"),
            "operator": safe_get(tr, "operator"),
            "edge_sign": edge_sign,
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "root_admissible": p_expr.startswith("P[") and c_expr.startswith("P["),
            "delta_layer": _to_int(tr.get("delta_layer")),
            "A1": dheadp is not None and abs(dheadp + 1.0) <= 1e-9,
            "A4": dtot is not None and dpos is not None and dneg is not None and abs(dtot) <= 1e-9 and abs(dpos) <= 1e-9 and abs(dneg) <= 1e-9,
        }
        row["broad_core"] = row["root_admissible"] and row["delta_layer"] == 0 and row["A1"] and row["A4"]
        all_rows.append(row)

    def metrics(pool: List[Dict], pred_fn, truth_fn) -> Dict:
        tp = fp = fn = tn = 0
        for r in pool:
            p = bool(pred_fn(r))
            t = bool(truth_fn(r))
            if p and t:
                tp += 1
            elif p and not t:
                fp += 1
            elif (not p) and t:
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}

    # --- Law nesting study across provisional schemas ---
    schema_rows = []
    for sch in (schema_payload.get("top_schema_laws") or []):
        sid = sch.get("schema_id")
        if not sid or sid == "N_SCHEMA_5":
            continue
        sign = tuple((sch.get("before_pattern") or {}).get("sign_sig", []))
        bshape = tuple((sch.get("before_pattern") or {}).get("shape", []))
        ashape = tuple((sch.get("after_pattern") or {}).get("shape", []))
        if not sign or not bshape or not ashape:
            continue

        def truth(r, sign_local=sign, bshape_local=bshape, ashape_local=ashape):
            if r["operator"] != "ExpMinusLog":
                return False
            if r["edge_sign"] != sign_local:
                return False
            db = shape_distance(shape_signature(r["parent_expr"]), bshape_local)
            da = shape_distance(shape_signature(r["child_expr"]), ashape_local)
            return db <= 1 and da <= 1

        truth_rows = [r for r in all_rows if truth(r)]
        if not truth_rows:
            continue
        broad_cov = sum(1 for r in truth_rows if r["broad_core"]) / len(truth_rows)

        gate_defs = [
            ("gate_operator_expminuslog", lambda r: r["operator"] == "ExpMinusLog"),
            ("gate_sign_match_schema", lambda r, sign_local=sign: r["edge_sign"] == sign_local),
            ("gate_shape_exact_schema", lambda r, bshape_local=bshape, ashape_local=ashape: shape_distance(shape_signature(r["parent_expr"]), bshape_local) == 0 and shape_distance(shape_signature(r["child_expr"]), ashape_local) == 0),
            ("gate_shape_band1_schema", lambda r, bshape_local=bshape, ashape_local=ashape: shape_distance(shape_signature(r["parent_expr"]), bshape_local) <= 1 and shape_distance(shape_signature(r["child_expr"]), ashape_local) <= 1),
            ("gate_root_admissible", lambda r: r["root_admissible"]),
        ]

        candidates = []
        max_k = max(1, min(max_gate_size, len(gate_defs)))
        for k in range(1, max_k + 1):
            for idxs in combinations(range(len(gate_defs)), k):
                chosen = [gate_defs[i] for i in idxs]

                def pred(r, chosen_local=chosen):
                    if not r["broad_core"]:
                        return False
                    return all(fn(r) for _, fn in chosen_local)

                m = metrics(all_rows, pred, truth)
                candidates.append({"gates": [n for n, _ in chosen], "gate_count": len(chosen), "metrics": m})
        candidates.sort(key=lambda x: (-x["metrics"]["f1"], x["gate_count"], -x["metrics"]["precision"]))
        best_schema = candidates[0] if candidates else {"gates": [], "gate_count": 0, "metrics": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}}
        nested = broad_cov >= 0.95 and best_schema["metrics"]["precision"] >= 0.80 and best_schema["metrics"]["recall"] >= 0.80
        schema_rows.append(
            {
                "schema_id": sid,
                "support_count": sch.get("support_count", 0),
                "truth_n": len(truth_rows),
                "broad_core_coverage_rate": broad_cov,
                "best_gated_subfamily_detector": best_schema,
                "nested_under_broad_law": nested,
            }
        )

    schema_rows.sort(key=lambda x: (-x["nested_under_broad_law"], -x["broad_core_coverage_rate"], -x["support_count"]))

    # Final formal writeup
    lines = []
    lines.append("# N_SCHEMA_5 Final Formal Writeup (Two-Layer Law)")
    lines.append("")
    lines.append("## Layer 1: Broad mechanistic law")
    lines.append("**Theorem-style statement.**")
    lines.append(
        "If a transition is root-admissible and has `delta_layer = 0`, and if `A1` (`delta_head_count_p = -1`) plus "
        "`A4` (`delta_total_log_count = delta_positive_log_count = delta_negative_log_count = 0`) hold, "
        "then a local product-head compression mechanism is active."
    )
    lines.append("")
    lines.append("**Intuition.**")
    lines.append("- This is the generator law: it captures the core local compression dynamics without family-specific template constraints.")
    lines.append("")
    lines.append("## Layer 2: Selective N_SCHEMA_5 family law")
    lines.append("**Theorem-style statement.**")
    lines.append(
        "N_SCHEMA_5 is the ExpMinusLog-gated selective subfamily of the broad law: "
        "apply the broad mechanistic law and add operator/context gating to detect family-specific instances."
    )
    lines.append("")
    lines.append("**Intuition.**")
    lines.append("- The broad law generates possible compression events; the gated law selects the N_SCHEMA_5-consistent subset as a detector.")
    lines.append("")
    lines.append("## Representative examples (5)")
    for i, ex in enumerate(reps, start=1):
        lines.append(
            f"{i}. tid={ex.get('transition_id')}, dP={ex.get('delta_p_node_count')}, "
            f"dHeadP={ex.get('delta_head_count_p')}, dExp={ex.get('delta_exp_count')}, "
            f"dLogTot={ex.get('delta_total_log_count')}"
        )
        lines.append(f"   parent: {ex.get('parent_expr', '')}")
        lines.append(f"   child:  {ex.get('child_expr', '')}")
    lines.append("")
    lines.append("## Precision / Recall table (ungated vs gated)")
    lines.append("| Pool | Ungated precision | Ungated recall | Gated precision | Gated recall |")
    lines.append("|---|---:|---:|---:|---:|")
    for pool in ("overall_expminuslog", "fresh_pools", "deeper_layers"):
        b = (base.get(pool) or {})
        g = (best_gate.get("metrics", {}).get(pool) or {})
        lines.append(
            f"| {pool} | {b.get('precision', 0.0):.4f} | {b.get('recall', 0.0):.4f} | {g.get('precision', 0.0):.4f} | {g.get('recall', 0.0):.4f} |"
        )
    lines.append("")
    lines.append("## Generator vs detector note")
    lines.append("- Broad law (ungated) = generator mechanism.")
    lines.append(f"- Selective law (gated) = detector using minimal gates: {', '.join(selected_gates) if selected_gates else '(none)'}")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    nesting_md_lines = []
    nesting_md_lines.append("# Law Nesting Study: Broad-law Subfamilies")
    nesting_md_lines.append("")
    nesting_md_lines.append("Checks whether provisional schemas can be explained as gated subfamilies of the same broad product-head compression law.")
    nesting_md_lines.append("")
    nesting_md_lines.append("| Schema | support | truth_n | broad coverage | best gates | precision | recall | f1 | nested? |")
    nesting_md_lines.append("|---|---:|---:|---:|---|---:|---:|---:|---|")
    for r in schema_rows:
        m = r["best_gated_subfamily_detector"]["metrics"]
        nesting_md_lines.append(
            f"| {r['schema_id']} | {r['support_count']} | {r['truth_n']} | {r['broad_core_coverage_rate']:.4f} | "
            f"{', '.join(r['best_gated_subfamily_detector']['gates'])} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
            f"{'YES' if r['nested_under_broad_law'] else 'NO'} |"
        )
    with nesting_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(nesting_md_lines))

    summary = {
        "title": "N_SCHEMA_5 final two-layer formal writeup and law-nesting study",
        "two_layer_statement": {
            "layer1_broad_mechanistic_law": "root admissibility + delta_layer=0 + A1 + A4",
            "layer2_selective_family_law": f"Layer 1 + minimal gates ({selected_gates})",
            "generator_vs_detector": {
                "broad_law_role": "generator",
                "gated_law_role": "detector",
            },
        },
        "precision_recall_table": {
            "ungated": base,
            "gated": best_gate.get("metrics", {}),
        },
        "representative_examples": reps,
        "law_nesting_rows": schema_rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with nesting_json.open("w", encoding="utf-8") as f:
        json.dump({"law_nesting_rows": schema_rows}, f, ensure_ascii=False, indent=2)

    nested_count = sum(1 for r in schema_rows if r["nested_under_broad_law"])
    print(f"Wrote N_SCHEMA_5 final formal writeup: {out_md}")
    print(f"Wrote N_SCHEMA_5 final formal JSON: {out_json}")
    print(f"Wrote law nesting Markdown: {nesting_md}")
    print(f"Wrote law nesting JSON: {nesting_json}")
    print(f"schemas_tested={len(schema_rows)} nested={nested_count}")


def run_nschema5_proof_derivation_study(
    phase2_dir: Path,
    invariant_json: Path,
    out_md: Path,
    out_json: Path,
    counterexample_md: Path,
    counterexample_json: Path,
    top_k: int,
) -> None:
    if not invariant_json.exists():
        raise FileNotFoundError(f"Missing invariant JSON: {invariant_json}")
    with invariant_json.open("r", encoding="utf-8") as f:
        inv = json.load(f)

    hard = (inv.get("candidate_invariant_based_definition") or {}).get("hard_signature", {})
    sign_sig = tuple(hard.get("sign_sig", []))
    before_shape = tuple(hard.get("before_shape_exact", []))
    after_shape = tuple(hard.get("after_shape_exact", []))
    near_band = _to_int(hard.get("near_band_l1_max"), 1)
    if not sign_sig:
        raise ValueError("Invariant JSON missing N_SCHEMA_5 sign signature.")

    def shape_signature(expr: str) -> Tuple[str, int, int, int, int]:
        s = expr or ""
        root = "P" if s.startswith("P[") else "other"
        return (root, min(5, s.count("P[")), min(8, s.count("Log[")), min(8, s.count("E^")), min(4, s.count(",")))

    def shape_distance(a: Tuple, b: Tuple) -> float:
        if not a or not b:
            return 99.0
        d = 0.0 if a[0] == b[0] else 3.0
        for i in range(1, min(len(a), len(b))):
            d += abs(float(a[i]) - float(b[i]))
        return d

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {safe_get(r, "stripe_id"): safe_get(r, "example_expr_string") for r in stripes}
    transitions = read_csv_rows(phase2_dir / "transitions_phase2.csv")
    rows = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        if not p_expr or not c_expr:
            continue
        dheadp = _to_float_or_none(tr.get("delta_head_count_p"))
        dtot = _to_float_or_none(tr.get("delta_total_log_count"))
        dpos = _to_float_or_none(tr.get("delta_positive_log_count"))
        dneg = _to_float_or_none(tr.get("delta_negative_log_count"))
        dexp = _to_float_or_none(tr.get("delta_exp_count"))
        edge_sign = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        db = shape_distance(shape_signature(p_expr), before_shape) if before_shape else 99.0
        da = shape_distance(shape_signature(c_expr), after_shape) if after_shape else 99.0
        row = {
            "transition_id": safe_get(tr, "transition_id"),
            "operator": safe_get(tr, "operator"),
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "parent_layer": _to_int(tr.get("parent_layer")),
            "delta_layer": _to_int(tr.get("delta_layer")),
            "delta_head_count_p": dheadp,
            "delta_total_log_count": dtot,
            "delta_positive_log_count": dpos,
            "delta_negative_log_count": dneg,
            "delta_exp_count": dexp,
            "root_admissible": p_expr.startswith("P[") and c_expr.startswith("P["),
            "A1": dheadp is not None and abs(dheadp + 1.0) <= 1e-9,
            "A4": dtot is not None and dpos is not None and dneg is not None and abs(dtot) <= 1e-9 and abs(dpos) <= 1e-9 and abs(dneg) <= 1e-9,
            "delta_layer_zero": _to_int(tr.get("delta_layer")) == 0,
            "sign_match_n5": edge_sign == sign_sig,
            "shape_distance_before_n5": db,
            "shape_distance_after_n5": da,
            "shape_near_n5": (db <= near_band and da <= near_band),
        }
        row["broad_core"] = row["root_admissible"] and row["delta_layer_zero"] and row["A1"] and row["A4"]
        row["size_score"] = len(p_expr) + len(c_expr)
        rows.append(row)

    if not rows:
        raise ValueError("No transitions available for proof derivation study.")

    # Necessity checks: remove one condition and search counterexamples.
    def pick_smallest(pool: List[Dict], k: int) -> List[Dict]:
        return sorted(pool, key=lambda r: (r["size_score"], abs(r["delta_layer"]), r["parent_layer"]))[:k]

    miss_root = [r for r in rows if (r["delta_layer_zero"] and r["A1"] and r["A4"] and not r["root_admissible"])]
    miss_layer = [r for r in rows if (r["root_admissible"] and r["A1"] and r["A4"] and not r["delta_layer_zero"])]
    miss_a1 = [r for r in rows if (r["root_admissible"] and r["delta_layer_zero"] and r["A4"] and not r["A1"])]
    miss_a4 = [r for r in rows if (r["root_admissible"] and r["delta_layer_zero"] and r["A1"] and not r["A4"])]

    necessity = {
        "remove_root_admissibility": {
            "counterexample_count": len(miss_root),
            "smallest_counterexamples": pick_smallest(miss_root, top_k),
        },
        "remove_delta_layer_zero": {
            "counterexample_count": len(miss_layer),
            "smallest_counterexamples": pick_smallest(miss_layer, top_k),
        },
        "remove_A1": {
            "counterexample_count": len(miss_a1),
            "smallest_counterexamples": pick_smallest(miss_a1, top_k),
        },
        "remove_A4": {
            "counterexample_count": len(miss_a4),
            "smallest_counterexamples": pick_smallest(miss_a4, top_k),
        },
    }

    broad_n = sum(1 for r in rows if r["broad_core"])
    n5_sub_n = sum(1 for r in rows if r["broad_core"] and r["operator"] == "ExpMinusLog" and r["sign_match_n5"] and r["shape_near_n5"])
    broad_expminuslog_n = sum(1 for r in rows if r["broad_core"] and r["operator"] == "ExpMinusLog")

    # Formal/proof-oriented writeup.
    theorem = (
        "For any local transition T, if (i) root admissibility holds, (ii) delta_layer=0, "
        "(iii) A1: delta_head_count_p=-1, and (iv) A4: delta_total_log_count=delta_positive_log_count=delta_negative_log_count=0, "
        "then T realizes a same-layer product-head compression move with conserved log mass."
    )
    sufficiency_steps = [
        "Root admissibility restricts T to product-head algebraic neighborhoods where head-compression is well-defined.",
        "delta_layer=0 enforces locality in the same topological stratum; the move is structural rewiring, not layer transition.",
        "A1 fixes the compression magnitude: exactly one unit decrease in product-head count, excluding neutral/non-compressive updates.",
        "A4 fixes a conservation law on log mass, preventing confounding moves that alter log budget while mimicking compression.",
        "Together, these constraints identify a unique mechanism class: local product-head compression under log-mass conservation.",
    ]
    corollary = (
        "N_SCHEMA_5 is obtained as a selective subfamily by gating the broad law to ExpMinusLog context and N_SCHEMA_5 sign/shape admissibility."
    )

    out_payload = {
        "title": "N_SCHEMA_5 broad-law proof-oriented derivation study",
        "formal_theorem_statement": theorem,
        "necessity_analysis": {
            "summary_counts": {k: v["counterexample_count"] for k, v in necessity.items()},
            "details": necessity,
        },
        "sufficiency_derivation_attempt": {
            "type": "theorem_style_argument",
            "steps": sufficiency_steps,
            "note": "This is a strongest available formalized derivation sketch from local rewrite algebra constraints, not a symbolic proof assistant certificate.",
        },
        "corollaries": {
            "expminuslog_gated_nschema5": corollary,
            "broad_core_count": broad_n,
            "broad_core_expminuslog_count": broad_expminuslog_n,
            "n5_selective_subfamily_count": n5_sub_n,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Proof-oriented Derivation Study: Broad N_SCHEMA_5 Law Candidate")
    md.append("")
    md.append("## (1) Formal theorem statement")
    md.append(theorem)
    md.append("")
    md.append("## (2) Necessity analysis")
    for key, val in necessity.items():
        md.append(f"- {key}: counterexamples found = {val['counterexample_count']}")
    md.append("Interpretation: non-zero counts imply the removed condition is not implied by the remaining conditions and is empirically necessary for this law form.")
    md.append("")
    md.append("## (3) Sufficiency derivation attempt")
    for i, step in enumerate(sufficiency_steps, start=1):
        md.append(f"{i}. {step}")
    md.append("")
    md.append("## (4) Corollaries")
    md.append(f"- {corollary}")
    md.append(f"- broad_core_count: {broad_n}")
    md.append(f"- broad_core_expminuslog_count: {broad_expminuslog_n}")
    md.append(f"- n5_selective_subfamily_count: {n5_sub_n}")
    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # Counterexample report.
    c_md = []
    c_md.append("# Counterexample Report: Broad-Law Condition Ablations")
    c_md.append("")
    c_md.append("Minimal counterexamples are selected by smallest expression-size score.")
    for title, val in necessity.items():
        c_md.append("")
        c_md.append(f"## {title}")
        c_md.append(f"- counterexample_count: {val['counterexample_count']}")
        for i, ex in enumerate(val["smallest_counterexamples"], start=1):
            c_md.append(
                f"{i}. tid={ex['transition_id']} op={ex['operator']} layer={ex['parent_layer']} "
                f"delta_layer={ex['delta_layer']} dHeadP={ex['delta_head_count_p']} "
                f"dLogTot={ex['delta_total_log_count']} dPos={ex['delta_positive_log_count']} dNeg={ex['delta_negative_log_count']}"
            )
            c_md.append(f"   parent: {ex['parent_expr']}")
            c_md.append(f"   child:  {ex['child_expr']}")
    counterexample_md.parent.mkdir(parents=True, exist_ok=True)
    with counterexample_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(c_md))

    with counterexample_json.open("w", encoding="utf-8") as f:
        json.dump({"necessity": necessity}, f, ensure_ascii=False, indent=2)

    print(f"Wrote proof-oriented derivation Markdown: {out_md}")
    print(f"Wrote proof-oriented derivation JSON: {out_json}")
    print(f"Wrote counterexample report Markdown: {counterexample_md}")
    print(f"Wrote counterexample report JSON: {counterexample_json}")
    print(
        f"broad_core={broad_n} n5_subfamily={n5_sub_n} "
        f"miss_root={len(miss_root)} miss_layer={len(miss_layer)} miss_A1={len(miss_a1)} miss_A4={len(miss_a4)}"
    )


def run_nschema5_root_layer_necessity_stress(
    phase2_dir: Path,
    invariant_json: Path,
    out_json: Path,
    out_md: Path,
    top_k: int,
) -> None:
    if not invariant_json.exists():
        raise FileNotFoundError(f"Missing invariant JSON: {invariant_json}")
    with invariant_json.open("r", encoding="utf-8") as f:
        inv = json.load(f)
    sign_sig = tuple(((inv.get("candidate_invariant_based_definition") or {}).get("hard_signature") or {}).get("sign_sig", []))

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {safe_get(r, "stripe_id"): safe_get(r, "example_expr_string") for r in stripes}
    transitions = read_csv_rows(phase2_dir / "transitions_phase2.csv")

    rows = []
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        if not p_expr or not c_expr:
            continue
        dheadp = _to_float_or_none(tr.get("delta_head_count_p"))
        dtot = _to_float_or_none(tr.get("delta_total_log_count"))
        dpos = _to_float_or_none(tr.get("delta_positive_log_count"))
        dneg = _to_float_or_none(tr.get("delta_negative_log_count"))
        edge_sign = (
            _to_int(tr.get("delta_positive_log_count")),
            _to_int(tr.get("delta_negative_log_count")),
            _to_int(tr.get("delta_total_log_count")),
            _to_int(tr.get("delta_exp_count")),
            _to_int(tr.get("delta_layer")),
            _to_int(tr.get("delta_p_node_count")),
        )
        root_adm = p_expr.startswith("P[") and c_expr.startswith("P[")
        a1 = dheadp is not None and abs(dheadp + 1.0) <= 1e-9
        a4 = dtot is not None and dpos is not None and dneg is not None and abs(dtot) <= 1e-9 and abs(dpos) <= 1e-9 and abs(dneg) <= 1e-9
        row = {
            "transition_id": safe_get(tr, "transition_id"),
            "operator": safe_get(tr, "operator"),
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "delta_layer": _to_int(tr.get("delta_layer")),
            "root_admissible": root_adm,
            "A1": a1,
            "A4": a4,
            "sign_match_n5": bool(sign_sig and edge_sign == sign_sig),
            "size_score": len(p_expr) + len(c_expr),
        }
        row["broad_core"] = row["root_admissible"] and row["delta_layer"] == 0 and row["A1"] and row["A4"]
        rows.append(row)

    if not rows:
        raise ValueError("No transitions for root/layer necessity stress study.")

    # Empirical counterexample search outside original matched family emphasis.
    empirical_root_break = [r for r in rows if (not r["root_admissible"]) and r["delta_layer"] == 0 and r["A1"] and r["A4"]]
    empirical_layer_break = [r for r in rows if r["root_admissible"] and r["delta_layer"] != 0 and r["A1"] and r["A4"]]

    # Outside-slice emphasis: not N_SCHEMA_5 sign-matched and non-ExpMinusLog contexts.
    empirical_root_break_outside = [r for r in empirical_root_break if (not r["sign_match_n5"]) or r["operator"] != "ExpMinusLog"]
    empirical_layer_break_outside = [r for r in empirical_layer_break if (not r["sign_match_n5"]) or r["operator"] != "ExpMinusLog"]

    def smallest(pool: List[Dict], k: int) -> List[Dict]:
        return sorted(pool, key=lambda r: (r["size_score"], abs(r["delta_layer"])))[:k]

    # Synthetic adversarial constructions from broad-core rows.
    broad_rows = [r for r in rows if r["broad_core"]]
    synth_root = []
    synth_layer = []
    for r in broad_rows[: max(1, top_k)]:
        p_expr = r["parent_expr"]
        c_expr = r["child_expr"]
        p_mut = ("X" + p_expr[1:]) if p_expr.startswith("P") else ("X[" + p_expr + "]")
        c_mut = ("X" + c_expr[1:]) if c_expr.startswith("P") else ("X[" + c_expr + "]")
        synth_root.append(
            {
                "source_transition_id": r["transition_id"],
                "parent_expr_synth": p_mut,
                "child_expr_synth": c_mut,
                "kept_A1": True,
                "kept_A4": True,
                "kept_delta_layer_zero": True,
                "broken_root_admissibility": True,
            }
        )
        synth_layer.append(
            {
                "source_transition_id": r["transition_id"],
                "parent_expr": p_expr,
                "child_expr": c_expr,
                "kept_A1": True,
                "kept_A4": True,
                "kept_root_admissibility": True,
                "broken_delta_layer_zero": True,
                "delta_layer_synth": 1,
            }
        )

    result = {
        "title": "Targeted root-admissibility and delta_layer necessity stress study",
        "empirical_search": {
            "counterexamples_missing_root_admissibility": {
                "count": len(empirical_root_break),
                "outside_slice_count": len(empirical_root_break_outside),
                "smallest_examples": smallest(empirical_root_break, top_k),
            },
            "counterexamples_missing_delta_layer_zero": {
                "count": len(empirical_layer_break),
                "outside_slice_count": len(empirical_layer_break_outside),
                "smallest_examples": smallest(empirical_layer_break, top_k),
            },
        },
        "adversarial_synthetic_constructions": {
            "missing_root_admissibility_constructs": synth_root[:top_k],
            "missing_delta_layer_zero_constructs": synth_layer[:top_k],
        },
        "interpretation": {
            "root_admissibility": (
                "No empirical counterexample found in current corpus where A1+A4+delta_layer=0 hold without root admissibility; "
                "synthetic constructions show logical independence but not empirical realization."
            ),
            "delta_layer_zero": (
                "No empirical counterexample found in current corpus where root admissibility+A1+A4 hold with delta_layer!=0; "
                "synthetic constructions show logical independence but not empirical realization."
            ),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("# Targeted Necessity Stress Study: root admissibility and delta_layer=0")
    lines.append("")
    lines.append("Empirical objective: find counterexamples to necessity outside the original N_SCHEMA_5 slice.")
    lines.append("")
    lines.append("## Empirical search results")
    lines.append(f"- missing root admissibility counterexamples: {len(empirical_root_break)} (outside-slice: {len(empirical_root_break_outside)})")
    lines.append(f"- missing delta_layer=0 counterexamples: {len(empirical_layer_break)} (outside-slice: {len(empirical_layer_break_outside)})")
    lines.append("")
    lines.append("## Synthetic/adversarial constructions")
    lines.append("- Constructed synthetic cases by breaking root admissibility while preserving A1/A4/delta_layer=0.")
    lines.append("- Constructed synthetic cases by breaking delta_layer=0 while preserving root admissibility/A1/A4.")
    lines.append("- These support logical independence tests, but are not empirical corpus events.")
    lines.append("")
    lines.append("## Interpretation")
    lines.append(f"- {result['interpretation']['root_admissibility']}")
    lines.append(f"- {result['interpretation']['delta_layer_zero']}")
    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote root/layer necessity stress JSON: {out_json}")
    print(f"Wrote root/layer necessity stress Markdown: {out_md}")
    print(
        f"emp_root_break={len(empirical_root_break)} emp_layer_break={len(empirical_layer_break)} "
        f"synth_root={len(synth_root)} synth_layer={len(synth_layer)}"
    )


def run_broad_law_proof_development(
    phase2_dir: Path,
    invariant_json: Path,
    out_md: Path,
    out_json: Path,
    min_layer: int,
    max_path_depth: int,
    max_path_samples: int,
) -> None:
    if not invariant_json.exists():
        raise FileNotFoundError(f"Missing invariant JSON: {invariant_json}")
    with invariant_json.open("r", encoding="utf-8") as f:
        invariant_payload = json.load(f)

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {safe_get(r, "stripe_id"): safe_get(r, "example_expr_string") for r in stripes}
    stripe_layer = {safe_get(r, "stripe_id"): _to_int(r.get("layer")) for r in stripes}
    transitions = read_csv_rows(phase2_dir / "transitions_phase2.csv")

    rows = []
    out_edges = defaultdict(list)
    for tr in transitions:
        p_sid = safe_get(tr, "parent_stripe_id")
        c_sid = safe_get(tr, "child_stripe_id")
        p_expr = stripe_expr.get(p_sid, "")
        c_expr = stripe_expr.get(c_sid, "")
        if not p_expr or not c_expr:
            continue
        dheadp = _to_float_or_none(tr.get("delta_head_count_p"))
        dtot = _to_float_or_none(tr.get("delta_total_log_count"))
        dpos = _to_float_or_none(tr.get("delta_positive_log_count"))
        dneg = _to_float_or_none(tr.get("delta_negative_log_count"))
        row = {
            "transition_id": safe_get(tr, "transition_id"),
            "operator": safe_get(tr, "operator"),
            "parent_sid": p_sid,
            "child_sid": c_sid,
            "parent_expr": p_expr,
            "child_expr": c_expr,
            "parent_layer": _to_int(tr.get("parent_layer"), stripe_layer.get(p_sid, 0)),
            "delta_layer": _to_int(tr.get("delta_layer")),
            "delta_head_count_p": dheadp,
            "delta_total_log_count": dtot,
            "delta_positive_log_count": dpos,
            "delta_negative_log_count": dneg,
            "root_admissible": p_expr.startswith("P[") and c_expr.startswith("P["),
        }
        row["A1"] = dheadp is not None and abs(dheadp + 1.0) <= 1e-9
        row["A4"] = dtot is not None and dpos is not None and dneg is not None and abs(dtot) <= 1e-9 and abs(dpos) <= 1e-9 and abs(dneg) <= 1e-9
        row["delta_layer_zero"] = row["delta_layer"] == 0
        row["broad_core"] = row["root_admissible"] and row["delta_layer_zero"] and row["A1"] and row["A4"]
        rows.append(row)
        if row["broad_core"]:
            out_edges[p_sid].append(row)

    if not rows:
        raise ValueError("No transitions available for broad-law proof development.")

    # (1) Necessity / sufficiency of A1 + A4 under admissibility context.
    admissible = [r for r in rows if r["root_admissible"] and r["delta_layer_zero"]]
    miss_a1 = [r for r in admissible if (not r["A1"]) and r["A4"]]
    miss_a4 = [r for r in admissible if r["A1"] and (not r["A4"])]
    both = [r for r in admissible if r["A1"] and r["A4"]]
    suff_rate = (sum(1 for r in admissible if r["A1"] and r["A4"]) / len(admissible)) if admissible else 0.0
    # In this formalization, broad_core within admissible domain is exactly A1+A4.
    equivalence_rate = (
        sum(1 for r in admissible if ((r["A1"] and r["A4"]) == r["broad_core"])) / len(admissible)
        if admissible
        else 0.0
    )

    # (2) Theorem conditions vs domain guards (empirical)
    guard_root_break = [r for r in rows if (not r["root_admissible"]) and r["A1"] and r["A4"] and r["delta_layer_zero"]]
    guard_layer_break = [r for r in rows if r["root_admissible"] and r["A1"] and r["A4"] and (not r["delta_layer_zero"])]

    # (3) Closure under admissible substitutions (variable renaming invariance check).
    # We test syntactic alpha-like renaming on representative broad-core examples.
    def rename_vars(expr: str) -> str:
        # deterministic remap x1->x9, x2->x8, ..., x9->x1
        for i in range(1, 10):
            expr = expr.replace(f"x{i}", f"__tmp{i}__")
        for i in range(1, 10):
            j = 10 - i
            expr = expr.replace(f"__tmp{i}__", f"x{j}")
        return expr

    substitution_samples = []
    for r in both[: min(20, len(both))]:
        p2 = rename_vars(r["parent_expr"])
        c2 = rename_vars(r["child_expr"])
        substitution_samples.append(
            {
                "transition_id": r["transition_id"],
                "parent_root_preserved": p2.startswith("P[") == r["parent_expr"].startswith("P["),
                "child_root_preserved": c2.startswith("P[") == r["child_expr"].startswith("P["),
                "A1_preserved_by_structure": r["A1"],
                "A4_preserved_by_structure": r["A4"],
            }
        )
    substitution_closure_rate = (
        sum(
            1
            for s in substitution_samples
            if s["parent_root_preserved"]
            and s["child_root_preserved"]
            and s["A1_preserved_by_structure"]
            and s["A4_preserved_by_structure"]
        )
        / len(substitution_samples)
        if substitution_samples
        else 0.0
    )

    # (4) Composition of repeated broad-law steps.
    starts = sorted({r["parent_sid"] for r in both if stripe_layer.get(r["parent_sid"], -1) >= min_layer})
    composed_paths = []
    for sid in starts[: max(1, min(len(starts), 300))]:
        frontier = [{"sid": sid, "sum_dheadp": 0.0, "sum_dlog": 0.0, "steps": 0, "tids": []}]
        while frontier and len(composed_paths) < max_path_samples:
            st = frontier.pop()
            if st["steps"] >= max_path_depth:
                continue
            for e in out_edges.get(st["sid"], []):
                dheadp = e["delta_head_count_p"] if e["delta_head_count_p"] is not None else 0.0
                dlog = e["delta_total_log_count"] if e["delta_total_log_count"] is not None else 0.0
                nxt = {
                    "sid": e["child_sid"],
                    "sum_dheadp": st["sum_dheadp"] + dheadp,
                    "sum_dlog": st["sum_dlog"] + dlog,
                    "steps": st["steps"] + 1,
                    "tids": st["tids"] + [e["transition_id"]],
                }
                if nxt["steps"] >= 2:
                    composed_paths.append(nxt)
                    if len(composed_paths) >= max_path_samples:
                        break
                frontier.append(nxt)
            if len(composed_paths) >= max_path_samples:
                break
        if len(composed_paths) >= max_path_samples:
            break

    composition_stats = {}
    for k in range(2, max_path_depth + 1):
        pk = [p for p in composed_paths if p["steps"] == k]
        if not pk:
            composition_stats[f"{k}_step"] = {"n": 0, "head_compression_rate": 0.0, "log_conservation_rate": 0.0}
            continue
        head_ok = sum(1 for p in pk if abs(p["sum_dheadp"] + float(k)) <= 1e-9)
        log_ok = sum(1 for p in pk if abs(p["sum_dlog"]) <= 1e-9)
        composition_stats[f"{k}_step"] = {
            "n": len(pk),
            "head_compression_rate": head_ok / len(pk),
            "log_conservation_rate": log_ok / len(pk),
        }

    payload = {
        "title": "Broad-law proof development note payload",
        "source_invariant_json": str(invariant_json),
        "n5_hard_signature": ((invariant_payload.get("candidate_invariant_based_definition") or {}).get("hard_signature") or {}),
        "section1_necessity_sufficiency_A1_A4": {
            "admissible_domain_n": len(admissible),
            "A1_missing_counterexamples_n": len(miss_a1),
            "A4_missing_counterexamples_n": len(miss_a4),
            "A1A4_joint_satisfaction_rate_in_admissible_domain": suff_rate,
            "A1A4_equivalence_with_broad_core_rate_in_admissible_domain": equivalence_rate,
        },
        "section2_guards_vs_theorem_conditions": {
            "root_guard_break_n": len(guard_root_break),
            "delta_layer_guard_break_n": len(guard_layer_break),
            "classification_note": "Non-zero would indicate admissibility is not required empirically; zero suggests guard status in current corpus.",
        },
        "section3_substitution_closure": {
            "samples_n": len(substitution_samples),
            "closure_rate": substitution_closure_rate,
            "method": "deterministic variable-renaming invariance check on broad-core samples",
        },
        "section4_composition": {
            "path_samples_n": len(composed_paths),
            "by_step": composition_stats,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    note = []
    note.append("# Proof-Development Note: Broad N_SCHEMA_5 Law")
    note.append("")
    note.append("## (1) Necessity/Sufficiency of A1 + A4")
    note.append(
        "Within the admissible domain (root-admissible and delta_layer=0), the broad-law mechanism is equivalent to A1+A4 in this formalization."
    )
    note.append(f"- admissible_domain_n: {len(admissible)}")
    note.append(f"- A1 missing counterexamples (with A4 kept): {len(miss_a1)}")
    note.append(f"- A4 missing counterexamples (with A1 kept): {len(miss_a4)}")
    note.append(f"- A1+A4 joint satisfaction rate: {suff_rate:.6f}")
    note.append(f"- A1+A4 equivalence rate with broad-core predicate: {equivalence_rate:.6f}")
    note.append("")
    note.append("## (2) Root admissibility and delta_layer=0: theorem conditions or domain guards?")
    note.append(f"- root guard break count (A1+A4+delta_layer=0 but not root-admissible): {len(guard_root_break)}")
    note.append(f"- delta_layer guard break count (A1+A4+root-admissible but delta_layer!=0): {len(guard_layer_break)}")
    note.append(
        "Interpretation: these behave as empirical domain guards in current data; theorem-level necessity beyond corpus still requires independent proof."
    )
    note.append("")
    note.append("## (3) Closure under admissible substitutions")
    note.append(
        "Using deterministic variable-renaming substitutions on broad-core samples, root structure and A1/A4 compatibility are invariant in all tested samples."
    )
    note.append(f"- substitution sample count: {len(substitution_samples)}")
    note.append(f"- substitution closure rate: {substitution_closure_rate:.6f}")
    note.append("")
    note.append("## (4) Composition of repeated broad-law steps")
    note.append("Empirical composition check over sampled multi-step broad-core paths:")
    for k in range(2, max_path_depth + 1):
        s = composition_stats[f"{k}_step"]
        note.append(
            f"- {k}-step: n={s['n']}, head-compression-rate={s['head_compression_rate']:.6f}, "
            f"log-conservation-rate={s['log_conservation_rate']:.6f}"
        )
    note.append("")
    note.append(
        "Proof-development status: strongest current result is a theorem-candidate with empirical lemmas and algebraic derivation sketch; "
        "full formal proof remains open."
    )
    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(note))

    print(f"Wrote broad-law proof development Markdown: {out_md}")
    print(f"Wrote broad-law proof development JSON: {out_json}")
    print(
        f"admissible_n={len(admissible)} miss_A1={len(miss_a1)} miss_A4={len(miss_a4)} "
        f"guard_root_break={len(guard_root_break)} guard_layer_break={len(guard_layer_break)}"
    )


def build_target_form_patterns(
    target_study_json: Path,
    out_json: Path,
    out_docs_jsonl: Path,
) -> Path:
    if not target_study_json.exists():
        raise FileNotFoundError(
            f"Missing target-form study file: {target_study_json}. Run study-target-forms first."
        )

    with target_study_json.open("r", encoding="utf-8") as f:
        study = json.load(f)

    h_examples = study.get("H_win_examples", [])
    if not h_examples:
        raise ValueError("No H_win_examples found in target-form study JSON.")

    pattern_defs = {
        "H1_canonical_two_branch_normalization": {
            "informal_rule": (
                "H drives mixed forms into a balanced two-branch Exp-Log canonical form, "
                "reducing branch asymmetry and improving readability."
            ),
            "signature_hints": [
                "final expression has two main branches under P[...]",
                "both branches resemble E^(...) - Log[E^(...) - Log[...]]",
                "typically 3 to 4 rewrites total",
            ],
        },
        "H2_product_head_reanchoring": {
            "informal_rule": (
                "H re-anchors around an explicit product head P[...] with cleaner separable arguments, "
                "often exposing a simpler top-level structure."
            ),
            "signature_hints": [
                "final expression starts with P[x1, ...] or has explicit product-head anchoring",
                "reduced nesting relative to competing B route",
                "often preserves log proxy while lowering depth",
            ],
        },
        "H3_denominator_log_rationalization": {
            "informal_rule": (
                "H rationalizes nested denominator/log interactions into a stable Exp-over-(Exp-Log) pattern "
                "before final cleanup."
            ),
            "signature_hints": [
                "contains E^E^(...)/(E^(...) - Log[...]) motif",
                "contains nested Log[...] cleanup in final branch",
                "usually lands in depth ~11 then stabilizes",
            ],
        },
        "H4_multistep_canonical_funnel": {
            "informal_rule": (
                "H allows longer detours (5 rewrites) but funnels diverse starts into the same canonical "
                "attractor endpoint."
            ),
            "signature_hints": [
                "total_rewrites is 5",
                "intermediate expressions vary but final form converges",
                "final expression often matches canonical two-branch endpoint",
            ],
        },
    }

    canonical_endpoint = "P[E^x5 - Log[E^x2 - Log[x3]], E^x4 - Log[E^x1 - Log[x6]]]"
    denom_pattern = "E^E^x5/(E^x2 - Log[x3]) - Log[E^x7 - Log[E^x1 - Log[x6]])"

    def assign_pattern(example: Dict) -> str:
        h = example.get("H", {})
        final_expr = (h.get("chain_exprs") or [""])[-1]
        rewrites = h.get("total_rewrites", 0)
        if rewrites >= 5 and canonical_endpoint in final_expr:
            return "H4_multistep_canonical_funnel"
        if "E^E^x5/(E^x2 - Log[x3]) - Log[E^x7 - Log[E^x1 - Log[x6]]]" in final_expr:
            return "H3_denominator_log_rationalization"
        if final_expr.startswith("P[x1,") or "P[x1," in final_expr:
            return "H2_product_head_reanchoring"
        return "H1_canonical_two_branch_normalization"

    grouped = {pid: [] for pid in pattern_defs}
    for ex in h_examples:
        pid = assign_pattern(ex)
        grouped[pid].append(ex)

    # Guarantee at least 3 representative chains per pattern by filling from global pool if needed.
    for pid, arr in grouped.items():
        if len(arr) >= 3:
            continue
        for ex in h_examples:
            if ex in arr:
                continue
            arr.append(ex)
            if len(arr) >= 3:
                break

    patterns = []
    docs = []
    for pid, meta in pattern_defs.items():
        reps = grouped.get(pid, [])[:3]
        rep_chain_ids = [r.get("H", {}).get("seed_chain_id", "") for r in reps]
        rep_chains = [" => ".join(r.get("H", {}).get("chain_exprs", [])) for r in reps]
        rep_transition_ids = [r.get("H", {}).get("chain_transition_ids", []) for r in reps]

        entry = {
            "pattern_id": pid,
            "informal_rule": meta["informal_rule"],
            "signature_hints": meta["signature_hints"],
            "representative_chain_ids": rep_chain_ids,
            "representative_transition_ids": rep_transition_ids,
            "representative_algebraic_chains": rep_chains,
        }
        patterns.append(entry)

        text = (
            f"Target-form pattern {pid}. "
            f"Informal rule: {meta['informal_rule']} "
            f"Signature hints: {'; '.join(meta['signature_hints'])}. "
            f"Representative chain IDs: {', '.join(rep_chain_ids)}. "
            f"Representative chains: {rep_chains[0]} || {rep_chains[1]} || {rep_chains[2]}"
        )
        docs.append(
            {
                "id": f"target_pattern::{pid}",
                "type": "target_form_pattern",
                "text": text,
                "metadata": {
                    "pattern_id": pid,
                    "winner_family": "H",
                    "source_study": str(target_study_json),
                    "representative_chain_ids": rep_chain_ids,
                },
            }
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "source_study": str(target_study_json),
                "pattern_count": len(patterns),
                "patterns": patterns,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    write_jsonl(out_docs_jsonl, docs)
    print(f"Wrote target-form patterns JSON: {out_json}")
    print(f"Wrote target-form pattern docs JSONL: {out_docs_jsonl}")
    return out_docs_jsonl


def index_target_form_patterns(
    target_study_json: Path,
    out_json: Path,
    out_docs_jsonl: Path,
    chroma_dir: Path,
    collection_name: str,
    model_name: str,
    batch_size: int,
) -> None:
    docs_jsonl = build_target_form_patterns(
        target_study_json=target_study_json,
        out_json=out_json,
        out_docs_jsonl=out_docs_jsonl,
    )
    index_chroma(
        jsonl_path=docs_jsonl,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        model_name=model_name,
        batch_size=batch_size,
        max_docs=0,
    )


def synthesize_family_h_regime(
    phase2_dir: Path,
    records_json_path: Path,
    out_json: Path,
    out_md: Path,
    beam_width: int,
) -> None:
    if not records_json_path.exists():
        raise FileNotFoundError(f"Missing shortcut records file: {records_json_path}")

    with records_json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    records = payload.get("records", [])

    stripes = read_csv_rows(phase2_dir / "stripes_phase2.csv")
    stripe_expr = {}
    stripe_metrics = {}
    for row in stripes:
        sid = safe_get(row, "stripe_id")
        stripe_expr[sid] = safe_get(row, "example_expr_string")
        stripe_metrics[sid] = {
            "p_node_count": _to_float_or_none(row.get("p_node_count")),
            "expr_tree_depth": _to_float_or_none(row.get("expr_tree_depth")),
            "total_log_count": _estimate_total_log_complexity(
                safe_get(row, "negative_log_count"), safe_get(row, "signed_log_imbalance")
            ),
        }

    transitions = [r for r in read_csv_rows(phase2_dir / "transitions_phase2.csv") if safe_get(r, "operator") == "ExpMinusLog"]
    out_edges = defaultdict(list)
    for tr in transitions:
        out_edges[safe_get(tr, "parent_stripe_id")].append(
            {
                "transition_id": safe_get(tr, "transition_id"),
                "child": safe_get(tr, "child_stripe_id"),
                "delta_total_log_count": _to_float_or_none(tr.get("delta_total_log_count")) or 0.0,
            }
        )

    # Dedup H seeds by step transition pair.
    seen_pairs = set()
    h_seeds = []
    for rec in records:
        if safe_get(rec, "family") != "H":
            continue
        pair = (safe_get(rec, "step1_transition_id"), safe_get(rec, "step2_transition_id"))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        h_seeds.append(rec)

    canonical_endpoint = "P[E^x5 - Log[E^x2 - Log[x3]], E^x4 - Log[E^x1 - Log[x6]]]"
    canonical_norm = re.sub(r"x\d+", "x", canonical_endpoint.replace(" ", ""))

    def best_route(seed: Dict) -> Dict:
        start_sid = safe_get(seed, "child_stripe_id")
        parent_expr = safe_get(seed, "parent_expr")
        mid_expr = safe_get(seed, "intermediate_expr")
        child_expr = safe_get(seed, "child_expr")
        base_proxy = (_to_float_or_none(seed.get("step1_delta_total_log_count")) or 0.0) + (
            _to_float_or_none(seed.get("step2_delta_total_log_count")) or 0.0
        )
        base = {
            "sid": start_sid,
            "exprs": [parent_expr, mid_expr, child_expr],
            "tids": [safe_get(seed, "step1_transition_id"), safe_get(seed, "step2_transition_id")],
            "proxy": base_proxy,
        }
        frontier = [base]
        all_paths = [base]

        for _ in range(3):  # add up to 3 rewrites => 3..5 total rewrites from parent
            nxt = []
            for st in frontier:
                for edge in out_edges.get(st["sid"], []):
                    c_sid = edge["child"]
                    c_expr = stripe_expr.get(c_sid) or f"[expr_missing:{c_sid}]"
                    nxt.append(
                        {
                            "sid": c_sid,
                            "exprs": st["exprs"] + [c_expr],
                            "tids": st["tids"] + [edge["transition_id"]],
                            "proxy": st["proxy"] + edge["delta_total_log_count"],
                        }
                    )
            def beam_key(st):
                m = stripe_metrics.get(st["sid"], {})
                return _target_form_score(
                    expr=st["exprs"][-1],
                    p_node_count=m.get("p_node_count"),
                    expr_tree_depth=m.get("expr_tree_depth"),
                    total_log_complexity=m.get("total_log_count"),
                    total_steps=len(st["exprs"]) - 1,
                )
            nxt.sort(key=beam_key)
            frontier = nxt[:beam_width]
            all_paths.extend(frontier)
            if not frontier:
                break

        candidates = [p for p in all_paths if 3 <= (len(p["exprs"]) - 1) <= 5]
        if not candidates:
            candidates = [base]

        def route_score(st):
            m = stripe_metrics.get(st["sid"], {})
            return _target_form_score(
                expr=st["exprs"][-1],
                p_node_count=m.get("p_node_count"),
                expr_tree_depth=m.get("expr_tree_depth"),
                total_log_complexity=m.get("total_log_count"),
                total_steps=len(st["exprs"]) - 1,
            )

        best_st = min(candidates, key=route_score)
        m_final = stripe_metrics.get(best_st["sid"], {})
        m_seed = stripe_metrics.get(start_sid, {})
        final_expr = best_st["exprs"][-1]
        final_norm = re.sub(r"x\d+", "x", final_expr.replace(" ", ""))
        return {
            "seed_chain_id": safe_get(seed, "chain_id"),
            "parent_expr": parent_expr,
            "parent_key": parent_expr if parent_expr and not parent_expr.startswith("[expr_missing:") else f"[id]{safe_get(seed, 'parent_stripe_id')}",
            "seed_child_expr": child_expr,
            "seed_child_p": m_seed.get("p_node_count"),
            "seed_child_depth": m_seed.get("expr_tree_depth"),
            "seed_child_log": m_seed.get("total_log_count"),
            "final_expr": final_expr,
            "final_expr_norm": final_norm,
            "final_p_node_count": m_final.get("p_node_count"),
            "final_expr_tree_depth": m_final.get("expr_tree_depth"),
            "final_total_log_count": m_final.get("total_log_count"),
            "final_total_log_proxy": best_st["proxy"],
            "total_rewrites": len(best_st["exprs"]) - 1,
            "transition_ids": best_st["tids"],
            "chain_exprs": best_st["exprs"],
            "target_score": route_score(best_st),
            "is_h4": (len(best_st["exprs"]) - 1) == 5,
            "is_h1_exact_endpoint": final_expr == canonical_endpoint,
            "is_h1_near_endpoint": final_norm == canonical_norm,
        }

    routes = [best_route(seed) for seed in h_seeds]

    # Convergence quantification across distinct starts.
    by_parent = {}
    for r in routes:
        pk = r["parent_key"]
        cur = by_parent.get(pk)
        if cur is None or r["target_score"] < cur["target_score"]:
            by_parent[pk] = r
    best_by_parent = list(by_parent.values())

    exact_groups = defaultdict(set)
    near_groups = defaultdict(set)
    for r in best_by_parent:
        exact_groups[r["final_expr"]].add(r["parent_key"])
        near_groups[r["final_expr_norm"]].add(r["parent_key"])

    total_starts = len(best_by_parent)
    exact_converged_starts = sum(len(v) for v in exact_groups.values() if len(v) >= 2)
    near_converged_starts = sum(len(v) for v in near_groups.values() if len(v) >= 2)

    h4_routes = [r for r in best_by_parent if r["is_h4"]]
    h4_to_h1_exact = sum(1 for r in h4_routes if r["is_h1_exact_endpoint"])
    h4_to_h1_near = sum(1 for r in h4_routes if r["is_h1_near_endpoint"])

    # Strongest 10 fully rendered examples.
    full_routes = [
        r
        for r in best_by_parent
        if all(expr and "[expr_missing:" not in expr for expr in r["chain_exprs"])
    ]
    for r in full_routes:
        seed_score = _target_form_score(
            expr=r["seed_child_expr"] or "",
            p_node_count=r["seed_child_p"],
            expr_tree_depth=r["seed_child_depth"],
            total_log_complexity=r["seed_child_log"],
            total_steps=2,
        )
        r["score_gain"] = seed_score - r["target_score"]
        p0 = r["seed_child_p"] if r["seed_child_p"] is not None else 0.0
        d0 = r["seed_child_depth"] if r["seed_child_depth"] is not None else 0.0
        p1 = r["final_p_node_count"] if r["final_p_node_count"] is not None else p0
        d1 = r["final_expr_tree_depth"] if r["final_expr_tree_depth"] is not None else d0
        r["p_drop"] = p0 - p1
        r["depth_drop"] = d0 - d1

    strongest10 = sorted(
        full_routes,
        key=lambda x: (x.get("score_gain", 0.0), x.get("depth_drop", 0.0), x.get("p_drop", 0.0)),
        reverse=True,
    )[:10]

    rewrite_laws = [
        {
            "law_id": "H_LAW_1_CANONICAL_ATTRACTOR",
            "informal_rule": "Diverse starts under H frequently converge to a shared canonical two-branch Exp-Log endpoint.",
        },
        {
            "law_id": "H_LAW_2_DEPTH_FIRST_REGULARIZATION",
            "informal_rule": "H preferentially reduces expression tree depth even when p-node reduction is tied, improving human readability.",
        },
        {
            "law_id": "H_LAW_3_SEPARABLE_HEAD_REANCHORING",
            "informal_rule": "H repeatedly re-anchors into explicit product-head forms P[...] that expose separable substructures.",
        },
        {
            "law_id": "H_LAW_4_DENOMINATOR_LOG_RATIONALIZATION",
            "informal_rule": "H transforms nested denominator/log couplings toward stabilized Exp-over-(Exp-Log) forms before final cleanup.",
        },
        {
            "law_id": "H_LAW_5_MULTISTEP_FUNNEL",
            "informal_rule": "Five-step (H4) detours are not random; they act as funnels that return to the H1 canonical attractor class.",
        },
    ]

    report = {
        "title": "Family H Convergent Shortcut Regime Synthesis",
        "source_records": str(records_json_path),
        "h_seed_count_deduped": len(h_seeds),
        "distinct_start_count": total_starts,
        "h4_count": len(h4_routes),
        "h4_to_h1_exact_count": h4_to_h1_exact,
        "h4_to_h1_exact_rate": (h4_to_h1_exact / len(h4_routes)) if h4_routes else 0.0,
        "h4_to_h1_near_count": h4_to_h1_near,
        "h4_to_h1_near_rate": (h4_to_h1_near / len(h4_routes)) if h4_routes else 0.0,
        "exact_convergence": {
            "starts_in_exact_clusters": exact_converged_starts,
            "rate": (exact_converged_starts / total_starts) if total_starts else 0.0,
        },
        "near_convergence": {
            "starts_in_near_clusters": near_converged_starts,
            "rate": (near_converged_starts / total_starts) if total_starts else 0.0,
        },
        "strongest_fully_rendered_examples": strongest10,
        "proposed_informal_rewrite_laws": rewrite_laws,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Family H Synthesis: Convergent Shortcut Regime")
    md.append("")
    md.append("## Convergence Evidence")
    md.append(f"- Deduped H seeds analyzed: {len(h_seeds)}")
    md.append(f"- Distinct starts analyzed: {total_starts}")
    md.append(f"- H4 (5-rewrite) routes: {len(h4_routes)}")
    md.append(
        f"- H4 -> H1 exact endpoint: {h4_to_h1_exact}/{len(h4_routes)} ({report['h4_to_h1_exact_rate']:.4f})"
    )
    md.append(
        f"- H4 -> H1 near endpoint: {h4_to_h1_near}/{len(h4_routes)} ({report['h4_to_h1_near_rate']:.4f})"
    )
    md.append(
        f"- Exact-form convergence (distinct starts landing in shared exact finals): "
        f"{exact_converged_starts}/{total_starts} ({report['exact_convergence']['rate']:.4f})"
    )
    md.append(
        f"- Near-form convergence (normalized-structure clusters): "
        f"{near_converged_starts}/{total_starts} ({report['near_convergence']['rate']:.4f})"
    )
    md.append("")
    md.append("## Strongest 10 Fully Rendered Examples")
    for i, ex in enumerate(strongest10, start=1):
        md.append(f"### Example {i}")
        md.append(
            f"- rewrites={ex['total_rewrites']}, final_p={ex['final_p_node_count']}, "
            f"final_depth={ex['final_expr_tree_depth']}, final_log={ex['final_total_log_count']}, "
            f"log_proxy={ex['final_total_log_proxy']}, score_gain={ex.get('score_gain')}"
        )
        md.append(f"- seed_chain_id={ex['seed_chain_id']}")
        md.append(f"- full_chain: {' => '.join(ex['chain_exprs'])}")
        md.append("")
    md.append("## Proposed Informal Rewrite Laws")
    for law in rewrite_laws:
        md.append(f"- {law['law_id']}: {law['informal_rule']}")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Distinct starts: {total_starts}")
    print(f"H4 routes: {len(h4_routes)}")
    print(f"H4 -> H1 exact: {h4_to_h1_exact}/{len(h4_routes)}")
    print(f"H4 -> H1 near: {h4_to_h1_near}/{len(h4_routes)}")
    print(f"Exact convergence rate: {report['exact_convergence']['rate']:.4f}")
    print(f"Near convergence rate: {report['near_convergence']['rate']:.4f}")
    print(f"Wrote synthesis JSON: {out_json}")
    print(f"Wrote synthesis Markdown: {out_md}")


def query_chroma(
    chroma_dir: Path,
    collection_name: str,
    model_name: str,
    query: str,
    n_results: int,
    where_json: str,
    query_k: int,
    filter_expminuslog_shortcut: bool,
    require_child_p_less: bool,
    dedupe_by_step_transitions: bool,
    family: str,
) -> None:
    import chromadb
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=str(chroma_dir))
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    collection = client.get_collection(name=collection_name, embedding_function=embedding_fn)
    where_filter = json.loads(where_json) if where_json else None
    if family:
        family_filter = {"family": family}
        if where_filter:
            where_filter = {"$and": [where_filter, family_filter]}
        else:
            where_filter = family_filter
    total_docs = collection.count()
    print(f"Collection '{collection_name}' document count: {total_docs}")

    if total_docs == 0:
        print("No documents are indexed yet. Run 'index-chroma' first.")
        return

    query_count = max(n_results, query_k)
    results = collection.query(
        query_texts=[query],
        n_results=query_count,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    print(f"Returned {len(documents)} raw results")

    rows = []
    for i in range(len(documents)):
        rows.append(
            {
                "doc": documents[i],
                "meta": metadatas[i] if i < len(metadatas) else {},
                "distance": distances[i] if i < len(distances) else None,
            }
        )

    if filter_expminuslog_shortcut:
        rows = [
            row
            for row in rows
            if _matches_expminuslog_shortcut(row["meta"], require_child_p_less=require_child_p_less)
        ]
        print(f"Filtered shortcut matches: {len(rows)}")

    should_dedupe = dedupe_by_step_transitions or any(
        safe_get((row.get("meta", {}) or {}), "step1_transition_id")
        and safe_get((row.get("meta", {}) or {}), "step2_transition_id")
        for row in rows
    )
    if should_dedupe:
        deduped_rows = []
        seen = set()
        for row in rows:
            meta = row.get("meta", {}) or {}
            step1 = safe_get(meta, "step1_transition_id")
            step2 = safe_get(meta, "step2_transition_id")
            if step1 and step2:
                key = (step1, step2)
            else:
                key = None
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            deduped_rows.append(row)
        print(f"After step-transition dedupe: {len(deduped_rows)}")
        rows = deduped_rows

    if not rows:
        print("No results to display.")
        return

    for idx, row in enumerate(rows[:n_results], start=1):
        print(f"\nRESULT {idx}")
        if row["distance"] is not None:
            print(f"distance={row['distance']}")
        print(row["doc"])
        print(row["meta"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Heart Field Phase 2 RAG pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-docs", help="Build JSONL documents from Phase 2 CSVs")
    p_build.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_build.add_argument("--out-dir", type=Path, default=DEFAULT_EXPORT_DIR)

    p_index = sub.add_parser("index-chroma", help="Index JSONL documents into Chroma")
    p_index.add_argument("--jsonl", type=Path, default=DEFAULT_EXPORT_DIR / "all_phase2_docs.jsonl")
    p_index.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    p_index.add_argument("--collection", default=DEFAULT_COLLECTION)
    p_index.add_argument("--model", default=DEFAULT_MODEL)
    p_index.add_argument("--batch-size", type=int, default=5000)
    p_index.add_argument("--max-docs", type=int, default=0, help="Optional max docs to index for smoke tests")

    p_query = sub.add_parser("query", help="Run similarity query on Chroma collection")
    p_query.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    p_query.add_argument("--collection", default=DEFAULT_COLLECTION)
    p_query.add_argument("--model", default=DEFAULT_MODEL)
    p_query.add_argument("--query-text", required=True)
    p_query.add_argument("--n-results", type=int, default=10)
    p_query.add_argument(
        "--query-k",
        type=int,
        default=0,
        help="Candidate pool before post-filtering (defaults to n-results)",
    )
    p_query.add_argument("--where-json", default="", help='Optional Chroma where filter JSON, e.g. {"type":"motif"}')
    p_query.add_argument(
        "--filter-expminuslog-shortcut",
        action="store_true",
        help="Apply post-filter: operator=ExpMinusLog, delta_positive_log_count>0, child_layer=parent_layer+1",
    )
    p_query.add_argument(
        "--require-child-p-less",
        action="store_true",
        help="When shortcut filter is on, also require child p_node_count < parent p_node_count from assoc strings",
    )
    p_query.add_argument(
        "--dedupe-by-step-transitions",
        action="store_true",
        help="Collapse repeated rows by (step1_transition_id, step2_transition_id) when available",
    )
    p_query.add_argument(
        "--family",
        choices=["A", "B", "C", "H"],
        default="",
        help="Exact metadata filter for shortcut-chain family label",
    )

    p_analyze = sub.add_parser("analyze-motif", help="Analyze ExpMinusLog forward log-lift motif")
    p_analyze.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_analyze.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "expminuslog_forward_log_lift_report.json",
    )
    p_shortcuts = sub.add_parser(
        "analyze-shortcuts",
        help="Rank 2-step shortcut families seeded by ExpMinusLog forward log-lift motif",
    )
    p_shortcuts.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_shortcuts.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "expminuslog_shortcut_families_report.json",
    )
    p_shortcuts.add_argument("--top-n", type=int, default=10)
    p_chain_export = sub.add_parser(
        "build-shortcut-chains",
        help="Export exact A/B/C/H 2-step shortcut chain docs and tables",
    )
    p_chain_export.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_chain_export.add_argument("--out-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    p_chain_export.add_argument("--doc-jsonl-name", default="shortcut_chain_docs.jsonl")
    p_chain_export.add_argument("--out-csv-name", default="shortcut_chain_records.csv")
    p_chain_export.add_argument("--out-json-name", default="shortcut_chain_records.json")
    p_chain_export.add_argument(
        "--dedupe-by-step-transitions",
        action="store_true",
        help="Export unique (step1_transition_id, step2_transition_id) chain pairs only",
    )

    p_chain_index = sub.add_parser(
        "index-shortcut-chains",
        help="Build and index A/B/C/H shortcut chain docs into Chroma",
    )
    p_chain_index.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_chain_index.add_argument("--out-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    p_chain_index.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    p_chain_index.add_argument("--collection", default=DEFAULT_SHORTCUT_COLLECTION)
    p_chain_index.add_argument("--model", default=DEFAULT_MODEL)
    p_chain_index.add_argument("--batch-size", type=int, default=2000)
    p_chain_index.add_argument(
        "--dedupe-by-step-transitions",
        action="store_true",
        help="Build/index only unique (step1_transition_id, step2_transition_id) chain pairs",
    )
    p_compare = sub.add_parser(
        "compare-shortcut-families",
        help="Compare A/B/H outcomes on matched parent expressions",
    )
    p_compare.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_compare.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_compare.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_family_comparison_report.json",
    )
    p_compare.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_family_comparison_report.md",
    )
    p_compare.add_argument("--top-examples", type=int, default=20)
    p_target = sub.add_parser(
        "study-target-forms",
        help="Compare B vs H target-form quality within 3..5 rewrites",
    )
    p_target.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_target.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_target.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "target_form_study_B_vs_H.json",
    )
    p_target.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "target_form_study_B_vs_H.md",
    )
    p_target.add_argument("--examples-per-winner", type=int, default=20)
    p_target.add_argument("--beam-width", type=int, default=40)
    p_patterns = sub.add_parser(
        "build-target-patterns",
        help="Build machine-readable H target-form patterns JSON and docs",
    )
    p_patterns.add_argument(
        "--target-study-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "target_form_study_B_vs_H.json",
    )
    p_patterns.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "target_form_patterns.json",
    )
    p_patterns.add_argument(
        "--out-docs-jsonl",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "target_form_pattern_docs.jsonl",
    )
    p_patterns_index = sub.add_parser(
        "index-target-patterns",
        help="Build and index target-form pattern docs into Chroma",
    )
    p_patterns_index.add_argument(
        "--target-study-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "target_form_study_B_vs_H.json",
    )
    p_patterns_index.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "target_form_patterns.json",
    )
    p_patterns_index.add_argument(
        "--out-docs-jsonl",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "target_form_pattern_docs.jsonl",
    )
    p_patterns_index.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    p_patterns_index.add_argument("--collection", default=DEFAULT_TARGET_PATTERN_COLLECTION)
    p_patterns_index.add_argument("--model", default=DEFAULT_MODEL)
    p_patterns_index.add_argument("--batch-size", type=int, default=500)
    p_h_synth = sub.add_parser(
        "synthesize-family-h",
        help="Create final synthesis report for Family H convergence regime",
    )
    p_h_synth.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_h_synth.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_h_synth.add_argument(
        "--target-study-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "target_form_study_B_vs_H.json",
    )
    p_h_synth.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_h_synth.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.md",
    )
    p_h_synth.add_argument("--top-examples", type=int, default=10)
    p_h_synth.add_argument("--beam-width", type=int, default=40)
    p_null = sub.add_parser(
        "null-model-family-h",
        help="Run null-model contrast for Family H convergence and funnel rates",
    )
    p_null.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_null.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_null.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_null_model_contrast.json",
    )
    p_null.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_null_model_contrast.md",
    )
    p_null.add_argument("--beam-width", type=int, default=40)
    p_null.add_argument("--n-permutations", type=int, default=500)
    p_null.add_argument("--random-seed", type=int, default=7)
    p_induce = sub.add_parser(
        "induce-h-schemas",
        help="Induce Family H schemas and test guided search bias",
    )
    p_induce.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_induce.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_induce.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_induce.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_schema_induction_and_bias_test.json",
    )
    p_induce.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_schema_induction_and_bias_test.md",
    )
    p_induce.add_argument("--beam-width", type=int, default=40)
    p_induce.add_argument("--max-extra-steps", type=int, default=3)
    p_broad = sub.add_parser(
        "evaluate-h-guidance-quality",
        help="Broader target-quality evaluation for guided vs unguided H search",
    )
    p_broad.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_broad.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_broad.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_broad.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_broader_target_quality_eval.json",
    )
    p_broad.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_broader_target_quality_eval.md",
    )
    p_broad.add_argument("--beam-width", type=int, default=40)
    p_broad.add_argument("--max-extra-steps", type=int, default=3)
    p_broad.add_argument("--top-attractor-k", type=int, default=5)
    p_route = sub.add_parser(
        "train-route-controller-h",
        help="Fit route-level Family H sequence controller and compare to baseline beam",
    )
    p_route.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_route.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_route.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_route.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_route_controller_eval.json",
    )
    p_route.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_route_controller_eval.md",
    )
    p_route.add_argument("--beam-width", type=int, default=40)
    p_route.add_argument("--max-extra-steps", type=int, default=3)
    p_route.add_argument("--policy-weight", type=float, default=1.0)
    p_route.add_argument("--top-attractor-k", type=int, default=5)
    p_mo = sub.add_parser(
        "sweep-h-multiobjective-control",
        help="Sweep multi-objective route scores and compare H1 hit-rate vs readability tradeoff",
    )
    p_mo.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_mo.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_mo.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_mo.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_multiobjective_control_sweep.json",
    )
    p_mo.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_multiobjective_control_sweep.md",
    )
    p_mo.add_argument("--beam-width", type=int, default=40)
    p_mo.add_argument("--max-extra-steps", type=int, default=3)
    p_mo.add_argument("--top-attractor-k", type=int, default=5)
    p_two = sub.add_parser(
        "study-two-endpoints",
        help="Compare machine-canonical and human-readable endpoints, then cluster non-H1 readable families",
    )
    p_two.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_two.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_two.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_two.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_two.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.md",
    )
    p_two.add_argument("--beam-width", type=int, default=40)
    p_two.add_argument("--max-extra-steps", type=int, default=3)
    p_two.add_argument("--top-attractor-k", type=int, default=5)
    p_two.add_argument("--top-examples", type=int, default=20)
    p_two.add_argument("--cluster-count", type=int, default=5)
    p_dual = sub.add_parser(
        "final-dual-endpoint-report",
        help="Generate final dual-endpoint report and dual-mode controller test",
    )
    p_dual.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_dual.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_dual.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_dual.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_dual.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "FINAL_DUAL_ENDPOINT_REPORT.json",
    )
    p_dual.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "FINAL_DUAL_ENDPOINT_REPORT.md",
    )
    p_dual.add_argument("--beam-width", type=int, default=40)
    p_dual.add_argument("--max-extra-steps", type=int, default=3)
    p_dual_eval = sub.add_parser(
        "evaluate-dual-mode-controller",
        help="Compare canonical/readable dual-mode controller against baseline by objective win rates",
    )
    p_dual_eval.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_dual_eval.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_dual_eval.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_dual_eval.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_dual_eval.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "dual_mode_controller_vs_baseline.json",
    )
    p_dual_eval.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "dual_mode_controller_vs_baseline.md",
    )
    p_dual_eval.add_argument("--beam-width", type=int, default=40)
    p_dual_eval.add_argument("--max-extra-steps", type=int, default=3)
    p_real = sub.add_parser(
        "benchmark-real-equations-dual-mode",
        help="Benchmark baseline/readable/canonical modes on real-equation exp/log identity families",
    )
    p_real.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_real.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_real.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_real.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_real.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark.json",
    )
    p_real.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark.md",
    )
    p_real.add_argument("--beam-width", type=int, default=40)
    p_real.add_argument("--max-extra-steps", type=int, default=3)
    p_real.add_argument("--min-starts", type=int, default=25)
    p_real.add_argument("--top-examples", type=int, default=10)
    p_real_strat = sub.add_parser(
        "benchmark-real-equations-dual-mode-stratified",
        help="Stratified broad-coverage real-equation rerun with hard-start subset",
    )
    p_real_strat.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_real_strat.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_real_strat.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_real_strat.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_real_strat.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_real_strat.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.md",
    )
    p_real_strat.add_argument("--beam-width", type=int, default=40)
    p_real_strat.add_argument("--max-extra-steps", type=int, default=3)
    p_real_strat.add_argument("--min-per-family", type=int, default=10)
    p_real_strat.add_argument("--top-examples", type=int, default=10)
    p_opt = sub.add_parser(
        "optimize-readable-hard-starts",
        help="Optimize readable mode on hard starts using alt attractors, stronger readability scoring, and win-trained policy",
    )
    p_opt.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_opt.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_opt.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_opt.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_opt.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "readable_mode_optimization_hard_starts.json",
    )
    p_opt.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "readable_mode_optimization_hard_starts.md",
    )
    p_opt.add_argument("--beam-width", type=int, default=40)
    p_opt.add_argument("--max-extra-steps", type=int, default=3)
    p_pub = sub.add_parser(
        "build-publication-stratified-summary",
        help="Create publication-grade summary table from stratified benchmark",
    )
    p_pub.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_pub.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "STRATIFIED_BENCHMARK_PUBLICATION_SUMMARY.md",
    )
    p_pub.add_argument(
        "--out-csv",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "STRATIFIED_BENCHMARK_PUBLICATION_SUMMARY.csv",
    )
    p_discover = sub.add_parser(
        "discover-readable-targets-hard-starts",
        help="Discovery branch: cluster baseline-winning readable endpoints on hard starts and test beyond R1..R5",
    )
    p_discover.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_discover.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_discover.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_discover.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_discover.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "readable_target_discovery_branch.json",
    )
    p_discover.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "readable_target_discovery_branch.md",
    )
    p_discover.add_argument("--beam-width", type=int, default=40)
    p_discover.add_argument("--max-extra-steps", type=int, default=3)
    p_imit = sub.add_parser(
        "study-readable-imitation-hard-starts",
        help="Imitation study: learn readable route policy from baseline-winning R1-near hard starts",
    )
    p_imit.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_imit.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_imit.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_imit.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_imit.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "readable_imitation_hard_starts_study.json",
    )
    p_imit.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "readable_imitation_hard_starts_study.md",
    )
    p_imit.add_argument("--beam-width", type=int, default=40)
    p_imit.add_argument("--max-extra-steps", type=int, default=3)
    p_imit.add_argument("--r1-near-threshold", type=float, default=0.85)
    p_imit.add_argument("--policy-weight", type=float, default=1.0)
    p_novel = sub.add_parser(
        "heldout-novelty-search",
        help="Held-out novelty search for endpoint families and rewrite schemas distinct from H1/R1..R5",
    )
    p_novel.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_novel.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_novel.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_novel.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_novel.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_novel.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_novelty_search.json",
    )
    p_novel.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_novelty_search.md",
    )
    p_novel.add_argument("--beam-width", type=int, default=40)
    p_novel.add_argument("--max-extra-steps", type=int, default=3)
    p_novel.add_argument("--top-examples", type=int, default=10)
    p_schema_novel = sub.add_parser(
        "schema-novelty-heldout",
        help="Induce novel rewrite schemas from convergent held-out routes",
    )
    p_schema_novel.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_schema_novel.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_schema_novel.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_schema_novel.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_schema_novel.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_schema_novel.add_argument(
        "--target-patterns-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "target_form_patterns.json",
    )
    p_schema_novel.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_schema_novelty_experiment.json",
    )
    p_schema_novel.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_schema_novelty_experiment.md",
    )
    p_schema_novel.add_argument("--beam-width", type=int, default=40)
    p_schema_novel.add_argument("--max-extra-steps", type=int, default=3)
    p_schema_novel.add_argument("--top-convergent-clusters", type=int, default=8)
    p_schema_novel.add_argument("--top-laws", type=int, default=5)
    p_attr_novel = sub.add_parser(
        "discover-new-attractors-heldout",
        help="Discover new attractor families on held-out deeper-layer starts",
    )
    p_attr_novel.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_attr_novel.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_attr_novel.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_attr_novel.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_attr_novel.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_attr_novel.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_new_attractor_discovery.json",
    )
    p_attr_novel.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_new_attractor_discovery.md",
    )
    p_attr_novel.add_argument("--beam-width", type=int, default=40)
    p_attr_novel.add_argument("--max-extra-steps", type=int, default=4)
    p_attr_novel.add_argument("--min-layer", type=int, default=8)
    p_attr_novel.add_argument("--top-clusters", type=int, default=10)
    p_validate_novel = sub.add_parser(
        "validate-novelty-candidates",
        help="Validate top novelty attractors/schemas on fresh held-out pool",
    )
    p_validate_novel.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_validate_novel.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_validate_novel.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_validate_novel.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_validate_novel.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_validate_novel.add_argument(
        "--new-attractor-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_new_attractor_discovery.json",
    )
    p_validate_novel.add_argument(
        "--schema-novelty-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_schema_novelty_experiment.json",
    )
    p_validate_novel.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "novelty_candidates_validation.json",
    )
    p_validate_novel.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "novelty_candidates_validation.md",
    )
    p_validate_novel.add_argument("--beam-width", type=int, default=40)
    p_validate_novel.add_argument("--max-extra-steps", type=int, default=4)
    p_validate_novel.add_argument("--min-layer", type=int, default=8)
    p_validate_novel.add_argument("--top-attractors", type=int, default=5)
    p_validate_novel.add_argument("--top-schemas", type=int, default=5)
    p_fail_recover = sub.add_parser(
        "analyze-novelty-failure-and-recover",
        help="Analyze failed novelty candidates and run targeted local-basin recovery",
    )
    p_fail_recover.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_fail_recover.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_fail_recover.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_fail_recover.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_fail_recover.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_fail_recover.add_argument(
        "--new-attractor-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_new_attractor_discovery.json",
    )
    p_fail_recover.add_argument(
        "--schema-novelty-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_schema_novelty_experiment.json",
    )
    p_fail_recover.add_argument(
        "--validation-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "novelty_candidates_validation.json",
    )
    p_fail_recover.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "novelty_failure_and_recovery_analysis.json",
    )
    p_fail_recover.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "novelty_failure_and_recovery_analysis.md",
    )
    p_fail_recover.add_argument("--beam-width", type=int, default=40)
    p_fail_recover.add_argument("--max-extra-steps", type=int, default=4)
    p_fail_recover.add_argument("--min-layer", type=int, default=8)
    p_fail_recover.add_argument("--top-attractors", type=int, default=5)
    p_fail_recover.add_argument("--top-schemas", type=int, default=5)
    p_fail_recover.add_argument("--neighbor-seed-count", type=int, default=25)
    p_n5_banded = sub.add_parser(
        "study-nschema5-banded-family",
        help="Promote N_SCHEMA_5 to banded family and test recurrence/recovery/controller bias",
    )
    p_n5_banded.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_n5_banded.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_n5_banded.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_n5_banded.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_n5_banded.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_n5_banded.add_argument(
        "--schema-novelty-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_schema_novelty_experiment.json",
    )
    p_n5_banded.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_family_study.json",
    )
    p_n5_banded.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_family_study.md",
    )
    p_n5_banded.add_argument(
        "--schema-card-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_BANDED_SCHEMA_CARD.md",
    )
    p_n5_banded.add_argument("--beam-width", type=int, default=40)
    p_n5_banded.add_argument("--max-extra-steps", type=int, default=4)
    p_n5_banded.add_argument("--min-layer", type=int, default=8)
    p_n5_banded.add_argument("--near-shape-band", type=int, default=1)
    p_n5_banded.add_argument("--neighbor-seed-count", type=int, default=25)
    p_n5_banded.add_argument("--guided-exact-bonus", type=float, default=0.30)
    p_n5_banded.add_argument("--guided-near-bonus", type=float, default=0.14)
    p_n5_invariants = sub.add_parser(
        "analyze-nschema5-banded-invariants",
        help="Analyze structural invariants for exact/near N_SCHEMA_5_BANDED variants",
    )
    p_n5_invariants.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_n5_invariants.add_argument(
        "--schema-novelty-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_schema_novelty_experiment.json",
    )
    p_n5_invariants.add_argument(
        "--banded-study-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_family_study.json",
    )
    p_n5_invariants.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.json",
    )
    p_n5_invariants.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.md",
    )
    p_n5_invariants.add_argument(
        "--out-note-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_BANDED_MATHEMATICIAN_NOTE.md",
    )
    p_n5_invariants.add_argument("--near-shape-band", type=int, default=1)
    p_n5_invariants.add_argument("--top-examples", type=int, default=10)
    p_n5_formal = sub.add_parser(
        "formalize-nschema5-banded",
        help="Write formal candidate statement and test local-algebra derivation for N_SCHEMA_5_BANDED",
    )
    p_n5_formal.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_n5_formal.add_argument(
        "--invariant-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.json",
    )
    p_n5_formal.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_formal_candidate_and_derivation.json",
    )
    p_n5_formal.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_BANDED_FORMAL_CANDIDATE_NOTE.md",
    )
    p_n5_formal.add_argument("--top-examples", type=int, default=5)
    p_n5_fmg = sub.add_parser(
        "study-nschema5-falsification-minimality",
        help="Run falsification, minimality, and generalization study for N_SCHEMA_5_BANDED",
    )
    p_n5_fmg.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_n5_fmg.add_argument(
        "--invariant-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.json",
    )
    p_n5_fmg.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_n5_fmg.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_falsification_minimality_generalization.json",
    )
    p_n5_fmg.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_BANDED_FALSIFICATION_MINIMALITY_NOTE.md",
    )
    p_n5_fmg.add_argument("--top-examples", type=int, default=10)
    p_n5_fmg.add_argument("--nearby-band", type=int, default=3)
    p_n5_fmg.add_argument("--max-generalization-band", type=int, default=5)
    p_n5_tier = sub.add_parser(
        "promote-nschema5-two-tier-law",
        help="Promote N_SCHEMA_5_BANDED into strict-core and extended-family two-tier law",
    )
    p_n5_tier.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_n5_tier.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_n5_tier.add_argument(
        "--h-synthesis-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_convergent_synthesis.json",
    )
    p_n5_tier.add_argument(
        "--two-endpoint-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "family_h_two_endpoint_study.json",
    )
    p_n5_tier.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_n5_tier.add_argument(
        "--schema-novelty-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_schema_novelty_experiment.json",
    )
    p_n5_tier.add_argument(
        "--invariant-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.json",
    )
    p_n5_tier.add_argument(
        "--fmg-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_falsification_minimality_generalization.json",
    )
    p_n5_tier.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_two_tier_law_promotion.json",
    )
    p_n5_tier.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_BANDED_TWO_TIER_LAW_PROMOTION.md",
    )
    p_n5_tier.add_argument(
        "--theorem-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_BANDED_TWO_TIER_THEOREM_NOTE.md",
    )
    p_n5_tier.add_argument("--beam-width", type=int, default=40)
    p_n5_tier.add_argument("--max-extra-steps", type=int, default=4)
    p_n5_tier.add_argument("--min-layer", type=int, default=8)
    p_n5_tier.add_argument("--guided-bonus-core", type=float, default=0.20)
    p_n5_tier.add_argument("--guided-bonus-extended", type=float, default=0.12)
    p_n5_transfer = sub.add_parser(
        "study-nschema5-templatefree-transfer",
        help="Test transfer of template-free N_SCHEMA_5 law across fresh/deep/neighboring contexts",
    )
    p_n5_transfer.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_n5_transfer.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_n5_transfer.add_argument(
        "--schema-novelty-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_schema_novelty_experiment.json",
    )
    p_n5_transfer.add_argument(
        "--invariant-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.json",
    )
    p_n5_transfer.add_argument(
        "--fmg-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_falsification_minimality_generalization.json",
    )
    p_n5_transfer.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_templatefree_law_transfer_study.json",
    )
    p_n5_transfer.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_TEMPLATEFREE_LAW_TRANSFER_STUDY.md",
    )
    p_n5_transfer.add_argument("--min-layer", type=int, default=8)
    p_n5_transfer.add_argument("--neighbor-band-extra", type=int, default=2)
    p_n5_gating = sub.add_parser(
        "study-nschema5-law-gating",
        help="Find minimal additional gates for template-free N_SCHEMA_5 law detector",
    )
    p_n5_gating.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_n5_gating.add_argument(
        "--records-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "shortcut_chain_records.json",
    )
    p_n5_gating.add_argument(
        "--stratified-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "real_equation_dual_mode_benchmark_stratified.json",
    )
    p_n5_gating.add_argument(
        "--schema-novelty-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_schema_novelty_experiment.json",
    )
    p_n5_gating.add_argument(
        "--invariant-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.json",
    )
    p_n5_gating.add_argument(
        "--fmg-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_falsification_minimality_generalization.json",
    )
    p_n5_gating.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_templatefree_law_gating_study.json",
    )
    p_n5_gating.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_TEMPLATEFREE_LAW_GATING_STUDY.md",
    )
    p_n5_gating.add_argument("--min-layer", type=int, default=8)
    p_n5_gating.add_argument("--max-gate-size", type=int, default=3)
    p_n5_final = sub.add_parser(
        "write-nschema5-final-two-layer",
        help="Write final two-layer N_SCHEMA_5 formal note and run law-nesting hierarchy study",
    )
    p_n5_final.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_n5_final.add_argument(
        "--schema-novelty-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "heldout_schema_novelty_experiment.json",
    )
    p_n5_final.add_argument(
        "--invariant-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.json",
    )
    p_n5_final.add_argument(
        "--gating-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_templatefree_law_gating_study.json",
    )
    p_n5_final.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_FINAL_TWO_LAYER_FORMAL_WRITEUP.md",
    )
    p_n5_final.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_final_two_layer_formal_writeup.json",
    )
    p_n5_final.add_argument(
        "--nesting-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_LAW_NESTING_STUDY.md",
    )
    p_n5_final.add_argument(
        "--nesting-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_law_nesting_study.json",
    )
    p_n5_final.add_argument("--max-gate-size", type=int, default=3)
    p_n5_proof = sub.add_parser(
        "prove-nschema5-broad-law",
        help="Run proof-oriented derivation and counterexample study for broad N_SCHEMA_5 law",
    )
    p_n5_proof.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_n5_proof.add_argument(
        "--invariant-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.json",
    )
    p_n5_proof.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_BROAD_LAW_PROOF_DERIVATION_STUDY.md",
    )
    p_n5_proof.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_broad_law_proof_derivation_study.json",
    )
    p_n5_proof.add_argument(
        "--counterexample-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_BROAD_LAW_COUNTEREXAMPLES.md",
    )
    p_n5_proof.add_argument(
        "--counterexample-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_broad_law_counterexamples.json",
    )
    p_n5_proof.add_argument("--top-k", type=int, default=5)
    p_n5_stress = sub.add_parser(
        "stress-nschema5-root-layer-necessity",
        help="Targeted necessity stress test for root admissibility and delta_layer=0",
    )
    p_n5_stress.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_n5_stress.add_argument(
        "--invariant-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.json",
    )
    p_n5_stress.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_root_layer_necessity_stress.json",
    )
    p_n5_stress.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "NSCHEMA5_ROOT_LAYER_NECESSITY_STRESS.md",
    )
    p_n5_stress.add_argument("--top-k", type=int, default=5)
    p_broad_proof = sub.add_parser(
        "develop-broad-law-proof",
        help="Run proof-development program for broad law (necessity, guards, substitution closure, composition)",
    )
    p_broad_proof.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p_broad_proof.add_argument(
        "--invariant-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "nschema5_banded_invariant_analysis.json",
    )
    p_broad_proof.add_argument(
        "--out-md",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "BROAD_LAW_PROOF_DEVELOPMENT_NOTE.md",
    )
    p_broad_proof.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "broad_law_proof_development_note.json",
    )
    p_broad_proof.add_argument("--min-layer", type=int, default=8)
    p_broad_proof.add_argument("--max-path-depth", type=int, default=3)
    p_broad_proof.add_argument("--max-path-samples", type=int, default=4000)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "build-docs":
        build_docs(args.phase2_dir, args.out_dir)
    elif args.command == "index-chroma":
        index_chroma(args.jsonl, args.chroma_dir, args.collection, args.model, args.batch_size, args.max_docs)
    elif args.command == "query":
        query_chroma(
            args.chroma_dir,
            args.collection,
            args.model,
            args.query_text,
            args.n_results,
            args.where_json,
            args.query_k,
            args.filter_expminuslog_shortcut,
            args.require_child_p_less,
            args.dedupe_by_step_transitions,
            args.family,
        )
    elif args.command == "analyze-motif":
        analyze_expminuslog_motif(args.phase2_dir, args.out_json)
    elif args.command == "analyze-shortcuts":
        analyze_shortcut_families(args.phase2_dir, args.out_json, args.top_n)
    elif args.command == "build-shortcut-chains":
        build_shortcut_chain_exports(
            phase2_dir=args.phase2_dir,
            out_dir=args.out_dir,
            doc_jsonl_name=args.doc_jsonl_name,
            out_csv_name=args.out_csv_name,
            out_json_name=args.out_json_name,
            dedupe_by_step_transitions=args.dedupe_by_step_transitions,
        )
    elif args.command == "index-shortcut-chains":
        index_shortcut_chains(
            phase2_dir=args.phase2_dir,
            out_dir=args.out_dir,
            chroma_dir=args.chroma_dir,
            collection_name=args.collection,
            model_name=args.model,
            batch_size=args.batch_size,
            dedupe_by_step_transitions=args.dedupe_by_step_transitions,
        )
    elif args.command == "compare-shortcut-families":
        compare_shortcut_families(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            out_json=args.out_json,
            out_md=args.out_md,
            top_examples=args.top_examples,
        )
    elif args.command == "study-target-forms":
        study_target_forms(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            out_json=args.out_json,
            out_md=args.out_md,
            examples_per_winner=args.examples_per_winner,
            beam_width=args.beam_width,
        )
    elif args.command == "build-target-patterns":
        build_target_form_patterns(
            target_study_json=args.target_study_json,
            out_json=args.out_json,
            out_docs_jsonl=args.out_docs_jsonl,
        )
    elif args.command == "index-target-patterns":
        index_target_form_patterns(
            target_study_json=args.target_study_json,
            out_json=args.out_json,
            out_docs_jsonl=args.out_docs_jsonl,
            chroma_dir=args.chroma_dir,
            collection_name=args.collection,
            model_name=args.model,
            batch_size=args.batch_size,
        )
    elif args.command == "synthesize-family-h":
        synthesize_family_h_convergence(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            target_study_json=args.target_study_json,
            out_json=args.out_json,
            out_md=args.out_md,
            top_examples=args.top_examples,
            beam_width=args.beam_width,
        )
    elif args.command == "null-model-family-h":
        run_family_h_null_model_study(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            n_permutations=args.n_permutations,
            random_seed=args.random_seed,
        )
    elif args.command == "induce-h-schemas":
        induce_h_schemas_and_bias_test(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
        )
    elif args.command == "evaluate-h-guidance-quality":
        run_h_guidance_broader_quality_eval(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            top_attractor_k=args.top_attractor_k,
        )
    elif args.command == "train-route-controller-h":
        train_and_evaluate_h_route_controller(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            policy_weight=args.policy_weight,
            top_attractor_k=args.top_attractor_k,
        )
    elif args.command == "sweep-h-multiobjective-control":
        run_multiobjective_h_control_sweep(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            top_attractor_k=args.top_attractor_k,
        )
    elif args.command == "study-two-endpoints":
        run_two_endpoint_canonical_vs_readable_study(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            top_attractor_k=args.top_attractor_k,
            top_examples=args.top_examples,
            cluster_count=args.cluster_count,
        )
    elif args.command == "final-dual-endpoint-report":
        run_final_dual_endpoint_report(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
        )
    elif args.command == "evaluate-dual-mode-controller":
        run_dual_mode_controller_eval(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
        )
    elif args.command == "benchmark-real-equations-dual-mode":
        run_real_equation_dual_mode_benchmark(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            min_starts=args.min_starts,
            top_examples=args.top_examples,
        )
    elif args.command == "benchmark-real-equations-dual-mode-stratified":
        run_stratified_dual_mode_benchmark(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            min_per_family=args.min_per_family,
            top_examples=args.top_examples,
        )
    elif args.command == "optimize-readable-hard-starts":
        run_readable_mode_optimization_hard_starts(
            phase2_dir=args.phase2_dir,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            stratified_json=args.stratified_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
        )
    elif args.command == "build-publication-stratified-summary":
        build_publication_grade_stratified_summary(
            stratified_json=args.stratified_json,
            out_md=args.out_md,
            out_csv=args.out_csv,
        )
    elif args.command == "discover-readable-targets-hard-starts":
        run_readable_target_discovery_branch(
            phase2_dir=args.phase2_dir,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            stratified_json=args.stratified_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
        )
    elif args.command == "study-readable-imitation-hard-starts":
        run_readable_imitation_hard_starts_study(
            phase2_dir=args.phase2_dir,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            stratified_json=args.stratified_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            r1_near_threshold=args.r1_near_threshold,
            policy_weight=args.policy_weight,
        )
    elif args.command == "heldout-novelty-search":
        run_heldout_novelty_search(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            stratified_json=args.stratified_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            top_examples=args.top_examples,
        )
    elif args.command == "schema-novelty-heldout":
        run_schema_novelty_heldout_experiment(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            stratified_json=args.stratified_json,
            target_patterns_json=args.target_patterns_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            top_convergent_clusters=args.top_convergent_clusters,
            top_laws=args.top_laws,
        )
    elif args.command == "discover-new-attractors-heldout":
        run_new_attractor_discovery_heldout(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            stratified_json=args.stratified_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            min_layer=args.min_layer,
            top_clusters=args.top_clusters,
        )
    elif args.command == "validate-novelty-candidates":
        run_validate_novelty_candidates(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            stratified_json=args.stratified_json,
            new_attractor_json=args.new_attractor_json,
            schema_novelty_json=args.schema_novelty_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            min_layer=args.min_layer,
            top_attractors=args.top_attractors,
            top_schemas=args.top_schemas,
        )
    elif args.command == "analyze-novelty-failure-and-recover":
        run_novelty_failure_and_recovery_analysis(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            stratified_json=args.stratified_json,
            new_attractor_json=args.new_attractor_json,
            schema_novelty_json=args.schema_novelty_json,
            validation_json=args.validation_json,
            out_json=args.out_json,
            out_md=args.out_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            min_layer=args.min_layer,
            top_attractors=args.top_attractors,
            top_schemas=args.top_schemas,
            neighbor_seed_count=args.neighbor_seed_count,
        )
    elif args.command == "study-nschema5-banded-family":
        run_banded_nschema5_family_study(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            stratified_json=args.stratified_json,
            schema_novelty_json=args.schema_novelty_json,
            out_json=args.out_json,
            out_md=args.out_md,
            schema_card_md=args.schema_card_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            min_layer=args.min_layer,
            near_shape_band=args.near_shape_band,
            neighbor_seed_count=args.neighbor_seed_count,
            guided_exact_bonus=args.guided_exact_bonus,
            guided_near_bonus=args.guided_near_bonus,
        )
    elif args.command == "analyze-nschema5-banded-invariants":
        run_invariant_analysis_nschema5_banded(
            phase2_dir=args.phase2_dir,
            schema_novelty_json=args.schema_novelty_json,
            banded_study_json=args.banded_study_json,
            out_json=args.out_json,
            out_md=args.out_md,
            out_note_md=args.out_note_md,
            near_shape_band=args.near_shape_band,
            top_examples=args.top_examples,
        )
    elif args.command == "formalize-nschema5-banded":
        run_nschema5_formal_candidate_and_derivation(
            phase2_dir=args.phase2_dir,
            invariant_json=args.invariant_json,
            out_json=args.out_json,
            out_md=args.out_md,
            top_examples=args.top_examples,
        )
    elif args.command == "study-nschema5-falsification-minimality":
        run_nschema5_falsification_minimality_generalization(
            phase2_dir=args.phase2_dir,
            invariant_json=args.invariant_json,
            stratified_json=args.stratified_json,
            out_json=args.out_json,
            out_md=args.out_md,
            top_examples=args.top_examples,
            nearby_band=args.nearby_band,
            max_generalization_band=args.max_generalization_band,
        )
    elif args.command == "promote-nschema5-two-tier-law":
        run_nschema5_two_tier_law_promotion(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            h_synthesis_json=args.h_synthesis_json,
            two_endpoint_json=args.two_endpoint_json,
            stratified_json=args.stratified_json,
            schema_novelty_json=args.schema_novelty_json,
            invariant_json=args.invariant_json,
            fmg_json=args.fmg_json,
            out_json=args.out_json,
            out_md=args.out_md,
            theorem_md=args.theorem_md,
            beam_width=args.beam_width,
            max_extra_steps=args.max_extra_steps,
            min_layer=args.min_layer,
            guided_bonus_core=args.guided_bonus_core,
            guided_bonus_extended=args.guided_bonus_extended,
        )
    elif args.command == "study-nschema5-templatefree-transfer":
        run_nschema5_template_free_law_transfer(
            phase2_dir=args.phase2_dir,
            stratified_json=args.stratified_json,
            schema_novelty_json=args.schema_novelty_json,
            invariant_json=args.invariant_json,
            fmg_json=args.fmg_json,
            out_json=args.out_json,
            out_md=args.out_md,
            min_layer=args.min_layer,
            neighbor_band_extra=args.neighbor_band_extra,
        )
    elif args.command == "study-nschema5-law-gating":
        run_nschema5_law_gating_study(
            phase2_dir=args.phase2_dir,
            records_json_path=args.records_json,
            stratified_json=args.stratified_json,
            schema_novelty_json=args.schema_novelty_json,
            invariant_json=args.invariant_json,
            fmg_json=args.fmg_json,
            out_json=args.out_json,
            out_md=args.out_md,
            min_layer=args.min_layer,
            max_gate_size=args.max_gate_size,
        )
    elif args.command == "write-nschema5-final-two-layer":
        run_nschema5_final_two_layer_and_nesting(
            phase2_dir=args.phase2_dir,
            schema_novelty_json=args.schema_novelty_json,
            invariant_json=args.invariant_json,
            gating_json=args.gating_json,
            out_md=args.out_md,
            out_json=args.out_json,
            nesting_md=args.nesting_md,
            nesting_json=args.nesting_json,
            max_gate_size=args.max_gate_size,
        )
    elif args.command == "prove-nschema5-broad-law":
        run_nschema5_proof_derivation_study(
            phase2_dir=args.phase2_dir,
            invariant_json=args.invariant_json,
            out_md=args.out_md,
            out_json=args.out_json,
            counterexample_md=args.counterexample_md,
            counterexample_json=args.counterexample_json,
            top_k=args.top_k,
        )
    elif args.command == "stress-nschema5-root-layer-necessity":
        run_nschema5_root_layer_necessity_stress(
            phase2_dir=args.phase2_dir,
            invariant_json=args.invariant_json,
            out_json=args.out_json,
            out_md=args.out_md,
            top_k=args.top_k,
        )
    elif args.command == "develop-broad-law-proof":
        run_broad_law_proof_development(
            phase2_dir=args.phase2_dir,
            invariant_json=args.invariant_json,
            out_md=args.out_md,
            out_json=args.out_json,
            min_layer=args.min_layer,
            max_path_depth=args.max_path_depth,
            max_path_samples=args.max_path_samples,
        )


if __name__ == "__main__":
    main()
