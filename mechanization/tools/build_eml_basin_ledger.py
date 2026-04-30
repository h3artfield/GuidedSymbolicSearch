import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def as_lean_bool(v: bool) -> str:
    return "true" if v else "false"


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    outputs = repo / "phase2_outputs"

    two_path = outputs / "family_h_two_endpoint_study_wider_deeper.json"
    novelty_path = outputs / "heldout_novelty_search_wider_deeper.json"
    attractor_path = outputs / "heldout_new_attractor_discovery_wider_deeper.json"
    validation_path = outputs / "novelty_candidates_validation_wider_deeper.json"

    two = json.loads(two_path.read_text(encoding="utf-8"))
    novelty = json.loads(novelty_path.read_text(encoding="utf-8"))
    attractor = json.loads(attractor_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))

    clusters = two["non_h1_high_readability_clusters"]["clusters"]
    cluster_ids = [c["cluster_id"] for c in clusters]
    cluster_member_counts = {c["cluster_id"]: int(c["member_count"]) for c in clusters}
    expected_r_ids = ["R1", "R2", "R3", "R4", "R5"]

    objective_sep = two["is_h1_best_canonical_but_not_best_readable"]
    concentration = novelty["baseline_vs_canonical"]["convergence_concentration"]

    robust = validation["robust_novelty"]
    robust_attractors_n = len(robust.get("attractors", []))
    robust_schemas_n = len(robust.get("schemas", []))

    basin_count_target_met = (
        sorted(cluster_ids) == expected_r_ids
        and objective_sep.get("canonical_best_family_by_quality") == "H1_exact"
    )
    contraction_stable = (
        concentration["canonical"]["hhi"] > concentration["baseline"]["hhi"]
        and concentration["canonical"]["top_cluster_share"] > concentration["baseline"]["top_cluster_share"]
        and concentration["canonical"]["effective_clusters"] < concentration["baseline"]["effective_clusters"]
    )
    novelty_still_not_robust = robust_attractors_n == 0 and robust_schemas_n == 0
    objective_separation_persists = bool(objective_sep.get("value", False))

    cert = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "two_endpoint_json": {
                "path": str(two_path),
                "sha256": sha256_file(two_path),
            },
            "heldout_novelty_json": {
                "path": str(novelty_path),
                "sha256": sha256_file(novelty_path),
            },
            "new_attractor_json": {
                "path": str(attractor_path),
                "sha256": sha256_file(attractor_path),
            },
            "novelty_validation_json": {
                "path": str(validation_path),
                "sha256": sha256_file(validation_path),
            },
        },
        "membership_criteria": {
            "H1": {
                "family_label": "H1_exact",
                "rule": "Exact H1 canonical family assignment from two-endpoint study.",
            },
            "R_families": {
                "cluster_ids": expected_r_ids,
                "rule": "Cluster assignment in non_h1_high_readability_clusters from wider/deeper two-endpoint study.",
            },
        },
        "frozen_basins": {
            "h1_best_quality_family": two["objective_1_machine_canonical"]["best_endpoint_family_by_quality"],
            "r_cluster_ids": cluster_ids,
            "r_cluster_member_counts": cluster_member_counts,
        },
        "recurrence_checks": {
            "starts_tested_two_endpoint": int(two["starts_tested"]),
            "heldout_starts_used": int(novelty["heldout_pool"]["heldout_starts_used"]),
            "heldout_deeper_starts_used": int(attractor["heldout_setup"]["heldout_deeper_starts_used"]),
            "fresh_pool_size": int(validation["fresh_pool"]["size"]),
        },
        "objective_separation": {
            "h1_best_canonical_not_readable": bool(objective_sep["value"]),
            "canonical_best_family_by_quality": objective_sep["canonical_best_family_by_quality"],
            "readable_best_family_by_quality": objective_sep["readable_best_family_by_quality"],
            "canonical_exact_h1_rate": float(two["objective_1_machine_canonical"]["exact_h1_rate"]),
            "readable_exact_h1_rate": float(two["objective_2_human_readable"]["exact_h1_rate"]),
        },
        "geometry_contraction": {
            "baseline_hhi": float(concentration["baseline"]["hhi"]),
            "canonical_hhi": float(concentration["canonical"]["hhi"]),
            "baseline_effective_clusters": float(concentration["baseline"]["effective_clusters"]),
            "canonical_effective_clusters": float(concentration["canonical"]["effective_clusters"]),
            "baseline_top_cluster_share": float(concentration["baseline"]["top_cluster_share"]),
            "canonical_top_cluster_share": float(concentration["canonical"]["top_cluster_share"]),
        },
        "out_of_sample_validation_status": {
            "robust_attractors_n": robust_attractors_n,
            "robust_schemas_n": robust_schemas_n,
            "stable_attractor_ids": robust.get("attractors", []),
            "stable_schema_ids": robust.get("schemas", []),
        },
        "phase2_checks": {
            "basin_count_target_met_H1_plus_R1_to_R5": basin_count_target_met,
            "canonical_contraction_metrics_stable_direction": contraction_stable,
            "novelty_attractors_still_fail_robustness": novelty_still_not_robust,
            "h1_r_objective_separation_persists": objective_separation_persists,
        },
    }

    cert_json_path = repo / "mechanization" / "certificates" / "eml_basin_ledger_certificate.json"
    cert_md_path = repo / "mechanization" / "certificates" / "eml_basin_ledger.md"
    lean_data_path = repo / "mechanization" / "EMLBasinLedgerData.lean"

    cert_json_path.write_text(json.dumps(cert, indent=2), encoding="utf-8")

    md = []
    md.append("# EML Basin Ledger (Certificate-backed)")
    md.append("")
    md.append("## Frozen basins")
    md.append(f"- H1 best canonical quality family: `{cert['frozen_basins']['h1_best_quality_family']}`")
    md.append(f"- Readable clusters frozen: `{', '.join(cert['frozen_basins']['r_cluster_ids'])}`")
    md.append(
        "- Cluster member counts: "
        + ", ".join(f"{k}={v}" for k, v in cert["frozen_basins"]["r_cluster_member_counts"].items())
    )
    md.append("")
    md.append("## Objective separation")
    md.append(f"- H1 best canonical but not readable: `{cert['objective_separation']['h1_best_canonical_not_readable']}`")
    md.append(f"- canonical exact H1 rate: `{cert['objective_separation']['canonical_exact_h1_rate']:.6f}`")
    md.append(f"- readable exact H1 rate: `{cert['objective_separation']['readable_exact_h1_rate']:.6f}`")
    md.append("")
    md.append("## Contraction geometry")
    md.append(
        f"- HHI baseline -> canonical: `{cert['geometry_contraction']['baseline_hhi']:.6f}` -> `{cert['geometry_contraction']['canonical_hhi']:.6f}`"
    )
    md.append(
        "- effective clusters baseline -> canonical: "
        f"`{cert['geometry_contraction']['baseline_effective_clusters']:.6f}` -> "
        f"`{cert['geometry_contraction']['canonical_effective_clusters']:.6f}`"
    )
    md.append(
        "- top-cluster share baseline -> canonical: "
        f"`{cert['geometry_contraction']['baseline_top_cluster_share']:.6f}` -> "
        f"`{cert['geometry_contraction']['canonical_top_cluster_share']:.6f}`"
    )
    md.append("")
    md.append("## Out-of-sample novelty robustness")
    md.append(f"- robust_attractors_n: `{cert['out_of_sample_validation_status']['robust_attractors_n']}`")
    md.append(f"- robust_schemas_n: `{cert['out_of_sample_validation_status']['robust_schemas_n']}`")
    md.append("")
    md.append("## Phase-2 checks")
    for k, v in cert["phase2_checks"].items():
        md.append(f"- {k}: `{v}`")
    md.append("")
    md.append("## Source hashes")
    for src_name, src in cert["sources"].items():
        md.append(f"- {src_name}: `{src['sha256']}`")

    cert_md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    lean = f"""namespace EMLBasinLedgerData

def startsTestedTwoEndpoint : Nat := {cert['recurrence_checks']['starts_tested_two_endpoint']}
def heldoutStartsUsed : Nat := {cert['recurrence_checks']['heldout_starts_used']}
def heldoutDeeperStartsUsed : Nat := {cert['recurrence_checks']['heldout_deeper_starts_used']}
def freshPoolSize : Nat := {cert['recurrence_checks']['fresh_pool_size']}

def h1BestCanonicalNotReadable : Bool := {as_lean_bool(cert['objective_separation']['h1_best_canonical_not_readable'])}
def canonicalExactH1RateMilli : Nat := {int(round(cert['objective_separation']['canonical_exact_h1_rate'] * 1000))}
def readableExactH1RateMilli : Nat := {int(round(cert['objective_separation']['readable_exact_h1_rate'] * 1000))}

def rClusterCount : Nat := {len(cert['frozen_basins']['r_cluster_ids'])}
def r1Count : Nat := {cert['frozen_basins']['r_cluster_member_counts'].get('R1', 0)}
def r2Count : Nat := {cert['frozen_basins']['r_cluster_member_counts'].get('R2', 0)}
def r3Count : Nat := {cert['frozen_basins']['r_cluster_member_counts'].get('R3', 0)}
def r4Count : Nat := {cert['frozen_basins']['r_cluster_member_counts'].get('R4', 0)}
def r5Count : Nat := {cert['frozen_basins']['r_cluster_member_counts'].get('R5', 0)}

def baselineHhiMilli : Nat := {int(round(cert['geometry_contraction']['baseline_hhi'] * 1000))}
def canonicalHhiMilli : Nat := {int(round(cert['geometry_contraction']['canonical_hhi'] * 1000))}
def baselineTopShareMilli : Nat := {int(round(cert['geometry_contraction']['baseline_top_cluster_share'] * 1000))}
def canonicalTopShareMilli : Nat := {int(round(cert['geometry_contraction']['canonical_top_cluster_share'] * 1000))}
def baselineEffectiveClustersMilli : Nat := {int(round(cert['geometry_contraction']['baseline_effective_clusters'] * 1000))}
def canonicalEffectiveClustersMilli : Nat := {int(round(cert['geometry_contraction']['canonical_effective_clusters'] * 1000))}

def robustAttractorsN : Nat := {cert['out_of_sample_validation_status']['robust_attractors_n']}
def robustSchemasN : Nat := {cert['out_of_sample_validation_status']['robust_schemas_n']}

def basinCountTargetMet : Bool := {as_lean_bool(cert['phase2_checks']['basin_count_target_met_H1_plus_R1_to_R5'])}
def contractionStableDirection : Bool := {as_lean_bool(cert['phase2_checks']['canonical_contraction_metrics_stable_direction'])}
def noveltyStillNotRobust : Bool := {as_lean_bool(cert['phase2_checks']['novelty_attractors_still_fail_robustness'])}
def objectiveSeparationPersists : Bool := {as_lean_bool(cert['phase2_checks']['h1_r_objective_separation_persists'])}

end EMLBasinLedgerData
"""
    lean_data_path.write_text(lean, encoding="utf-8")

    print(f"Wrote certificate JSON: {cert_json_path}")
    print(f"Wrote ledger Markdown: {cert_md_path}")
    print(f"Wrote Lean data module: {lean_data_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
