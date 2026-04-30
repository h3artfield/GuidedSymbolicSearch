import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def to_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_stripes(stripes_csv: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    with stripes_csv.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            sid = (row.get("stripe_id") or "").strip()
            if sid:
                out[sid] = row
    return out


def load_unique_transitions(transitions_csv: Path, stripes: Dict[str, Dict[str, str]]):
    rows = []
    seen = set()
    with transitions_csv.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        for tr in r:
            tid = (tr.get("transition_id") or "").strip()
            if not tid or tid in seen:
                continue
            seen.add(tid)

            ps = (tr.get("parent_stripe_id") or "").strip()
            cs = (tr.get("child_stripe_id") or "").strip()
            pe = (stripes.get(ps, {}).get("example_expr_string") or "").strip()
            ce = (stripes.get(cs, {}).get("example_expr_string") or "").strip()
            if not pe or not ce:
                continue

            root_adm = pe.startswith("P[") and ce.startswith("P[")
            dl = to_float(tr.get("delta_layer"))
            layer_adm = abs(dl) <= 1e-9 if dl is not None else True

            dhead = to_float(tr.get("delta_head_count_p"))
            dtot = to_float(tr.get("delta_total_log_count"))
            dpos = to_float(tr.get("delta_positive_log_count"))
            dneg = to_float(tr.get("delta_negative_log_count"))

            a1 = dhead is not None and abs(dhead + 1.0) <= 1e-9
            a4 = (
                dtot is not None
                and dpos is not None
                and dneg is not None
                and abs(dtot) <= 1e-9
                and abs(dpos) <= 1e-9
                and abs(dneg) <= 1e-9
            )

            rows.append(
                {
                    "tid": tid,
                    "p": ps,
                    "c": cs,
                    "rootadm": root_adm,
                    "layeradm": layer_adm,
                    "dhead": dhead,
                    "dtot": dtot,
                    "dpos": dpos,
                    "dneg": dneg,
                    "a1": a1,
                    "a4": a4,
                }
            )
    return rows


def compute_mixed_support(rows):
    by_parent: Dict[str, list] = {}
    for r in rows:
        by_parent.setdefault(r["p"], []).append(r)

    def is_broad(x) -> bool:
        return bool(x["rootadm"] and x["layeradm"] and x["a1"] and x["a4"])

    bnb_total = 0
    bnb_pres = 0
    for t1 in rows:
        if not is_broad(t1):
            continue
        for t2 in by_parent.get(t1["c"], []):
            if is_broad(t2):
                continue
            for t3 in by_parent.get(t2["c"], []):
                if not is_broad(t3):
                    continue
                bnb_total += 1
                dh = (t1["dhead"] or 0) + (t2["dhead"] or 0) + (t3["dhead"] or 0)
                dt = (t1["dtot"] or 0) + (t2["dtot"] or 0) + (t3["dtot"] or 0)
                dp = (t1["dpos"] or 0) + (t2["dpos"] or 0) + (t3["dpos"] or 0)
                dn = (t1["dneg"] or 0) + (t2["dneg"] or 0) + (t3["dneg"] or 0)
                if abs(dh + 2.0) <= 1e-9 and abs(dt) <= 1e-9 and abs(dp) <= 1e-9 and abs(dn) <= 1e-9:
                    bnb_pres += 1

    bnnb_total = 0
    bnnb_pres = 0
    for t1 in rows:
        if not is_broad(t1):
            continue
        for t2 in by_parent.get(t1["c"], []):
            if is_broad(t2):
                continue
            for t3 in by_parent.get(t2["c"], []):
                if is_broad(t3):
                    continue
                for t4 in by_parent.get(t3["c"], []):
                    if not is_broad(t4):
                        continue
                    bnnb_total += 1
                    dh = (t1["dhead"] or 0) + (t2["dhead"] or 0) + (t3["dhead"] or 0) + (t4["dhead"] or 0)
                    dt = (t1["dtot"] or 0) + (t2["dtot"] or 0) + (t3["dtot"] or 0) + (t4["dtot"] or 0)
                    dp = (t1["dpos"] or 0) + (t2["dpos"] or 0) + (t3["dpos"] or 0) + (t4["dpos"] or 0)
                    dn = (t1["dneg"] or 0) + (t2["dneg"] or 0) + (t3["dneg"] or 0) + (t4["dneg"] or 0)
                    if abs(dh + 2.0) <= 1e-9 and abs(dt) <= 1e-9 and abs(dp) <= 1e-9 and abs(dn) <= 1e-9:
                        bnnb_pres += 1

    return {
        "bnb_total": bnb_total,
        "bnb_preserve": bnb_pres,
        "bnnb_total": bnnb_total,
        "bnnb_preserve": bnnb_pres,
    }


def emit_lean(cert: Dict[str, Any], out_path: Path) -> None:
    f = cert["facts"]
    w11 = cert["witnesses"]["lemma11"]
    w12 = cert["witnesses"]["lemma12"]
    s = cert["sources"]
    text = f"""namespace BroadLawCertData

def proofJsonSha256 : String := "{s["proof_json"]["sha256"]}"
def transitionsCsvSha256 : String := "{s["transitions_csv"]["sha256"]}"
def stripesCsvSha256 : String := "{s["stripes_csv"]["sha256"]}"

def admissibleDomainN : Nat := {f["lemma11_counts"]["admissible_domain_n"]}
def a1MissingCounterexamplesN : Nat := {f["lemma11_counts"]["counterexamples_n"]}
def a4MissingCounterexamplesN : Nat := {f["lemma12_counts"]["counterexamples_n"]}
def sigmaAlphaSamplesN : Nat := {f["sigma_alpha_sample_closure"]["samples_n"]}

def mixedBnbTotal : Nat := {f["mixed_support"]["bnb_total"]}
def mixedBnbPreserve : Nat := {f["mixed_support"]["bnb_preserve"]}
def mixedBnnbTotal : Nat := {f["mixed_support"]["bnnb_total"]}
def mixedBnnbPreserve : Nat := {f["mixed_support"]["bnnb_preserve"]}

def lemma11TransitionId : String := "{w11["transition_id"]}"
def lemma11SrcProdRoot : Bool := {"true" if w11["src_prod_root"] else "false"}
def lemma11DstProdRoot : Bool := {"true" if w11["dst_prod_root"] else "false"}
def lemma11Dlayer : Int := {w11["dlayer"]}
def lemma11Dhp : Int := {w11["dhp"]}
def lemma11Dlt : Int := {w11["dlt"]}
def lemma11Dlp : Int := {w11["dlp"]}
def lemma11Dln : Int := {w11["dln"]}

def lemma12TransitionId : String := "{w12["transition_id"]}"
def lemma12SrcProdRoot : Bool := {"true" if w12["src_prod_root"] else "false"}
def lemma12DstProdRoot : Bool := {"true" if w12["dst_prod_root"] else "false"}
def lemma12Dlayer : Int := {w12["dlayer"]}
def lemma12Dhp : Int := {w12["dhp"]}
def lemma12Dlt : Int := {w12["dlt"]}
def lemma12Dlp : Int := {w12["dlp"]}
def lemma12Dln : Int := {w12["dln"]}

end BroadLawCertData
"""
    out_path.write_text(text, encoding="utf-8")


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    cert_path = repo / "mechanization" / "certificates" / "broadlaw_empirical_certificate.json"
    out_lean = repo / "mechanization" / "EmpiricalCertificateData.lean"
    audit_log = repo / "mechanization" / "certificates" / "broadlaw_empirical_audit_log.json"

    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    src = cert["sources"]

    proof_json = Path(src["proof_json"]["path"])
    transitions_csv = Path(src["transitions_csv"]["path"])
    stripes_csv = Path(src["stripes_csv"]["path"])

    audit: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "certificate_path": str(cert_path),
        "outputs": {
            "lean_data_path": str(out_lean),
            "audit_log_path": str(audit_log),
        },
        "hash_checks": {},
        "proof_json_checks": {},
        "mixed_support_check": {},
        "witness_checks": {},
    }

    # Hash validation
    for k, p in (("proof_json", proof_json), ("transitions_csv", transitions_csv), ("stripes_csv", stripes_csv)):
        got = sha256_file(p)
        expected = src[k]["sha256"]
        audit["hash_checks"][k] = {
            "path": str(p),
            "expected_sha256": expected,
            "actual_sha256": got,
            "match": got == expected,
        }
        if got != expected:
            raise RuntimeError(f"Hash mismatch for {k}: expected {expected}, got {got}")

    # Parsed count validation from proof JSON
    pj = json.loads(proof_json.read_text(encoding="utf-8"))
    f = cert["facts"]
    admissible_n_ok = pj["section1_necessity_sufficiency_A1_A4"]["admissible_domain_n"] == f["lemma11_counts"]["admissible_domain_n"]
    a1_n_ok = pj["section1_necessity_sufficiency_A1_A4"]["A1_missing_counterexamples_n"] == f["lemma11_counts"]["counterexamples_n"]
    a4_n_ok = pj["section1_necessity_sufficiency_A1_A4"]["A4_missing_counterexamples_n"] == f["lemma12_counts"]["counterexamples_n"]
    sigma_n_ok = pj["section3_substitution_closure"]["samples_n"] == f["sigma_alpha_sample_closure"]["samples_n"]
    audit["proof_json_checks"] = {
        "admissible_domain_n": {
            "expected": f["lemma11_counts"]["admissible_domain_n"],
            "actual": pj["section1_necessity_sufficiency_A1_A4"]["admissible_domain_n"],
            "match": admissible_n_ok,
        },
        "A1_missing_counterexamples_n": {
            "expected": f["lemma11_counts"]["counterexamples_n"],
            "actual": pj["section1_necessity_sufficiency_A1_A4"]["A1_missing_counterexamples_n"],
            "match": a1_n_ok,
        },
        "A4_missing_counterexamples_n": {
            "expected": f["lemma12_counts"]["counterexamples_n"],
            "actual": pj["section1_necessity_sufficiency_A1_A4"]["A4_missing_counterexamples_n"],
            "match": a4_n_ok,
        },
        "sigma_alpha_samples_n": {
            "expected": f["sigma_alpha_sample_closure"]["samples_n"],
            "actual": pj["section3_substitution_closure"]["samples_n"],
            "match": sigma_n_ok,
        },
    }
    if not admissible_n_ok:
        raise RuntimeError("admissible_domain_n mismatch vs proof JSON")
    if not a1_n_ok:
        raise RuntimeError("A1_missing_counterexamples_n mismatch vs proof JSON")
    if not a4_n_ok:
        raise RuntimeError("A4_missing_counterexamples_n mismatch vs proof JSON")
    if not sigma_n_ok:
        raise RuntimeError("sigma_alpha samples mismatch vs proof JSON")

    # Parsed mixed support validation
    stripes = load_stripes(stripes_csv)
    rows = load_unique_transitions(transitions_csv, stripes)
    mixed = compute_mixed_support(rows)
    audit["mixed_support_check"] = {
        "expected": f["mixed_support"],
        "actual": mixed,
        "match": mixed == f["mixed_support"],
    }
    if mixed != f["mixed_support"]:
        raise RuntimeError(f"mixed support mismatch: expected {f['mixed_support']}, got {mixed}")

    # Witness validation by transition id and parsed values
    by_tid = {r["tid"]: r for r in rows}
    for key in ("lemma11", "lemma12"):
        w = cert["witnesses"][key]
        tid = w["transition_id"]
        if tid not in by_tid:
            raise RuntimeError(f"{key} witness transition id missing: {tid}")
        r = by_tid[tid]
        expected = {
            "src_prod_root": r["rootadm"],  # rootadm already requires both src and dst product-root
            "dst_prod_root": r["rootadm"],
            "dlayer": 0 if r["layeradm"] else 1,
            "dhp": int(r["dhead"] if r["dhead"] is not None else 0),
            "dlt": int(r["dtot"] if r["dtot"] is not None else 0),
            "dlp": int(r["dpos"] if r["dpos"] is not None else 0),
            "dln": int(r["dneg"] if r["dneg"] is not None else 0),
        }
        field_checks = {}
        for fld, val in expected.items():
            field_checks[fld] = {"expected": w[fld], "actual": val, "match": (w[fld] == val)}
            if w[fld] != val:
                raise RuntimeError(f"{key} witness field mismatch for {fld}: expected {val}, got {w[fld]}")
        audit["witness_checks"][key] = {
            "transition_id": tid,
            "exists_in_dataset": True,
            "field_checks": field_checks,
            "all_fields_match": all(fc["match"] for fc in field_checks.values()),
        }

    emit_lean(cert, out_lean)
    out_lean_hash = sha256_file(out_lean)
    audit["outputs"]["lean_data_sha256"] = out_lean_hash
    audit["overall_pass"] = True
    audit_log.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"certificate OK; wrote {out_lean}")
    print(f"audit log OK; wrote {audit_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
