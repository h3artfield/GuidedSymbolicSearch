# Mechanized Broad-Law Theorem Candidate

### Structural Laws of EML-Generated Expressions  
### (Compression and Canonicalization in EML Rewrite Space)

## External Review Submission Packet

Prepared from current checked project state in `mechanization/`.

Framing statement:

**A mechanized broad-law theorem candidate with explicit certificate-backed empirical dependencies and no Lean axioms remaining in the checked source.**

---

## Table of Contents

1. [Abstract](#abstract)
2. [Section 00: Positioning Relative to EML Universality](#section-00-positioning-relative-to-eml-universality)
3. [Section 01: Executive Summary (One Page)](#section-01-executive-summary-one-page)
4. [Section 02: Theorem Summary for Mathematicians](#section-02-theorem-summary-for-mathematicians)
5. [Section 03: Mechanization Status (One Pager)](#section-03-mechanization-status-one-pager)
6. [Section 04: Explicit Trust-Boundary Note](#section-04-explicit-trust-boundary-note)
7. [Section 05: Strongest Validated Claims vs Open Proof Gaps](#section-05-strongest-validated-claims-vs-open-proof-gaps)
8. [Section 06: What Is Actually Proved? (2-Minute Reviewer Note)](#section-06-what-is-actually-proved-2-minute-reviewer-note)
9. [Section 07: Gap-Closing Results](#section-07-gap-closing-results)
10. [Section 08: Reviewer Critique Response: Rewrite-Semantics Upgrade](#section-08-reviewer-critique-response-rewrite-semantics-upgrade)
11. [Appendix A: Artifact List, Paths, and Exact Commands](#appendix-a-artifact-list-paths-and-exact-commands)
12. [Appendix B: References](#appendix-b-references)

---

## Abstract

This work studies the rewrite dynamics of expressions generated from the EML operator, eml(x, y) = exp(x) − log(y). Building on EML’s role as a universal generative primitive, we investigate whether its reachable expression space has measurable organization. The central finding is that EML rewrite space is not uniformly predictable at every descriptive scale: intermediate structural features predict terminal basin identity significantly better than coarse summaries, richer over-detailed features, and dimension-matched shuffled controls. This suggests that EML rewrite dynamics possess a natural information scale where global structure becomes visible.

From that scale-sensitive view, we identify a broader rewrite-space architecture: local compression mechanics, canonical and readable endpoint basins, controller-induced contraction, and a mechanized candidate law for product-head compression with log-mass conservation. The result is a developing theory of EML rewrite space in which local symbolic laws, global attractor basins, and multi-scale predictability fit into one framework: EML provides the grammar, while rewrite dynamics reveal the geometry of that grammar.

---

## Section 00: Positioning Relative to EML Universality

### Related Work / Foundation

Prior result (foundation): the EML operator  
`eml(x, y) = exp(x) - log(y)`  
was reported as expressively universal for a scientific-calculator basis ([EML 2026], arXiv:2603.21852).

### Positioning statement

1. **Prior result:** EML gives a single binary primitive capable of generating a broad scientific-calculator basis.
2. **Our contribution:** We do not claim to rediscover EML universality; we study rewrite geometry of EML-generated expression space.
3. **Main extension:** We identify a local product-head compression mechanism governed by `A1 + A4`:
   - one-unit product-head compression,
   - log-mass conservation.
4. **Interpretation:** The EML paper gives the grammar; this work studies the dynamics of that grammar.
5. **Strongest current claim:** A mechanized broad-law theorem candidate for local compression behavior in EML-generated rewrite space, with certificate-backed empirical dependencies and a Lean-checked formal core.

To our knowledge, prior work has not focused on rewrite dynamics or invariant structure of EML-generated expressions.

---

## Section 01: Executive Summary (One Page)

## What this project now claims

The project has advanced from an empirical law candidate to a **mechanized broad-law theorem candidate** in Lean, with a clearly separated empirical layer imported through validated certificates, built on the EML universality foundation ([EML 2026]).

Core framing:

- **Mechanistic core:** `A1 + A4` (one-unit product-head compression + log-mass conservation).
- **Applicability regime:** admissible product-rooted/local transitions (`RootAdm`, `LayerAdm`).
- **Mixed composition upgrade:** non-broad inserted segments are permitted if they are **block-neutral** in the relevant delta channels.

## What is formally checked now

- Lean project builds successfully with `.\check.ps1`.
- No Lean `axiom` declarations remain in checked source files.
- Core algebra/path lemmas and composition propositions are proved in Lean.
- Empirical dependencies are imported via generated Lean constants and then used in ordinary Lean theorems.

## What is certificate-backed

Empirical facts are carried through:

- source-hash-anchored certificate JSON,
- validator/generator script,
- generated Lean constants module,
- machine-readable audit log of hash checks, parsed fact checks, mixed-support checks, and witness checks.

This converts the empirical layer from opaque assumptions into a reproducible, inspectable import pipeline.

## Why this matters for external review

Reviewers can now separate:

- proof-kernel mathematics (Lean-proved),
- data-dependent claims (certificate-backed),
- open theorem gaps (explicitly listed).

This avoids conflating formal theorem content with empirical support.

## Bottom line

The current artifact is a credible **theorem-candidate package**:

- mechanized where symbolic structure is mature,
- explicit and audited where empirical dependence remains,
- transparent about unresolved global claims.

---

## Section 02: Theorem Summary for Mathematicians

## Foundation (prior work)

The EML operator  
`eml(x, y) = exp(x) - log(y)`  
has been reported as expressively universal for a scientific-calculator basis ([EML 2026], arXiv:2603.21852).

This document does not claim a new universal primitive; it studies rewrite laws inside that generated expression universe.

## Candidate law (broad layer)

Let `t` be a local transition with delta observables on:

- product-head count (`dhp`),
- total/positive/negative log counts (`dlt`, `dlp`, `dln`),
- layer (`dlayer`).

Define:

- `A1(t) : dhp(t) = -1`,
- `A4(t) : dlt(t)=dlp(t)=dln(t)=0`,
- `Core(t) := A1(t) ∧ A4(t)`,
- `Adm(t) := RootAdm(t) ∧ LayerAdm(t)`.

**Broad-law statement (domain-restricted form):**

If `Adm(t)` and `Core(t)`, then `t` is a local one-unit product-head compression with exact log-mass conservation.

## Composition (current strongest mechanized side condition)

For anchored mixed paths:

- anchor transitions satisfy broad-law conditions,
- inserted non-core segments are block-neutral:
  `Δ(head)=Δ(total_log)=Δ(pos_log)=Δ(neg_log)=0`.

Then anchor-level invariants compose additively exactly as in broad-closed paths.

## Relationship to selective families

`N_SCHEMA_5` is treated as an operator/context-gated selective subfamily of the broad mechanism (generator vs detector split).

## Status of theorem components

- Symbolic delta algebra and composition under stated side conditions: mechanized in Lean.
- Empirical necessity/counterexample and support-count claims: imported via audited certificates.
- Global claims still open:
  - guard necessity/non-necessity beyond regime framing,
  - full substitution closure,
  - unrestricted arbitrary-length mixed-rule theorem without current side condition.

---

## Section 03: Mechanization Status (One Pager)

## Fully Proved in Lean

- Object model and predicates:
  - `Expr`, `Transition`, `Delta`, `A1`, `A4`, `Core`, `Adm`, `R`.
- Delta and path algebra:
  - `zero_add_delta`, `add_zero_delta`, `add_assoc_delta`,
  - `deltaSum_append`, `pathDelta_append`.
- Broad-path theorem stack:
  - `broadPath_head_sum`,
  - `broadPath_dlt_zero`,
  - `broadPath_dlp_zero`,
  - `broadPath_dln_zero`,
  - `broadClosedComposition`.
- Mixed-path theorem stack:
  - `blocksDelta_*_zero` lemmas,
  - `weakenedMixedComposition` under block-neutral inserted segments.

## Proved Modulo Imported Certificates

Lean theorems over imported certificate constants:

- `lemma11_counterexample_exists`
- `lemma12_counterexample_exists`
- `lemma11_counts`
- `lemma12_counts`
- `sigmaAlpha_sample_closure`
- `mixedPath_BNB_support`
- `mixedPath_BNNB_support`

Additional Lean consistency layer:

- positivity and bound checks on imported counts/support values,
- witness-to-count consistency conjunctions,
- imported-summary internal consistency theorem.

## Still Open

- Global theorem-level necessity/non-necessity of admissibility guards.
- Full substitution-closure theorem beyond current restricted classes.
- Unrestricted arbitrary-length mixed-rule composition theorem.
- In-kernel formalization of parsing/hash verification logic (currently trusted preprocessor).

---

## Section 04: Explicit Trust-Boundary Note

## In-kernel (Lean-trusted) content

- All symbolic definitions and theorems in checked Lean modules:
  - `BroadLawKernel.lean`
  - `CertificateConsistency.lean`
- No Lean `axiom` declarations remain in checked source.

## Imported empirical boundary

The empirical layer is imported through a small trusted pipeline:

1. certificate JSON (`certificates/broadlaw_empirical_certificate.json`)
2. validator/generator (`tools/validate_empirical_certificate.py`)
3. generated Lean constants (`EmpiricalCertificateData.lean`)
4. audit log (`certificates/broadlaw_empirical_audit_log.json`)

## What the validator checks

- source SHA-256 hashes,
- proof-note parsed counts consistency,
- recomputed mixed-support consistency,
- witness transition-field consistency,
- emitted Lean data file hash.

## What remains trusted after this pass

- correctness of Python runtime and parser/hash libraries,
- correctness/completeness of validator logic,
- integrity of source artifacts and generated files between validation and build.

## Practical interpretation

The mathematical core is mechanized in Lean; data-dependent claims are now transparent, replayable, and auditable, but still rely on an external trusted preprocessor.

---

## Section 05: Strongest Validated Claims vs Open Proof Gaps

## Strongest validated claims

- Broad-law core transition characterization (`A1 + A4`) is mechanized under stated admissibility regime.
- Broad-closed composition is proved in Lean.
- Weakened mixed composition with block-neutral inserted segments is proved in Lean.
- Empirical support interfaces are imported without Lean axioms and checked against hash-anchored sources.
- Lean-side consistency checks validate imported numeric relationships (bounds/positivity/coherence).

## Open proof gaps

- **Guard globality gap:** theorem-level necessity/non-necessity of `RootAdm` and `LayerAdm` outside current regime treatment.
- **Substitution gap:** full substitution closure theorem beyond renaming/restricted subclasses.
- **Mixed-composition generality gap:** unrestricted arbitrary-length mixed-rule theorem without current block-neutral condition.
- **End-to-end formalization gap:** validator/parsing/hash checks are outside Lean kernel.

## Risk interpretation

- Low risk for internal algebraic statements already mechanized.
- Moderate risk for data-dependent claims (controlled by certificate/audit pipeline).
- High conceptual uncertainty remains only in explicitly open global-strengthening statements.

---

## Section 06: What Is Actually Proved? (2-Minute Reviewer Note)

## Proved inside Lean

- Core broad-law symbolic machinery:
  - definitions (`A1`, `A4`, `Core`, `Adm`),
  - delta/path algebra,
  - broad-path composition,
  - mixed-path composition under block-neutral inserted segments.

These statements are proved in Lean from first principles in checked source.

## Proved modulo imported certificates

- Empirical existence/count/support statements are proved in Lean **from imported constants** generated by a validator.
- The validator enforces:
  - hash checks,
  - parsed fact checks,
  - witness checks,
  - and emits an audit log.

So these are not free assumptions in Lean, but they are only as strong as the trusted import pipeline.

## Still open

- Global theorem-strengthening claims:
  - guard necessity/non-necessity beyond current regime,
  - full substitution closure,
  - unrestricted mixed-rule theorem.
- Full in-kernel formalization of the certificate validator itself.

## One-line verdict

This is a mechanized broad-law theorem candidate with explicit, audited certificate-backed empirical dependencies and no remaining Lean axioms in checked source.

---

## Section 07: Gap-Closing Results

This section updates all previously listed open gaps after the dedicated gap-closing pass.

### G1 — Guard Globality

- **Status:** Core transitions are guard-stable in-slice (`core_total=8188`, root/layer violations among core = `0`).
- **Attempt:** strongest necessity argument from observed core set; strongest anti-necessity argument from synthetic Lean witnesses (`core_without_rootadm_exists`, `core_without_layeradm_exists`).
- **Result:** guards remain best treated as domain guards, not globally proven theorem necessities.
- **Theorem impact:** no change (keep domain-restricted theorem branch).
- **Confidence:** high (in-slice guard stability), moderate (domain-guard interpretation), low (global necessity claim).

### G2 — Substitution Closure

- **Status:** renaming-only closure remains the maximal safe mechanized class.
- **Attempt:** closure-class ladder reviewed from renaming-only through broader structural classes; minimal failing shapes remain structural-injection and regime-breaking constructor remap cases.
- **Result:** no larger globally safe class accepted without stronger footprint-preservation side conditions.
- **Theorem impact:** no change.
- **Confidence:** high (renaming-only), moderate (narrow extensions), low (broad unrestricted classes).

### G3 — Mixed-Rule Composition

- **Status:** weaker-than-block-neutral condition search completed on mixed anchored paths (`paths_total=128114`, `preserve_total=20672`).
- **Attempt:** tested candidate side conditions; `block_neutral` retained precision/recall `1.0/1.0`; weaker log-only conditions fail with explicit minimal counterexamples.
- **Result:** no accepted theorem weakening beyond current block-neutral inserted-segment condition.
- **Theorem impact:** no change.
- **Confidence:** high for current theorem-side condition; moderate for observational equivalence hints in-slice.

### G4 — Certificate Formalization

- **Status:** trust-reduction pass completed and integrated (certificate JSON + validator + generated Lean data + audit log + Lean consistency layer).
- **Attempt:** added machine-readable audit log emission and Lean-side numeric/witness consistency theorems over imported constants.
- **Result:** no Lean axioms in checked source; remaining trust is concentrated in validator correctness and source/generated artifact integrity.
- **Theorem impact:** no change.
- **Confidence:** high for reproducibility and consistency checks; moderate for end-to-end trust due external preprocessor boundary.

No theorem changes required after gap-closing pass.

---

## Section 08: Reviewer Critique Response: Rewrite-Semantics Upgrade

This section addresses the review critique that the prior theorem statement was too definitional.

1. **Original critique:** the broad-law theorem was too close to a delta-characterization restatement (`A1 + A4`) and therefore vulnerable to definitional circularity concerns.

2. **New formal module:** `mechanization/RewriteSemanticsExpMinusLog.lean` has been added and included in the checked Lean project.

3. **Concrete rewrite rule:** the local rewrite semantics are defined as `ExpMinusLogCompression`, mapping:
   - `src = P[a, P[Sub(Exp u, Log v), w]]`
   - `dst = P[a, Sub(Div(Exp(Exp u), w), Log v)]`.

4. **Forward theorem:** `expMinusLogCompression_implies_A1_A4` proves that if a transition is generated by `ExpMinusLogCompression`, then:
   - `deltaHeadCountP = -1`,
   - `deltaTotalLogCount = 0`,
   - `deltaPosLogCount = 0`,
   - `deltaNegLogCount = 0`,
   together with root admissibility.

5. **Converse false-positive result:** `converse_false_positive_exists` proves there exist transitions satisfying `rootAdm + A1 + A4` that do not arise from `ExpMinusLogCompression` (they arise from a broader compression relation), so converse equivalence fails without extra syntactic guards.

6. **Revised non-circular theorem statement:** the recommended theorem shape is now semantic-to-invariant:
   - **forward direction (claimed):** rewrite generation by `ExpMinusLogCompression` implies the delta invariants;
   - **converse (not claimed):** `Adm + A1 + A4` alone is insufficient to identify this specific rewrite rule.

---

## Appendix A: Artifact List, Paths, and Exact Commands

### A.1 Core review artifacts

- `mechanization/review_packet/00_PACKET_INDEX.md`
- `mechanization/review_packet/01_EXECUTIVE_SUMMARY_ONE_PAGE.md`
- `mechanization/review_packet/02_THEOREM_SUMMARY_FOR_MATHEMATICIANS.md`
- `mechanization/review_packet/03_MECHANIZATION_STATUS_ONE_PAGER.md`
- `mechanization/review_packet/04_TRUST_BOUNDARY_NOTE.md`
- `mechanization/review_packet/05_VALIDATED_CLAIMS_VS_OPEN_PROOF_GAPS.md`
- `mechanization/review_packet/06_WHAT_IS_ACTUALLY_PROVED_2MIN.md`
- `mechanization/review_packet/FINAL_SUBMISSION_REVIEW_PACKET.md` (this document)

### A.2 Mechanization source artifacts

- `mechanization/BroadLawKernel.lean`
- `mechanization/CertificateConsistency.lean`
- `mechanization/EmpiricalCertificateData.lean`
- `mechanization/BroadlawMechanization.lean`
- `mechanization/Main.lean`
- `mechanization/lakefile.toml`
- `mechanization/lean-toolchain`

### A.3 Certificate pipeline artifacts

- `mechanization/certificates/broadlaw_empirical_certificate.json`
- `mechanization/certificates/broadlaw_empirical_audit_log.json`
- `mechanization/tools/validate_empirical_certificate.py`

### A.4 Exact validation and build commands

Run from `mechanization/`:

```powershell
python .\tools\validate_empirical_certificate.py
.\check.ps1
```

Optional Unix-like equivalent:

```bash
python ./tools/validate_empirical_certificate.py
./check.sh
```

### A.5 Verification checks used for this packet

- Build success check: `.\check.ps1`
- Lean axiom scan in checked source:

```powershell
rg "^axiom\\s+" . --glob "*.lean"
```

Expected result: no matches in checked mechanization Lean modules.

## Appendix B: References

- [EML 2026] arXiv:2603.21852 (April 2026). EML universality foundation: `eml(x, y) = exp(x) - log(y)` as an expressive universal primitive for a scientific-calculator basis.
