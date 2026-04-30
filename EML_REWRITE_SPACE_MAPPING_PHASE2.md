# EML Rewrite-space Mapping (Phase 2)

This pass executes the Phase-1 recommended next steps:
1. certificate-backed basin ledger,
2. Lean theorem-candidate stubs with status tagging,
3. wider/deeper external validation.

## 1) Certificate-backed basin ledger

### What was frozen
- Basin definitions:
  - canonical basin anchor: `H1_exact`,
  - readable basins: `R1..R5`.
- Membership criteria (certificate-level):
  - H1 membership by exact family label in two-endpoint study,
  - R-family membership by frozen cluster assignment in non-H1 readable clustering.
- Recurrence and validation checks:
  - two-endpoint starts tested,
  - held-out and deeper held-out pool sizes,
  - fresh validation pool size,
  - out-of-sample robust novelty status.

### Certificate artifacts
- JSON certificate: `mechanization/certificates/eml_basin_ledger_certificate.json`
- Human-readable ledger: `mechanization/certificates/eml_basin_ledger.md`
- Lean-importable constants: `mechanization/EMLBasinLedgerData.lean`
- Builder script: `mechanization/tools/build_eml_basin_ledger.py`

### Key frozen facts
- Basin target check (`H1 + R1..R5`) = `true`.
- Objective separation persists = `true`.
- Canonical contraction direction = `true`.
- Novelty still not robust out-of-sample = `true`.

## 2) Lean theorem-candidate stubs (C1/B1/L1/G1)

### New Lean module
- `mechanization/RewriteSpaceGeometryStubs.lean`

### Status tagging model
- Introduced `ClaimStatus` with explicit values:
  - `provedInLean`,
  - `certificateBacked`,
  - `open`.
- Added tagged records for each candidate:
  - `C1_tags`, `B1_tags`, `L1_tags`, `G1_tags`.

### Candidate stubs and current status
- `C1` (bi-objective endpoint theorem):
  - certificate-backed check implemented (`C1_certificate_backed`),
  - global/unbounded optimality remains open.
- `B1` (finite basin decomposition):
  - certificate-backed check implemented (`B1_certificate_backed`),
  - threshold-independent/asymptotic completeness remains open.
- `L1` (core-plus-gates law basis):
  - proved-in-Lean core component (`L1_core_component_proved`) via existing `broadClosedComposition`,
  - certificate-backed gate component (`L1_gate_component_certificate_backed`),
  - full minimal complete basis remains open.
- `G1` (controller-induced contraction):
  - certificate-backed check implemented (`G1_certificate_backed`),
  - semantic contraction proof without certificates remains open.

### Mechanization integration
- Updated imports/root wiring:
  - `mechanization/BroadlawMechanization.lean` now imports `RewriteSpaceGeometryStubs`,
  - `mechanization/lakefile.toml` includes `EMLBasinLedgerData` and `RewriteSpaceGeometryStubs`.
- Build status: `lake build` succeeds.

## 3) Wider/deeper external validation

### Runs performed
- `study-two-endpoints --beam-width 60 --max-extra-steps 5`
- `heldout-novelty-search --beam-width 60 --max-extra-steps 5`
- `schema-novelty-heldout --beam-width 60 --max-extra-steps 5`
- `discover-new-attractors-heldout --min-layer 10 --beam-width 60 --max-extra-steps 6`
- `validate-novelty-candidates --min-layer 10 --beam-width 60 --max-extra-steps 6`

### Validation outcomes against requested checks
- Basin count remains `H1 + R1..R5`: **PASS**
- Canonical contraction metrics stable: **PASS**
- Novelty attractors still fail robustness: **PASS**
- H1/R-family objective separation persists: **PASS**

Reference summary:
- `EML_REWRITE_SPACE_VALIDATION_SUMMARY.md`

Detailed run outputs:
- `phase2_outputs/family_h_two_endpoint_study_wider_deeper.json`
- `phase2_outputs/heldout_novelty_search_wider_deeper.json`
- `phase2_outputs/heldout_schema_novelty_wider_deeper.json`
- `phase2_outputs/heldout_new_attractor_discovery_wider_deeper.json`
- `phase2_outputs/novelty_candidates_validation_wider_deeper.json`

## Net phase result

Phase-2 objectives are completed with machine-readable artifacts, Lean-integrated theorem-candidate scaffolding, and a wider/deeper validation pass that preserves the main structural conclusions from Phase 1.
