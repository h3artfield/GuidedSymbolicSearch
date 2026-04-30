# Trust Boundary After Certificate Import

This note defines the exact trust split after replacing empirical axioms with imported certificate data and adding audit-log validation.

## What is inside the Lean proof kernel

- All structural definitions and proofs in `BroadLawKernel.lean`:
  - object model (`Expr`, `Transition`, `Delta`),
  - `A1`, `A4`, `Core`, `Adm`, `R`,
  - additive/path composition lemmas,
  - `broadClosedComposition`,
  - `weakenedMixedComposition`,
  - empirical-interface theorems in `EmpiricalCertificates` namespace.
- The certificate facts are consumed as ordinary `def` constants from `EmpiricalCertificateData.lean`, not as Lean axioms.
- Lean-side numeric consistency checks are proved in `CertificateConsistency.lean`:
  - bounds (`preserve <= total`, `counterexamples <= admissible`),
  - positivity checks,
  - witness-to-count consistency (existence witness plus positive count).

## What remains outside the kernel (trusted preprocessor boundary)

- `tools/validate_empirical_certificate.py` is trusted to:
  - verify source file hashes,
  - parse and validate count/support facts,
  - validate witness transitions against parsed dataset rows,
  - emit `EmpiricalCertificateData.lean`,
  - emit machine-readable audit log `certificates/broadlaw_empirical_audit_log.json`.
- `certificates/broadlaw_empirical_certificate.json` is trusted as the signed-off artifact containing:
  - source hashes,
  - selected empirical facts,
  - witness metadata.
- `certificates/broadlaw_empirical_audit_log.json` is trusted as evidence that:
  - source hash checks passed,
  - parsed facts matched declared certificate facts,
  - witness fields matched parsed transition rows,
  - generated Lean data file hash was recorded.

## Residual external assumptions

- Correctness of Python runtime, CSV/JSON parsing, and hash implementation.
- Correctness/completeness of extraction logic in `validate_empirical_certificate.py`.
- Integrity of source files identified by hash/path pair.
- Integrity of generated files (`EmpiricalCertificateData.lean`, audit log) between generation and Lean build.

## Current trust model

The trusted computing base is now:

1) Lean kernel + compiled Lean code, and  
2) minimal trusted preprocessor (`validate_empirical_certificate.py`) + certificate JSON + audit log artifact.

No empirical theorem in `BroadLawKernel.lean` depends on `axiom` declarations anymore.
