# Explicit Trust-Boundary Note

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
