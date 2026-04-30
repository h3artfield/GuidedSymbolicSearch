# Executive Summary (One Page)

## Positioning Relative to EML Universality

Prior foundation: the EML paper shows that  
`eml(x, y) = exp(x) - log(y)` provides expressive universality for a scientific-calculator basis ([EML 2026], arXiv:2603.21852).

Our contribution is not universality discovery; it is structural/dynamical analysis of rewrite behavior in EML-generated expression space.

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

## Reference

- [EML 2026] arXiv:2603.21852 (April 2026), establishing expressive universality of `eml(x, y) = exp(x) - log(y)`.
