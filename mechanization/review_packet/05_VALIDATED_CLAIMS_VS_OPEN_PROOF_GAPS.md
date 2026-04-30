# Strongest Validated Claims vs Open Proof Gaps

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
