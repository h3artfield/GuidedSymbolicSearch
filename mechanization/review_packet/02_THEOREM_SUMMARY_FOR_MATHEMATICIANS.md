# Theorem Summary for Mathematicians

## Foundation (prior work)

The EML operator  
`eml(x, y) = exp(x) - log(y)`  
has been reported as expressively universal for a scientific-calculator basis ([EML 2026], arXiv:2603.21852).

This note does not claim a new universal primitive; it studies rewrite laws inside that generated expression universe.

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

## Reference

- [EML 2026] arXiv:2603.21852 (April 2026), `eml(x, y) = exp(x) - log(y)` universality foundation.
