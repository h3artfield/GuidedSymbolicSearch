# Mechanization Status (One Pager)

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
