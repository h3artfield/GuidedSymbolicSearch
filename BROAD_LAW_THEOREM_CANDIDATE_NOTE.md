# Historical / Exploratory Note

This note predates later benchmark corrections and stricter holdout transfer audits.
Do not treat the claims here as current project conclusions. See `README.md`,
`RESULTS_SUMMARY.md`, and `CLAIMS.md` for current status.

# Broad Law Theorem-Candidate Note

## (1) Minimal core = A1 + A4

The minimal mechanistic core is:

- `A1`: `delta_head_count_p = -1` (one product-head compression step)
- `A4`: `delta_total_log_count = delta_positive_log_count = delta_negative_log_count = 0` (log-mass conservation)

This core is the smallest empirically successful mechanism-level description in the current study pipeline.

## (2) Empirical admissibility conditions = root admissibility and delta_layer=0

The core is currently applied under empirical admissibility guards:

- `root admissibility`: parent and child are both product-root expressions
- `delta_layer = 0`: same-layer local transition

In current data, these act as stable boundary conditions for the broad law regime.

## (3) N_SCHEMA_5 as an ExpMinusLog-gated subfamily

`N_SCHEMA_5` is modeled as a selective subfamily of the broad law by adding operator/context gating:

- Broad law core: `A1 + A4` (with admissibility conditions above)
- Subfamily gate: `operator = ExpMinusLog` (plus the family-specific structural/signature filters used in N_SCHEMA_5 analysis)

Interpretation: the broad law is the generator mechanism; N_SCHEMA_5 is one gated detector-level family inside that generator.

## (4) What is proven empirically

From current corpus-wide and targeted studies:

- Removing `A1` yields many empirical counterexamples (`11849`) -> `A1` is empirically necessary in current regime.
- Removing `A4` yields many empirical counterexamples (`67439`) -> `A4` is empirically necessary in current regime.
- Targeted outside-slice search found no empirical counterexamples for dropping `root admissibility` or `delta_layer=0` while keeping `A1+A4`.
- Gated detector variants improve practical selectivity on fresh/deeper pools relative to ungated core while preserving high recall in the studied regime.

## (5) What remains open for full formal proof

Open items for a full theorem-level proof (beyond empirical/theorem-candidate status):

- A symbolic derivation proving necessity/sufficiency of admissibility conditions (`root admissibility`, `delta_layer=0`) in a formal rewrite algebra, not just corpus evidence.
- A formal closure argument showing the broad law is stable under admissible substitutions and composition of local rewrites.
- A confluence/normal-form argument establishing when broad-law steps guarantee progression toward specific endpoint families.
- Cross-corpus replication with pre-registered thresholds to separate structural law from corpus-specific regularity.
