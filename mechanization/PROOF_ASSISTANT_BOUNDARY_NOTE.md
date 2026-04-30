# Proof Assistant Boundary Note

This note separates the mechanization starter package into:
- purely formalized/proved content,
- empirical assumptions imported as certificates,
- and theorem-strengthening work still open.

Source-of-truth kernel alignment: `BROAD_LAW_PROOF_DEVELOPMENT_NOTE.md`.
Implementation artifact: `mechanization/BroadLawKernel.lean`.

## Already Purely Formalized

- **Object model**
  - `Expr`, `OpTag`, `Delta`, `Transition`, `measure`.
- **Core predicates**
  - `A1`, `A4`, `Core`, `RootAdm`, `LayerAdm`, `Adm`, `R`, `Broad`.
- **Path algebra**
  - `deltaSum`, `pathDelta`, `deltaSum_append`, `pathDelta_append`.
- **Phase 1 proved lemmas**
  - head/log additive lemmas for pure broad paths:
    - `broadPath_head_sum`
    - `broadPath_dlt_zero`
    - `broadPath_dlp_zero`
    - `broadPath_dln_zero`
  - broad-closed composition proposition:
    - `broadClosedComposition`.
- **Phase 2 definitions**
  - `BlockNeutral`, `AnchoredMixedPath`, `blocksDelta`, `mixedDelta`, `AllBlockNeutral`.
- **Phase 2 proved proposition**
  - weakened mixed composition with block-neutral inserted segments:
    - `weakenedMixedComposition`.

## Explicitly Empirical / Imported-Certificate Layer

These are represented as assumptions in `namespace EmpiricalCertificates`:

- Lemma 1.1/1.2 counterexample existence and count facts.
- Renaming-closure sample-size fact.
- Mixed-path support totals for `B-N-B` and `B-N-N-B`.

These are **data-supported hypotheses/certificates**, not currently proved from rewrite semantics alone.

## Requires Future Theorem Strengthening

- **Guard necessity/globality**
  - prove or refute theorem-level necessity of `RootAdm`, `LayerAdm` beyond domain restriction.
- **Substitution closure**
  - upgrade from renaming-fragment (`Sigma_alpha`) to a formal partial/full substitution theorem.
- **Mixed composition generality**
  - strengthen from currently modeled block-neutral condition to unrestricted arbitrary-length mixed-rule theorem (if true), or characterize maximal valid side conditions.
- **Certificate hardening**
  - replace axiomatic certificate stubs with hash-bound machine-checked imports from reproducible verification scripts.

## Interpretation Boundary

- **Proved mathematics (current):**
  additive delta algebra and composition results under explicit formal side conditions.
- **Data-supported hypotheses (current):**
  empirical necessity counts and observed mixed-path support rates.
- **Open bridge to full theorem:**
  global guard/substitution claims and unrestricted mixed-rule composition.
