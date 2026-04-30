# Gap-Closing Program Results (G1-G4)

This report records the direct gap-closing pass requested for guard globality, substitution closure, mixed-rule composition, and certificate formalization.

For each gap, the format is:

1. current status,
2. attempted proof or counterexample,
3. result,
4. theorem impact,
5. confidence.

---

## G1 — Guard Globality (`RootAdm`, `LayerAdm`)

### 1) Current status

- In the current corpus slice, all observed `Core` transitions satisfy guards:
  - `core_total = 8188`
  - `outside_root_count = 0`
  - `outside_layer_count = 0`
  - `outside_either_count = 0`
- This is strong empirical support for guard stability in-slice.

### 2) Attempted proof/counterexample

- **Strongest necessity-side argument:** exhaustive observed core set has zero guard violations.
- **Strongest anti-necessity counterexample:** formal synthetic Lean witnesses in `CertificateConsistency.lean`:
  - `core_without_rootadm_exists`
  - `core_without_layeradm_exists`
  These show `Core` can hold while an individual guard fails in the abstract kernel.

### 3) Result

- Guards are not proven as global logical necessities of the core mechanism.
- Best interpretation remains: **domain guards** with strong empirical support in the current dataset.

### 4) Theorem impact

- **No change** to selected theorem branch:
  - keep domain-restricted statement (`R := RootAdm ∧ LayerAdm`) as canonical theorem framing.

### 5) Final confidence

- **High** for “guards are stable empirically in this slice.”
- **Moderate** for “guards are domain delimiters, not core equalities.”
- **Low** for any claim of global necessity/non-necessity beyond current formal/data scope.

---

## G2 — Substitution Closure

### 1) Current status

- Renaming closure is supported (certificate-backed sample count, plus prior analyses).
- Full substitution closure remains open.

### 2) Attempted proof/counterexample

- Closure hierarchy evaluated as:
  - renaming-only -> safe,
  - atom-profile-preserving (strict) -> plausible extension,
  - root-preserving / operator-preserving / context-preserving broad classes -> not globally safe without stronger side conditions.
- Minimal failing classes remain structural-injection style substitutions (previously identified in manuscript):
  - inject operator-bearing structure into compressed slot (`C_partial_min`),
  - top-level constructor remap breaking regime (`C_full_min`).

### 3) Result

- **Maximal currently safe class:** renaming-only (`Sigma_alpha`) with strict structure preservation.
- Any larger class requires explicit footprint-preservation constraints not yet mechanized as a complete theorem.

### 4) Theorem impact

- **No change** to Theorem 3.1 core statement.
- Substitution closure remains a separate strengthening program, not a prerequisite for current theorem candidate validity.

### 5) Final confidence

- **High** for renaming-only closure.
- **Moderate** for narrow structure-preserving extension.
- **Low** for unrestricted root/operator/context-preserving classes without further formal side-condition theorems.

---

## G3 — Mixed-Rule Composition (weaker-than-block-neutral search)

### 1) Current status

- Existing theorem uses block-neutral inserted segments.
- New direct search run on mixed anchored paths (`B-N-B` and `B-N-N-B`) pooled:
  - `paths_total = 128114`
  - `preserve_total = 20672`.

### 2) Attempted proof/counterexample

- Candidate weaker conditions tested (precision/recall against preservation):
  - `block_neutral`: precision `1.0`, recall `1.0`.
  - `head_neutral_only`: precision `1.0`, recall `1.0` (empirically equivalent in this slice).
  - `log_neutral_only`: precision `0.9148`, recall `1.0` (fails).
  - `total_log_neutral_only`: precision `0.7798`, recall `1.0` (fails).
- Minimal failing examples captured for weaker failing conditions, including:
  - `transition_10f786... -> transition_cf7df5... -> transition_582878... -> transition_a76c41...`
  - `transition_9fc1c3... -> transition_17339a... -> transition_d5ff30...`.

### 3) Result

- No strictly weaker universally safe condition was validated beyond the current block-neutral form.
- In this data slice, head-neutral-only is observationally equivalent to block-neutral, but this equivalence is not yet promoted to a general theorem.

### 4) Theorem impact

- **No theorem weakening accepted** in this pass.
- Keep current mixed-composition theorem statement unchanged (block-neutral inserted segments).

### 5) Final confidence

- **High** for current block-neutral theorem-side condition.
- **Moderate** for empirical equivalence hints (head-neutral-only) in this corpus slice.
- **Low** for global replacement of block-neutrality without further formal proof.

---

## G4 — Certificate Formalization (trust reduction)

### 1) Current status

- Completed trust-reduction pass includes:
  - certificate JSON,
  - validator/generator,
  - generated Lean certificate module,
  - machine-readable audit log,
  - Lean consistency module over imported constants.

### 2) Attempted proof/counterexample

- Added Lean consistency theorems (`CertificateConsistency.lean`) proving:
  - positivity and bound relations on imported counts,
  - witness-to-count consistency conjunctions,
  - internal summary consistency.
- No counterexample observed to imported numeric coherence under current validator.

### 3) Result

- Trust boundary is reduced but not eliminated.
- Lean kernel now proves all theorem wrappers without axioms; external trust is concentrated in validator + source artifacts + generated-file integrity.

### 4) Theorem impact

- The theorem stack is unchanged in substance.
- Confidence and auditability of the empirical import layer are strengthened.

### 5) Final confidence

- **High** for current certificate pipeline reproducibility and consistency checks.
- **Moderate** for end-to-end assurance due external trusted preprocessor.

---

## G4 Next Formalization Plan (practical, incremental)

1. **Near-term (realistic):**
   - make validator output canonicalized deterministic serialization plus output hash lockfile;
   - add Lean theorems over those lockfile constants (already pattern-established).
2. **Mid-term:**
   - migrate certificate payload from JSON to a restricted canonical S-expression or Lean-native data literal generated once and hash-locked;
   - reduce parser complexity in the trusted boundary.
3. **Long-term:**
   - formalize selected checker components in Lean (count relations and witness-shape checks fully in-kernel);
   - keep cryptographic hashing as an external oracle unless adopting a verified hash implementation workflow.
