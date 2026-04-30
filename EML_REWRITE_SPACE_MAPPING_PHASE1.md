# EML Rewrite-space Mapping (Phase 1)

This document maps the current structure of EML rewrite space and organizes each axis as:
- empirical study (current evidence),
- formal statement candidate,
- mechanization feasibility.

---

## 1) Canonical form theory (H1/R1 optimality)

### Empirical study
- From `FINAL_DUAL_ENDPOINT_REPORT.md` (280 starts):
  - `H1` exact hit-rate in canonical mode: `0.232143`.
  - `R1` exact hit-rate in readable mode: `0.307143`.
  - Objective separation is strong:
    - H1 mode -> exact R1 hit-rate: `0.053571`.
    - R1 mode -> exact H1 hit-rate: `0.003571`.
- Hard-start benchmark:
  - machine objective winners: `{'canonical': 24}`.
  - human objective winners: `{'baseline': 16, 'readable': 8}`.
- From `family_h_two_endpoint_study.json`:
  - `H1_exact` is best by canonical quality (proximity `1.0` when hit),
  - but not best for readable quality (best readable family is non-H1 `H_other`).

Interpretation: current evidence supports **objective-conditional optimality** (H1 for canonical matching, R-family for human readability), not a single universal normal form.

### Formal statement candidate
**Candidate C1 (bi-objective endpoint theorem, empirical form).**
Let `Obj_canon` be canonical proximity and `Obj_read` be readability-oriented quality. Over the tested EML start distribution and bounded search budget:
- H1-family endpoints maximize `Obj_canon` frequency/quality,
- R-family endpoints maximize `Obj_read` frequency/quality,
- and no single endpoint family jointly maximizes both objectives.

### Mechanization feasibility
- **Feasible now (medium):**
  - mechanize definitions of endpoint families, objective functions, and bounded-search outcome predicates.
  - prove conditional implications once empirical outcome tables are imported as certificates.
- **Hard/open:**
  - proving global optimality over unbounded rewrite space (requires stronger semantic model and completeness assumptions).

---

## 2) Attractor basin analysis (how many stable endpoint families)

### Empirical study
- Known human-readable basin decomposition (`family_h_two_endpoint_study.json`):
  - non-H1 high-readability clusters found: `5` (`R1..R5`), with member counts:
    - R1: 72, R2: 30, R3: 29, R4: 28, R5: 27.
- Canonical attractor concentration:
  - H1-like canonical endpoint cluster remains dominant in multiple studies (e.g., `CNA1` support 36, convergence `0.4091` in deeper held-out run).
- Held-out novelty check (`novelty_candidates_validation.json`):
  - robust new attractors: `0` (all top novelty attractor candidates failed out-of-sample recurrence).

Estimated stable basin count (current evidence): **~6 validated families** (H1 + R1..R5), with additional provisional/deeper clusters not yet stable out-of-sample.

### Formal statement candidate
**Candidate B1 (finite basin decomposition, current corpus regime).**
In regime `R` (current admissible corpus slice + tested depth band), rewrite endpoints partition into a finite family set with:
- one dominant canonical basin centered at H1,
- five recurrent human-readable basins (R1..R5),
- no additional attractor family currently validated under out-of-sample recurrence testing.

### Mechanization feasibility
- **Feasible now (medium-low):**
  - mechanize basin definitions as equivalence classes under similarity thresholds plus certified cluster assignments.
- **Hard/open:**
  - threshold-independent attractor proofs and asymptotic basin completeness (currently empirical/statistical, not structural theorem-level).

---

## 3) Minimal rewrite-law basis (smallest core law set)

### Empirical study
- Minimality studies (`NSCHEMA5_BANDED_FALSIFICATION_MINIMALITY_NOTE.md`) support:
  - minimal core axioms for local compression family: `A1 + A4`,
  - reported precision/recall/f1 = `1.0/1.0/1.0` on the studied matched set.
- Two-tier and template-free reports (`NSCHEMA5_BANDED_TWO_TIER_LAW_PROMOTION.md`) support:
  - clean template-free form: `root_admissibility + delta_layer=0 + A1 + A4`.
- Law nesting (`nschema5_law_nesting_study.json`):
  - `N_SCHEMA_15` and `N_SCHEMA_4` are fully nested under broad core with two gates (`operator_expminuslog`, `shape_band1_schema`),
  - `N_SCHEMA_1` and `N_SCHEMA_13` are not nested (coverage 0), indicating basis incompleteness for all known motifs.

Interpretation: one strong local core law exists, but a complete minimal basis for all observed schema families is not yet solved.

### Formal statement candidate
**Candidate L1 (core-plus-gates law basis).**
There exists a local core law `Core := A1 ∧ A4` on admissible regime `R` such that:
1. `Core` generates one-unit product-head compression with log-mass conservation,
2. schema families are detector-level gated subfamilies `Core ∧ Gate_i`,
3. at least some observed schemas (e.g., N_SCHEMA_15/N_SCHEMA_4) are exactly representable this way.

### Mechanization feasibility
- **Feasible now (high for core, medium for basis extension):**
  - core law is already close to mechanizable status in current Lean stack.
  - gate predicates can be encoded and proved as detector refinements.
- **Hard/open:**
  - proving minimality/completeness of a full basis across all motifs needs stronger semantic rewrite completeness and additional certified data.

---

## 4) Rewrite-space geometry (distance, clustering, convergence)

### Empirical study
- From `heldout_novelty_search.json` (120 held-out starts):
  - route length mean: baseline `1.70`, canonical `1.4917` (canonical shorter more often: 42 vs 12).
  - convergence concentration:
    - baseline HHI `0.1525`, effective clusters `6.56`, top share `0.20`,
    - canonical HHI `0.1990`, effective clusters `5.02`, top share `0.40`.
- From `family_h_convergent_synthesis.md`:
  - exact convergence to canonical endpoint: `108/354` (`30.51%`).

Interpretation: canonical control induces a more concentrated geometry (fewer effective endpoint basins, higher top-cluster mass), while baseline explores a more diffuse endpoint distribution.

### Formal statement candidate
**Candidate G1 (controller-induced geometric contraction, bounded setting).**
Under fixed search horizon and start distribution, canonical control induces contraction toward fewer endpoint basins compared to baseline, as measured by:
- increased concentration (HHI),
- reduced effective cluster count,
- increased dominant-cluster share,
- and shorter average path length.

### Mechanization feasibility
- **Feasible now (low-medium):**
  - mechanize metric definitions and certified inequality checks between reported aggregates.
- **Hard/open:**
  - derive these geometric effects from rewrite semantics alone (without empirical certificates) and prove asymptotic convergence-rate theorems.

### Deep geometry questions (phase-space view)

#### Q1: Is rewrite space a lattice, graph, or manifold-like object?
**Empirical study**
- The operational object is a **directed labeled graph**:
  - nodes: expressions,
  - edges: admissible local rewrites,
  - edge labels: delta signatures / operator context.
- Current evidence does **not** support a global lattice structure:
  - no established meet/join operators for arbitrary expression pairs,
  - non-uniqueness of normal forms across objectives (H1 vs R-family) breaks a single-order canonical lattice narrative.
- It is **manifold-like only in a coarse statistical sense**:
  - local neighborhoods cluster by shape/signature,
  - but globally the space is discrete, branching, and anisotropic (controller-dependent contraction).

**Formal statement candidate**
**Candidate G2 (typed rewrite graph model).**
EML rewrite space is a typed directed multigraph `G = (V, E, tau)` with feature map `phi: V -> Z^k`.  
`G` admits local chart-like neighborhoods in `phi`-space, but is not assumed to satisfy lattice axioms or smooth manifold axioms globally.

**Mechanization feasibility**
- **Feasible now (high):** graph object model, edge typing, neighborhood predicates.
- **Not yet feasible as theorem:** proving/refuting global lattice laws without a formal join/meet semantics.

#### Q2: Are there distances that behave nicely?
**Empirical study**
- Distances that already behave usefully in your pipeline:
  - path distance: rewrite-step count,
  - endpoint similarity distance: `1 - SequenceMatcher`/shape-similarity style distances,
  - feature distance: deltas and structural vectors (`p_node_count`, depth, log counts).
- These distances are useful for clustering and convergence scoring, but they are generally **pseudo-metrics** in practice:
  - identity can fail under equivalent-but-different surface forms,
  - triangle inequality is not established.
- Still, they are stable enough to separate known basins (H1 vs R1..R5) and to quantify controller contraction (HHI/effective-cluster shift).

**Formal statement candidate**
**Candidate G3 (quasi-metric geometry).**
There exists a family of computable distances `{d_step, d_shape, d_feat}` on rewrite states such that:
1. each is nonnegative and symmetric up to representation conventions,
2. each induces basin-separating clustering on tested corpora,
3. at least one induces monotone contraction under canonical control in expectation over the benchmark distribution.

**Mechanization feasibility**
- **Feasible now (medium):** formalize distance functions and certificate-backed inequality checks.
- **Open:** proving triangle inequality or metric equivalence classes for semantic expression identity.

#### Q3: Are attractors stable under perturbations?
**Empirical study**
- Stability is asymmetric:
  - **validated attractors (H1/R1..R5)** are recurrent across many starts and stratified benchmarks.
  - **provisional novelty attractors** fail out-of-sample recurrence (`robust_attractors=0` in `novelty_candidates_validation.json`).
- This suggests structural basins exist, but many candidate clusters are sampling artifacts unless recurrence survives fresh pools.
- Practical conclusion: basin stability appears strong for established families, weak for one-off novelty clusters.

**Formal statement candidate**
**Candidate G4 (distributional attractor stability).**
For attractor family `A`, define perturbations as start-state perturbations within a structural class and bounded controller/noise variation.  
`A` is stable if recurrence probability and basin-membership concentration remain above threshold under these perturbations.  
Current evidence classifies H1/R1..R5 as stable and recent novelty clusters as unstable.

**Mechanization feasibility**
- **Feasible now (medium-low):** formalize stability predicate and verify certified recurrence thresholds.
- **Hard/open:** full robustness theorem under unrestricted perturbations and infinite-horizon rewrites.

---

## Overall status for “EML rewrite-space map”

- **Most supported now:** local core law structure (`A1 + A4`) and objective split between canonical vs readable endpoints.
- **Moderately supported:** finite practical basin picture (H1 + R1..R5 as validated basins in current regime).
- **Least formalized:** global geometry theorems and complete minimal basis across all schema classes.

## Recommended next pass

1. Certificate-backed basin ledger: freeze H1/R1..R5 cluster definitions and out-of-sample recurrence checks as importable certificates.
2. Formalize C1/B1/L1/G1 as theorem-candidate stubs in Lean with explicit “proved vs certificate-backed vs open” tags.
3. Run one wider-depth external validation pool to test whether basin count and contraction metrics remain stable.
