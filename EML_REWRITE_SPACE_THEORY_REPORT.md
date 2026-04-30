# Historical / Exploratory Report

This report predates later benchmark corrections and stricter holdout transfer audits.
Do not treat the claims here as current project conclusions. See `README.md`,
`RESULTS_SUMMARY.md`, and `CLAIMS.md` for current status.

# EML Rewrite-Space Theory (Consolidated Phase 1 + Phase 2)

## Abstract

This work studies the rewrite dynamics of expressions generated from the EML operator, eml(x, y) = exp(x) − log(y). Building on EML’s role as a universal generative primitive, we investigate whether its reachable expression space has measurable organization. The central finding is that EML rewrite space is not uniformly predictable at every descriptive scale: intermediate structural features predict terminal basin identity significantly better than coarse summaries, richer over-detailed features, and dimension-matched shuffled controls. This suggests that EML rewrite dynamics possess a natural information scale where global structure becomes visible.

From that scale-sensitive view, we identify a broader rewrite-space architecture: local compression mechanics, canonical and readable endpoint basins, controller-induced contraction, and a mechanized candidate law for product-head compression with log-mass conservation. The result is a developing theory of EML rewrite space in which local symbolic laws, global attractor basins, and multi-scale predictability fit into one framework: EML provides the grammar, while rewrite dynamics reveal the geometry of that grammar.

---

This report consolidates `EML_REWRITE_SPACE_MAPPING_PHASE1.md` and `EML_REWRITE_SPACE_MAPPING_PHASE2.md` under a single thesis:

**Rewrite space is organized, and it becomes predictably structured at an intermediate observational scale.**

Core references:
- EML universality foundation (arXiv:2603.21852).
- Multi-scale technical note: `Heartfield_Technical_Note.pdf`.

---

## 1. Foundation

The EML universality result (`eml(x, y) = exp(x) - log(y)`) provides the generative primitive and expressive basis.  
This project studies rewrite dynamics within that generated universe, with the multi-scale evidence from `Heartfield_Technical_Note.pdf` treated as a core structural reference for scale-dependent predictability.

- **Status:** `empirical validated` (foundation/framing), `open` (deeper dynamical axiomatization).

---

## 2. Multi-Scale Predictability in EML Rewrite Space

### L0-L3 feature hierarchy
From `Heartfield_Technical_Note.pdf`, feature levels are nested:
- `L0_Coarse` (~9): coarse global counts.
- `L1_Shallow` (~12): L0 plus shallow structural counts.
- `L2_Hist` (~25): L1 plus depth/head histograms.
- `L3_FullRich` (~50): L2 plus richer motif/pair/profile features.

### Replicated key result
Terminal basin prediction from mid-trajectory states shows:
- `L2_Hist` beats dimension-matched shuffled control (`L2_Shuffled`) across 20 replicates:
  - mean difference `0.081`,
  - `t(19)=4.37`,
  - `p=0.00033`,
  - 95% CI `[0.042, 0.120]`.
- `L2_Hist` also outperforms:
  - `L0_Coarse` (too coarse; replicated means `0.636` vs `0.486`),
  - `L3_FullRich` (over-detailed in reported single-seed comparison `0.729` vs `0.612`).

### Interpretation: Goldilocks predictive scale
There is an intermediate predictive scale where basin identity becomes most predictable:
- below it, features under-resolve basin-relevant structure,
- above it, extra detail does not necessarily preserve terminal relevance.

### Intermediate-Scale Predictability Theorem (Empirical)
**Statement (empirical / certificate-backed at theory layer):**  
At fixed intermediate feature level `L2_Hist`, mid-trajectory states predict terminal basin identity with statistically significant advantage over dimension-matched shuffled controls.

Evidence basis:
- empirical significance from `Heartfield_Technical_Note.pdf`,
- phase-2 certificate/ledger consistency with stable basin outcomes and contraction direction.

- **Status:** `empirical validated` (technical-note result), `certificate-backed` (phase-2 consistency artifacts), `open` (cross-operator replication and formal mechanized theorem for scale-optimality).

---

## 3. Theory Lens: Micro -> Bridge -> Macro

This report is interpreted through a three-layer dynamical lens:
- **Micro dynamics:** local rewrite laws (`A1 + A4`) describe what steps do locally.
- **Bridge scale:** `L2_Hist` is where macro outcomes become predictably inferable from mid-trajectory structure.
- **Macro outcomes:** basin identities (`H1`, `R1..R5`) are endpoint-level organization.

This is the information-geometry claim for rewrite space: predictive structure is scale-dependent, with `L2` as the effective bridge.

- **Status:** `empirical validated` (for ExpMinusLog-tested regime), `open` (universality of this bridge across operators/families).

---

## 4. Local law (micro dynamics)

### Broad local compression law
- `A1`: `delta_head_count_p = -1`.
- `A4`: `delta_total_log_count = delta_positive_log_count = delta_negative_log_count = 0`.

### Role in this theory
`A1 + A4` are local mechanism descriptors. They do not by themselves define global basin identity; predictive linkage to basins appears at the intermediate structural scale.

- **Status:** `proved in Lean` (kernel path consequences), `certificate-backed` (data-linked interfaces), `empirical validated` (held-out/stress behavior), `open` (full semantic completeness beyond current regime).

---

## 5. Mechanization (unchanged proof core)

Lean core and certificate pipeline remain unchanged as formal core:
- `BroadLawKernel.lean`
- `RewriteSemanticsExpMinusLog.lean`
- `CertificateConsistency.lean`

Theory-layer additions (no change to formal law core):
- `RewriteSpaceGeometryStubs.lean`
- `EMLBasinLedgerData.lean`
- `mechanization/certificates/eml_basin_ledger_certificate.json`

Build status:
- `lake build` passes.
- No change here alters the existing formal kernel theorem content.

- **Status:** `proved in Lean` (existing core), `certificate-backed` (empirical imports), `open` (broader formalization scope).

---

## 6. Global geometry and controller dynamics (macro consistency with scale thesis)

Validated basin picture:
- canonical anchor: `H1`,
- readable basins: `R1..R5`,
- frozen counts: `R1=72`, `R2=30`, `R3=29`, `R4=28`, `R5=27`.

Controller-induced contraction (phase-2 wider/deeper):
- held-out starts `120`,
- HHI baseline `0.152500` -> canonical `0.214306`,
- effective clusters `6.557377` -> `4.666235`,
- top-cluster share `0.200000` -> `0.416667`.

Connection to the multi-scale thesis:
- stable basin structure and contraction are consistent with an organized macro geometry,
- intermediate-scale features explain when this macro geometry becomes predictively visible from trajectories.

- **Status:** `certificate-backed`, `empirical validated`, `open` (fully semantic contraction proof).

---

## 7. Negative result and open problems

### Negative result
Wider/deeper novelty validation remains non-robust:
- fresh deeper pool `38` (`min_layer=10`),
- robust attractors `0`,
- robust schemas `0`.

So stable validated basin count remains `H1 + R1..R5`.

### Open problems
1. Global optimality beyond bounded-search objective split. (`open`)
2. Full basis completeness across broader schema families. (`open`)
3. Stronger metric/information geometry theorems for scale dependence. (`open`)
4. Proof-assistant expansion from local kernel to richer global dynamical theorems. (`open`)
5. Cross-operator replication of intermediate-scale predictive optimality. (`open`)

---

## Claim-status ledger (concise)

- **Intermediate-scale predictability (`L2_Hist` advantage):** `empirical validated` + `certificate-backed` / `open`
- **Local law core (`A1 + A4` consequences):** `proved in Lean` + `certificate-backed` + `empirical validated` / `open`
- **Mechanization and trust pipeline:** `proved in Lean` + `certificate-backed` / `open`
- **Finite basin picture (`H1 + R1..R5`):** `certificate-backed` + `empirical validated` / `open`
- **Controller contraction:** `certificate-backed` + `empirical validated` / `open`
- **Novelty robustness failure (wider/deeper):** `certificate-backed` + `empirical validated`

---

## Strongest claim update (multiscale phase 2)
- **Native chain-ablation support:** data-native shortcut-chain ablations show that intermediate shape+deltas outperform operator-sector-only and A1/A4-only predictors for terminal basin family identity.


Using `EML_MULTISCALE_EXPERIMENTS_PHASE2.md` and tables in `phase2_outputs/multiscale_phase2/`:
- Cross-operator replication shows `L2_Hist > shuffled` with strong positive margins across all tested operators (`ExpMinusLog`, `ExpPlusLog`, `XMinusLog`, `SinMinusLog`, `ExpMinusY`, `ExpMinusSin`).
- In this testbed, intermediate-scale predictability is therefore not only ExpMinusLog-specific.

Updated strongest claim wording:
- **Intermediate-scale predictability appears general across the tested EML-like operator family, with local rewrite laws (`A1 + A4`-style micro dynamics) linking to macro basin outcomes through a mesoscopic information scale.**

Scope note:
- This update is empirical/theory-layer only and does not alter the formal Lean core theorem stack.

### Native motif-ablation support: intermediate shape grammar predicts proxy basin identity

This subsection is empirical Phase-2 support only (not part of the Lean proof kernel or theorem stack).

| Hypothesis (condensed) | Status | Evidence (condensed) |
|---|---|---|
| H1: H-family convergence uses A1/A4-style compression + log-mass conservation + depth change. | Partially supported | `only_A1A4_features` is weak alone (macro-F1 `0.1647`), indicating local law cues are contributory but not sufficient predictors by themselves. |
| H2: Readable-route motifs (nested P ladders, separable branches, denominator-log forms, Exp-Log towers) carry strong basin signal. | Supported | `only_shape_motifs` macro-F1 `0.8918`, close to `all_L2_plus_deltas` macro-F1 `0.8960`. |
| H3: Operator sector alone is insufficient; structure+deltas carry signal. | Supported | `only_operator_sector` macro-F1 `0.1597` vs `all_L2_plus_deltas` `0.8960`. |
| H4: Branch geometry and depth redistribution dominate over raw size/local counts. | Supported | Top importances emphasize branch symmetry/imbalance and depth-redistribution features; motif-only performance remains strong. |
| H5: H-family/R-family/Other proxy separation is shape-grammar visible (R1-specific claims weak). | Empirically supported as proxy claim | Separation is strong at proxy-family level; R1-specific interpretation remains suggestive due to small sample (`n=16`). |

The native motif-ablation study provides empirical Phase-2 support for the strongest current project claim: intermediate symbolic morphology carries most of the observable basin signal. In leakage-controlled shortcut-chain experiments, shape motifs alone nearly matched the full L2+deltas predictor, while operator-sector-only and A1/A4-only predictors were weak. This supports the interpretation that local rewrite laws generate movement, but basin identity becomes visible through intermediate expression geometry: branch symmetry, nested P-ladders, Exp-Log towers, denominator-log structures, log-anchored branches, separable two-branch forms, and depth-histogram redistribution.

This remains an empirical proxy-basin result and should not be presented as a formal theorem; R1-specific claims are suggestive only because the R1 sample is very small.

No Lean core definitions, theorem statements, or theorem-stack dependencies were changed by this update.

### Shape generalization stress test: robustness and limits of the morphology claim

A dedicated shape-generalization stress runner tested whether the intermediate-morphology claim survives harder controls. The strongest result is that endpoint-blind prediction remained high: macro-F1 mean = 0.8636 versus full = 0.8965. This supports the interpretation that basin-relevant information is already visible before absolute child/end-state features are used. Balanced-target performance also remained strong, with macro-F1 mean = 0.9204 and balanced accuracy = 0.9640.

The stress test also found important limits. Family-held-out validation weakened substantially, with macro-F1 mean = 0.4274, suggesting that some motifs remain family/context dependent rather than fully general across held-out families. Depth-held-out validation weakened but remained useful, with macro-F1 mean = 0.7935, supporting partial scale stability but not complete invariance. Motif scrambling reduced performance by delta macro-F1 = 0.0317, supporting that motif-to-chain alignment matters. Operator-held-out validation was not estimable because this corpus only contains ExpMinusLog chains. R1-specific conclusions remain suggestive only because R1 support is 16.

The safe strengthened claim is therefore: intermediate symbolic morphology robustly predicts proxy basin identity in leakage-controlled, endpoint-blind, and balanced settings, but its generalization across held-out families is only partial and should be presented as an empirical Phase-2 phenomenon rather than a formal universality theorem.

No Lean core or theorem-stack changes were made.

### Basin visibility threshold: prediction becomes reliable once morphology declares itself

Forced endpoint-blind predictor:
- macro-F1 = 0.6358
- balanced accuracy = 0.7938

Confidence threshold 0.80:
- coverage = 0.5949
- macro-F1 = 0.7980
- balanced accuracy = 0.8892

Confidence threshold 0.90:
- coverage = 0.5168
- macro-F1 = 0.8899
- balanced accuracy = 0.9196

Agreement + threshold 0.80:
- coverage = 0.5913
- macro-F1 = 0.8014

Agreement + threshold 0.90:
- coverage = 0.5102
- macro-F1 = 0.8898

Diagnostics:
- basin-visible subset: 1159 chains
- ambiguous subset: 329 chains
- dominant ambiguity causes:
  - mixed_H_R_motifs: 281
  - class_boundary_fuzziness: 275
  - shallow_layer: 74
  - weak_branch_symmetry_signal: 29
  - rare_R_family_or_R1_support: 5

The visibility-threshold experiment resolves the apparent gap between strong retrospective shape separability and moderate forced endpoint-blind prediction. Basin identity is not uniformly visible in every intermediate state. However, when pre-endpoint morphology reaches a high-confidence basin-visible regime, prediction becomes substantially more reliable. At threshold 0.90, endpoint-blind morphology predicts proxy basin identity with macro-F1 = 0.8899 and balanced accuracy = 0.9196 while covering 51.68% of chains. The dominant ambiguous cases are not random errors; they are concentrated in mixed H/R motifs, fuzzy class boundaries, shallow layers, and weak branch-symmetry signals. This supports a basin-visibility model of EML rewrite space.

The safe claim is no longer merely that shape motifs are predictive. The stronger and more precise claim is that terminal basin identity becomes reliably forecastable when intermediate symbolic morphology crosses a basin-visibility threshold.

This remains empirical Phase-2 evidence over the tested EML rewrite corpus (ExpMinusLog shortcut-chain slice) using proxy basin identity. It is not a Lean theorem, and no Lean core or theorem-stack changes were made.

### Lead-time basin prediction: precursor morphology before terminal convergence

Lead-time trajectories available:
- 74 chains
- 232 lead-time rows

Baseline endpoint-blind prediction by lead:

| Lead time before terminal | Macro-F1 | Balanced accuracy | Interpretation |
|---:|---:|---:|---|
| 1 step | 0.8880 | 0.9071 | Strong near-terminal prediction. |
| 2 steps | 0.8006 | 0.8175 | Still strong enough to support pre-terminal precursor morphology. |
| 3 steps | 0.7061 | 0.7308 | Weaker, but does not fully collapse. |
| 4 / 5+ steps | insufficient rows | insufficient rows | Not enough support in this export slice. |

High-confidence thresholded subsets:
- lead 2 @ threshold 0.90: macro-F1 = 1.0000, coverage = 0.20
- lead 3 @ threshold 0.80: macro-F1 = 1.0000, coverage = 0.3478

These high-confidence results are promising but based on small covered subsets, so they should be treated as preliminary reliability evidence, not as a saturated/settled result.

The lead-time experiment addresses the circularity concern that basin prediction might only work once the basin is already visually obvious. Performance declines as prediction is pushed farther away from terminal convergence, which is expected. However, prediction does not collapse at lead 2 or lead 3. At two steps before terminal convergence, endpoint-blind prediction remains strong enough to support the existence of pre-terminal precursor morphology. At three steps, the signal weakens but remains above collapse. This supports the refined claim that basin identity becomes increasingly visible along the trajectory, with detectable precursor shape appearing before terminal convergence.

The safe claim is that EML shortcut chains show measurable pre-terminal basin precursor morphology: basin identity is most reliable near terminal convergence, but remains meaningfully predictable at least two steps earlier in the available lead-time corpus slice.

Caveats:
- The lead-time corpus slice is small: 74 chains and 232 lead-time rows.
- Lead 4 and 5+ are not estimable from this slice.
- Perfect high-confidence scores are based on small covered subsets.
- These are empirical proxy-basin results, not formal theorems.
- No Lean core or theorem-stack changes were made.

### Canonical corridor test: useful H-predictive morphology, not an exclusive H-only path

At corridor threshold 0.80, corridor entry rates were:
- H-family: 0.4737
- R-family: 0.3913
- Other: 0.4615

H-family entered the corridor more often than R-family, but Other was close to H-family in this slice. Therefore, corridor membership should not be described as an exclusive H-family pathway.

H-family mean lead-to-terminal at threshold 0.80:
- 1.6667 steps

Corridor score vs generic L2 comparator for H prediction:
- corridor model: F1 = 0.8800; balanced accuracy = 0.8674
- generic model: F1 = 0.8148; balanced accuracy = 0.7765

H4-like long-detour behavior:
- H4-like chains with >=5 rewrites that enter corridor: n = 6
- mean entry layer = 4
- non-H4 corridor-entering H chains: mean entry layer = 1

Interpretation:
This supports the idea that some long H-family detours enter a shared corridor later rather than following a completely separate path.

H3-to-H1 motif precedence:
- H-family examples containing both motifs: n = 20
- H3 before H1 precedence rate = 0.15

Interpretation:
H3 denominator-log rationalization is a possible bridge motif, but it is not the dominant required precursor to H1 two-branch normalization in this slice.

The canonical corridor test partially supports the corridor framing. Corridor-style features outperform a generic comparator for H prediction, suggesting that the corridor captures useful basin-relevant morphology. However, corridor entry is not unique to H-family, since Other chains enter at a similar rate in this slice. The safest interpretation is that the corridor is a predictive morphology, not an exclusive highway. H4-like long-detour chains may enter this corridor later, supporting a delayed-corridor-entry view. H3 denominator-log rationalization should be treated as one possible bridge motif rather than a required route into H1.

This is empirical Phase-2 evidence over the tested EML rewrite corpus slice using proxy basin identity. It is not a Lean theorem, and no Lean core or theorem-stack changes were made.

### Function bridge corridor: shared pre-visibility states, not yet a proven cross-sector law

Dataset:
- records analyzed: 7839
- expression rows: 23517
- transition edges: 15678
- state nodes in transition graph: 32

Cross-sector convergence test:
- observed mean distinct parent sectors per intermediate state = 1.875
- permutation mean = 2.0
- p = 1.0

Interpretation:
This does not support stronger-than-chance cross-sector convergence under the tested statistic. Therefore, do not claim that different function sectors consistently funnel into the same corridor.

Bridge states:
- strongest bridge states are predominantly Exp-Log mixed and rational/denominator-log motif-sector states.

Basin-independence:
- bridge nodes total: 24
- bridge nodes with 2+ basins: 23
- bridge nodes with all 3 basins: 18

Interpretation:
Bridge-like states are largely basin-independent in this corpus, appearing across H-family, R-family, and Other pathways.

Bridge timing relative to basin visibility:
- bridge_before_visibility: 4384
- same_layer: 2548
- visibility_before_bridge: 907
- mean lead-to-terminal for bridge entry: 1.799
- mean lead-to-terminal for basin visibility: 1.379

Interpretation:
Bridge states often occur before basin visibility, suggesting they may be pre-visibility morphology rather than merely endpoint recognition.

The function-bridge corridor test gives mixed but useful evidence. It does not support a strong cross-sector convergence law under the current permutation statistic. However, the bridge-like states identified by the graph analysis are largely basin-independent and often appear before basin visibility. The safest interpretation is that EML rewrite space contains shared pre-visibility motif states, especially Exp-Log mixed and rational/denominator-log states, that can participate in multiple basin pathways. These states should be treated as candidate bridge morphologies, not as evidence of equivalence between mathematical function sectors.

This is empirical Phase-2 evidence over the tested EML rewrite corpus using proxy basin identity and coarse function-sector bins. It is not a Lean theorem, not a proof of function equivalence, and no Lean core or theorem-stack changes were made.

### Rewrite trajectory phase map: morphology amplifies local-law signals

- chains: 74
- phase rows: 306

Phase-ordering readout:

- visibility absent: 52 / 74
- bridge_before_visibility: 11
- same_layer: 7
- visibility_before_bridge: 1
- bridge_without_visibility: 52

Interpretation:
Under the strict 0.80 basin-visibility threshold, most chains in this export slice did not reach a basin-visible state before terminal. Therefore, do not claim that the dominant trajectory is local -> bridge -> visible -> terminal. Bridge-before-visibility appears, but it is not the dominant ordering in this slice.

Local-law vs morphology interaction:

| Feature set | Macro-F1 | Balanced accuracy |
|---|---:|---:|
| local_law_only | 0.4005 | 0.5005 |
| shape_only | 0.7345 | 0.7301 |
| local_plus_shape | 0.8051 | 0.8313 |

Interpretation:
This strongly supports the interaction hypothesis: A1/A4-style local-law signals are weak by themselves, shape morphology is much stronger, and the combination of local-law signals embedded inside shape context is strongest.

The trajectory phase-map experiment gives a mixed but important result. It does not support a single phase ordering under the strict 0.80 visibility definition, because most chains in this export slice remain visibility-absent before terminal convergence. However, it strongly supports the local-law/morphology interaction claim: local rewrite mechanics alone are weak predictors, shape morphology is substantially stronger, and local-law signals become most predictive when embedded in morphological context. This suggests that A1/A4-style local rules may act as local mechanics whose basin relevance is expressed through larger-scale symbolic shape.

This is empirical Phase-2 evidence over a small lead-time/trajectory slice of 74 chains and 306 phase rows. It is not a Lean theorem, not a universal phase law, and no Lean core or theorem-stack changes were made.

### Visibility failure audit: basin visibility is graded, not binary

Dataset:
- chains audited: 74
- visibility-absent at threshold 0.80: 55 / 74

Failure taxonomy:
- near_miss_threshold: 37
- too_short_before_terminal: 17
- feature_blind_spot: 1

Threshold relaxation:
- at 0.75: 37 / 55 absent chains become visible = 67.3%
- at 0.70: 47 / 55 = 85.5%
- at 0.65: 51 / 55 = 92.7%
- at 0.60: 53 / 55 = 96.4%

Near-miss counts:
- 0.75-0.80: 12 chains
- 0.70-0.75: 10 chains

Bridge-without-visibility analysis:
- bridge-without-visibility chains: 52
- too generic bridge: 11.5%
- not basin-specific: 36.5%
- missing downstream shape amplification: 13.5%
- too early bridge: 0% under current heuristic

Visible minus absent feature gaps:
- exp_log_towers: +0.2419
- bridge_corridor_score: +0.1558
- denominator_log_structures: +0.1473

The visibility failure audit shows that strict 0.80 basin visibility is too binary for this corpus slice. Most visibility-absent chains are not structural failures; they are near-threshold cases or trajectories with too little pre-terminal runway. Lowering the threshold from 0.80 to 0.75 recovers 67.3% of absent chains, and lowering to 0.70 recovers 85.5%. This supports replacing a hard visible/absent distinction with soft visibility tiers.

Recommended visibility tiers:

- hard basin-visible: confidence >= 0.80
- likely basin-visible: confidence >= 0.75
- soft basin-visible: confidence >= 0.70
- emerging basin-visible: confidence >= 0.60
- ambiguous: confidence < 0.60

The safe conclusion is that basin visibility is graded, not binary. EML chains often develop basin-relevant morphology below the strict 0.80 threshold, especially through Exp-Log towers, denominator-log structures, and corridor-like motifs. Bridge states by themselves are not always basin-specific; they become predictive when downstream morphology amplifies into stronger basin-facing shape. This refines the trajectory model: local laws create structural motion, bridge states may appear, and basin visibility strengthens by degrees rather than appearing all at once.

This is empirical Phase-2 evidence over a small 74-chain lead-time/trajectory slice in the tested EML rewrite corpus using proxy basin identity and model confidence thresholds. It is not a Lean theorem, and no Lean core or theorem-stack changes were made.

Audit reference: detailed run artifacts are in `EML_SHAPE_GENERALIZATION_STRESS_REPORT.md` and `phase2_outputs/shape_generalization_stress/`.

### Soft visibility tiers: basin visibility is graded rather than binary

Five-tier recommendation:
- recommended framing: B_five_tier_graded_visibility

Tier reliability:
- hard: macro-F1 = 0.798; balanced accuracy = 0.889
- likely: macro-F1 = 0.442; balanced accuracy = 0.744
- ambiguous: macro-F1 = 0.302; balanced accuracy = 0.599

Key tier separations:
- soft vs ambiguous macro-F1 gain = +0.335
- likely vs hard macro-F1 gap = 0.356

Collapsed 3-tier comparison:
- visible >= 0.75: macro-F1 = 0.741
- emerging 0.60-0.75: macro-F1 = 0.575
- ambiguous < 0.60: macro-F1 = 0.302

The soft-tier validation supports replacing binary basin visibility with a graded visibility model. Higher-confidence tiers show stronger prediction reliability, and the soft/emerging tiers remain meaningfully better than ambiguity. The five-tier model is most faithful for technical analysis because likely-visible and hard-visible behave differently. The collapsed three-tier model remains useful for simple communication: visible, emerging, and ambiguous.

Recommended report framing:

Use five tiers in technical sections:
- hard basin-visible: confidence >= 0.80
- likely basin-visible: 0.75 <= confidence < 0.80
- soft basin-visible: 0.70 <= confidence < 0.75
- emerging basin-visible: 0.60 <= confidence < 0.70
- ambiguous: confidence < 0.60

Use three tiers in summaries:
- visible: confidence >= 0.75
- emerging: 0.60 <= confidence < 0.75
- ambiguous: confidence < 0.60

The safest conclusion is that EML basin visibility is graded, not binary. Intermediate symbolic morphology accumulates basin-facing structure in stages, and prediction reliability rises with visibility tier. This supports the view that basin identity emerges progressively along the rewrite trajectory rather than appearing only at terminal convergence.

Caveat:
This is empirical Phase-2 evidence over the tested EML rewrite corpus and predictor outputs. It is not a Lean theorem, not a formal universality claim, and no Lean core or theorem-stack changes were made.

### Compression vs morphology: basin signal is not merely formula condensation

Feature group scores:
- compression_only: macro-F1 = 0.5651; balanced accuracy = 0.7295
- morphology_only: macro-F1 = 0.6381; balanced accuracy = 0.7942
- compression_plus_morphology: macro-F1 = 0.6370; balanced accuracy = 0.7897
- shuffled_morphology_control mean over 10 repeats: macro-F1 = 0.6141; balanced accuracy = 0.6632

Incremental gains:
- morphology_only - compression_only = +0.0730 macro-F1
- compression_plus_morphology - compression_only = +0.0719 macro-F1
- compression_plus_morphology - shuffled_morphology_control = +0.0229 macro-F1

Compression-matched bins:
- bins evaluated: 8
- mean gain morphology_only - compression_only = +0.1335
- mean gain compression_plus_morphology - compression_only = +0.1291
- compression_plus_morphology beats compression_only in 7 / 8 bins

Generic condensation explains part of basin predictability, but not all of it. Morphology-specific features add predictive signal beyond compression-only baselines, survive compression-matched comparisons, and degrade when motif alignment is shuffled. Therefore, the meaningful signal is not merely that formulas condense, but what structural form they condense into.

Compression-only is not enough. Generic formula condensation carries some predictive signal, but morphology-specific features add additional basin-facing information. The compression-matched-bin analysis is especially important: among chains with similar compression behavior, morphology still improves prediction. Therefore, the current evidence supports the claim that basin signal is not merely "formulas got shorter/simpler," but depends on what structural shape they condense into.

The compression control directly addresses the condensation criticism. Within the tested EML rewrite corpus, formula condensation contributes to basin predictability, but does not fully explain it. Shape motifs outperform compression-only features, add signal in compression-matched bins, and lose performance when motif alignment is shuffled. The safe claim is that EML basin forecasting depends on morphology beyond generic compression.

Overall meaning now:
The rewrite chain is not just messy formula -> simpler formula -> endpoint. It is better described as messy formula -> compressed/moved by local laws -> takes on specific morphology -> morphology reveals basin tendency -> endpoint. In simple terms: it is not just that formulas condense; it is that they condense into recognizable shapes that forecast where the rewrite chain is going.

Caveat:
This is empirical Phase-2 evidence over the tested EML rewrite corpus and proxy basin identity. It is not a Lean theorem, not a proof of universal symbolic geometry, and no Lean core or theorem-stack changes were made.

### Shape Grammar Learner: candidate motif rules and temporal shape sequences

Artifacts:
- EML_SHAPE_GRAMMAR_LEARNER_REPORT.md
- EML_SHAPE_GRAMMAR_DICTIONARY.md
- motif_cooccurrence.csv
- association_rules.csv
- motif_sequence_rules.csv
- contrastive_motif_enrichment.csv
- compression_controlled_rules.csv
- rule_based_classifier_scores.csv
- rule_based_predictions.csv
- shape_grammar_learner_results.json

Main findings:
- The learner mined motif co-occurrences, association rules, temporal motif sequences, contrastive H/R/Other enrichment, and compression-controlled rule-bin checks.
- Strong R-family candidate rules appear with high lift, including examples around lift ~= 6.5.
- Compression-controlled rule validation found 76 / 118 rule-bin rows remained predictive beyond bin baseline, about 0.644 share.
- Temporal candidate sequences include:
  - nested_p_ladder -> denominator_log -> exp_log_tower
  - bridge_state -> soft_visibility -> hard_visibility

Rule-based classifier:
- macro-F1 = 0.3154
- balanced accuracy = 0.5791
- coverage = 0.3520
- abstention = 0.6480

Interpretation:
The shape grammar learner supports the existence of reusable empirical motif rules and temporal shape sequences, but the transparent rule-based classifier remains weak and highly abstaining. Therefore, the grammar should be treated as an interpretable dictionary of candidate morphology rules, not as a replacement for the learned endpoint-blind predictors.

Within the tested EML rewrite corpus, basin-facing morphology can be partially summarized by an empirical shape grammar: reusable motif combinations and temporal motif sequences that correlate with proxy basin identity and visibility tier beyond generic compression. However, the current grammar is incomplete. Interpretable rules reveal meaningful structure, especially compression-controlled motif rules and R-facing high-lift candidates, but strong basin forecasting still depends on learned continuous morphology models.

Caveats:
- Call these empirical grammar rules or candidate grammar rules, not standalone law claims.
- Do not claim causality.
- Do not claim universality.
- R1-specific rules remain low-support.
- The rule-based classifier is weak/abstaining and should not be oversold.
- No Lean core or theorem-stack changes were made.

So the best current statement is:

We have identified candidate symbolic grammar rules that describe how EML expressions move through shape space, but the full grammar remains partially learned and currently works best when paired with continuous L2 morphology features.

In plain English:

We can name some of the shapes now, and we can see some of their sequences, but the full language of the rewrite space is still being decoded.

### Unsupervised Shape Discovery: new candidate shape families beyond hand-defined motifs

Dataset:
- chains: 7,839
- expression states: 23,517
- transitions: 15,678

Discovery outputs:
- expression clusters
- transition move clusters
- frequent subtree motifs
- frequent path motifs
- cluster-basin enrichment
- unknown motif enrichment
- compression-controlled cluster validation
- discovered shape catalog

Cluster method:
- best KMeans at k = 16
- sample silhouette ~= 0.211
- agglomerative and DBSCAN diagnostics were also produced
- HDBSCAN skipped gracefully if unavailable

Main findings:
- Automatically discovered candidate shape families and transition moves exist beyond the hand-defined motif list.
- Unknown motif discovery found high-lift unnamed motifs, including R-facing candidates up to lift ~= 5.20 and H-facing candidates up to lift ~= 3.54.
- Compression-controlled validation found 238 / 367 cluster/motif-bin validations remained predictive beyond bin baseline, about 0.649 share.
- The discovered shape catalog includes recurring examples such as denominator-log bridge forms and log-anchored parent forms.

Interpretation:
This supports the idea that the current hand-built motif dictionary is incomplete. The corpus contains additional candidate shape families that correlate with proxy basin identity or visibility tier beyond generic compression. These discovered clusters should be treated as candidate shape families for human naming and retesting, not as standalone law claims.

The unsupervised discovery pass strengthens the shape-grammar program. It shows that EML morphology is not limited to the motifs we manually named; the corpus contains automatically discovered expression families, transition moves, subtree motifs, and path motifs that remain predictive under compression controls. This provides a path toward learning the shape language rather than only testing a fixed motif list.

Caveats:
- Candidate shape families, not standalone law claims.
- No causality claim.
- No universality claim.
- Cluster silhouette is modest, so clusters are useful but not perfectly separated.
- R1-specific conclusions remain low-support.
- No Lean core or theorem-stack changes were made.

### Discovered Motif Reintegration: small selective gains over the hand-built grammar

Selected motifs/families:
- 8 selected discovered motifs/families
- 7 discovered subtree motifs
- 1 discovered expression cluster
- all assigned human-readable provisional names

Core model comparison:
- hand_morphology_only: macro-F1 = 0.6381
- discovered_motifs_only: macro-F1 = 0.4728
- hand_plus_discovered_motifs: macro-F1 = 0.6433
- gain over hand-only = +0.0052
- hand_plus_discovered_with_compression_controls: macro-F1 = 0.6459
- gain over hand-only = +0.0077

R-family effect:
- hand-only R_family F1 = 0.6799
- hand+discovered R_family F1 = 0.6711
- interpretation: R-family effect is mixed/slightly lower in this pass, so do not claim R-family improvement.

Compression-matched validation:
- 8 bins evaluated
- discovered features improve macro-F1 in 4 / 8 bins
- mean macro gain = +0.0251
- mean R-family gain = -0.0049

Ablation:
- most impactful discovered family: collapsed_two_arm_exp_log_form
- macro drop when removed = +0.0067

Interpretation paragraph:
The reintegration study shows that automatically discovered motifs add a small but measurable refinement to the hand-built morphology dictionary. Discovered motifs alone are weaker than the hand-built grammar, but hand-plus-discovered features slightly outperform hand-only features, including under compression-control settings. The improvement is selective rather than broad, and the R-family effect is mixed in this pass. Therefore, discovered motifs should be promoted cautiously as provisional v2 grammar candidates, not as replacement features and not as standalone law claims.

Dictionary recommendation:
Keep the original hand-built motifs as the core grammar. Promote only selected discovered motifs into EML_SHAPE_GRAMMAR_DICTIONARY_V2.md as provisional additions, especially collapsed_two_arm_exp_log_form.

Caveat:
This is empirical Phase-2 evidence over the tested EML rewrite corpus and proxy basin identity. The discovered motifs are candidate grammar refinements, not causal mechanisms or universal symbolic structures. no Lean core or theorem-stack changes were made.

### Subtype Stability Validation: Other_failed_H emerges as a stable grammar subtype

The subtype-stability validation tested whether the R/Other morphology subtypes discovered in the previous pass were stable under bootstrap resampling, split-half validation, out-of-sample prediction, compression-controlled subtype validation, and promotion scoring.

Validated promotion outcome:
- promote_to_core: Other_failed_H
- promote_to_provisional: Other_failed_H_2
- keep_experimental: Other_failed_H_1, R_mixed_bridge, R_denominator_bridge, R_mixed_bridge_3
- reject_or_merge: R_mixed_bridge_2

The most important validated result is that Other_failed_H should be promoted into the core grammar. This suggests that part of the broad Other class is not arbitrary residue; it contains a stable failed-H morphology subtype. In other words, some chains develop H-like or canonicalizing morphology but do not complete into the H-family endpoint. This helps explain why Other sometimes appears close to H-like corridor structure in earlier experiments. R-family subtypes remain more experimental in this validation pass and should not yet be promoted to core.

The validated V3 grammar should treat Other_failed_H as a core subtype, Other_failed_H_2 as provisional, and the current R bridge subtypes as experimental pending more support. This refines the EML shape grammar from broad H/R/Other labels toward a more meaningful morphology taxonomy.

Caveat:
This is empirical Phase-2 evidence from subtype validation using proxy basin identity and feature-derived taxonomy. It is not a Lean theorem, not a causal claim, and no Lean core or theorem-stack changes were made.

### H vs failed-H discriminator: separating successful canonicalization from failed H-like morphology

After subtype validation promoted Other_failed_H into the core grammar, a focused discriminator tested whether true H-family trajectories can be separated from failed-H trajectories using pre-terminal morphology.

Task:
- true_H = H_family
- failed_H = Other_failed_H

Optional contrast projections:
- Other_failed_H_2
- Other_canonical_like
- Other_bridge_only, if present

Core results:
- targeted endpoint-blind model: macro-F1 = 0.8881; balanced accuracy = 0.8954
- full endpoint-blind numeric benchmark: macro-F1 = 0.9849; balanced accuracy = 0.9841

The H vs failed-H discriminator strongly supports the promoted Other_failed_H subtype. Successful H-family canonicalization and failed H-like morphology are highly separable under endpoint-blind features. This suggests that Other_failed_H is not arbitrary residual noise; it is a stable H-like trajectory class that develops canonicalizing morphology but does not complete into the H-family endpoint. The targeted feature model already performs strongly, while the full endpoint-blind numeric benchmark shows that the separation is very clear in the available feature space.

The safe conclusion is that H-like morphology splits into at least two empirically distinguishable outcomes: successful H canonicalization and failed-H morphology. This refines the grammar by separating H completion indicators from H failure / obstruction indicators.

Caveats:
- This is empirical Phase-2 evidence using proxy basin identity and feature-derived subtype structure.
- The full numeric benchmark may include broader feature information than the targeted interpretable model, so emphasize the targeted endpoint-blind result for explainability.
- Do not claim causal proof.
- Do not claim universality.
- Do not call these laws.
- No Lean core or theorem-stack changes were made.

### Grammar-guided steering: first operational test of the V4 shape grammar

Policy comparison:
- guided vs baseline:
  - delta true_H = +0.0646
  - delta Other_failed_H = -0.0470
- guided vs random:
  - delta true_H = +0.0418
  - delta Other_failed_H = -0.0543
- guided vs anti-H:
  - delta true_H = +0.0744
  - delta Other_failed_H = -0.0842

The grammar-guided steering experiment is the first operational test of the V4 shape grammar. Instead of only asking whether morphology predicts proxy basin identity, it asks whether grammar-derived scores can guide rewrite choices toward true H completion and away from Other_failed_H. In the available one-decision branching export, the guided policy increased true_H outcomes and reduced Other_failed_H outcomes relative to baseline, random, and anti-H controls. This supports the view that the grammar has operational value at rewrite choice points.

This is not yet full long-horizon control. The current exported graph provides strong one-decision branching with many alternatives per start, but not complete multi-hop transition chaining. Therefore, the safe claim is grammar-guided bias at available choice points, not complete trajectory steering. This remains empirical exploratory evidence; it is not a Lean theorem, not causal proof of universal control, and no Lean core or theorem-stack changes were made.

### Endpoint-blind basin predictor

A strict endpoint-blind basin predictor was implemented using only pre-endpoint information:
- parent structural features
- intermediate structural features
- parent->intermediate deltas
- operator sector
- motif counters at parent/intermediate
- branch geometry
- head/depth histograms
- step1 A1/A4-style indicators

The predictor explicitly excluded:
- absolute child features
- endpoint/final attractor similarity features
- terminal/end-state descriptors

Main proxy basin identity labels:
- H_family
- R_family
- Other

Fine labels observed:
- H1 = 98
- R1 = 16, caveated as low-support

Core scores:
- all_endpoint_blind_L2_model: macro-F1 = 0.6358; balanced accuracy = 0.7938
- motif_only_model: macro-F1 = 0.6351; balanced accuracy = 0.7934
- agreement_model: macro-F1 = 0.6368; balanced accuracy = 0.7949; coverage = 0.9918

Interpretation:

The endpoint-blind predictor gives a practical basin-forecasting result above baseline using only pre-endpoint morphology. The motif-only model nearly matches the full endpoint-blind L2 model, which reinforces the central morphology claim: much of the forecast signal is carried by recognizable symbolic shape motifs rather than by endpoint leakage or operator-sector identity alone.

Important caveat:

The deployable prediction task is harder than the earlier retrospective stress tests. The predictor's macro-F1 is moderate rather than near-saturated, so the claim should be framed as "practical above-baseline endpoint-blind basin forecasting," not as solved classification. Balanced accuracy remains strong, but macro-F1 shows that class-level performance is uneven, especially with small-support labels and proxy basin boundaries.

Within the tested ExpMinusLog shortcut-chain corpus, pre-endpoint symbolic morphology supports practical proxy basin forecasting above baseline, and motif-only features recover nearly the same predictive strength as full endpoint-blind L2 features. This strengthens the empirical morphology claim while showing that deployable prediction remains a harder, class-sensitive task.

No Lean core or theorem-stack changes were made.

