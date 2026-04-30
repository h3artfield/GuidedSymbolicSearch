## Final Split-Conclusion Report

### (1) Family H As A Convergent Shortcut Regime

Family H shows attractor-like convergence behavior, not just local simplification.

- H seed routes analyzed: `401`
- Fully rendered H routes: `354`
- Distinct starts: `111`
- Exact convergence to dominant canonical endpoint: `108/354` (`30.51%`)
- Near-identical normalized convergence: `108/354` (`30.51%`)
- H4 routes (5 rewrites): `39`
- H4 -> canonical endpoint (exact): `16/39` (`41.03%`)
- H4 -> canonical endpoint (near-identical): `16/39` (`41.03%`)

Null-model contrast further supports this as non-random:

- Observed exact convergence rate: `0.3051`
  - random control mean: `0.0171` (effect `+0.2879`, fold `17.79x`, `p=0.001996`)
  - signature-matched control mean: `0.1081` (effect `+0.1970`, fold `2.82x`, `p=0.001996`)
- Observed H4->H1 exact funnel rate: `0.4103`
  - random control mean: `0.0037` (effect `+0.4065`, fold `109.89x`, `p=0.001996`)
  - signature-matched control mean: `0.0789` (effect `+0.3313`, fold `5.20x`, `p=0.001996`)

**Conclusion:** Family H is best interpreted as a convergent shortcut regime with a real funnel dynamic (H4) toward a canonical endpoint family (H1-style).

---

### (2) H-Guided Search As A Practical Algebra-Cleanup Policy

When evaluating broader target quality (not only exact H1 hits), guided search helps on some practical dimensions:

- Starts tested: `297`
- Best final `p_node_count` (lower is better):
  - guided better: `50`, unguided better: `1`, ties: `210`, `p=0.000000`
- Best readability/canonicality score (lower is better):
  - guided better: `261`, unguided better: `0`, ties: `19`, `p=0.000000`

But guidance does **not** yet improve key attractor-specific metrics:

- Best final depth:
  - guided better: `0`, unguided better: `1`, ties: `260`, `p=1.000000`
- Proximity to top H attractor family:
  - guided better: `3`, unguided better: `52`, ties: `225`, `p=1.000000`

**Conclusion:** current H-guided policy is useful as a practical cleanup heuristic (readability + p-node compression), but not yet a stronger attractor-targeting policy (exact H1/family proximity or depth).

---

### Readability-Win Examples (Both Miss Exact H1 Endpoint)

Below are concrete cases where guided search returns a cleaner target than unguided while both miss exact H1.

#### Example A
- Start stripe: `stripe_d0bba9927ba8adadff448a015e35afb1cdce8358b7970d6918926a61722cd51e`
- Guided readability gain (`delta_score`): `+4.3384`
- Guided chain:
  - `P[P[x1, E^x2 - Log[x8]], P[x3, E^x4 - Log[P[x5, E^x6 - Log[x7]]]]]`
  - `=> P[E^x5 - Log[x7], -Log[P[x8, E^x3 - Log[x4]]] + E^E^x6/P[x1, x2]]`
- Unguided chain:
  - `P[P[x1, E^x2 - Log[x8]], P[x3, E^x4 - Log[P[x5, E^x6 - Log[x7]]]]]`
  - `=> P[E^x3 - Log[x5], E^x1 - Log[E^x7 - Log[P[x2, P[x4, x6]]]]]`
  - `=> P[x1, P[E^x4 - Log[x6], E^x5 - Log[E^x2 - Log[x3]]]]`

#### Example B
- Start stripe: `stripe_48cc94ce12111fdddb10e6c4abcfeedca30d2e77dc50eb62bb8ace276b90d611`
- Guided readability gain (`delta_score`): `+2.8500`
- Guided chain:
  - `P[P[x1, E^x2 - Log[x8]], P[x3, E^x4 - Log[P[x5, P[x6, x7]]]]]`
  - `=> P[E^x1 - Log[E^x2 - Log[x8]], P[x3, E^x4 - Log[P[x5, P[x6, x7]]]]]`
- Unguided chain:
  - `P[P[x1, E^x2 - Log[x8]], P[x3, E^x4 - Log[P[x5, P[x6, x7]]]]]`
  - `=> P[P[x5, x7], E^E^x6/(E^x1 - Log[x2]) - Log[P[x8, P[x3, x4]]]]`

#### Example C
- Start stripe: `stripe_c63cf873cc961874fe84b7cf661eb208f33465db033c293b98a60ce73420ec3d`
- Guided readability gain (`delta_score`): `+2.8360`
- Guided chain:
  - `P[P[x5, x7], E^E^x6/(E^x1 - Log[x2]) - Log[P[x8, P[x3, x4]]]]`
  - `=> P[E^x3 - Log[x5], P[x1, P[x7, E^x2 - Log[E^x4 - Log[x6]]]]]`
- Unguided chain:
  - `P[P[x5, x7], E^E^x6/(E^x1 - Log[x2]) - Log[P[x8, P[x3, x4]]]]`
  - `=> P[E^x5 - Log[E^x2 - Log[x3]], P[x4, P[x1, x6]]]`

---

### Practical Takeaway

Use Family H in two modes:

1. **Scientific mode:** as evidence for convergent shortcut dynamics (strong funnel + null-model significance).
2. **Engineering mode:** as a readability/p-node cleanup prior, while continuing to improve explicit attractor targeting and depth optimization.

---

### Held-out Novelty Results

Held-out novelty discovery was run on deeper-layer starts excluded from discovery classes (`min_layer=8`, `heldout_deeper_starts_used=88`). Clusters below are structurally distinct from H1/R1-R5 (`known_similarity_max < 0.90`).

#### Ranked New Attractor Families

- `BNA5` (baseline): support `7`, convergence `0.0795`, stability `1.0000`, known_similarity_max `0.7632`  
  - why distinct: low similarity to H1/R clusters and stable compact 3-head product form  
  - representative: `P[E^x5 - Log[E^x2 - Log[x3]], P[x4, P[x1, x6]]]`
- `BNA6` (baseline): support `7`, convergence `0.0795`, stability `1.0000`, known_similarity_max `0.8800`  
  - why distinct: nested two-branch form recurring outside canonical/readable attractors  
  - representative: `P[x1, P[E^x4 - Log[x6], E^x5 - Log[E^x2 - Log[x3]]]]`
- `CNA3` (canonical): support `7`, convergence `0.0795`, stability `0.7678`, known_similarity_max `0.7477`  
  - why distinct: canonical mode repeatedly lands in a rationalized-log endpoint not matching H1/R families  
  - representative: `P[E^x1 - Log[x4], -Log[E^x2 - Log[x7]] + E^(E^E^x5/x6)/(E^x8 - Log[E^x3 - Log[x9]])]`
- `BNA7` (baseline): support `6`, convergence `0.0682`, stability `1.0000`, known_similarity_max `0.8598`  
  - why distinct: deep nested exp-log branch family recurring in held-out starts  
  - representative: `P[x6, E^E^x4/x9 - Log[E^x1 - Log[E^E^x7/(E^x5 - Log[x8]) - Log[E^x2 - Log[x3]]]]]`
- `BNA8` (baseline): support `5`, convergence `0.0568`, stability `1.0000`, known_similarity_max `0.7632`  
  - why distinct: repeated compressed branch-normalized form outside H1/R templates  
  - representative: `P[P[x5, P[x2, x3]], E^x4 - Log[E^x1 - Log[x6]]]`

---

### Schema Novelty Laws

Schemas were induced from top convergent held-out routes and filtered for novelty against H1/H4 and R1-R5 families.

#### Top 5 Candidate New Rewrite Laws

- `N_SCHEMA_1`: support `22`, cross-family `2` (`B`,`H`), canon_gain `+0.2871`, read_gain `+0.3200`, novel_endpoint_rate `1.0000`  
  - why distinct: after-state similarity to known families stays below `0.90` (example `0.8780`) while improving both objectives  
  - before->after pattern: `(-1, +1, 0, +1, 0, -1)` with shape `('P',4,2,3,3) -> ('P',3,2,3,3)`
- `N_SCHEMA_5`: support `13`, cross-family `3` (`B`,`C`,`H`), canon_gain `+0.1469`, read_gain `+0.3350`, novel_endpoint_rate `1.0000`  
  - why distinct: broad cross-family recurrence and low known-family similarity (example `0.7865`)  
  - before->after pattern: `(0,0,0,+1,0,-1)` with shape `('P',4,3,4,3) -> ('P',3,3,4,3)`
- `N_SCHEMA_15`: support `8`, cross-family `2` (`B`,`H`), canon_gain `-0.0195`, read_gain `+0.4100`, novel_endpoint_rate `1.0000`  
  - why distinct: consistent readability gain with novel endpoint neighborhood (example `0.7632`)  
  - before->after pattern: `(0,0,0,+1,0,-1)` with shape `('P',4,2,3,3) -> ('P',3,2,2,3)`
- `N_SCHEMA_13`: support `9`, cross-family `3` (`A`,`B`,`H`), canon_gain `0.0000`, read_gain `0.0000`, novel_endpoint_rate `1.0000`  
  - why distinct: recurrent neutral-stability schema in a distinct deep-log basin (example `0.8598`)  
  - before->after pattern: `(0,0,0,0,0,0)` with shape `('P',1,5,6,1) -> ('P',1,5,6,1)`
- `N_SCHEMA_4`: support `7`, cross-family `2` (`B`,`H`), canon_gain `-0.0429`, read_gain `+0.2000`, novel_endpoint_rate `1.0000`  
  - why distinct: recurrent readability-oriented scaffold rewrite with novel intermediates (example `0.7527`)  
  - before->after pattern: `(0,0,0,+1,0,-1)` with shape `('P',4,2,2,3) -> ('P',4,2,3,3)`

#### Out-of-sample Validation (Fresh Held-out Pool)

Validation used a fresh non-overlapping held-out pool (`size=55`, `min_layer=8`, excluded candidate training sids=`38`).

- Attractor validation: `BNA5`, `BNA6`, `CNA3`, `BNA7`, `BNA8` all had validation support `0` (`stable=NO`).
- Schema validation: `N_SCHEMA_1`, `N_SCHEMA_5`, `N_SCHEMA_15`, `N_SCHEMA_13`, `N_SCHEMA_4` all had validation recurrence `0.0` (`stable=NO`).

**Robustness conclusion:** under this strict out-of-sample split, none of the current top novelty candidates remained stable; treat them as provisional signals rather than confirmed new attractor families.

---

### N_SCHEMA_5 As A Banded Rewrite Family

`N_SCHEMA_5` should be treated as a **banded schema family** (exact + near variants), not forced into a single exact-endpoint criterion.

- Family name: `N_SCHEMA_5_BANDED`
- Exact structural signature:
  - `sign_sig=(0, 0, 0, 1, 0, -1)`
  - before shape `('P', 4, 3, 4, 3)`
  - after shape `('P', 3, 3, 4, 3)`
- Near-form band:
  - same `sign_sig`
  - before/after shape L1 distance `<= 1`
- Training support: `13`
- Cross-family recurrence: `3`

Held-out banded recurrence (fresh starts `n=95`) is stable across split pools under relaxed matching:

- pool A baseline near rate: `0.0833`
- pool B baseline near rate: `0.0426`
- pool A canonical near rate: `0.0833`
- pool B canonical near rate: `0.0426`
- focused local-basin recovery near rate: `0.2400`

Controller/scoring utility test (guided by banded `N_SCHEMA_5` feature):

- Canonical-mode helper: **weak positive at medium/high weight**
  - low weight (`0.20/0.10` exact/near): guided better `0`, ties `95`
  - medium (`0.30/0.14`): guided better `1`, ties `94`
  - high (`0.50/0.22`): guided better `1`, ties `94`
- Readable mode effect: **negative** in current weighting
  - guided better `0`, unguided better `10`, ties `85` (same across tested weights)

**Operational interpretation:** keep `N_SCHEMA_5_BANDED` as a named rewrite family and canonical-side auxiliary feature; do not treat it as a hard exact-target rule, and do not currently use it as a readable-mode bias.

---

### Two-tier rule upgrade

`N_SCHEMA_5_BANDED` is promoted as a two-tier candidate grammar rule:

#### (1) Tier 1 strict core (strongest current candidate grammar rule)

- Minimal-core detector: `A1_product_head_compression + A4_log_mass_conservation`
- Narrow high-precision admissibility band: `L1 <= 1`
- Interpretation: strongest currently supported rule core for precise detection.

#### (2) Tier 2 extended family (broader descriptive family)

- Same minimal-core detector: `A1 + A4`
- Broader stable admissibility band: `L1 <= 5`
- Interpretation: broader geometric/descriptive family around the same invariant compression mechanism.

#### (3) Controller test results (guided vs unguided, `n=188`)

- Strict-core detector:
  - canonical objective (`H1 proximity`): guided better `1`, baseline better `0`, ties `187` (`guided_mean=0.816326`, `baseline_mean=0.816034`)
  - readable objective (`penalty`): guided better `0`, baseline better `12`, ties `176` (`guided_mean=-0.976809`, `baseline_mean=-0.998963`)
- Extended-family detector:
  - canonical objective (`H1 proximity`): guided better `0`, baseline better `38`, ties `150` (`guided_mean=0.806572`, `baseline_mean=0.816034`)
  - readable objective (`penalty`): guided better `0`, baseline better `8`, ties `180` (`guided_mean=-0.984947`, `baseline_mean=-0.998963`)

#### (4) Final template-free rule statement

The cleanest rule-level statement currently supported by data is:

`root admissibility + delta_layer = 0 + A1 + A4`

where:

- `A1`: `delta_head_count_p = -1` (one product-head compression step)
- `A4`: `delta_total_log_count = delta_positive_log_count = delta_negative_log_count = 0` (log-mass conservation)

Template-free formulation quality (vs extended-family truth in nearby pool): `precision=1.0000`, `recall=1.0000`, `f1=1.0000`.

---

## Phase-2 Native Motif-Ablation Result: Shape Grammar Predicts Basin Identity

| Hypothesis | Status | Evidence |
|---|---|---|
| H1: H-family convergence is predicted by A1/A4-style product-head compression plus log-mass conservation plus decreasing depth. | Partially supported | A1/A4 cues contribute locally but are weak alone: `only_A1A4_features` macro-F1 = `0.1647`. They matter as part of the structural pipeline, not as sufficient predictors. |
| H2: R-family convergence is predicted by branch-preserving readable motifs such as nested P ladders, separable branches, denominator-log structures, and Exp-Log towers. | Supported | Shape motifs alone reached macro-F1 = `0.8918`, nearly matching the full L2+deltas model at `0.8960`. |
| H3: Operator sector alone is insufficient; operator sector plus structural deltas carries the signal. | Supported | `only_operator_sector` macro-F1 = `0.1597`, while `all_L2_plus_deltas` reached `0.8960`. |
| H4: Basin identity is predicted more by branch geometry and depth redistribution than by raw expression size or local law counts alone. | Supported | Top feature importances include branch symmetry/imbalance and depth-redistribution features. Shape motifs alone nearly match full performance. |
| H5: H1 behaves like a canonicalizing attractor, while R-family endpoints behave like readable-structure attractors. | Empirically supported as proxy claim | Proxy basin labels separate strongly under motif and L2 structural features, with H-family/R-family distinctions emerging from shape grammar rather than operator identity alone. |

The native motif-ablation study supports the central Phase-2 claim: terminal basin identity is foreshadowed by intermediate-layer shape grammar. The strongest empirical signal is not the operator sector alone and not A1/A4 compression alone, but the structural geometry of the expression: branch symmetry, nested P-ladders, Exp-Log towers, denominator-log forms, log-anchored branches, separable two-branch forms, and depth-histogram redistribution. This reframes EML rewrite space as a geometry of symbolic shape flow: local rewrite laws generate movement, but basin identity becomes visible through intermediate morphology.

Important caveat: these are empirical proxy-basin results, not formal theorems. The robust evidence is strongest for H-family vs Other separation and for shape motifs vs operator-sector-only or A1/A4-only features. R1 has only `16` examples in this corpus, so R1-specific conclusions are suggestive only, and fine-grained R-family subclass claims should be treated as preliminary.

---

## Shape Generalization Stress Test

| Stress test | Result | Interpretation |
|---|---:|---|
| Balanced target | macro-F1 mean = 0.9204; balanced accuracy = 0.9640 | Strong robustness under class balancing. |
| Endpoint-blind | macro-F1 mean = 0.8636 vs full = 0.8965 | Basin signal is visible before absolute child/end-state features. |
| Early-layer prediction | first-layer macro-F1 = 0.8427; best layer 12 = 0.9073 | Predictive morphology appears early and strengthens with depth. |
| Depth-held-out | macro-F1 mean = 0.7935 | Shape signal partially generalizes across scale/depth. |
| Motif scramble control | delta macro-F1 = 0.0317 drop | Motif alignment matters; signal is not purely generic feature mass. |
| Family-held-out | macro-F1 mean = 0.4274 | Family transfer is limited; avoid claiming full universality. |
| Operator-held-out | not estimable | Corpus contains only ExpMinusLog chains. |
| R1 support | 16 examples | R1-specific claims are suggestive only. |

The stress suite strengthens the morphology claim while clarifying its limits. The most important result is endpoint-blind performance: intermediate features alone retained high predictive power, which supports the claim that basin identity becomes visible before the final child state. Balanced-target performance remained very strong, and early-layer prediction shows that recognizable basin-relevant shape appears surprisingly early. However, family-held-out performance weakened substantially, so the correct claim is not full general transfer across all held-out symbolic families. The safe conclusion is that EML rewrite space exhibits a robust empirical morphology within the tested EML rewrite corpus (ExpMinusLog shortcut-chain slice), with partial depth generalization and limited family-held-out transfer.

Audit reference: detailed run artifacts are in `EML_SHAPE_GENERALIZATION_STRESS_REPORT.md` and `phase2_outputs/shape_generalization_stress/`.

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

### Multi-hop grammar steering: real chaining, mixed control signal

The multi-hop steering experiment used a real expression-level transition graph:
- fallback used = False
- average until-terminal rollout lengths:
  - baseline: 3.082759
  - guided: 2.848276
  - anti-H: 3.227586
  - greedy visibility: 2.813793
  - beam w3: 2.634483
  - beam w5: 2.641379
  - random mean: 3.052414

Guided vs baseline:
- horizon 3: delta true_H = +0.082759; delta Other_failed_H = +0.000000
- horizon 4: delta true_H = +0.082759; delta Other_failed_H = -0.068966
- until_terminal: delta true_H = +0.027586; delta Other_failed_H = -0.131034

Guided vs random:
- mixed
- until_terminal: delta true_H = +0.023448; delta Other_failed_H = +0.024828

Guided vs anti-H:
- mixed
- until_terminal: delta true_H = +0.034483; delta Other_failed_H = +0.137931

Trajectory diagnostics:
- guided H completion score did not rise overall
- guided branch symmetry declined
- anti-H obstruction score rose consistently for multi-step horizons

Interpretation:
The multi-hop steering experiment confirms that real chained rollout is possible and that grammar-guided policy improves some longer-horizon outcomes versus baseline, especially reducing Other_failed_H at horizon 4 and until-terminal. However, the result is mixed across random and anti-H controls, and the stepwise diagnostics do not show monotonic improvement in H completion indicators or branch symmetry. Therefore, the V4 grammar currently has stronger evidence as a predictive morphology model than as a reliable long-horizon control policy.

Safe conclusion:
Grammar-guided steering remains exploratory. The current evidence supports weak-to-moderate operational bias at multi-hop choice points, not solved trajectory control.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Steering reward alignment audit: prediction features are not automatically control rewards

The reward-alignment audit tested whether grammar-derived features that predict H vs failed-H also function as valid stepwise steering rewards in the multi-hop rollout graph.

Conclusion:
- current guided reward: misaligned in the tested rollout graph

Tasks completed:
- reward-signal correlations by horizon
- logistic coefficients
- AUC for true_H
- AUC for avoiding Other_failed_H
- reward ablation policy variants
- long-horizon comparison
- off-policy top-ranked vs lower-ranked candidate evaluation
- recommended reward function export

Interpretation:
The audit shows that the V4 grammar is currently stronger as a predictive morphology model than as a stepwise control policy. Features that classify successful H completion versus failed-H morphology do not automatically become valid local steering rewards. Some motifs may be useful as temporary bridge states even if they look like obstructions near terminal convergence.

Safe conclusion:
Prediction grammar and control grammar must be separated. The current evidence supports empirical morphology-based prediction, graded visibility, and H-vs-failed-H separation, but long-horizon steering requires a dedicated trajectory-aware reward model.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Trajectory reward learning: learned reward improves steering over static grammar reward

Learned model quality:
- logistic terminal-success model: AUC = 0.677488
- transition advantage model: AUC = 0.745809
- pairwise ranking model: AUC = 0.879752
- phase-aware model: AUC = 0.746354
- regularized phase-aware model: AUC = 0.743216

Pairwise ranking by horizon:
- h1: 0.445000
- h2: 0.768136
- h3: 0.890400
- h4: 1.000000
- until_terminal: 0.990000

Rollout comparison:
- learned_weighted_reward:
  - true_H = 0.142069
  - Other_failed_H = 0.177931
  - other_terminal = 0.680000
  - avg_steps = 2.438621
- static completion_minus_failure:
  - true_H = 0.048276
  - Other_failed_H = 0.320000
  - other_terminal = 0.631724
  - avg_steps = 2.413793
- random:
  - true_H = 0.058207
  - Other_failed_H = 0.303724
  - other_terminal = 0.638069
  - avg_steps = 2.316138

Key deltas:
- learned vs static:
  - delta true_H = +0.093793
  - delta Other_failed_H = -0.142069
- learned vs random:
  - delta true_H = +0.083862
  - delta Other_failed_H = -0.125793

Interpretation:
The trajectory reward learning pass improves the steering story. The earlier static completion-minus-failure reward was misaligned, but a learned reward model substantially increases true_H outcomes and reduces Other_failed_H outcomes relative to both the static reward and random policy in this audit rollout set. The strong pairwise ranking result suggests that branch choice may be better modeled as a learned ranking problem than as a hand-weighted local reward.

Nuance:
The learned reward does not yet solve long-horizon control. Completion-score monotonicity remains weak, branch-symmetry monotonicity improves only slightly, and the exported recommended reward is not explicitly phase-aware despite phase-aware models being evaluated. Some weights are counterintuitive, suggesting that obstruction-like motifs may function as useful temporary bridge states in certain phases.

Safe conclusion:
The safe conclusion is that trajectory reward learning partially converts the V4 shape grammar from a predictive morphology model into an operational steering signal. It improves steering relative to static and random policies, but it is not yet a fully solved, interpretable, long-horizon controller.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Phase-aware reward controller: interpretable phase roles, but not a stronger control model yet

Core result:
The phase-aware controller should remain experimental. It did not consistently beat static_learned_reward on the joint objective of higher true_H and lower Other_failed_H.

Policy summary:
- static_learned_reward:
  - true_H = 0.158416
  - Other_failed_H = 0.246865
  - other_terminal = 0.594719
  - avg_steps = 2.300990
- phase_aware_greedy:
  - true_H = 0.149835
  - Other_failed_H = 0.194719
  - other_terminal = 0.655446
  - avg_steps = 2.201980
- phase_aware_beam_w5:
  - true_H = 0.171617
  - Other_failed_H = 0.267987
  - other_terminal = 0.560396
  - avg_steps = 2.100330
- phase_aware_with_hysteresis:
  - true_H = 0.146535
  - Other_failed_H = 0.186799
  - other_terminal = 0.666667
  - avg_steps = 2.203960

Compared with static_learned_reward:
- phase_aware_greedy reduced Other_failed_H by -0.052145 but also reduced true_H by -0.008581.
- phase_aware_beam_w5 increased true_H by +0.013201 but worsened Other_failed_H by +0.021122.
- phase_aware_with_hysteresis reduced Other_failed_H by -0.060066 but reduced true_H by -0.011881.
- No phase-aware policy improved both true_H and Other_failed_H simultaneously.

Sanity controls:
- shuffled_phase_labels: true_H = 0.161056; failed_H = 0.189439
- random_phase_policy: true_H = 0.136898; failed_H = 0.197492
- single_global_weight_control: true_H = 0.161056; failed_H = 0.154455
- phase_aware_without_motif_features: true_H = 0.135974; failed_H = 0.200660
- phase_aware_without_visibility_features: true_H = 0.149835; failed_H = 0.193399

Interpretation:
Real phase labels and motif/visibility features matter somewhat, but not decisively. The single_global_weight_control is very strong, suggesting that much of the gain comes from a strong global reward rather than reliable phase-specific switching.

Phase-role findings:
- p_node_compression appears useful early but harmful late.
- denominator_log_structures_raw appears harmful early but useful late.
- log_mass_conservation and exp_log_tower_count remain consistently success-associated.
- denominator_log_obstruction and branch_imbalance remain consistently failure-associated.

Safe conclusion:
The phase-aware controller improves interpretability of motif roles, but it should not yet be promoted as the main control model. The current best control result remains the learned global reward, with phase-aware structure treated as experimental guidance for future reward shaping.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Global reward refinement: steering signal exists, but control remains multi-objective

The global reward refinement pass tested whether the learned global reward could be improved through objective-specific refinements, phase bonuses/penalties, conservative weighting, and lambda-weighted joint rewards.

Horizon-averaged policy comparison:
- joint_reward: true_H = 0.142099; Other_failed_H = 0.140832; other_terminal = 0.717069; avg_steps = 2.291802; joint@lambda1 = +0.001267
- current_learned_weighted_reward: true_H = 0.155512; Other_failed_H = 0.161584; other_terminal = 0.682904; avg_steps = 2.296370; joint@lambda1 = -0.006073
- single_global_weight_control: true_H = 0.148911; Other_failed_H = 0.156964; other_terminal = 0.694125; avg_steps = 2.297162; joint@lambda1 = -0.008053
- true_H_optimized_reward: true_H = 0.147591; Other_failed_H = 0.154191; other_terminal = 0.698218; avg_steps = 2.299010; joint@lambda1 = -0.006601
- failed_H_avoidance_reward: true_H = 0.125545; Other_failed_H = 0.141386; other_terminal = 0.733069; avg_steps = 2.267063; joint@lambda1 = -0.015842
- random: true_H = 0.073135; Other_failed_H = 0.305215
- static_completion_minus_failure: true_H = 0.071419; Other_failed_H = 0.309307
- baseline_default: true_H = 0.033531; Other_failed_H = 0.321716

Best horizon:
- most refined/global controllers peak at horizon 3 for joint@lambda1
- joint_reward best horizon is 3 with joint@lambda1 = 0.080396
- weak baselines/random peak at horizon 1

Lambda sweep for joint_reward:
- lambda = 0.25: true_H = 0.151683; Other_failed_H = 0.154323; joint = 0.113102
- lambda = 0.5: joint = 0.084950
- lambda = 1.0: joint = -0.015050
- lambda = 1.5: joint = -0.052145
- lambda = 2.0: joint = -0.145215

Interpretation:
No refined controller clearly dominates both objectives. The current learned reward remains the strongest true_H maximizer among global-style contenders. The joint_reward improves the lambda=1 joint score mainly by reducing Other_failed_H, but it sacrifices true_H. The failed_H_avoidance_reward lowers failed_H but sacrifices true_H more strongly. Therefore, the control problem should be treated as multi-objective rather than solved by a single scalar reward.

Safe conclusion:
The global reward refinement pass confirms that learned rewards carry real steering signal and strongly outperform random/static/baseline policies. However, no refined policy is ready for promotion as a robust controller. The correct next framing is Pareto-style control: true_H maximization and Other_failed_H avoidance form a tradeoff frontier.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Pareto steering frontier: control is risk-profile dependent

The Pareto steering experiment mapped the tradeoff between maximizing true_H and minimizing Other_failed_H. The result supports promoting a Pareto controller selection layer rather than a single universal controller.

Overall Pareto-optimal policies:
- joint_reward_lambda_1.25
- joint_reward_lambda_0.5
- joint_reward_lambda_0.25
- current_learned_weighted_reward
- static_learned_reward
- phase_aware_beam_w5

Dominated weak baselines:
- baseline_default
- static_completion_minus_failure
- random

Key selections:
- knee point: static_learned_reward
- best true_H: phase_aware_beam_w5
- best failed_H avoidance: joint_reward_lambda_1.25
- best balanced: joint_reward_lambda_1.25
- short horizon: joint_reward_lambda_0.5
- long horizon: joint_reward_lambda_1.5
- fastest terminal: phase_aware_beam_w3

Bootstrap Pareto-membership stability:
- joint_reward_lambda_0.5: 0.915
- joint_reward_lambda_1.25: 0.790
- phase_aware_beam_w5: 0.790
- current_learned_weighted_reward: 0.560
- joint_reward_lambda_1.5: 0.530

Interpretation:
The Pareto frontier resolves the apparent mixed steering results. The control problem is not solved by a single universally dominant scalar reward. Instead, controller choice depends on risk preference and horizon. Some policies are better for aggressive H completion, while others are better for avoiding Other_failed_H or balancing both objectives. This supports a Pareto/risk-profile controller selection layer as the current best steering architecture.

Safe conclusion:
The current control result should be framed as Pareto-guided steering, not universal control. Learned rewards clearly outperform weak baselines, and several policies lie on a stable frontier, but the best policy depends on the desired tradeoff between true_H completion and failed-H avoidance.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Pareto controller selector validation: held-out evidence supports promotion

Held-out setup:
- starts total = 303
- train = 212
- held-out = 91

Selected policies by risk profile:
- aggressive_H: phase_aware_beam_w5
  - true_H = 0.145055
  - Other_failed_H = 0.298901
  - joint = -0.153846
  - regret vs oracle = 0.000000
  - bootstrap modal stability = 0.953
- balanced: joint_reward_lambda_1.5
  - true_H = 0.129670
  - Other_failed_H = 0.144615
  - joint = -0.014945
  - regret vs oracle = 0.009231
- conservative: joint_reward_lambda_1.5
  - true_H = 0.129670
  - Other_failed_H = 0.144615
  - joint = -0.014945
  - regret vs oracle = 0.002637
  - bootstrap modal stability = 0.653
- short_horizon: failed_H_avoidance_reward
  - true_H = 0.175824
  - Other_failed_H = 0.230769
  - joint = -0.054945
  - regret vs oracle = 0.000000
- long_horizon: joint_reward_lambda_1.5
  - true_H = 0.184615
  - Other_failed_H = 0.105495
  - joint = 0.079121
  - regret vs oracle = 0.000000
- fastest_terminal: phase_aware_with_hysteresis
  - true_H = 0.105934
  - Other_failed_H = 0.229011
  - avg_steps = 2.180220
  - regret vs oracle = 0.116484

Generalization diagnostics:
- low-regret share, regret <= 0.02: 0.8333
- selected policy beating current_learned_weighted_reward baseline metric share: 1.0
- selector generalizes: True
- experiment decision: A_promote_pareto_controller_selection_layer

Interpretation:
The held-out validation supports promoting the Pareto controller selection layer. The selector chooses different policies for different steering goals and achieves low regret for most profiles. This confirms that EML steering is better framed as risk-profile-dependent control than as a search for one universal reward. The strongest validated profiles are aggressive_H, conservative, balanced, short_horizon, and long_horizon.

Caution:
The fastest_terminal profile remains weaker, with higher regret and lower bootstrap stability. It should remain experimental.

Safe conclusion:
The Pareto selector layer generalizes on held-out starts and should be promoted as the current best control architecture. It does not prove universal control, but it provides an operational steering framework: choose the controller according to the desired tradeoff between true_H completion, failed-H avoidance, horizon, and terminal speed.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### External held-out validation: partial generalization under moderate drift

External corpus:
- chains: 1594
- states: 478
- transitions: 3188
- H/R/Other distribution:
  - H = 164
  - R = 93
  - Other = 1337

Locked V4 generalization:
- basin prediction macro-F1 = 0.629351
- morphology vs compression gain = +0.303270
- visibility tier reliability = 0.722710
- true_H vs failed_H score = 0.684642
- Pareto selector low-regret share = 0.8333
- selector beats baseline share = 0.6667
- drift level = moderate drift
- final decision = B_partial_external_generalization

Interpretation:
The external held-out validation provides partial generalization evidence. The strongest transferring result is the morphology-vs-compression control: V4 morphology still adds substantial predictive value beyond generic formula condensation on fresh held-out data. Graded visibility remains useful, and the Pareto selector retains a strong low-regret share. However, basin prediction and true_H-vs-failed_H separation weaken relative to internal results, and the drift analysis indicates moderate distribution shift.

Safe conclusion:
The V4 EML shape grammar and Pareto steering selector partially generalize to a fresh held-out rewrite corpus. The core morphology-over-compression claim transfers strongly, while finer basin prediction and H-vs-failed-H separation require further validation and possible calibration under drift.

Caveat:
This is empirical evidence over a generated held-out EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### External drift calibration: V4 grammar transfers, but needs calibration under drift

Final diagnosis:
- D_mixed
- failed-H validation support = 630
- not support-limited

Basin prediction:
- locked macro-F1 = 0.651688
- locked balanced accuracy = 0.733866
- best calibrated macro-F1 = 0.692010
- best mode = class_prior_adjustment
- gain = +0.040322

Probability calibration:
- locked ECE = 0.152252
- confidence_calibration_only ECE = 0.036219
- delta = -0.116033
- lightweight_adapter ECE = 0.032857
- delta = -0.119395
- Brier score improved in all calibrated modes

Visibility reliability:
- locked weighted reliability = 0.791014
- class_prior_adjustment = 0.879833
- lightweight_adapter = 0.880878
- confidence_calibration_only = 0.874608

true_H vs failed_H:
- locked macro-F1 = 0.594120
- subtype_threshold_calibration macro-F1 = 0.868749
- gain = +0.274629
- lightweight_adapter macro-F1 = 0.793695
- gain = +0.199575

Pareto selector:
- locked low-regret share = 0.8333
- reward_score_calibration low-regret share = 1.0000
- locked beats-baseline share = 0.6667
- reward_score_calibration beats-baseline share = 1.0000

Drift residual:
- locked L1 residual = 0.200627
- class_prior_adjustment = 0.089864
- confidence_calibration_only = 0.112853
- lightweight_adapter = 0.137931

Interpretation:
External drift calibration shows that the locked V4 grammar does not collapse under moderate drift. Several weaknesses in locked external evaluation are substantially recoverable through lightweight calibration, especially class-prior adjustment, probability calibration, subtype-threshold calibration, and reward-score calibration. This suggests the external weakness is partly a calibration/prior-shift problem rather than a failure of the morphology itself.

Safe conclusion:
The V4 EML shape grammar and Pareto steering selector partially transfer to external held-out data and improve substantially with calibration. The grammar does not need to be rediscovered, but external deployment should include calibration of priors, visibility confidence, failed-H thresholds, and reward scores.

Caveat:
This is empirical evidence over a generated held-out EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Second external validation: calibration-stable generalization

Second external corpus:
- corpus name: heartfield_phase3_external_heldout_chains_02
- chains = 1562
- states = 472
- transitions = 3124
- H/R/Other:
  - H = 203
  - R = 80
  - Other = 1279
- true_H count = 203
- Other_failed_H count = 965
- R/R1 support:
  - R = 80
  - R1 = 3
- depth range = 0.0 to 1.0
- operator sector = ExpMinusLog

Locked V4 evaluation:
- basin prediction macro-F1 = 0.664480
- balanced accuracy = 0.841623
- ECE for H-family = 0.168964
- morphology vs compression gain = +0.100166
- true_H vs failed_H macro-F1 = 0.420409
- Pareto selector low-regret share = 0.5000
- selector beats baseline share = 1.0000

Pre-registered calibrated recipe:
- class-prior adjusted basin macro-F1 = 0.700962
- gain = +0.036481
- confidence-calibrated ECE = 0.035526
- subtype-threshold calibrated true_H vs failed_H macro-F1 = 0.671735
- gain = +0.251325
- reward-score calibrated selector low-regret share = 1.0000
- gain = +0.5000
- selector beats baseline share = 1.0000, unchanged because locked was already max

Reproducibility vs external01:
- basin macro-F1 gain:
  - external01 = +0.040322
  - external02 = +0.036481
- true_H vs failed_H gain:
  - external01 = +0.274629
  - external02 = +0.251325
- selector low-regret gain:
  - external01 = +0.166667
  - external02 = +0.500000

Drift:
- external02 drift profile differs from external01
- selector policy recommendations stayed stable across external01 and external02 for all risk profiles

Final robustness label:
- B_calibration_stable_generalization

Interpretation:
The second external validation strengthens the external-transfer claim. The locked V4 grammar again transferred partially, morphology still beat compression, and the pre-registered calibration recipe improved basin prediction, calibration error, true_H-vs-failed_H separation, and Pareto selector low-regret performance. Importantly, these gains reproduced despite a different drift profile from external01, and risk-profile policy recommendations stayed stable across both external corpora.

Safe conclusion:
The V4 EML shape grammar is not merely overfit to the original corpus. Across two external held-out corpora, the grammar shows partial locked transfer and calibration-stable generalization. The strongest stable deployment architecture is now: locked V4 grammar, fixed motif extraction, external calibration layer, and Pareto risk-profile controller selector.

Caveat:
This is empirical evidence over generated held-out EML rewrite corpora. It remains limited to the tested operator sector and corpus-generation regime. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Phase-2 Shape Grammar Synthesis

For the consolidated reviewer-facing synthesis of Phase-2 morphology, visibility, subtype, and H-completion/failure results, see:

- `EML_PHASE2_SHAPE_GRAMMAR_SYNTHESIS.md`

This section is a pointer only. The full synthesis, claim-status table, V4 grammar summary, unresolved items, and next-research recommendations are maintained in the dedicated synthesis report.

### Branch divergence: shared states exist, but move-level prediction is not solved

Retrospective branch-divergence results:
- shared-state groups = 482
- high-entropy divergent shared states = 80
- shared-state outgoing moves analyzed = 22,968
- recoverability classifier: macro-F1 = 0.684; balanced accuracy = 0.765
- retrospective branch-choice classifier: macro-F1 = 1.000; balanced accuracy = 1.000

Leakage-safe addendum:
- grouped split by shared state
- all outgoing moves from a shared state kept in the same split
- test scoring excludes terminal/future identity
- conclusion_category = C
- conclusion: explanatory only / not predictive yet

Interpretation:
The branch-divergence experiment shows that some rewrite states are genuinely shared by multiple possible future outcomes. This supports the idea that static morphology alone does not fully determine terminal behavior; outgoing rewrite choice matters. However, the leakage-safe held-out validation shows that current move-level signatures do not yet generalize reliably enough to predict the best outgoing move on unseen shared states.

Safe conclusion:
Branch divergence is real and useful for retrospective explanation, but fine-grained move-level policy learning remains unsolved. The current GPS should be presented as a diagnostic and risk-profile steering assistant, not as a guaranteed next-move oracle.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpus. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Controlled fork dataset: move-level steering improves with lookahead

Dataset:
- controlled fork states = 576
- rollout rows = 54,033
- move feature rows = 4,548
- train states = 332
- held-out states = 143

Held-out top-1 true_H comparison:
- current_gps_score = 0.364
- new_no_lookahead_model = 0.573
- new_lookahead_3_step_model = 0.601
- new_graph_context_model = 0.601

Best model:
- new_lookahead_3_step_model by top-1 true_H
- graph_context matched it at 0.601

Required conclusion:
- A: richer controlled fork data

Interpretation:
The controlled fork dataset resolves the earlier move-level failure. The previous leakage-safe shared-state addendum found that move-level prediction was not solved using the existing retrospective features. The controlled fork expansion shows that the problem is not hopeless; it requires richer fork-specific data and short-horizon lookahead. With controlled fork rollouts, held-out top-1 true_H ranking improves substantially over the current GPS score.

Safe conclusion:
Exact next-move steering is not solved by static morphology alone, but it becomes significantly more learnable when fork states are expanded with controlled rollouts and 3-step lookahead features. This supports the next GPS direction: combine state diagnosis with lookahead-based move ranking.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpus and controlled fork expansion. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### External fork lookahead validation: locked gains persist under external drift

External fork evaluation set:
- external fork states = 6,202
- external fork candidates = 68,975

Locked external ranking (overall):
- current_gps_score top-1 true_H = 0.516
- lookahead_3_step_model top-1 true_H = 0.854
- graph_context_model top-1 true_H = 0.854
- graph_context_model pairwise AUC = 1.000

Calibration-only adaptation:
- external02 top-1 gain after calibration for lookahead_3_step_model = +0.000
- interpretation: locked lookahead ranking was already strong in this external fork split

Decision label:
- A: strong_external_lookahead_generalization

Interpretation:
The external fork validation indicates that 3-step lookahead move ranking can generalize beyond the controlled fork expansion to fresh external fork states, with a substantial lift over current GPS scoring on top-1 true_H candidate selection. Graph-context scoring matches the 3-step lookahead model in this run.

Safe conclusion:
External fork results support promoting lookahead ranking as an experimental GPS mode for move selection, while retaining explicit safe framing that it is an empirical steering aid rather than a guaranteed oracle.

Caveat:
This is empirical evidence over held-out EML rewrite corpora under the tested generation and drift regime. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### V6 trajectory motif mining: provisional trajectory grammar and core guards

Group counts:
- lookahead_rescues = 3403
- gps_correct_lookahead_correct = 1891
- gps_wrong_lookahead_wrong = 908
- lookahead_false_positive = 0
- graph_context_only_wins = 0

Classifier comparison:
- immediate only top-1 true_H = 0.856689; pairwise AUC = 0.999643; MRR = 0.857067
- 3-step trajectory top-1 true_H = 0.857596; pairwise AUC = 0.999989; MRR = 0.857596
- graph-context top-1 true_H = 0.857596; pairwise AUC = 1.000000; MRR = 0.857596
- combined trajectory grammar top-1 true_H = 0.857596; pairwise AUC = 1.000000; MRR = 0.857596

Deltas vs immediate:
- 3-step top-1 true_H gain = +0.000907
- 3-step pairwise AUC gain = +0.000345
- graph-context top-1 true_H gain = +0.000907
- combined top-1 true_H gain = +0.000907

Delayed signal findings:
- true_H trajectory: delayed AUC 0.859 vs immediate 0.472, gain +0.387
- visibility trajectory: delayed AUC 0.861 vs immediate 0.498, gain +0.363
- failed_H risk trajectory: delayed AUC 0.815 vs immediate 0.544, gain +0.271
- exp_log_tower trajectory: delayed AUC 0.681 vs immediate 0.636, gain +0.045
- obstruction trajectory: delayed AUC 0.314 vs immediate 0.460, gain -0.146

V6 rule recommendation:
- Recommendation = B, provisional additions with selective core guards

Promote as core guards:
- V6_RULE_01_RECOVERABLE_H_BRIDGE
- V6_RULE_02_TERMINAL_OBSTRUCTION_RISK
- false_H_jump_then_failure

Promote as provisional motifs:
- denominator_log_to_exp_log_cleanup
- obstruction_resolves_by_step_2
- delayed_H_completion
- temporary_R_bridge_to_H

Keep experimental:
- visibility_promotion
- branch_imbalance_declines_after_delay
- log_anchor_resolves_after_bridge

Interpretation:
The V6 mining run shows that immediate features are already near ceiling for candidate ranking, so trajectory motifs add only small top-line performance gains in this run. However, delayed trajectory signals are much more informative than immediate snapshots for true_H, visibility, and failed_H risk trajectories. Therefore, V6 should be treated primarily as an explanation and guard-layer upgrade: it helps distinguish recoverable bridge behavior, terminal obstruction persistence, and false H jumps.

Safe conclusion:
V6 trajectory motifs should be added provisionally to the grammar dictionary, with recoverable bridge and terminal obstruction rules promoted as core guards. The result strengthens GPS explanation quality more than it improves already-high ranking accuracy.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpora. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### V6 explanation validation: broader coverage, but precision not yet improved

The V6 explanation validation tested whether trajectory-motif explanations improve the interpretability of lookahead steering.

Reliable explanation classes in this run:
- temporary_R_bridge_to_H
- delayed_H_completion
- recoverable_H_bridge
- obstruction_resolves_by_step_2

Misleading explanation patterns flagged:
- delayed_H_completion_without_true_H
- terminal_obstruction_risk_but_true_H

V5 vs V6 summary:
- V5 precision = 0.269
- V6 precision = 0.269
- V5 coverage = 0.534
- V6 coverage = 0.596

Interpretation:
V6 did not improve explanation precision over V5 in this run, but it improved explanation coverage while preserving precision. This means V6 trajectory motifs help the GPS explain more lookahead decisions, but the explanation classes still need refinement before being treated as highly reliable causal or rule-like descriptions.

Safe conclusion:
V6 trajectory explanations should be treated as provisional. The most useful additions are recoverable bridge and delayed-completion style explanations, but misleading cases remain. V6 currently improves explanation coverage more than explanation correctness.

Caveat:
This is empirical exploratory evidence over held-out EML fork cases. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Step-2 depth family law: shortcut-family identity collapses to second-step depth

The targeted validation tested whether the lens_00000007 lane geometry was primarily driven by step2_delta_expr_tree_depth.

Results:
- step2_delta_expr_tree_depth alone macro-F1 = 1.0000
- step2_delta_expr_tree_depth + branch imbalance macro-F1 = 1.0000
- lens_00000007 available-features macro-F1 = 1.0000
- shuffled depth-alone macro-F1 = 0.1995
- required conclusion = A: step2 depth alone is a strong family law

Important implementation note:
candidate_visibility_rank was not present in the family table, so full lens_00000007 was evaluated using available features:
- step2_delta_expr_tree_depth
- i2c_delta_branch_size_imbalance
missing:
- candidate_visibility_rank

Interpretation:
The earlier lens_00000007 geometry revealed a shortcut-family lane structure, but the follow-up shows that the core separating variable is even simpler: second-step expression-depth change. In the tested shortcut-family corpus, A/B/C/H family identity is perfectly separated by step2_delta_expr_tree_depth, far above shuffled control. This suggests a focused A1/A4 follow-on law: after the initial log-lift phase, the second-step depth delta determines the shortcut-family mode.

Promote as:
A1/A4-L3: second-step depth family law

Safe conclusion:
A1/A4-L3 is the strongest current focused law candidate after the original A1/A4 log-lift family. It should be added to the grammar dictionary as a strong empirical candidate law, with external-label caveats.

Caveat:
This is empirical evidence over the current shortcut-family table. External shortcut-family labels are not currently available, so external01/external02 replication for this exact family-law task remains untested. This is not a theorem, and no Lean core or theorem-stack changes were made.

Exact step2 depth rule table (from `step2_depth_rule_table.csv`):
- `step2_delta_expr_tree_depth = -1` -> mapped family `H`; support `516`; purity `1.0000`; ambiguity `low`
- `step2_delta_expr_tree_depth = 0` -> mapped family `B`; support `2226`; purity `1.0000`; ambiguity `low`
- `step2_delta_expr_tree_depth = 1` -> mapped family `C`; support `1662`; purity `1.0000`; ambiguity `low`
- `step2_delta_expr_tree_depth = 2` -> mapped family `A`; support `3435`; purity `1.0000`; ambiguity `low`

Ambiguous values:
- none in the current shortcut-family table (`second_family` empty for all depth bins; `second_share = 0.0`).

Failure/misclassification examples:
- none for depth-alone classification in the current validation split (confusion matrix is perfectly diagonal; macro-F1 = 1.0000).

### Rewrite-site forecast V2: A1/A4-L3 remains diagnostic, not pre-child forecastive

The rewrite-site forecast V2 tested whether better AST-based rewrite-site extraction could make the A1/A4-L3 second-step depth family law predictable before observing the child transition.

Support retained:
- token_diff: 7839 rows, 1.00
- ast_exact: 3137 rows, 0.4002
- ast_exact_or_high_confidence: 3137 rows, 0.4002

Best depth-mode macro-F1:
- token_diff: 0.3833
- ast_exact: 0.3724
- ast_exact_or_high_confidence: 0.3724

Best H-mode F1:
- token_diff: 0.1757
- ast_exact: 0.1897
- ast_exact_or_high_confidence: 0.1897

Conclusion:
- C: local signal remains weak even with better extraction

Interpretation:
AST-based site extraction improved the quality of rewrite-site reconstruction but did not reveal a strong pre-child forecast signal. Therefore A1/A4-L3 should be treated as a strong observed diagnostic law, not a reliable pre-child forecasting law. The family identity is cleanly determined by the observed second-step depth delta, but available parent/intermediate/site-local features do not reliably predict that delta before the child transition.

Safe conclusion:
A1/A4-L3 remains valid as a diagnostic shortcut-family law in the tested corpus, but not as a forecast law from current pre-child features.

Caveat:
This is empirical evidence over reconstructed rewrite-site data. It is not a theorem, not a universality claim, and no Lean core or theorem-stack changes were made.

### Safe compact move-ranking lens: basin-margin plus H-distance beats lookahead3 baseline

The move-ranking lens-family safety validation tested whether the apparent high-performing ranking lenses were legitimate GPS ranking features or artifacts of post-child/lookahead/schema-dependent signals.

Required conclusion:
A. safe compact move-ranking family beats lookahead3/graph-context

Baselines:
- lookahead3_score top1 true_H: 0.8536
- graph_context_score top1 true_H: 0.8536
- current_GPS top1 true_H: 0.3049
- h_distance_basin_geometry top1 true_H: 0.8294

Best/simplest safe preserved lens:
- lens_00014225
- effective ranking-table features:
  - basin_margin_delta
  - distance_to_h_candidate

Metrics:
- top1 true_H: 0.8838
- MRR: 0.9307
- AUC: 0.8992
- external01 top1: 0.8711
- external02 top1: 0.8696
- post-child-removal drop: 0.0
- lookahead-removal drop: 0.0
- candidate-safe-only performance: unchanged

Interpretation:
The validated safe ranking signal is a compact basin-margin/H-distance steering coordinate. It improves over lookahead3 and graph-context baselines without relying on post-child diagnostic features or lookahead-derived features.

Lookahead-enhanced variant:
- distance_to_h_candidate + h3_lookahead_gain_y
- top1 true_H: 0.9329
- MRR: 0.9589
- AUC: 0.9397
- lookahead-removal drop: 0.0651
This is useful as an enhanced ranking layer but should be distinguished from the safer compact default.

Safe conclusion:
A compact candidate-safe lens, basin_margin_delta + distance_to_h_candidate, should be promoted as the default safe move-ranking geometry layer for GPS. Lookahead-enhanced variants remain useful but should be labeled separately.

Caveat:
This is an empirical ranking-layer result over the tested ranking-table projection and external splits. It is not a theorem, not a universality claim, and no Lean theorem-stack changes were made.

### Morphology-space geometry: trajectory flow explains what scalar laws missed

The morphology-space geometry experiment tested whether EML regularities are better understood as trajectory flow through high-dimensional shape space rather than isolated scalar monotonic laws.

Required-question snapshot:
- real structure vs artifact: likely_real_structure
- basins occupy distinguishable regions: yes
- mean trajectory H-projection signal: 1.5325
- geometric law candidates:
  - strong geometric candidate = 1
  - provisional geometric candidate = 1
- geometry explaining scalar-law weakness: plausible
- GPS should use distance/direction-to-basin features: yes_experimental

Forecasting / ranking comparison:
- candidate ranking top-1 true_H:
  - scalar = 0.516
  - geometry = 0.646
  - gain = +0.1298
- candidate ranking MRR:
  - scalar = 0.734
  - geometry = 0.848
- basin macro-F1:
  - scalar = 0.980
  - geometry = 0.979
- terminal gate precision:
  - saturated at 1.000 in this evaluation slice

External drift:
- external01_mean_shift = 0.3098
- external02_mean_shift = 0.3199

Interpretation:
The scalar law-mining pass found mostly weak or artifact-prone candidates, but the geometry experiment shows that rewrite behavior has meaningful structure in morphology space. The main gain appears in candidate move ranking, where geometry improves top-1 true_H selection and MRR over scalar features. This suggests that the strongest regularities may be geometric flow patterns — distance, direction, and basin approach — rather than single-feature monotonic laws.

Safe conclusion:
Morphology-space geometry should be added to the GPS as an experimental steering layer. The result supports the original visual intuition from the 3D trajectory plots: different rewrite outcomes move along distinguishable paths through morphology space. This is empirical trajectory-flow evidence, not formal proof of a geometric law.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpora. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Geometric law candidate deep dive: one provisional trajectory-flow law survives

Overall conclusion:
- B: provisional level

Candidate decisions:
- G1: geom_basin_margin_increases_pre_convergence
  - decision = C: useful_forecasting_feature_only
  - reason: strong support/replication, but weaker embedding robustness gate
- G2: geom_true_h_monotonic_distance_reduction
  - decision = B: provisional_geometric_law
  - reason: strong effect, strong controls, and robustness across multiple embedding spaces

Interpretation:
The scalar law discovery pass did not produce additional strong candidate laws, but morphology-space geometry produced a more promising direction. The deep dive suggests that true_H behavior may be better captured as monotonic distance reduction toward an H-region in morphology space than as a single scalar feature law. G2 is therefore retained as a provisional geometric rewrite law candidate, while G1 is retained only as a useful forecasting feature.

Safe conclusion:
The strongest current post-A1/A4 law candidate is geometric rather than scalar: true_H trajectories appear to reduce distance toward the H-region in morphology space under the tested representation. This remains provisional and empirical, not a proven theorem.

Caveat:
This is empirical exploratory evidence over the tested EML rewrite corpora and embedding/feature representations. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Original log-sign geometry validation: focused Exp/Log/sign space strongly separates operator sectors

The original-feature replication tested the exact seven-feature Mathematica-aligned geometry:
- SignedLogImbalance
- ExpNegativeLogMix
- TotalLogCount
- ExpCount
- RepeatedNegativeLog
- NegativeLogCount
- PositiveLogCount

Operator sectors:
- ExpMinusLog
- ExpPlusLog
- XMinusLog

Required-question results:
- exact seven-feature geometry separates operators: yes
- stronger than broad morphology geometry: yes
- best accuracy = 0.9953
- broad geometry best accuracy = 0.6399
- different flow directions by operator: yes
- candidate operator-sector geometric law: provisional_candidate
- add as lightweight GPS layer: yes_experimental

Feature drivers:
- PC1: SignedLogImbalance, PositiveLogCount, NegativeLogCount
- PC2/PC3: ExpCount, TotalLogCount, ExpNegativeLogMix

Interpretation:
The historical 3D Mathematica plots were not merely visual artifacts. The focused seven-feature Exp/Log/sign geometry strongly separates operator sectors and outperforms the broader morphology feature geometry. This suggests that some rewrite regularities are best captured in carefully chosen low-dimensional geometry rather than broad aggregate feature spaces.

Safe conclusion:
Original log-sign geometry provides strong empirical evidence for operator-sector structure in EML rewrite space. The strongest current interpretation is that ExpMinusLog, ExpPlusLog, and XMinusLog occupy distinct regions and flow directions in focused Exp/Log/sign morphology space. This should be treated as a provisional operator-sector geometric law candidate and added to the GPS as an experimental diagnostic layer.

Caveat:
This is empirical geometry evidence, not a formal theorem. No Lean core or theorem-stack changes were made.

### Terminal explanation precision gate: selective terminal claims recover trust

The terminal explanation precision gate tested whether V6.1 terminal explanations should be issued selectively rather than always.

Results:
- V6.1 ungated: precision = 0.584; coverage = 0.461
- V7 ungated: precision = 0.295; coverage = 0.861
- calibrated gate coverage at precision >= 0.70 = 0.385
- calibrated gate coverage at precision >= 0.80 = 0.337

Conclusion:
- A: gated V6.1 should replace ungated V6.1 for terminal explanations

Interpretation:
V7 should not be promoted. V6.1 remains the better explanation grammar, but terminal explanations should be gated. The calibrated gate provides a high-precision subset of terminal claims while allowing the GPS to abstain when terminal implication is uncertain. This resolves the explanation problem by separating always-available local/trajectory explanations from selective terminal explanations.

Safe conclusion:
The GPS explanation architecture should be:
- local move effects: always available
- short-horizon trajectory effects: always available
- terminal forecast explanations: gated/selective
- uncertain terminal cases: explicitly abstain

Caveat:
This is empirical exploratory evidence over held-out EML fork cases. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.

### Explanation target audit: explanations must be scoped by level

The explanation target audit separated explanation correctness into three target levels:
- local move explanation
- short-horizon trajectory explanation
- terminal outcome explanation

Results:
- V5: local = 0.652; trajectory = 0.999; terminal = 0.504
- V6: local = 0.684; trajectory = 0.822; terminal = 0.451
- V6.1: local = 0.827; trajectory = 0.951; terminal = 0.584
- Exemplar: unsupported in this target-audit mapping

Conclusion:
- B: bad/mixed explanation targets

Interpretation:
The earlier explanation-validation failures were largely caused by evaluating all explanations as if they were terminal-outcome claims. The audit shows that explanations can be valid locally or over short-horizon trajectory behavior even when they are not decisive terminal predictions. V6.1 is strongest when evaluated with scoped targets, especially at the local and terminal levels, while retaining strong trajectory-level validity.

Safe conclusion:
GPS explanations should be layered rather than absolute. The system should distinguish local move effects, short-horizon trajectory effects, and terminal risk forecasts. A locally correct explanation does not guarantee terminal true_H completion.

Caveat:
This is empirical exploratory evidence over held-out EML fork cases. It is not causal proof, not a universality claim, not a theorem, and no Lean core or theorem-stack changes were made.
