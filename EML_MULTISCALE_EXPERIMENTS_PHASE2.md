# EML Multiscale Experiments Phase 2

## Data-native setup
- Shortcut chains analyzed: 7839
- Terminal basin classes: {'Other': 6482, 'H_family': 812, 'H1': 98, 'R_family': 431, 'R1': 16}
- Features computed on parent/intermediate structure + parent->intermediate and intermediate->child deltas.

## RAG-motif hypotheses as measurable ablations
- remove_branch_symmetry: macro_f1=0.8978 (+/- 0.0124), acc=0.9489, n_features=124
- remove_depth_histogram: macro_f1=0.8961 (+/- 0.0131), acc=0.9472, n_features=104
- remove_A1A4_compression: macro_f1=0.8961 (+/- 0.0131), acc=0.9472, n_features=126
- all_L2_plus_deltas: macro_f1=0.8960 (+/- 0.0130), acc=0.9470, n_features=136
- remove_operator_sector: macro_f1=0.8959 (+/- 0.0134), acc=0.9470, n_features=135
- remove_head_histogram: macro_f1=0.8945 (+/- 0.0152), acc=0.9470, n_features=108
- only_shape_motifs: macro_f1=0.8918 (+/- 0.0156), acc=0.9447, n_features=36
- only_A1A4_features: macro_f1=0.1647 (+/- 0.0009), acc=0.6096, n_features=10
- only_operator_sector: macro_f1=0.1597 (+/- 0.0564), acc=0.7241, n_features=1

## Interpretation
- Compare `all_L2_plus_deltas` against `only_operator_sector`, `only_A1A4_features`, and `only_shape_motifs` to identify whether shape-delta signal dominates operator-only or compression-only signals.
- Top predictive features (importance) are exported for direct motif inspection.

## Output tables
- `phase2_outputs\multiscale_phase2_native\native_chain_feature_table.csv`
- `phase2_outputs\multiscale_phase2_native\native_chain_ablation_scores.csv`
- `phase2_outputs\multiscale_phase2_native\native_chain_feature_importance.csv`
- `phase2_outputs\multiscale_phase2_native\eml_multiscale_phase2_native_results.json`

## Strongest-claim section update
- Updated in `EML_REWRITE_SPACE_THEORY_REPORT.md` with native chain-ablation support note.

### Subtype Stability Validation: Other_failed_H emerges as a stable grammar subtype

The subtype-stability validation tested whether the R/Other morphology subtypes discovered in the previous pass were stable under bootstrap resampling, split-half validation, out-of-sample prediction, compression-controlled subtype validation, and promotion scoring.

Validated promotion outcome:
- promote_to_core: Other_failed_H
- promote_to_provisional: Other_failed_H_2
- keep_experimental: Other_failed_H_1, R_mixed_bridge, R_denominator_bridge, R_mixed_bridge_3
- reject_or_merge: R_mixed_bridge_2

The most important validated result is that Other_failed_H should be promoted into the core grammar. This suggests that part of the broad Other class is not arbitrary residue; it contains a stable failed-H morphology subtype. In other words, some chains develop H-like or canonicalizing morphology but do not complete into the H-family endpoint. This helps explain why Other sometimes appears close to H-like corridor structure in earlier experiments. R-family subtypes remain more experimental in this validation pass and should not yet be promoted to core.

Caveat:
This is empirical Phase-2 evidence from subtype validation using proxy basin identity and feature-derived taxonomy. It is not a Lean theorem, not a causal claim, and no Lean core or theorem-stack changes were made.

This subsection is mirrored for cross-report consistency. The authoritative synthesis remains in EML_REWRITE_SPACE_THEORY_REPORT.md and FINAL_SPLIT_CONCLUSION_REPORT.md.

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
