# EML Shape Generalization Stress Report

## Setup
- Samples: `7839`
- Label counts: `{'Other': 6482, 'H_family': 812, 'H1': 98, 'R_family': 431, 'R1': 16}`
- Source families: `{'A': 3435, 'B': 2226, 'H': 516, 'C': 1662}`
- Operators: `{'ExpMinusLog': 7839}`
- R1 support (explicit): `16`

## What survived stress testing?
- Balanced-target performance remains strong (`macro-F1` mean `0.9204`; `balanced-accuracy` mean `0.9640`).
- Motif alignment matters: scrambling motif columns reduces `macro-F1` by `0.0317` on average.
- Endpoint-blind prediction stays informative (endpoint-blind `macro-F1` mean `0.8636`).

## What weakened?
- Family-held-out transfer is weaker (`macro-F1` mean `0.4274`), indicating template-shift cost.
- Depth-held-out transfer is weaker than in-domain (`macro-F1` mean `0.7935`).
- Operator-held-out transfer is not estimable with current corpus operator diversity (mostly single-sector chains).

## Which claims remain safe?
- Intermediate morphology still carries predictive signal under balancing, scramble controls, and endpoint-blind constraints.
- Shape motifs outperform operator-only and A1/A4-only predictors as a robust empirical trend.
- Claims are safe at proxy-family level (`H-family / R-family / Other`), not as formal theorem statements.

## Which claims need softer wording?
- R1-specific claims should remain soft due to very small support (`n=16`).
- Fine-grained R-family subclass conclusions should be treated as provisional.
- Cross-operator generalization claims should remain conditional until multi-operator chain coverage is expanded.

## Output files
- `phase2_outputs\shape_generalization_stress\shape_generalization_stress_results.json`
- `phase2_outputs\shape_generalization_stress\balanced_target_scores.csv`
- `phase2_outputs\shape_generalization_stress\family_heldout_scores.csv`
- `phase2_outputs\shape_generalization_stress\depth_heldout_scores.csv`
- `phase2_outputs\shape_generalization_stress\operator_heldout_scores.csv`
- `phase2_outputs\shape_generalization_stress\motif_scramble_control.csv`
- `phase2_outputs\shape_generalization_stress\endpoint_blind_scores.csv`
- `phase2_outputs\shape_generalization_stress\early_layer_prediction_curve.csv`
