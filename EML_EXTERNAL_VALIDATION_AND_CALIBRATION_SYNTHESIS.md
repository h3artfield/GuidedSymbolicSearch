# EML External Validation and Calibration Synthesis

## 1. Executive summary
The V4 EML shape grammar partially generalized to a fresh held-out rewrite corpus under locked evaluation. The strongest locked transfer was morphology-over-compression. Under moderate drift, calibration substantially improved basin prediction, visibility reliability, true_H vs failed_H separation, and Pareto selector performance.

## 2. External corpus
- chains = 1594
- states = 478
- transitions = 3188
- H = 164
- R = 93
- Other = 1337

## 3. Locked external validation
- basin prediction macro-F1 = 0.629351
- morphology vs compression gain = +0.303270
- visibility tier reliability = 0.722710
- true_H vs failed_H score = 0.684642
- Pareto selector low-regret share = 0.8333
- selector beats baseline share = 0.6667
- drift level = moderate drift
- final decision = B_partial_external_generalization

## 4. Drift calibration
- final diagnosis = D_mixed
- failed-H validation support = 630
- locked macro-F1 = 0.651688
- best calibrated macro-F1 = 0.692010 via class_prior_adjustment
- locked ECE = 0.152252
- confidence_calibration_only ECE = 0.036219
- lightweight_adapter ECE = 0.032857
- locked visibility reliability = 0.791014
- calibrated visibility reliability approx 0.875-0.881
- locked true_H vs failed_H macro-F1 = 0.594120
- subtype_threshold_calibration macro-F1 = 0.868749
- Pareto selector low-regret share improved from 0.8333 to 1.0000
- selector beats-baseline share improved from 0.6667 to 1.0000

## 5. Interpretation
Locked transfer was partial, not perfect. However, the grammar did not collapse. The strongest evidence is that morphology still beat compression externally, and calibration improved most weakened metrics without motif rediscovery or dictionary rewrite.

## 6. What this supports
- V4 morphology transfers under moderate drift.
- Calibration is needed for external deployment.
- The grammar should be treated as portable but not plug-and-play.
- Pareto selector remains promising when reward scores are calibrated.

## 7. What this does not support
- universal generalization
- causal proof
- theorem-level control
- no-drift deployment
- final cross-operator validity

## 8. Recommended next validation
A second external corpus with the calibration recipe pre-registered:
- locked evaluation first
- apply calibration recipe second
- compare against the first external validation
- report whether calibration gains reproduce

## 9. Safe conclusion
External validation supports partial generalization of the V4 EML shape grammar and Pareto steering selector. The grammar transfers best at the morphology-over-compression level, while finer basin prediction and H-vs-failed-H separation require calibration under drift. These are empirical results over held-out EML rewrite data, not causal proof, not universality claims, not theorems, and no Lean core or theorem-stack changes were made.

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

