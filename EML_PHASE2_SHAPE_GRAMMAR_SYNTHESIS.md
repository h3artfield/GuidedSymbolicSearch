# EML Phase-2 Shape Grammar Synthesis

## 1. Executive summary

EML rewrite trajectories exhibit empirical shape grammar. Proxy basin identity is not merely a final endpoint label; it becomes progressively visible through intermediate symbolic morphology. Generic formula compression helps, but the decisive signal is what shape expressions condense into.

Phase-2 evidence is consistent across multiple lenses: motif ablation, endpoint-blind prediction, confidence/visibility tiering, lead-time forecasting, compression controls, subtype discovery and stability, and H-completion-vs-failure discrimination. The strongest consolidated update is that `Other_failed_H` is now empirically stable enough to treat as a core subtype, and that H-like appearance can be separated from H completion.

## 2. What Phase 2 tested

- native motif-ablation (`EML_MULTISCALE_EXPERIMENTS_PHASE2.md`)
- stress tests (`EML_SHAPE_GENERALIZATION_STRESS_REPORT.md`)
- endpoint-blind prediction (`phase2_outputs/basin_predictor/EML_BASIN_PREDICTOR_REPORT.md`)
- visibility thresholding and visibility-failure audit (`phase2_outputs/visibility_failure_audit/EML_VISIBILITY_FAILURE_AUDIT_REPORT.md`)
- lead-time prediction (`phase2_outputs/basin_leadtime_prediction/EML_BASIN_LEADTIME_PREDICTION_REPORT.md`)
- compression vs morphology controls (`phase2_outputs/compression_vs_morphology_control/EML_COMPRESSION_VS_MORPHOLOGY_CONTROL_REPORT.md`)
- soft visibility tiers (`phase2_outputs/soft_visibility_tiers/EML_SOFT_VISIBILITY_TIERS_REPORT.md`)
- unsupervised shape discovery (`phase2_outputs/unsupervised_shape_discovery/`)
- discovered motif reintegration (`phase2_outputs/discovered_motif_reintegration/EML_DISCOVERED_MOTIF_REINTEGRATION_REPORT.md`)
- R/Other subtype discovery (`phase2_outputs/r_other_subtype_discovery/EML_R_OTHER_SUBTYPE_DISCOVERY_REPORT.md`)
- subtype stability validation (`phase2_outputs/subtype_stability_validation/EML_SUBTYPE_STABILITY_VALIDATION_REPORT.md`)
- H vs failed-H discrimination (`phase2_outputs/h_vs_failed_h_discriminator/EML_H_VS_FAILED_H_DISCRIMINATOR_REPORT.md`)
- H completion/failure dictionary extraction (`phase2_outputs/h_completion_failure_dictionary/EML_H_COMPLETION_FAILURE_DICTIONARY_REPORT.md`)

## 3. Core empirical claims

| Claim | Status | Evidence | Caveat |
|---|---|---|---|
| 1) Shape motifs carry basin signal beyond local laws. | empirical supported | Native ablation: `only_shape_motifs` macro-F1 `0.8918` vs `only_A1A4_features` `0.1647` and `only_operator_sector` `0.1597`; full `all_L2_plus_deltas` `0.8960`. | Proxy basin identity and tested EML rewrite corpus only. |
| 2) Morphology adds signal beyond generic formula compression. | empirical supported | Compression control: `morphology_only` macro-F1 `0.6381` vs `compression_only` `0.5651`; compression-matched bins show morphology gain in `7/8` bins. | Not a causal decomposition; empirical control only. |
| 3) Basin visibility is graded, not binary. | empirical supported | Soft-tier and failure-audit results: many 0.80-absent chains become visible at 0.75/0.70 (`37/55`, `47/55`). | Tiering is model-confidence based, not a formal phase theorem. |
| 4) Pre-terminal morphology predicts basin identity before terminal convergence. | empirical supported | Lead-time baseline macro-F1: lead1 `0.8880`, lead2 `0.8006`, lead3 `0.7061`; earliest strong thresholded lead bin = `2`. | Lead-time slice is relatively small (`74` trajectories). |
| 5) `Other_failed_H` is a stable grammar subtype. | empirical supported | Subtype stability and promotion: `promote_to_core = Other_failed_H`; bootstrap ARI (Other) `0.5388 +/- 0.0900`; compression-control survival share `0.880`. | Subtype labels are empirical taxonomy, not standalone law claims. |
| 6) `true_H` and `failed_H` are endpoint-blind separable. | empirical supported | H-vs-failed-H discriminator: targeted macro-F1 `0.8881`, balanced accuracy `0.8954`; full numeric benchmark `0.9849` / `0.9841`. | Full benchmark may include broader feature signal than targeted interpretable model. |
| 7) H completion indicators and H failure / obstruction indicators are identifiable. | empirical supported | V4 extraction: H completion indicators include log-mass conservation and branch-symmetry increase; H failure / obstruction indicators include denominator-log obstruction and persistent imbalance/ladder motifs. | Indicator sets are empirical heuristics with promotion thresholds. |
| 8) R-family grammar remains less mature / experimental. | empirical supported | R-side subtype labels remain experimental (`R_mixed_bridge`, `R_denominator_bridge`, etc.); low stable promotion support compared with `Other_failed_H`. | Needs larger R/R1 support and further held-out validation. |
| 9) Cross-function bridge corridor remains suggestive, not proven. | suggestive only | Bridge analyses identify shared pre-visibility bridge states; evidence mixed for stronger cross-sector law. | Do not claim function-equivalence law from current tests. |
| 10) No Lean theorem-stack claims are changed. | confirmed | All Phase-2 additions are empirical/report-layer; repeated caveat across reports. | None. |

## 4. The learned V4 shape grammar

From `phase2_outputs/h_completion_failure_dictionary/EML_SHAPE_GRAMMAR_DICTIONARY_V4.md`:

Terminology note for cross-report consistency: treat mined motifs/sequences as **candidate grammar rules**, discovered clusters/motifs as **candidate shape families**, and confidence buckets as **graded basin visibility** tiers.

- **Core motifs**
  - Exp-Log towers
  - two-branch separable forms
  - branch symmetry / imbalance controls
  - denominator-log structures
  - nested P-ladders
- **Provisional discovered motifs**
  - `collapsed_two_arm_exp_log_form`
  - `denominator_log_bridge_branch`
  - `log_anchored_parent_ladder`
  - `p_preserving_rational_bridge`
- **Stable subtypes**
  - core: `Other_failed_H`
  - provisional: `Other_failed_H_2`
  - experimental: `Other_failed_H_1`, `R_mixed_bridge`, `R_denominator_bridge`, `R_mixed_bridge_3`
- **H completion indicators**
  - log-mass conservation inside canonicalizing shape
  - branch symmetry increase
  - balanced two-branch Exp-Log form (currently weaker / experimental score)
  - organized Exp-Log tower formation (currently weaker / experimental score)
- **H failure / obstruction indicators**
  - denominator-log obstruction
  - mixed H/R motif conflict
  - H-like morphology without final branch symmetry
  - branch imbalance persistence
  - persistent nested P ladder
- **Visibility tiers**
  - hard (>=0.80), likely (0.75-0.80), soft (0.70-0.75), emerging (0.60-0.70), ambiguous (<0.60)

## 5. H completion vs H failure

H-like morphology can go two ways.

Successful H:
- balanced/collapsed two-arm Exp-Log form
- branch symmetry
- P-node compression
- controlled depth cleanup
- organized Exp-Log tower formation

Failed-H:
- H-like motifs appear but do not complete
- persistent branch imbalance
- denominator-log obstruction
- unresolved log-anchored branches
- bridge-only state without downstream amplification
- mixed H/R conflict

Interpretation: the H-vs-failed-H pass supports a real morphology fork. `Other_failed_H` is not generic residue; it is an H-like but non-completing trajectory class.

## 6. What is still unresolved

- R-family subtypes remain experimental.
- R1 remains low support.
- Other may contain additional hidden subtypes.
- Clusters/subtypes are empirical categories, not standalone law claims.
- Cross-operator generalization is not established.
- Universality is not claimed.
- Causal control is not yet proven.

## 7. Recommended next research

1. collect/generate more R/R1 examples  
2. cross-operator corpus expansion  
3. validate V4 dictionary on new held-out chains  
4. test steering/control: can choosing rewrites force H completion vs failed-H?  
5. turn grammar rules into a visual trajectory explorer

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

## 8. Safe final conclusion

Phase 2 supports an empirical morphology view of EML rewrite space. Local rewrite laws generate symbolic motion, but basin-level behavior is expressed through intermediate shape. Expressions do not merely simplify; they condense into recognizable symbolic morphologies. Those morphologies support graded basin visibility, pre-terminal forecasting, and a refined taxonomy that separates successful H canonicalization from stable failed-H trajectories. These are empirical Phase-2 findings over proxy basin identity in the tested EML rewrite corpus, not formal Lean theorems or universality claims.
