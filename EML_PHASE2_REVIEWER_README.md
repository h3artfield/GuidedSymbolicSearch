# EML Phase-2 Reviewer README

## What to read first
- `EML_PHASE2_SHAPE_GRAMMAR_SYNTHESIS.md` (single best entry point).
- `EML_REWRITE_SPACE_THEORY_REPORT.md` (full theory context and caveated claim ledger).
- `FINAL_SPLIT_CONCLUSION_REPORT.md` (historical arc plus synchronized Phase-2 inserts).
- `phase2_outputs/h_completion_failure_dictionary/EML_SHAPE_GRAMMAR_DICTIONARY_V4.md` and `phase2_outputs/h_completion_failure_dictionary/EML_H_COMPLETION_FAILURE_DICTIONARY_REPORT.md` (interpretable grammar dictionary layer).

## Five key findings
- Intermediate morphology carries proxy basin identity signal beyond local A1/A4-only or operator-only features.
- Basin visibility is graded basin visibility, not binary; reliability rises across confidence tiers.
- Morphology contributes beyond generic compression (`compression_only=0.5651`, `morphology_only=0.6381`).
- `Other_failed_H` is promoted to core as a stable empirical subtype; R-family subtypes remain experimental.
- `true_H` vs `failed_H` is endpoint-blind separable (targeted `0.8881/0.8954`; full benchmark `0.9849/0.9841`), supporting distinct H completion indicators vs H failure / obstruction indicators.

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

## What is proved vs empirical
- **Proved (Lean core):** local kernel components already in the theorem stack (`A1/A4` consequence layer and existing mechanization artifacts) are unchanged in this pass.
- **Empirical (Phase-2):** shape grammar, graded basin visibility, subtype promotion, H-vs-failed-H discrimination, discovered motifs, and lead-time behavior are empirical Phase-2 evidence in the tested EML rewrite corpus over proxy basin identity.

## What is not claimed
- No new Lean theorem was proved in Phase-2.
- No causal claim (predictive association is not mechanism proof).
- No universality claim across all operators/functions.
- No claim that proxy basin identity equals formally proved terminal basin semantics.
- No strong R1 theorem-level claim (R1 remains low-support in this corpus).

## Next recommended experiment
- Run an operator-diverse, held-out replication of the V4 grammar + graded basin visibility + H-vs-failed-H discriminator on newly generated trajectories, with explicit R/R1 expansion and pre-registered thresholds for promotion/demotion of candidate grammar rules and candidate shape families.

Audit scope note: this reviewer README reflects a consistency pass over the synchronized Phase-2 packet and preserves the "empirical only / no Lean core-theorem-stack changes" boundary.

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
