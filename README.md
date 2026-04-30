# GuidedSymbolicSearch

A research repo for testing guided symbolic rewrite search.

## Abstract

This repository investigates whether symbolic rewrite search can be improved by learned
path-value signals. Early static lens ranking was not sufficient: it was prone to false
pruning and poor transfer. The strongest result came from using lookahead planning/MCTS
to generate successful rollout traces, then distilling those traces into a value model.

Current evidence supports a limited claim: rollout-distilled value lenses can improve
within-distribution symbolic rewrite planning and reduce compute relative to random rollout
search. The evidence does not yet support a universal domain-independent symbolic navigator;
blind-domain transfer remains weak.

## Current Status

The strongest surviving result is:

> Static feature lenses are not enough for hard symbolic search, but lookahead planning
> and rollout-distilled value lenses can improve within-distribution rewrite planning.

### Confirmed Findings

- Greedy/static lens ranking is fragile.
- MCTS/lookahead planning improves over static ranking.
- Rollout-distilled value lenses can match random MCTS on related tasks with lower compute.
- Strict task holdout survives.
- Blind-domain transfer is not solved.
- Topology-only transfer is asymmetric and does not yet prove a universal structural navigator.

### Rejected or Downgraded Claims

- This is not a universal symbolic-search solver.
- This is not proof of EML becoming intelligence.
- This does not yet show domain-independent symbolic navigation.

## One-Sentence Identity

GuidedSymbolicSearch is an experimental framework for testing path-aware symbolic rewrite
planning, with the strongest current evidence supporting rollout-distilled value lenses
within related task distributions, not universal cross-domain symbolic navigation.

## Core Scripts (Current)

- `run_lavi_symbolic_planning.py`
- `run_rollout_distilled_value_lens.py`
- `run_topology_only_value_lens.py`
- `run_candidate_generation_bottleneck_analysis.py`
- `run_lens_beam_failure_mechanism_replay.py`
- `run_boolean_rewrite_gps_benchmark.py`
- `run_frugal_polynomial_gps_benchmark_hard.py`

## Streamlit App

Deployable entrypoint:

- `streamlit_app.py` (main file for Streamlit Cloud)
- implementation in `eml_rewrite_gps_app.py`
- live app: [https://guidedsymbolicsearch-xdobme2bvujwct7b6ehwb.streamlit.app](https://guidedsymbolicsearch-xdobme2bvujwct7b6ehwb.streamlit.app)

### Deploy on Streamlit Community Cloud

1. Select repo: `h3artfield/GuidedSymbolicSearch`
2. Select branch: `main`
3. Main file path: `streamlit_app.py`
4. Click deploy.

## Fast Reproduction

See `REPRODUCE.md` for a minimal run path and expected outputs.

