# EML Rewrite-space Wider/Deeper Validation Summary

## Run configuration
- Command suite run from `main.py` with widened/deeper settings:
  - `study-two-endpoints --beam-width 60 --max-extra-steps 5`
  - `heldout-novelty-search --beam-width 60 --max-extra-steps 5`
  - `schema-novelty-heldout --beam-width 60 --max-extra-steps 5`
  - `discover-new-attractors-heldout --beam-width 60 --max-extra-steps 6 --min-layer 10`
  - `validate-novelty-candidates --beam-width 60 --max-extra-steps 6 --min-layer 10`
- Output directory: `phase2_outputs`.

## Core checks requested

### 1) Basin count remains H1 + R1..R5
- PASS.
- H1 remains best canonical-quality family (`H1_exact`).
- Readable basin clustering still returns exactly `R1..R5`.
- Cluster membership counts:
  - R1=72, R2=30, R3=29, R4=28, R5=27.

### 2) Canonical contraction metrics remain stable
- PASS (stable direction, stronger than prior run).
- Held-out pool size: 120.
- HHI: baseline `0.152500` -> canonical `0.214306`.
- Effective clusters: baseline `6.557377` -> canonical `4.666235`.
- Top-cluster share: baseline `0.200000` -> canonical `0.416667`.

### 3) Novelty attractors still fail robustness
- PASS (for this claim).
- Fresh deeper validation pool: 38 (`min_layer=10`).
- Robust novelty summary:
  - robust attractors: `0`
  - robust schemas: `0`

### 4) H1/R-family objective separation persists
- PASS.
- `H1 best canonical but not best readable = YES`.
- Canonical objective best-quality family: `H1_exact`.
- Readable objective best-quality family: `H_other`.
- Exact H1 rates:
  - canonical objective run: `0.239286`
  - readable objective run: `0.000000`

## Artifacts produced
- `phase2_outputs/family_h_two_endpoint_study_wider_deeper.json`
- `phase2_outputs/heldout_novelty_search_wider_deeper.json`
- `phase2_outputs/heldout_schema_novelty_wider_deeper.json`
- `phase2_outputs/heldout_new_attractor_discovery_wider_deeper.json`
- `phase2_outputs/novelty_candidates_validation_wider_deeper.json`
