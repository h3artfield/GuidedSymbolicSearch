# Reproduce

This is the shortest path to reproduce the strongest surviving results.

## 1) Rollout-distilled value lens

```bash
python run_rollout_distilled_value_lens.py
```

Expected headline outputs:
- `phase4_outputs/rollout_distilled_value_lens/rollout_distilled_results.json`
- `phase4_outputs/rollout_distilled_value_lens/ROLLOUT_DISTILLED_VALUE_LENS_REPORT.md`

## 2) Strict task holdout

```bash
python run_rollout_distilled_value_lens.py --split-mode strict_task_holdout
```

Expected headline outputs:
- `phase4_outputs/rollout_distilled_value_lens_holdout/holdout_results.json`
- `phase4_outputs/rollout_distilled_value_lens_holdout/ROLLOUT_DISTILLED_VALUE_LENS_HOLDOUT_REPORT.md`

## 3) Topology-only destructive check

```bash
python run_topology_only_value_lens.py
```

Expected headline outputs:
- `phase4_outputs/topology_only_value_lens/topology_only_results.json`
- `phase4_outputs/topology_only_value_lens/TOPOLOGY_ONLY_TRANSFER_AUDIT.md`

## 4) LAVI planning check

```bash
python run_lavi_symbolic_planning.py --seeds 1 --task-limit-per-domain 3 --depths 2,3,4 --max-frontier 120
```

Expected headline outputs:
- `phase4_outputs/lavi_symbolic_planning/lavi_results.json`
- `phase4_outputs/lavi_symbolic_planning/LAVI_SYMBOLIC_PLANNING_REPORT.md`

