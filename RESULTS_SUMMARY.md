# Results Summary

| Experiment | Result | Interpretation |
|---|---:|---|
| Static lens ranking | Weak | Too greedy and fragile |
| LAVI / MCTS planning | +14.1 points vs static | Lookahead matters |
| Rollout-distilled value lens | Matched MCTS with lower compute | Promising within distribution |
| Strict task holdout | Survived | Not pure task-ID leakage |
| Blind-domain transfer | Weak/mixed | Not universal |
| Topology-only lens | Strict holdout yes, blind transfer not symmetric | Topology signal exists, not universal |
| Boolean strict benchmark | Reliable but not always superior | Mature simplifiers still strong |
| Polynomial hard benchmark | Limited advantage | Current lens/planner not enough |

## Current Best-Supported Claim

Path-aware planning and rollout distillation improve symbolic rewrite search in related
task distributions, but universal blind-domain transfer remains open.

