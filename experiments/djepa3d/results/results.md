# dJEPA-3D · Fresh-seed evaluation

499 training hunts, 6,512 training trajectories. 60 fresh hunts from 20 seeds, 28 juveniles. Five independent paired draws per test hunt score all policies. Twenty different paired draws provide the simulator oracle and shuffled-label placebo.

## Forecast accuracy

Lower is better. Errors average both candidate actions over individual evaluation outcomes, with equal seed weight. Food uses adult-equivalent portions. Persistence holds initial hunger constant.

| Predictor | Any feeding Brier | Food RMSE | Mean hunger RMSE | Final hunger RMSE |
|---|---:|---:|---:|---:|
| conditioned | 0.16834 | 0.17532 | 0.08382 | 0.14108 |
| agnostic | 0.16364 | 0.18176 | 0.08220 | 0.14408 |
| Persistence | — | — | 0.06654 | 0.16239 |

## Decisions

Higher utility is better. Raw food is the hunter's consumption in meal units. Ties select the original proposal. The agnostic model assigns the same value to both actions. Oracle and placebo require simulator draws and are offline references.

| Policy | Alternatives | Utility | Fed | Raw food | Mean hunger | A utility | B utility | C utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 0 | 0.333397 | 0.803333 | 0.114083 | 0.517538 | 0.298487 | 0.299347 | 0.402357 |
| alternative | 60 | 0.346720 | 0.836667 | 0.124592 | 0.508977 | 0.297127 | 0.320215 | 0.422817 |
| longer | 54 | 0.339537 | 0.820000 | 0.117508 | 0.513010 | 0.297077 | 0.313865 | 0.407667 |
| bite | 1 | 0.334564 | 0.803333 | 0.114500 | 0.516872 | 0.301987 | 0.299347 | 0.402357 |
| placebo | 18 | 0.341694 | 0.823333 | 0.123825 | 0.512912 | 0.296887 | 0.310587 | 0.417607 |
| agnostic | 0 | 0.333397 | 0.803333 | 0.114083 | 0.517538 | 0.298487 | 0.299347 | 0.402357 |
| conditioned | 33 | 0.340346 | 0.810000 | 0.116717 | 0.512475 | 0.297887 | 0.318887 | 0.404262 |
| oracle | 28 | 0.349462 | 0.836667 | 0.127642 | 0.506693 | 0.301627 | 0.321915 | 0.424842 |

## Decision gate

Best fixed rule — alternative. Model minus the strongest fixed, placebo or agnostic comparator — -0.006374, 95% seed bootstrap interval [-0.019746, +0.002522]. The strongest comparator is reselected in every resample. Gate — no pass.

Model and simulator oracle agreed on 29/60 hunts. Among 48 non-tied simulator estimates they agreed on 25.

[Protocol](../PROTOCOL.md) · [Per-action errors](errors.csv) · [Policy returns](policies.csv) · [Action rankings](choices.csv)

## Exploratory check of the predicted action difference

Root mean squared error for the difference in utility between the alternative and original commands. Predicting zero means expecting equal returns.

| Reference | Conditioned | Zero difference |
|---|---:|---:|
| planning_delta | 0.04965 | 0.04643 |
| heldout_delta | 0.05421 | 0.05180 |
