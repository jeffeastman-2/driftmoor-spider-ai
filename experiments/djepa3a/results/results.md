# dJEPA-3A · Sparse dispersal pilot

15 caverns, 14 offers, 84 forecasts. Each cavern ran for 1,000 turns. Three matched draws per action were shared across both scores. Identical live actions share the same continuation.

No hatch — B-53005.
Hatched without an offer — none.

## Survival to age 200

The primary result is the B2 paired change. Each seed gets equal weight after averaging its eligible layout differences. Pooled counts weight individual hatchlings. A zero denominator has no survival rate. Focal counts include tracked individuals with a full follow-up. Final adult counts include every cavern.

| Arm | Departures | Paired change (pp) | Higher / tied / lower caverns | Pooled survivors | Focal survivors | Final adults |
|---|---:|---:|---:|---:|---:|---:|
| 2G.3 | 0/14 | +0.00 | 0 / 14 / 0 | 1338/3984 (33.58%) | 11/14 | 277 |
| B1 individual | 5/14 | -2.78 | 1 / 9 / 4 | 1250/4192 (29.82%) | 11/14 | 225 |
| B2 colony | 7/14 | -3.14 | 2 / 7 / 5 | 1260/4224 (29.83%) | 11/14 | 239 |

## Decisions and actual changes by seed

Positive values mean higher whole-cavern survival than 2G.3, in percentage points. Stay keeps the existing proposal, which can itself move. Layouts A, B and C use random replacement, seven sites and fourteen sites respectively.

| Seed | Layout | Turn | B1 | B2 | B1 change | B2 change |
|---:|---|---:|---|---|---:|---:|
| 53001 | A | 127 | Depart | Depart | -21.47 | -21.47 |
| 53001 | B | 309 | Stay | Depart | +0.00 | -16.33 |
| 53001 | C | 358 | Stay | Depart | +0.00 | +10.97 |
| 53002 | A | 340 | Stay | Stay | +0.00 | +0.00 |
| 53002 | B | 165 | Stay | Stay | +0.00 | +0.00 |
| 53002 | C | 89 | Stay | Stay | +0.00 | +0.00 |
| 53003 | A | 98 | Stay | Stay | +0.00 | +0.00 |
| 53003 | B | 277 | Depart | Depart | -3.33 | -3.33 |
| 53003 | C | 108 | Depart | Depart | -23.38 | -23.38 |
| 53004 | A | 85 | Stay | Stay | +0.00 | +0.00 |
| 53004 | B | 88 | Depart | Depart | +8.85 | +8.85 |
| 53004 | C | 91 | Stay | Stay | +0.00 | +0.00 |
| 53005 | A | 369 | Depart | Depart | -1.62 | -1.62 |
| 53005 | B | — | — | — | — | — |
| 53005 | C | 157 | Stay | Stay | +0.00 | +0.00 |

## Paired differences (percentage points)

| Subset | B1 | B2 |
|---|---:|---:|
| 53001 | -7.16 | -8.94 |
| 53002 | +0.00 | +0.00 |
| 53003 | -8.90 | -8.90 |
| 53004 | +2.95 | +2.95 |
| 53005 | -0.81 | -0.81 |
| A | -4.62 | -4.62 |
| B | +1.38 | -2.70 |
| C | -4.67 | -2.48 |

Five seed clusters support a feasibility check only. The colony forecast covers juveniles alive at the intervention. Actual survival includes later broods born through turn 800.

[Protocol](../PROTOCOL.md) · [Trial counts](trials.csv) · [Forecast readings](forecasts.csv) · [Per-spider audit](audit.json)

## Forecast agreement

The score advantage is departure minus the baseline command. Opposing draws means at least one positive and one negative advantage for that oracle. These diagnostics describe forecast variability only.

| Oracle | Positive on all draws | Opposing draws | Negative on all draws |
|---|---:|---:|---:|
| B1 | 1 | 6 | 2 |
| B2 | 1 | 9 | 1 |

[Individual draw scores](choices.csv)

## Blocked-site sensitivity

The original sampler stopped when no valid factory position was found. In the rerun, exhausted placements waited until the next turn. Scoring and eligibility stayed fixed. The following counts refer to shared live continuations.

- B-53003 A had 1 deferred placement(s), first at turn 619.

Excluding B-53003, the seed-weighted changes are -3.34 pp for B1 and -3.70 pp for B2.
