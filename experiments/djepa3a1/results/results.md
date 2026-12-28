# dJEPA-3A.1 · Dispersal oracles with prey overlap

15 caverns, 14 offers, 84 forecasts. Each cavern ran for 1,000 turns. Three matched draws per action were shared across both scores. Identical live actions share the same continuation.

No hatch — B-53005.
Hatched without an offer — none.

## Survival to age 200

The primary result is the B2 paired change. Each seed gets equal weight after averaging its eligible layout differences. Pooled counts weight individual hatchlings. A zero denominator has no survival rate. Focal counts include tracked individuals with a full follow-up. Final adult counts include every cavern.

| Arm | Departures | Paired change (pp) | Higher / tied / lower caverns | Pooled survivors | Focal survivors | Final adults |
|---|---:|---:|---:|---:|---:|---:|
| 3A.1 reactive | 0/14 | +0.00 | 0 / 14 / 0 | 1263/3872 (32.62%) | 12/14 | 249 |
| B1 individual | 5/14 | +3.05 | 2 / 9 / 3 | 1211/3504 (34.56%) | 12/14 | 229 |
| B2 colony | 9/14 | +2.31 | 4 / 5 / 5 | 1263/3728 (33.88%) | 12/14 | 230 |

## Decisions and actual changes by seed

Positive values mean higher whole-cavern survival than 3A.1 reactive, in percentage points. Stay keeps the existing proposal, which can itself move. Layouts A, B and C use random replacement, seven sites and fourteen sites respectively.

| Seed | Layout | Turn | B1 | B2 | B1 change | B2 change |
|---:|---|---:|---|---|---:|---:|
| 53001 | A | 127 | Depart | Depart | -2.40 | -2.40 |
| 53001 | B | 309 | Stay | Depart | +0.00 | +4.69 |
| 53001 | C | 358 | Stay | Depart | +0.00 | +11.17 |
| 53002 | A | 340 | Stay | Stay | +0.00 | +0.00 |
| 53002 | B | 165 | Stay | Stay | +0.00 | +0.00 |
| 53002 | C | 373 | Stay | Depart | +0.00 | -14.40 |
| 53003 | A | 98 | Stay | Stay | +0.00 | +0.00 |
| 53003 | B | 186 | Stay | Stay | +0.00 | +0.00 |
| 53003 | C | 108 | Depart | Depart | -12.98 | -12.98 |
| 53004 | A | 85 | Stay | Stay | +0.00 | +0.00 |
| 53004 | B | 88 | Depart | Depart | +35.20 | +35.20 |
| 53004 | C | 91 | Stay | Depart | +0.00 | -12.66 |
| 53005 | A | 369 | Depart | Depart | -1.70 | -1.70 |
| 53005 | B | — | — | — | — | — |
| 53005 | C | 157 | Depart | Depart | +19.04 | +19.04 |

## Paired differences (percentage points)

| Subset | B1 | B2 |
|---|---:|---:|
| 53001 | -0.80 | +4.49 |
| 53002 | +0.00 | -4.80 |
| 53003 | -4.33 | -4.33 |
| 53004 | +11.73 | +7.51 |
| 53005 | +8.67 | +8.67 |
| A | -0.82 | -0.82 |
| B | +8.80 | +9.97 |
| C | +1.21 | -1.97 |

Five seed clusters support a feasibility check only. The colony forecast covers juveniles alive at the intervention. Actual survival includes later broods born through turn 800.

[Protocol](../../djepa3a/PROTOCOL.md) · [Trial counts](trials.csv) · [Forecast readings](forecasts.csv) · [Per-spider audit](audit.json)

## Forecast agreement

The score advantage is departure minus the baseline command. Opposing draws means at least one positive and one negative advantage for that oracle. These diagnostics describe forecast variability only.

| Oracle | Positive on all draws | Opposing draws | Negative on all draws |
|---|---:|---:|---:|
| B1 | 1 | 7 | 1 |
| B2 | 2 | 10 | 0 |

[Individual draw scores](choices.csv)
