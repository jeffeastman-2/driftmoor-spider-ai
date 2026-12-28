# dJEPA-3A.1 · Prey replacement without creature clearance

The reactive controller is unchanged. Only replacement rats and crickets can spawn on occupied floor. All runs start at turn zero. Each layout uses the same five seeds as 3A.

## Reactive baseline for 3B

Survival counts hatchlings born through turn 800 and alive 200 turns later. Pooled rates weight hatchlings. Paired changes average layout differences within a seed and then weight seeds equally. Caverns without eligible births have no rate. Counts include all caverns.

| Layout | 3A survival | 3A.1 survival | Paired change (pp) | Higher / tied / lower | Hatchlings (old → new) | Final adults (old → new) | Rat / cricket replacements |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 396/1056 (37.50%) | 394/1248 (31.57%) | -4.87 | 1 / 0 / 4 | 1680 → 1600 | 79 → 85 | 817 / 796 |
| B | 361/1200 (30.08%) | 405/1440 (28.12%) | -2.07 | 2 / 0 / 2 | 1408 → 1568 | 76 → 67 | 768 / 1001 |
| C | 581/1728 (33.62%) | 464/1184 (39.19%) | +6.40 | 4 / 0 / 1 | 2016 → 1584 | 122 → 97 | 940 / 1026 |
| All | 1338/3984 (33.58%) | 1263/3872 (32.62%) | +0.41 | 7 / 0 / 7 | 5104 → 4752 | 277 → 249 | 2525 / 2823 |

Deferred placements across reactive runs — 0.

## Controllers in the revised ecology

Pooled survival rates by layout. The last columns use the revised reactive controller as reference.

| Layout | Reactive | Individual oracle | Colony oracle | Individual paired (pp) | Colony paired (pp) |
|---|---:|---:|---:|---:|---:|
| A | 31.57% | 30.61% | 30.61% | -0.82 | -0.82 |
| B | 28.12% | 36.93% | 37.50% | +8.80 | +9.97 |
| C | 39.19% | 37.50% | 34.49% | +1.21 | -1.97 |
| All | 32.62% | 34.56% | 33.88% | +3.05 | +2.31 |

[Matched baseline trials](baseline.csv) · [Oracle choices and forecast checks](results.md) · [Controller trials](trials.csv)
