# dJEPA-3B.1 · Whole-cavern follow-up

Only the hunt-level winner advances. Each cavern receives one decision. Both actions resume the same pre-action state using live rolls, then all spiders follow the reactive controller through turn 1,000. Rows sharing an action reuse its trajectory. Counts include the history before the decision. Survival covers births through turn 800. Total births include later broods.

## Individual oracle versus alternative

The best fixed rule was chosen on the hunt test. Rates in the first table pool hatchlings. The second table averages matched percentage-point differences within each seed, then averages the seeds. No rate is assigned to a cavern without eligible births.

| Layout | Rule | All births | Eligible births | Survivors at 200 | Survival | Final adults | Caverns with births |
|---|---|---:|---:|---:|---:|---:|---:|
| All | original | 21504 | 18416 | 5602 | 30.42% | 1000 | 56/60 |
| All | longer | 20448 | 17360 | 5551 | 31.98% | 1018 | 57/60 |
| All | alternative | 20640 | 17664 | 5581 | 31.60% | 1007 | 57/60 |
| All | oracle | 20240 | 17648 | 5508 | 31.21% | 906 | 56/60 |
| A | original | 6800 | 6016 | 1710 | 28.42% | 301 | 19/20 |
| A | longer | 6336 | 5280 | 1598 | 30.27% | 275 | 19/20 |
| A | alternative | 6336 | 5280 | 1623 | 30.74% | 291 | 19/20 |
| A | oracle | 6064 | 5296 | 1620 | 30.59% | 270 | 19/20 |
| B | original | 8464 | 6960 | 2289 | 32.89% | 403 | 19/20 |
| B | longer | 7616 | 6512 | 2289 | 35.15% | 408 | 19/20 |
| B | alternative | 7584 | 6560 | 2254 | 34.36% | 389 | 19/20 |
| B | oracle | 7984 | 6800 | 2267 | 33.34% | 362 | 19/20 |
| C | original | 6240 | 5440 | 1603 | 29.47% | 296 | 18/20 |
| C | longer | 6496 | 5568 | 1664 | 29.89% | 335 | 19/20 |
| C | alternative | 6720 | 5824 | 1704 | 29.26% | 327 | 19/20 |
| C | oracle | 6192 | 5552 | 1621 | 29.20% | 274 | 18/20 |

| Layout | Oracle versus | Paired change (pp) | Higher / tied / lower | Unpaired |
|---|---|---:|---:|---:|
| All | original | +0.98 | 14 / 36 / 6 | 4 |
| All | longer | -1.11 | 11 / 27 / 18 | 4 |
| All | alternative | -0.86 | 10 / 30 / 16 | 4 |
| A | original | +2.96 | 5 / 13 / 1 | 1 |
| A | longer | +0.09 | 4 / 9 / 6 | 1 |
| A | alternative | -0.53 | 4 / 7 / 8 | 1 |
| B | original | +0.55 | 6 / 10 / 3 | 1 |
| B | longer | -3.01 | 3 / 10 / 6 | 1 |
| B | alternative | -2.46 | 2 / 13 / 4 | 1 |
| C | original | -0.60 | 3 / 13 / 2 | 2 |
| C | longer | -0.45 | 4 / 8 / 6 | 2 |
| C | alternative | +0.41 | 4 / 10 / 4 | 2 |

This is an exploratory follow-up on the same seeds. Decisions after turn 800 cannot change which births enter the denominator. A decision after a spider's 200th turn cannot affect that spider's recorded survival.

[Cavern counts](caverns.csv) · [Paired differences](paired.csv) · [Hunt-level results](results.md)
