# dJEPA-3B.1 · Hunt-level evaluation

60 hunts on 20 seeds. Each hunt used 20 planning pairs and five held-out pairs. Only the held-out draws enter the comparisons. Each seed carries equal weight.

Missing opportunities — none.

| Layout | Hunts | Turns 10–333 / 334–666 / 667–990 | Fallbacks | Juveniles | Rats / crickets | Attack offered |
|---|---:|---:|---:|---:|---:|---:|
| A | 20 | 7 / 7 / 6 | 0 | 9 | 9 / 11 | 5 |
| B | 20 | 6 / 7 / 7 | 0 | 10 | 6 / 14 | 4 |
| C | 20 | 7 / 5 / 8 | 0 | 9 | 8 / 12 | 7 |
| All | 60 | 20 / 19 / 21 | 0 | 28 | 23 / 37 | 16 |

## Individual objective · pass

The oracle scored +0.006099 against the best fixed rule (alternative) and +0.005759 against placebo. The central 95% seed bootstrap interval for the difference from the strongest comparator was [+0.001242, +0.007498]. Each resample reselects the comparator.

Planning draws favored different actions within 16 hunts. At least one held-out pair differed in 41 hunts.

| Rule | Alternatives | Utility | Raw food | Mean hunger | Survival | A utility | B utility | C utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 0 | 0.353113 | 0.107350 | 0.456173 | 1.000000 | 0.366125 | 0.366960 | 0.326255 |
| alternative | 60 | 0.356186 | 0.112683 | 0.454936 | 1.000000 | 0.376679 | 0.370450 | 0.321430 |
| longer | 53 | 0.355378 | 0.112575 | 0.456119 | 1.000000 | 0.376629 | 0.370925 | 0.318580 |
| bite | 1 | 0.353480 | 0.107350 | 0.455440 | 1.000000 | 0.366125 | 0.366960 | 0.327355 |
| placebo | 21 | 0.356527 | 0.110200 | 0.453697 | 1.000000 | 0.377325 | 0.369125 | 0.323130 |
| oracle | 25 | 0.362285 | 0.115583 | 0.449888 | 1.000000 | 0.386351 | 0.371400 | 0.329105 |

## Colony objective · no pass

The oracle scored +0.001113 against the best fixed rule (alternative) and +0.000508 against placebo. The central 95% seed bootstrap interval for the difference from the strongest comparator was [-0.000252, +0.001310]. Each resample reselects the comparator.

Planning draws favored different actions within 35 hunts. At least one held-out pair differed in 47 hunts.

| Rule | Alternatives | Utility | Raw food | Mean hunger | Survival | A utility | B utility | C utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 0 | 0.282810 | 0.055645 | 0.522680 | 0.967436 | 0.279405 | 0.290711 | 0.278316 |
| alternative | 60 | 0.284023 | 0.058886 | 0.523195 | 0.967431 | 0.285327 | 0.289538 | 0.277204 |
| longer | 53 | 0.283878 | 0.058887 | 0.523464 | 0.967431 | 0.285402 | 0.289604 | 0.276628 |
| bite | 1 | 0.282915 | 0.055645 | 0.522470 | 0.967436 | 0.279405 | 0.290711 | 0.278630 |
| placebo | 26 | 0.284629 | 0.059130 | 0.522654 | 0.967435 | 0.285895 | 0.289891 | 0.278100 |
| oracle | 28 | 0.285137 | 0.059255 | 0.521642 | 0.967431 | 0.286002 | 0.290496 | 0.278912 |

Food is in meal units per spider. Survival is the fraction alive at the tenth turn. Colony readings use the spiders alive at the decision. The utility normalizes food for juvenile meal size.

[Protocol](../PROTOCOL.md) · [Hunts](hunts.csv) · [Held-out rule scores](heldout.csv) · [All action draws](draws.csv)
