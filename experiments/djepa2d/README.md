# dJEPA-2D population dynamics

[Summary](results/README.md) · [Per-seed results](results/trials.csv) · [Run manifest](results/manifest.json)

All groups use frozen RL-1, the C-on single-sheet teacher and trapping rules,
immediate rat and cricket replacement, alternating couriers every 100 turns
and two founders at 50% hunger. The ten seeds are matched across groups.
These are accelerated simulator parameters. No training or engine edits are involved.

A hatches a male and female adult at 80% hunger after two turns.
B, C and D incubate for 50 turns and produce 8, 16 and 32 juveniles respectively.
Each sex is sampled independently with equal probability. If the full brood
cannot fit locally the sac retries on subsequent turns.

Hatchlings start at 1 × 1 × 0.5 ft with six HP and 90% hunger. Hunger rises
two percentage points per turn. A full bite costs 0.025 food units and relieves
ten percentage points of hunger. At full hunger the normal starvation rules
apply. No survival probabilities are imposed. At 0.15 and 0.35 cumulative
food units the footprint grows to 2 × 2 and 3 × 3 ft. Maturity requires
100 turns and 0.5 units eaten. It restores adult dimensions and adult maximum
HP while retaining the approximate health fraction. Only adults can mate.
Movement, combat actions and silk decisions use existing controllers.

Compare B through D for brood size. A also changes incubation, sex assignment
and development. In the CSV, births counts prey replacements, born counts
spider offspring, and pairs counts possible opposite-sex pairings without
reuse. The inherited established flag only tests whether more than two spiders
are alive. Use adults, pairs and pending sacs to interpret persistence.

Run from the research repository with the usual Driftmoor environment and
a fresh output directory.

```sh
python -m experiments.djepa2d.run --workers 16 --out experiments/djepa2d/runs-repeat
python -m experiments.djepa2d.report experiments/djepa2d/runs-repeat
```
