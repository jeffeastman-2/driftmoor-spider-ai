# dJEPA-2F opportunity attacks

[Comparison](results/README.md) · [Trials](results/trials.csv) · [Manifest](results/manifest.json)

The 2E population and frozen policies are unchanged. A living spider may
automatically take one extra stationary bite per round against a moving rat,
cricket or courier. There is no hunger or current-goal requirement. An
attempt spends the reaction even if it misses. Each spider retains its
ordinary action. This tests a combat rule, with no additional training.

The ecology clips movement to the valid path first. The withdrawal experiment's
quarter-foot sweep and bisection locate the first exit from melee reach,
including a single move through the whole reach volume. The socket and
oriented target box determine distance. The ordinary stationary resolver
checks sight, facing and weapon range at the exit. No free turn to face the
target is granted. The sweep can miss grazing contacts shorter than a sample.
Movement order follows the existing ecology. Within one move, contacts are
resolved in path order with web entry first on ties and spider ID breaking
simultaneous reaction ties. A capture ends movement. A lethal bite stops the
mover, leaves an edible carcass, and preserves normal replacement schedules.

Each trial records attempts, hits and killing blows by target species.
Courier losses also include ordinary attacks. Rapid rat and cricket replacement
can amplify food supply. These runs cannot isolate courier bites from the
effects of other prey. Population and capture totals are colony measures.

## Reproduction

From the spider repo in the same environment, choose a fresh output directory.

```sh
python -m experiments.djepa2f.run --workers 10 --out experiments/djepa2f/runs-repeat
python -m experiments.djepa2f.report experiments/djepa2f/runs-repeat
python -m experiments.djepa2a.view --population F --seed 727 --port 8089
```

The viewer starts paused. Use **Run / resume** for live turns.
The map's Play control is for history.

## Observed crossing

In a separate check, replaying 2D-C seed 1162586351 reproduced the saved
turn 102 positions and decisions. Enabling reactions for turn 103 alone
produced two juvenile attacks on the courier. One hit for four HP and the
other missed. The courier completed that move with eight HP. This check is
excluded from the 2F benchmark.
