# dJEPA-2G.4 · Should a spiderling leave its siblings?

[Results](results/results.md) · [Model](model.json) · [Growth baseline](../djepa2g3/README.md)

From the repository root after [setup](../../README.md#setup), run
`python -m experiments.djepa2g4.view B --seed 691 --port 8097`.
Open [Mature spiders only](http://localhost:8097/?view=mature) or choose it
in the left pane. The map retains all ages. Switch to All spiders to read
individual dispersal decisions. The counter gives selected steps / offers.

## What the spiderling learns

The controller keeps the 2G.3 goals and growth limit. We assume a spiderling
can recognize broodmates from its egg sac. It sees only their local visual
tracks within 12 ft. A hand-designed rule offers an alternative to moving
or waiting when at least two such siblings are visible and visible meals
within 12 ft contain less than 0.10 units per spider including itself.
Damage or a meal within 6 ft suppresses the offer. The controller proposes
up to 5 ft along one of eight clear headings, scoring the mean gain in
sibling distance plus half the minimum gain. It skips equivalent moves.

A ridge regression estimates the reward difference between that step and
the original command. A positive estimate selects the step. Each decision
starts an eight-turn cooldown even when declined. Offers stop after age
192. The model learns when to take a step offline. The direction, thresholds
and reward are design choices. The existing RL-1 and pursuit weights stay frozen.

Pressure is the fractional food shortfall times the number of visible
siblings capped at five and divided by five. This proxy can be high even
when there is no prey nearby. The eight-turn reward is food consumed minus
0.04 times mean subsequent pressure minus 0.25 for death. Death closes the
window early with zero future pressure. Unfinished windows at trial end
are omitted.

## Reproduce

Use fresh output directories for each run. To evaluate the included model,
run these commands from the repository root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.djepa2g4.run --workers 10
python -m experiments.djepa2g4.report
```

To retrain separately, run `python -m experiments.djepa2g4.train --workers 10`.
Compare the resulting `experiments/djepa2g4/runs-train/model.json` with the
included model before replacing it. Raw runs are ignored by Git.

Training randomizes offers 50/50 for 340 turns per seed, rotating A/B/C.
Seeds 40601–40618 yielded 6,792 completed decisions. Seeds 40619–40624
yielded 2,361 validation decisions. For the 357 validation offers the
model favored, randomized departures reduced mean pressure from 0.680 to
0.601 but also reduced food from 0.01175 to 0.00649 and mean reward from
−0.01546 to −0.01756. These decisions can be correlated within a brood.
The validation data provide no clear evidence of a reward gain.

The separate 1,000-turn comparison uses A (random replacement), B (seven
sites) and C (fourteen sites). The report checks replay metrics against
the archived CSV and population trajectories when local 2G.3 runs exist.
It pools hatchlings for survival and separately compares rates within
matched seeds. Birth timing, population size and survivor composition
can all change after a single different decision.
