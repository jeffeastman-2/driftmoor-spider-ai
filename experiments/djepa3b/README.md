# dJEPA-3B · Hunting oracle pilot

[Frozen protocol](PROTOCOL.md) · [Results](results/results.md) · [Trials](results/trials.csv) · [Forecast differences](results/forecasts.csv) · [Full audit](results/audit.json)

The colony oracle fell 1.50 percentage points below the 3A.1 reactive
baseline on the primary paired juvenile survival measure. The individual
oracle gained 2.64 points. With only five reused seeds, the estimates are
sensitive to individual caverns. As a post hoc sensitivity check, omitting
seed 53004 changes the individual estimate to about −0.43 points.

## What the pilot actually tested

The first eligible hunt in every cavern occurred on turn one. The male
founder moved east toward cave_cricket_1. The engine executed 5 ft in
the original branches and 8.05 ft in the alternative branches. This
tests one opening approach. No bite timing or prey selection comparison
occurred. The policy sees a private visual track. The audit identifies
the target after the experiment.

The two forecasts use the same three random draw IDs and separate live
rolls. The focal spider or the two founders together are scored over 100
turns. Later hatchlings never enter the forecast score. The primary
endpoint measures their survival to age 200 across the 1,000-turn run.
A higher short-term founder score need not imply better offspring survival.

The individual oracle chose the longer move ten times and the colony
oracle eleven. Both switched B-53005 from no hatches to 120 survivors
among 416 eligible hatchlings. Both also switched C-53003 from 91
survivors among 256 to no hatches. The rates use only the 13 matched
caverns with eligible births in both arms. Total population counts and
hatching frequency include all 15. The 45 controller records share 28
distinct live trajectories. The whole-cavern rates and the number of
survivors can move in opposite directions when brood sizes change.

A follow-up should preselect a variety of later eligible hunts, including
close encounters, and add a fixed longer-step control. That comparison
would help distinguish the effect of choosing a longer step from the
value of predicting when it will help.

## Reproduce

After [setup](../../README.md#setup), run from the repository root with
normal Python assertions and a fresh output directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=experiments/djepa3b/runs-new
python -m experiments.djepa3b.run --workers 10 --out "$out"
python -m experiments.djepa3b.report --root "$out" --out "$out/report"
```

The runner checks the protocol digest before starting. It forks one
decision per cavern and preserves 3A.1 prey overlap and growth rules.
The report recomputes scores from per-spider readings, checks every
baseline count against the archived 3A.1 results and replays the action
to measure distance. Only use trusted locally generated decision snapshots.
The audit and CSVs contain the measurements without the binary snapshots.
