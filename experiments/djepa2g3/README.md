# dJEPA-2G.3 · Growth-dependent movement

[Report](results/results.md) · [Age profiles](results/comparison.svg) · [Whole trials](results/trials.csv) · [Census totals and means](results/ages.csv) · [Matched differences](results/paired.csv)

This experiment promotes the optional 2G.2 growth-speed treatment to a benchmark. It uses exactly the existing GrowingStride class. The control retains the 2G.2 developmental goal mask, the same silk and reaction rules and the same frozen models. The control and growth arms share the new observer counters.

The maximum movement per turn grows linearly from 5 feet at hatching to 30 feet after 200 turns. Roaming can use half the allowance and pursuit can use the full amount. Neither increases a shorter request. The 5-foot roam and 10-foot pursuit requests normally fit by age 40. Food gates adult status but does not change the movement allowance.

## Findings

At age 10, average displacement was lower in 29 of 30 matched comparisons.
Mean sibling distance fell from 13.62 to 10.46 ft. At age 20 the share of
living sibling pairs within ten feet increased from 51.85% to 58.35%.
By age 100 the mean separation was 40.43 versus 40.15 ft.

Of the eligible hatchlings, 2,681 of 8,240 survived to 200 turns with growth
speed, compared with 2,971 of 8,928 in the control. Survival increased in
10 pairs and decreased in 20. Weighting each pair equally gives a mean
change of −1.36 percentage points. The small pooled improvement for the
14-site layout occurred alongside declines in six of its ten pairs.

## Reading the measurements

The study follows hatchlings born through turn 800. Age zero records each individual hatch location. At ages 10, 20, 40, 100 and 200, displacement measures how far each living spider is from its own starting position. Pairwise spacing measures how far apart living siblings from one egg sac are, even when the brood moves together. Close pairs are at most ten feet apart. Planar distance can cross walls. Neither statistic measures cumulative distance traveled or demonstrates joint intent.

The pooled summaries weight each living spider or sibling pair equally. The paired CSV subtracts the 2G.2 rate or distance from 2G.3 within each seed and layout. A blank means there was no denominator. Changing the controller can alter hatching, prey turnover, competition and which individuals survive, so the populations diverge even on matched seeds.

## Repeat

From the spider repository with the spider virtual environment active, use a fresh folder.

```sh
python -m experiments.djepa2g3.run --workers 10 --out experiments/djepa2g3/runs-repeat
python -m experiments.djepa2g3.report experiments/djepa2g3/runs-repeat --out experiments/djepa2g3/runs-repeat/results
```

To watch the same treatment in the existing spectator, use `python3 -m experiments.djepa2g3.view B --seed 691 --port 8096`. Substitute A or C to select another layout.
