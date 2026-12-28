# dJEPA-3B.1 · Does simulating a hunt improve the decision?

[Protocol frozen before sampling](PROTOCOL.md) · [Results](results/results.md) · [Gate statistics](results/gate.json)

[Whole-cavern results](results/whole.md) · [Birth and survivor counts](results/caverns.csv)

The individual oracle passed the hunt test. Its advantage over the stronger
of the best fixed rule and placebo was 0.00576 utility units. The colony
oracle missed the gate. Only the individual oracle advanced.

Across the same 60 caverns, individual planning gained 0.98 percentage
points of paired age-200 survival over the reactive baseline but fell
1.11 points below the longer approach and 0.86 below always choosing the
alternative. The baseline produced 5,602 survivors compared with 5,508
under the individual oracle. These data support a short-term feeding
advantage. They do not establish an advantage in colony survival.

## Sample and decisions

Start each cavern from the reactive 3A.1 ecology. Rotate sampling times
across random prey placement (A), seven factory sites (B) and fourteen
sites (C). The first qualifying hunt after each assigned turn uses the
spider's visual pursuit track. Eligibility considers range, hunger, nearby
meals, incoming damage and whether there is a different action to try.
The sampler filters to rats and crickets. The proposal itself uses
the spider's private observations.

All 60 caverns supplied a hunt at or after the assigned turn. Across
turns 55–946, 28 hunters were juveniles and 32 were adults. The targets
were 23 rats and 37 crickets. Of the 16 bite-versus-movement choices,
the original controller proposed the bite in 15. The other 44 choices
compare two moves, which can also differ in heading.

## Evaluation

The original and alternative each run for ten turns with identical
initial draw IDs. Subsequent events may consume different numbers of
rolls. The planner averages 20 paired draws. Its choices are saved
before five additional pairs are evaluated. The placebo flips the sign
of each planning difference independently with 50% probability using a
separate deterministic random stream. Ties keep the original command.

For each spider the score weights normalized food and mean satiety
equally. A juvenile's raw consumption is multiplied by four for scoring
because its meal portions are one quarter of adult size. The initial
life stage is fixed. Raw consumption is also reported. Death counts
as full hunger for the remaining readings. The individual objective
scores the hunter. The colony objective gives every spider alive at
the fork equal weight. Compare utility within each objective.

The longer rule picks the greater speed-capped commanded distance,
counting stationary choices as zero. The bite rule picks the bite when
available. The other fixed rules always keep the original or always
use the alternative. Each rule uses the same held-out action outcomes.
Each of 10,000 bootstrap samples resamples whole seeds, retaining the
three layouts and selecting the strongest comparator again. The gate
requires the lower 2.5th percentile of the paired margin to exceed zero.

## Reproduce

After [setup](../../README.md#setup), use a new output directory and normal
Python assertions. Rerun the same command to resume complete case files
and draw pairs. Use only your own trusted local decision snapshots.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=experiments/djepa3b1/runs-new
python -m experiments.djepa3b1.run --workers 12 --out "$out"
python -m experiments.djepa3b1.report --root "$out" --out "$out/report"
```

[Hunts](results/hunts.csv) records the sampled decisions and advantages.
[Held-out scores](results/heldout.csv) gives the chosen action per hunt,
objective and rule. In [draws](results/draws.csv), action 0 is the
original command and action 1 the proposed alternative. Draw indices
0–19 are for planning and 20–24 for evaluation. The runner does not
modify the viewer or production policy.

## Conditional follow-up

After generating the hunt report, run these commands with the same
output directory. The runner checks the gate and uses the original live
random streams for each continuation. Every arm changes at most one
decision in a 1,000-turn run. The four policies reuse two continuations
per case, preserving prior births and survival observations.

```sh
python -m experiments.djepa3b1.caverns --root "$out" --results "$out/report" --workers 12
python -m experiments.djepa3b1.whole --root "$out" --out "$out/report"
```
