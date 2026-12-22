# dJEPA-2A · Physical silk in the Level 2 cavern

Does adding a simple builder to RL-1 improve establishment or final population
when web sensing depends on physical silk? The primary comparison is C versus B.
A provides context for the previous simulator profile. No weights change in 2A.

| Group | Sensing | Silk wear | Building |
|---|---|---|---|
| A | Historical zone cues plus authored webs | Historical static sheets | None |
| B | Physical contact with connected sheets | Movement and natural decay | None |
| C | Same as B | Same as B | Scripted decision before RL-1 |

All three start with three authored sheets and two spiders at 80% hunger.
The same ten historical seeds run for 1,000 six-second rounds each. All groups
use the published RL-1 goal model and original v4 pursuit network, with
deterministic action selection. The engine revision and model hashes are in
[the manifest](results/manifest.json). Keep the current shadowbeast body
(2 × 5 × 3 ft) in all three arms. The older RL-1 benchmark used a different
body model, so use the newly measured A for comparisons.

## Ultra results

| Group | Established | Living at turn 1,000 | Egg sacs | Contact with silk or zone cue |
|---|---:|---:|---:|---:|
| A | 8/10 | 285 | 695 | 100% |
| B | 8/10 | 364 | 713 | 0.25% |
| C | 9/10 | 390 | 746 | 8.45% |

C finished ahead of B in four of ten pairs. The total difference was +26,
including +39 in seed 691. The other nine pairs together finished 13 lower.
This is weak evidence for a general survival benefit. Both B and C recorded
zero exclusively web-detected tracks despite 503 constructions in C.
The teacher made no repairs and had no rejected spins. Movement destroyed
180 sheets in C, leaving 353 including surviving authored silk.

The real cavern control in `test_silk.py` connects fourteen adjacent sheets
and detects a rat 69 ft away, beyond 60 ft darkvision. Cutting the middle
sheet removes the contact. A useful next comparison would explicitly extend
connected networks and measure exclusive contacts before training a policy.

## Mechanics

Driftmoor supplies silk contact, placement, reinforcement, slowing, trampling
and decay. The simulator keeps its usual mating, carcass and hunger rules
even with synthetic zone contacts disabled. Only completed movement segments
cause wear. There is no automatic prey capture. Each trial spans 100 game
minutes, too short for a fresh sheet to lose its first daily HP to decay.

The teacher intervenes only immediately after a successful feed, with at most
15% hunger, at least half HP, no incoming damage and no perceived courtship
signal. Each spider can spin once per 100 rounds. It prefers restoring a
damaged owned patch, then points toward the nearest visible meal or its own
heading. Four cardinal actions are screened using copies of local silk state
and Driftmoor's placement rules. The teacher receives no hidden prey positions.
A spin consumes the turn and one percentage point of hunger. On a spin turn
the frozen controller's recurrent state is held. The next observation contains
the engine's action result. Hatchlings use the same rule and independent timers.

## Read the results

- [Trials](results/trials.csv) records each cavern. Established means more
  than two living spiders at the final turn, matching RL-1. Living is a
  snapshot, and eggs and hatches count sacs. Feeds count successful feeding
  actions. Multiple actions can consume the same meal.
- [Paired counts](results/paired.csv) show the same starting seed in each
  group. Divergent actions change later random draws. Ten reused seeds are
  exploratory, and each cavern is one replicate.
- [Summary](results/summary.csv) pools counts. Touching is the number of
  spider decisions made in contact with silk, always true under zone sensing.
  Web-only counts tracks per observation that have no other sensed modality.
  It does not measure slowing, improved bearing or extra courtship signals.
  Destroyed and live sheets include the three authored ones.
- [Population history](results/population.csv) sums living spiders across
  ten caverns at every turn. The [figure](results/comparison.png) compares
  the trajectories and the paired C minus B differences.

## Reproduce

Use the project environment with Driftmoor, LATN, Torch and Matplotlib.
Run from the research repo with a fresh output directory. Workers share an
isolated database under that directory. No game save or engine edit is needed.

```sh
export DRIFTMOOR_ROOT="$HOME/Python/Driftmoor"
python -m pytest -q tests experiments
python -m experiments.djepa2a.run --workers 18 --out experiments/djepa2a/runs
python -m experiments.djepa2a.report
```

For another run use a new directory with `--out` and supply it to the report
with `--runs`. Use `--results` to preserve the published tables. Per-trial
summaries in the run directory include population histories and spin events.
