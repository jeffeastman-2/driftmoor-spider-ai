# dJEPA-3A.0 · First-hatch checkpoints and decision forks

[Replay checks and timing results](results/results.md) · [Raw measurements](results/measurements.json)

This is a feasibility experiment. It runs the frozen 2G.3 controller, uses
the 2G.4 local competition rule to propose one outward action and does
no training or scoring. No planner is enabled in the live viewer.

## Reproduce

From the repository root after [setup](../../README.md#setup), choose a
fresh output directory. The example isolates the simulation database.
Use normal Python with assertions enabled. Run each verifier in its own
process. No saved checkpoint is needed to start the benchmark.

```sh
export DRIFTMOOR_WORLD_DB="$(mktemp -d)/world.sqlite3"
out=experiments/djepa3a0/runs-new
python -m experiments.djepa3a0.benchmark --out "$out" --seed 691 --repeats 3
for g in A B C; do
  python -m experiments.djepa3a0.verify "$g" --out "$out" --seed 691 || break
done
python -m experiments.djepa3a0.report --root "$out" --out "$out/report"
```

Use only your own trusted checkpoints. They contain Python pickle data
and require a compatible local Python, Torch, engine and project checkout.
The checksum detects accidental corruption. Snapshots are local and ignored
by Git. The files support headless simulation. Viewer output, LLM callbacks
and geometry caches are outside the replay contract. Geometry caches and
spider proprioception callbacks are rebuilt on restore.

## Reuse the first hatch

Each layout and seed has its own snapshot at the end of the first hatch
turn, before the newborns' first decisions. The run keeps its original
clock. A seed without a hatch by turn 1,000 gets a no-hatch record.
The benchmark requires an eligible decision in the following 20 turns
and reports an error if it cannot find one.

```python
from pathlib import Path
from experiments.djepa3a0.state import restore, step

data = Path("experiments/djepa3a0/runs-new/B-691/hatch.bin").read_bytes()
baseline, _ = restore(data)
treatment, _ = restore(data)
assert baseline.round == treatment.round == 88
assert step(baseline) == step(treatment)
```

The checkpoint contains the encounter, scheduled couriers, active and
dormant policies, neural weights and memories, private tracks, food, webs,
growth records, prey sources and random streams. New webs receive stable
IDs based on time and builder within this experiment. The shared Driftmoor
engine still uses UUIDs.

## Branch at an individual decision

```python
from experiments.djepa3a0.benchmark import capture, forecast

run, _ = restore(data)
saved, live_records = capture(run)
seconds_a, a, _ = forecast(saved, 100, draw=0, change=False)
seconds_b, b, _ = forecast(saved, 100, draw=0, change=True)
```

The callback captures the actor's observation, command, recurrent updates,
earlier records and remaining actors before the growth cap and action.
The baseline and alternative both go through the usual movement limits.
The branch completes this turn once, then every actor follows 2G.3.
The horizon counts the focal turn as turn one. For decisions away from
the first brood, use the before_action callback in step and freeze the
run with the callback arguments. The capture helper targets first hatch only.

A draw number selects fresh streams for combat, prey placement, web
capture, sex, scripted actors, spider movement and future newborns.
Use the same draw for both alternatives. Subsequent events can consume
different numbers of rolls. A draw of None preserves the live streams
for replay testing only. Use processes for concurrent simulations because
Driftmoor switches a process-global combat RNG during attacks.

## What is checked

The verifier compares fresh, uninterrupted play with a saved run after
each turn through 1,000. It compares complete action records, positions,
active population, health, hunger, food, webs, broods, lifecycle events,
private tracks, recurrent tensors, courier metrics, factory events and RNG
states. It also compares the first 100 turns of a replay fork. If archived
2G.3 histories are present, it checks population at every turn against them.
The isolation test additionally changes one action, advances both branches
and checks that the live continuation still matches an untouched copy.

Times are elapsed seconds with one Torch thread. Branches ran serially
while other verification processes could be active. The three draws are
replicates at one decision per layout. They cannot establish an effect on
survival. A future planner can collect the 10- and 25-turn readings during
the 100-turn trajectory to avoid simulating the same prefixes again.
