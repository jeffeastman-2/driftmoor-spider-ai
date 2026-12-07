# Driftmoor creature-controller experiments (dJEPA)

This project owns the learned spider controllers, encounter harnesses, training,
experiments and live ecology viewer. Driftmoor supplies the world, geometry,
movement, combat dice and map renderer through a separate compatible checkout.
There is no video pipeline, V-JEPA dependency or LLM call in creature inference.

Current reference, audited December 6, 2026:

- [DESIGN.md](DESIGN.md): active lifecycle network, pursuit motor, observations,
  goals, memory, engine boundary and what is still procedural.
- [Experiment index](experiments/README.md): current runners and historical work.
- [Population baselines](experiments/POPULATION_BASELINE.md): three matched
  10 × 1,000-turn hunger experiments and their limits.
- [Driftmoor integration plan](DRIFTMOOR_INTEGRATION.md): production boundaries,
  missing dependencies, database migration and incremental acceptance criteria.

## What currently runs

The experimental learned viewer uses two networks per spider: a **152-input
lifecycle encoder → GRU(64) → nine-goal head**, and a separate learned pursuit
motor with 36 observations, GRU(48) and a scorer for 21-value motor candidates.
Each creature has its own two memories and target bookkeeping; weights are
shared and fixed during a run. The current local lifecycle checkpoint is
`safe-recovery-model-v4/gru.pt` (feature schema **v3**, despite the v4 run name).

The lifecycle network chooses hunt, approach meal, wrap, feed, seek mate,
approach mate, court, defend or survive. Procedural motor controllers translate
those goals into engine commands. Other residents are scripted: small creatures
forage/flee; Shadowbeasts pursue sufficiently large perceived bodies. Rats and
crickets are excluded from Shadowbeast prey choices; replacement beasts inherit
that preference. Shadowbeast eating/metabolism is not implemented or planned in
this checkpoint.

The older `watch_level2` runner uses authored lifecycle goals unless explicitly
configured otherwise. Choosing a neural pursuit checkpoint alone does **not**
install the learned lifecycle selector. The banner and controller signature
identify what a viewer actually loaded. Neither viewer is the normal Driftmoor
player session; the neural controller is not yet integrated into that session.

## Setup

Run commands from this repository. The default engine dependency is the sibling
`../Driftmoor-spider-sim` worktree, branch `codex/spider-world-model`. This is a
Git worktree of Driftmoor, not another copy of this project's experiment code.
The normal `../Driftmoor` main checkout is not yet a compatible replacement:
it lacks the experimental sensing/body/web interfaces and has newer world-DB
loading. Do not point these runners at it until the integration plan is applied.

```sh
python3 -m pip install -r requirements.txt -r ../Driftmoor-spider-sim/requirements.txt
python3 -m pytest -q tests experiments
```

Set `DRIFTMOOR_ROOT` before starting Python to select another compatible game
checkout. Some older launchers also accept `--driftmoor-root`; the learned viewer
uses the environment/default selection. One process loads one game checkout.
VS Code's included settings expose both projects to reference resolution while
keeping this repository as the workspace you edit.

## Watch the learned lifecycle model

Checkpoints are deliberately outside Git. On the development machine the
artifact root is `~/Documents/ChatGPT/White Fang/experiments`. Set these paths to
existing compatible weights; there is no automatic model download.

```sh
export DRIFTMOOR_ROOT="$HOME/Python/Driftmoor-spider-sim"
export ARTIFACT_ROOT="$HOME/Documents/ChatGPT/White Fang/experiments"
export PURSUIT_WEIGHTS="$ARTIFACT_ROOT/pursuit-imitation-v1/spider.pt"
python3 -m experiments.watch_learned_lifecycle \
  --output /tmp/driftmoor-learned-new-run \
  --model "$ARTIFACT_ROOT/safe-recovery-model-v4/gru.pt" \
  --pursuit "$PURSUIT_WEIGHTS" --seed 631 --rounds 1000 --interval 1 --port 8082
```

Use a new output directory. Open <http://localhost:8082/?view=spiders>:

- **Run / resume** continues the current encounter; **One round** advances once.
- **Restart with new seed** archives the episode and begins a fresh paused one.
- The status line displays the seed and current checkpoint.
- `--resume` restores a saved episode with the same seed and controller signature;
  it refuses divergent replay. Older histories may require their recorded code
  revision as well as their original weights.
- `--next-model PATH` queues compatible weights for the next Restart while
  retaining the current encounter's original weights and memories.

For an authored baseline viewer, use
`python3 -m experiments.watch_level2 --output /tmp/driftmoor-scripted-new-run --port 8081`.
This minimal command is the ordinary scripted ecology, not a matched paired
lifecycle control; see [LEVEL2_ECOLOGY.md](experiments/LEVEL2_ECOLOGY.md) and
[LIFECYCLE.md](experiments/LIFECYCLE.md) for the extra lifecycle flags.
Ports are conventions, not persistent services; launching these commands starts
local servers. A repository checkout does not itself start a viewer.

## Batch runs, training and saved evidence

[LEARNED_LIFECYCLE.md](experiments/LEARNED_LIFECYCLE.md) records dataset splits,
corrective imitation, fine-tuning and matched evaluation commands.
`experiments.evaluate_learned_lifecycle` runs the teacher **and** each supplied
model on each seed; one model with ten seeds therefore launches twenty trials.
The November hunger sweeps instead ran only the fixed learned controller.
Their exact standalone drivers and artifact locations are documented in
[POPULATION_BASELINE.md](experiments/POPULATION_BASELINE.md).

Keep generated datasets, model weights and full histories outside Git. Small
reports belong in `experiments/results/`. The original video-based prototype
was removed; old historical checkpoints need not be downloaded to use current
compatible local weights.

## Current ecology decisions and limits

The learned viewer uses six-second rounds, hunger +1 percentage point per round,
80% initial hunger for founders and hatchlings, finite food, wrapping, feeding,
food-supported recovery, mating and accelerated hatching. The 50% hunger variants
were batch interventions; **they have not changed live/default rules**. See
[LIFECYCLE.md](experiments/LIFECYCLE.md) for ordinary-run defaults versus the
learned viewer's recovery/30% mating-cutoff profile.

Eight of ten founding pairs established populations in the 50%-founder trials.
Early losses to Shadowbeasts are accepted ecological outcomes; no initial grace
period or guaranteed reproduction was added. Controllers can still make poor
post-combat food choices. Population survival alone does not establish neural
world-model accuracy or production readiness.

This is JEPA-inspired work: private perception, recurrent state, shallow goal
hierarchy and separately studied outcome predictors. The current live goal
head imitates demonstrations; it does not use an operational world-model/cost
planner, beam search, online learning or a learned configurator. The next research
step is to improve and validate the existing offline action-conditioned
prediction work before letting forecasts influence decisions.

## Code map

| Location | Responsibility |
|---|---|
| `spider_sim/lifecycle_model.py`, `learned_lifecycle.py` | Lifecycle features, network, inference and motor execution |
| `spider_sim/pursuit.py`, `locomotion.py`, `meal_target.py` | Learned pursuit, local detours and shared meal selection |
| `spider_sim/ecology.py`, `lifecycle.py`, `feeding.py` | Experiment world adapter, resources/births and authored teacher |
| `experiments/watch_learned_lifecycle.py`, `watch_level2.py` | Learned and authored live viewers |
| `experiments/collect_*`, `train_lifecycle_model.py` | Private experience recording, corrections and offline training |
| `experiments/train_lifecycle_predictor.py` | Separate frozen-representation predictor experiment |
| `spider_sim/runtime.py` | External Driftmoor checkout selection |
| `tests/`, `experiments/test_*.py` | Engine-adapter, controller, model and viewer regression checks |

## Last validation

December 6, 2026: all 300 project regression tests passed against the compatible
experimental engine worktree. Documentation links, learned-viewer CLI arguments,
checkpoint loading, feature lengths (99/145/152) and both network parameter
counts were checked. This does not certify compatibility with current Driftmoor
main; its production integration gates are listed separately.
