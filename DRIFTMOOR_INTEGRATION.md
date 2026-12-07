# Integrating dJEPA creature control into Driftmoor

Design assessment, December 6, 2026. This is an implementation plan, not a claim
that the normal game session already invokes the neural controller.

## Current boundary and inspected revisions

| Repository / checkout | Observed state |
|---|---|
| `driftmoor-spider-ai` | Creature policies, experiments and training; working checkpoint `6eb383e` before this documentation audit |
| `Driftmoor-spider-sim` | Separate worktree of Driftmoor, branch `codex/spider-world-model`, checkpoint `8d67b9a`; generic experimental mechanics plus old scenario content |
| `Driftmoor` | Main at `930f27b`, with substantial additional uncommitted engine/content changes; database-backed world and session APIs |

The housekeeping merge concerns **this project's branch into this project's
main**. The Driftmoor main working tree is not modified or merged by that step.
Its uncommitted changes must remain intact. Recheck its interfaces after that
work is committed; the names below describe the inspected tree, not a frozen API.

The simulator already calls Driftmoor geometry, sensory and combat machinery,
but `EcologyEncounter` owns its own positions, active set, HP/food bookkeeping,
round scheduling and lifecycle. It does not run `engine.session.iter_session`.
Using the native web renderer does not make it a production session integration.

## Proposed ownership

```text
Driftmoor session: clock, actors, geometry, inventory, HP, needs, persistence
          │
          ├─ private observation adapter + per-actor opaque track map
          │              │
          │       optional dJEPA controller package
          │       frozen shared weights / individual memories
          │              │
          ├─ typed motor command dispatcher (single mutation authority)
          │              │
          └─ authoritative result, checkpoint and observer annotations
```

Keep neural policy/training code in this project. Put reusable sensing, body,
web, movement, resource and action-resolution services in Driftmoor. A hosted
policy must not instantiate a second world or call `EcologyEncounter.act()` on
copied game characters. One session owns initiative, time, movement, damage and
birth/death changes; one result is applied once.

The ordinary human transport and language-capable NPC paths stay available.
Opt in specific creatures; do not globally replace the four-role LLM pipeline.
A later language layer can set goals for an embodied controller, but that
supervisor interface is not implemented in the current nine-goal imitation model.

## Concrete gaps and migration work

### 1. Port generic primitives onto current game main

Current main lacks `engine/sensory.py`, `models/body_geometry.py` and the
experimental web API that `spider_sim.runtime.game_root()` requires. The old
worktree contains them, but a blanket merge is inappropriate:

- Its combat resolver predates current loadout/armor-class and thrown-weapon
  handling. Do not replace the new resolver with the experimental file.
- Its geometry and Level-2 content predate the author's revised layouts. Do not
  restore its room footprints or connecting-passage overlays over current data.
- Its loader reads source files; current `engine.md_loader` uses
  `read_authored_text()` / `authored_document_paths()` from `engine.world_db`.

Use a fresh integration worktree based on current game main after the ongoing
changes are checkpointed. Port generic body/orientation/socket math, structured
private sensing and optional web behavior selectively with their tests. Adapt
loader reads to the world DB. Preserve current armor/loadout/throwing behavior.
Keep the old engine worktree available for reproducing the recorded experiments.

Content migration must upsert only needed creature profiles, dimensions, scene
controller settings and web/silk metadata through the DB's authored-document
and structured-record paths. Do not reset/rebuild a player's world DB to load
these additions, and do not treat editing a source Markdown file as updating
an existing runtime world. Retain authored current zone IDs and geometry.
The implicit zone-wide silk rule should be an explicit scene option, not a
new universal property of every room in Driftmoor.

### 2. Make the policy package hostable

There is no `pyproject.toml`/installable package contract yet. In addition,
importing pursuit dependencies currently reaches `djepa_ecology.game_root()`
and chooses a sibling game checkout at import time. Therefore an editable
install alone is not a production plugin interface.

Separate pure numeric features/model/inference from game-bootstrap imports.
Keep environment discovery in launchers/adapters. Add a versioned installable
package and optional neural dependency group; normal Driftmoor should not need
Torch or a checkpoint when no actor opts into neural control. Load model paths
and hashes from explicit controller configuration, not a hard-coded user home.

Suggested host-neutral contract (proposed, not current API):

```python
controller = factory.create(model_spec, actor_seed)
command = controller.choose(private_observation)  # updates only controller state
state = controller.export_state()                 # versioned per-actor memory
controller.restore_state(state, expected_model_hash)
```

The observation contract must preserve the 152-input feature ordering, own sex/
cooldown/last goal, feedback, clearance, private tracks and selected-meal snapshot.
If game sensing or units differ, version the schema and validate/retrain; do not
silently feed a new interpretation into old weights. Candidate names and screen
names are not model inputs. Resolve opaque tracks to authoritative target IDs
inside the host adapter, after validating current visibility and target life.

### 3. Add an opt-in decision path in the session

`engine.session.iter_session` builds each actor's context, then calls
`_player_roles_via_transport()` for Player-Left/Player-Right. Unconfigured
non-human actors currently fall through to LLM player roles. The session then
resolves attacks and other adjudications and constructs `CharacterTurnResult`
via the scene-manager pipeline.

Add a per-character controller registry/configuration separate from
`player_transport`. At that decision point, opted-in creatures receive private
numeric observations and produce typed motor commands; normal players and other
NPCs retain their existing routing. Do not translate numeric commands into
prose and send them through an LLM to recover the original action.

Activation remains engine-owned. A sensory-driven spider needs an explicit
awake/sensory-activation configuration instead of blindly inheriting a chamber-
entry gate. Use only legitimate sensory evidence to activate it; a distant actor
or corpse in the global position registry must not wake it. Do not add the
rejected early-Shadowbeast grace period as part of integration.

After authoritative execution, create normal turn/checkpoint records with
controller source, selected goal, goal scores, target annotations and resolved
outcome. The session also invokes narration (`TurnCycle.narrate_turn` / DM-Right).
For a complete no-LLM creature path, use a deterministic result narrator and
skip both player-role and adjudication/narration provider calls for supported
numeric actions. Human-role narration can remain independently configured.
Goal scores are not a neural verbal explanation or predicted damage.

### 4. Share native numeric action execution

The current production `CombatResolver.resolve()` calls `_move_toward()` before
choosing/resolving a weapon. The experiment uses a stationary copied actor and
experimental contact-distance/height arguments. Current main does not expose
those arguments. A direct call could make an impossible model bite move into
range and would change the meaning of training labels.

Add an opt-in stationary/numeric combat entry point or equivalent resolver
option, preserving legacy callers. It should accept engine-validated body/socket
geometry and floor-relative heights, reject illegal reach/facing, and retain the
current game's armor, weapons, dice and damage semantics. Do not mutate the real
actor's speed to zero or apply damage twice. Share movement speed/boundary/rock/
web checks and update body/travel heading under one action budget.

Recommended pilot order:

1. Validate private sensing and wait/move/attack in a small bounded encounter.
2. Add engine-owned wrap/feed/food, then court/web-signal and lifecycle services.
3. Enable the full learned lifecycle policy only when its emitted commands have
   explicit host semantics. During diagnostics, unsupported commands must be
   recorded as such; do not silently invoke an LLM, substitute a teacher goal or
   disguise them as successful waits.

The policy emits `wait`, `move`, `attack`, `wrap`, `feed`, `court` and
`vibrate_web`; the experiment engine additionally supports web repair/damage.
The host must return a compatible last-result/status contract. At least one
engine integration test should prove that an unreachable bite stays unreachable
and that each admitted hit updates HP once.

### 5. Reconcile resources and persistent state

Current game work includes `engine.needs.advance_needs`, with hunger/thirst in
`CharacterCondition.extensions`, needs rates and accumulated damage exposure.
The inspected rates are hunger 72 hours to maximum / 1 HP per 6 hours at maximum,
and thirst 24 hours / 1 HP per hour. The lab instead advances hunger by 1% per
six-second round and applies 1 HP starvation damage each round. These are vastly
different profiles; do not replace production needs with the lab clock or tick
both systems for the same creature.

Use one authoritative hunger value and elapsed-time service. Add an explicit
accelerated ecology profile for the lab and a separately chosen gameplay profile.
Founders and hatchlings should have distinct configurable initial hunger rather
than worker-local monkeypatches. The 50% sweeps are evidence for selecting a
profile, not authorization to change production default rates or every species.

Persist world facts through the game's runtime state/DB and `_save_turn` path:
HP, needs, positions, body pose, food remaining/wrapping, egg sacs, cooldowns,
spawn/death identity and clocks. Persist individual controller state separately
with model/schema hash, both GRUs, previous goal/result, private track mapping,
target/meal/defense and locomotion memory, plus reproducible RNG state. Never
serialize shared weights into every creature. On birth create fresh memory;
on death retire its controller; on reload restore or explicitly reject an
incompatible checkpoint. A memory reset must not look like exact resume.

Free adult-sized two-turn hatching, automatic prey/Shadowbeast replacement,
healing and unlimited shared-carcass access are experiment rules. Make their
production adoption explicit and scene-scoped; do not make every creature in the
normal campaign respawn or reproduce at laboratory speed. Shadowbeast feeding
remains outside this work.

## Incremental acceptance gates

| Gate | Evidence before proceeding |
|---|---|
| Generic engine prerequisites | Body/sensing/web tests, current combat/loadout regression tests; current layouts preserved |
| Passive observation | No hidden ID/HP/position leakage; correct occlusion, elevation, opaque-track and selected-meal handling |
| Numeric command execution | Reach/facing/collision rejection, single time/HP application, no auto-approach surprise |
| One opt-in creature | Real `iter_session` run with provider calls trapped as errors for that creature; other transports and NPCs unchanged |
| Persistent lifecycle | Food conservation, restart/resume equality, newborn fresh memories, dead actors excluded, model-hash mismatch rejected |
| Spectator/gameplay pilot | Existing human web session sees ordinary turn results and useful controller annotations |
| Research feedback loop | Engine-generated private histories with profile/model/content hashes, whole-seed heldouts and stochastic outcome metrics |

The first implementation slice should be the engine primitives plus a passive
observation adapter against the current DB-backed game, followed by a short
single-spider wait/move/bite pilot. A successful live rendering or population
trial is not sufficient evidence for that session integration. Full Level-2
reproduction follows after authoritative resources and persistence work.

The separate next research milestone remains action-conditioned outcome learning
and shadow-mode comparison. Integration can provide richer experience without
requiring a planner to control the first production pilot. Preserve the accepted
possibility of unlucky founding-pair extinction instead of training a guarantee
of population survival.
