# Visual spider brain: build plan

Written 2026-12-29 for whoever picks this up next. It assumes you know the repo
through dJEPA-4A.4 and nothing about the conversation behind the plan. Progress is
logged at the end.

## Goal

Replace the current controller with a spider that acts on what its senses deliver.
Jeff's target architecture:

```
              EXTERNAL SENSES

Forward retina ─────► Visual CNN ────────┐
Peripheral retina ──► Visual CNN ────────┤
Rear retina ────────► Visual CNN ────────┤
Eight legs ─────────► Vibration encoder ─┤
Chemical receptors ─► Chemical encoder ──┤
              INTERNAL SENSES            │
Hunger, energy, injury ──────────────────┤
Reproductive state ──────────────────────┤
Body orientation and motion ─────────────┤
                                         ▼
                                  Sensory fusion
                                         ▼
                                 Recurrent memory
                                         ▼
                                    World model
                                         ▼
                                  Action selection
```

**First milestone:** a spider with retina, memory and internal senses that finds
and bites prey in the 4A.4 cavern. It has no vibration, scent, mating or world model.

## Approach: a new brain, not vision bolted onto v3

"v3" here means the running controller: the RL-1 goal network on the 152 `v3`
features (`spider_sim/lifecycle_model.py`), the original-v4 pursuit motor, and
the authored rules around them.

Those networks expect facts such as "prey at this exact relative position". A retina
gives distances along rays. Feeding one to the other means converting vision back
into v3's format, so the new brain starts fresh. v3 keeps three jobs:

| Job | How it is used |
|---|---|
| Teacher | v3 drives while we record the view before each decision and the action chosen. The new brain first learns to predict those actions from its own senses. |
| Benchmark | Both brains run in the same 4A.4 world on the same seeds. |
| Answer key | v3's inputs contain true prey positions. They label training and test data. The live visual brain never receives them. |

The world, body, engine actions and internal signals carry over.

## What the code gives us today

- **Retina.** `render_batch` returns 4,500 depths per spider at 2°: 30 × 90 forward
  and 20 × 90 rear. It also gives a web flag per ray and gravity in body coordinates.
  There is no separate peripheral field yet, so the forward CNN covers it for now.
- **Depth only.** There is no colour, identity or motion signal. A carcass and a
  live rat of the same shape look the same in one frame. Telling them apart needs
  memory, movement across frames, or later scent.
- **Range.** Sight ends at 30 ft in every Level 2 zone. In a 120-turn check v3
  pursued prey listed at up to 45 ft, so some of its choices cannot be
  explained by the retina.
- **Resolution.** In the 4A.1 audit, 2° put at least one ray on 161 of 165 visible
  prey under 10 ft, but on only 59 of 193 rats at 20–30 ft.
- **Cost.** Capturing and rendering one view took about 0.9 ms on the Mac Studio.
  Recording every decision is affordable.
- **Saved 4A frames cannot train a policy.** They are taken after the turn and hold
  no actions. Spiders act one after another within a turn, so the view must be
  captured at each spider's own decision.
- **Actions use private creature tags.** `attack`, `wrap` and `feed` name a target
  such as `contact_3`. A retina has no such tags.
- **Part of the 4A.4 baseline already exists.** `experiments/djepa4a4` ran the
  unchanged spider for 400 turns on 30 caverns: 2,192 hatchlings, and 335 of 560
  eligible young alive at age 200. Feeding was not reported, so that is still to add.

## Build steps

Each step has a test to pass before the next one starts. The new code lives in
`experiments/djepa5a/`.

| # | Step | Done when |
|---|---|---|
| 1 | **Aim by direction.** Bite, wrap and feed take a body-relative direction. An adapter finds the first solid thing there and calls the existing engine action. | Replaying v3's targeted actions as directions picks the same creature in nearly all cases, and every mismatch is explained. |
| 2 | **Record decisions.** Save the view, internal senses, last-action feedback, v3's action and the outcome. Keep answer-key labels in a separate file. | Recording leaves the simulation identical to an unrecorded run, and seeds are split by cavern. |
| 3 | **Test what vision can recover.** Predict nearby prey presence, direction and distance from one frame, then from a short history. | We have scores by range on unseen seeds, against a blind control given only internal senses. |
| 4 | **Train the first brain by imitation.** Retina CNNs, internal-sense encoder, fusion, GRU, action heads. | It beats the blind control at predicting v3's hunting actions on unseen seeds. |
| 5 | **Let it practise.** It drives, v3 labels the same moments with what it would have done, and we retrain (DAgger). Then reward learning, if imitation levels off. | Its closed-loop feeding stops improving between rounds. |
| 6 | **Judge the milestone.** One visual spider hunts in 4A.4 on fresh seeds. | It lands more bites and eats more than the blind control. Its gap to v3 is reported. |
| 6b | **Test in unseen rooms with a flat floor.** Level 4 first, then Level 3. No training there. | It still beats the blind control on food. Reported per level. |
| 6c | **Test on uneven ground.** Level 1, after the retina and floor signal are fixed for slopes (below). | It still beats the blind control, with results split by flat and sloped rooms. |
| 7 | **Add senses one at a time.** Vibration, then scent, then mating and web actions. | Each addition is kept only if it helps on fresh seeds. |
| 8 | **Add the world model.** Predict the next fused state from memory and action, then choose by looking ahead. | It beats "nothing changes" at prediction, then beats the step 7 spider in the cavern. |

The **blind control** is the same network trained with the retina blanked. Without
it, a spider that wanders and bites on habit could pass for one that sees.

## Maps for the unseen-room tests

Floor heights come from each level's `GEOMETRY.md` corner coordinates. I read them
through the engine at every half foot of all four levels.

| Level | Floor | Ready to run? |
|---|---|---|
| 2, training map | Flat at −55 ft everywhere, no steps. | Yes |
| 4 | Flat at −125 ft in all 8 rooms, no steps. | Yes, through `experiments/djepa5a/places.py`. |
| 3 | Flat at −95 ft in 5 of 6 rooms. **Chainworks slopes** about 7°, and its fitted floor meets the avenue with a step of up to 1.6 ft. | No. The fast retina refuses any map with a sloped room. |
| 1 | Seven rooms are flat, each at its own height from 0 to −20 ft. Four passages slope: First and Rocky (3°), Deep (10°) and Pool (27°). The Collapsed Tunnel (45°) is marked impassable, which cuts off the Hidden Cavern. | No |

**Levels 3 and 4 have geometry but no residents.** `places.py` supplies Level 4's: Level 2's
residents, fixed starting places, rat and cricket factories (7 sites in layout B, 14 in C) and
the courier's stops. Level 2's authored webs and props are left out. Level 3 needs one more
entry in that file's `LEVELS`.

**Before Level 3**, either level Chainworks for the test or finish the slope work below.

**Before Level 1:**

1. **Fix the retina on slopes.** The Python renderer treats each stretch of floor as
   level. In sample views from the sloped passages, 16–39% of rays were off by more than
   3 inches, and the worst by 30 ft. The fast renderer does not support slopes at all.
2. **Replace the flat-floor signal.** From the Pool Passage it misreads 75% of nearby
   bare floor by over 6 inches, and from the Deep Passage 30%. Fitting a tilted plane to
   the spider's own downward rays, through its feet, cut these to 3% and 0%. That trial
   had bare rooms with no creatures. The raw distances stay as they are. Retrain after the change.
3. **Expect a ceiling.** Level 1's is 8 to 28 ft up, so the spider will see it. On Levels
   2 to 4 it is 63 ft or more above the floor, out of sight, so this brain has never
   seen one. Those heights look like a default ceiling of +8 ft that ignores floor depth.

## Rules that keep the result honest

1. The live brain reads only the senses file format. Positions, tags, names and
   v3 features stay in the answer file.
2. Split by seed, never by turn. Neighbouring turns are nearly identical.
3. Treat an all-zero view as missing, and flag it. About 2.5% of 4A.4 views are
   blank, 87% of those because of an inactive lizard.
4. Fix the evaluation seeds and scores before looking at results. Seeds
   85101–85110 have been used repeatedly, so use new ones for the milestone.
5. Before claiming that vision beats v3 overall, retrain v3 in 4A.4 for a similar
   amount. Its networks learned in a world without solid bodies.

## Assumptions to confirm

- **4A.4 solid bodies are the world for this work.** Jeff has not explicitly
  confirmed this. It is one line (`world.torsos = Torsos(world)`) to change, but
  changing it means recording the data again.
- **The 4A.4 lizard blockages stay for now.** They are rare and flagged.

## Working on it

The work is on branch `experiment/visual-brain`, cut from `experiment/spider-senses`
at 8958183. No existing file is modified. The checkout has no `.venv`. This works:

```sh
PY="$HOME/Documents/ChatGPT/Driftmoor Spider AI/.venv/bin/python"
export PYTHONPATH="$HOME/Python/LATN"
export DRIFTMOOR_WORLD_DB="$(mktemp -d)/world.sqlite3"
"$PY" -m spider_sim.retina_batch   # once, builds the native renderer
"$PY" -m pytest -q experiments/djepa5a
```

## Progress

- 2026-12-29: plan written. Steps 1 to 6 built in `experiments/djepa5a/`.
- 2026-12-29: **first milestone passed.** On 60 unused episodes the visual spider ate
  0.73 against 0.09 for the blind control (difference 95% +0.35 to +0.95). v3 ate 2.06.
  See [the results](experiments/djepa5a/README.md).
- 2026-12-29, **correction:** 82% of that food was chained lizards. Rats and crickets
  gave 0.05 of the 0.73. The rule was met, but the brain does not yet catch moving prey.
- 2026-12-29: Level 4 test run with rat and cricket factories (`places.py`). Visual 0.18,
  blind 0.04, v3 1.95. The rule is met barely (+0.01 to +0.32) and the skill mostly does not carry over.
- Things that cost time: v3's own roaming heading made bad lessons until the coach was
  synced to the pupil's body; the coach had to be limited to prey the retina can see;
  and the pupil saw prey but did not steer to it until steering was linked to what it sees.
- **Next, recommended:** back to step 5. Record and practise with the lizards removed, on
  more than one set of rooms, until it catches rats and crickets. From now on score rats and
  crickets separately, with the rule written that way. Keep Level 3 unseen for the test.
- **Later:** other creatures, once Jeff has chosen from [this list](experiments/djepa5a/CREATURES.md).
