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
| 6b | **Test on a map it has never seen.** Every seed so far shares one fixed, flat Level 2 map. | It still beats the blind control on different geometry. |
| 7 | **Add senses one at a time.** Vibration, then scent, then mating and web actions. | Each addition is kept only if it helps on fresh seeds. |
| 8 | **Add the world model.** Predict the next fused state from memory and action, then choose by looking ahead. | It beats "nothing changes" at prediction, then beats the step 7 spider in the cavern. |

The **blind control** is the same network trained with the retina blanked. Without
it, a spider that wanders and bites on habit could pass for one that sees.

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

- 2026-12-29: plan written. Step 1 started.
