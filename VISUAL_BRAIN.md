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
- **Depth only, in 4A.** That retina has no colour, identity or motion signal (5A now adds color, below). A carcass and a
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

## Color and texture

Jeff's decision, 2026-12-29: each species gets its own color, stored beside its bounding box.
Driftmoor's `IDENTITY.md` files for the giant spider, cave rat, cave cricket, giant lizard and
shadowbeast now have a `- **color:** #RRGGBB` line. Other creatures, players and NPCs can
follow later. A creature without one is drawn in a neutral tone.

- `appearance.py` gives every ray red, green and blue: the species color with a slight individual
  variation and light texture. Rock walls and floors have two colors of their own.
- **Required before any new creature is added:** practise with colors that vary far more between
  individuals and rooms. Done on 2026-12-29 (`palette.py`): the brain before it caught nothing when prey
  colors changed, and the brain after it keeps about half its catch.
- A fresh carcass looks like the live animal. Only silk wrapping turns it white.
- The brain gets the color on each ray, never a name. With distinct colors that is still close
  to being told the species, so a depth-only brain with identical lessons is always run beside it.

## Vibration

`tremor.py` gives eight feet three signals each: light steps, heavy steps and the patter of many legs. Walking
animals are felt through rock out to 60 ft, fading with distance and blurred by noise, more so when the spider itself
walks. The still and the dead are silent. The game's own silk sense stops at the edge of the room, so
reaching through rock is a choice made here. Within one room, vibration added little for the coach.

## Body changes, 2026-12-29

These apply to all new runs, v3 included. Older tests keep the old body by default
(`mouth="box"`, `cricket="authored"` in `places.run_in`).

- **Mouth.** It moved from the front of the bounding box to the front of the torso. The 4 ft box
  includes the legs, so the old mouth sat at the leg tips and could not reach prey under the body.
  Bite reach is still 5 ft from the mouth.
- **Cricket.** It is now a rat's size, 0.5 × 1 × 0.5 ft, with food still 0.2. In 24 matched v3 runs
  this made no clear difference to the colony. Raising its food to 0.5 about doubled the colony.

## Design: a lizard that hunts (built 2026-12-30, `monitor.py`)

A **new species**, working name *cave monitor*. The chained giant lizards, their data and all past
results stay as they are. It comes after rats and crickets, then rattlesnakes.

**Why it is needed.** Today's giant lizard only wanders or flees, although its own description
mentions a "defensive bite". In scratch trials, free lizards given the shadowbeast's hunting rule
killed about 0.8 of the two founding adults per 200 turns. That rule has no hunger, so they
attacked the nearest animal without stopping.

**Behavior**, chosen from its own senses each turn:

| State | When | What it does |
|---|---|---|
| Rest | Full | Stays near a resting place and moves little |
| Roam | Getting hungry, nothing sensed | Walks between rooms with a steady heading |
| Hunt | Hungry, prey sensed | Stalks, then bites. Prefers rats, crickets and young spiders, and takes an adult spider only when very hungry |
| Eat | Beside its kill | Feeds until full or the food is gone, without wrapping it |
| Defend | Bitten | Bites back if healthy, retreats when badly hurt |

Preying on young has to be designed in: in the trials, lizards hardly ever bit them.

**Starting values, to be tuned:** 19 HP, bite +4 for 1d8+2 and speed 30 ft, as the giant lizard. Its own
bounding box and color. One lizard at a time, and a dead one is replaced only after a long delay.

**Code it needs:**

1. Hunger for a non-spider. Hunger, feeding and energy are now restricted to `world.spiders`.
2. An eating action without silk. `feed` refuses anything unwrapped.
3. Dead spiders as food. Today they leave no meal. Whether spiders may eat them too is Jeff's choice.
4. A controller with the states above, limited to its senses.
5. A slow factory, separate from the rat and cricket ones.

**As built.** A cave monitor of 2 × 5 × 1.5 ft, dark green (#1F6B32), 19 HP. It rests where it is, not at a fixed place, and heals
slowly when not hungry. It judges animals by body size only. Dead spiders feed only the monitor, until Jeff decides otherwise.
In 24 v3 colonies 23 survived, the same as without it.

**Tests before use:** it stops hunting when full; chained lizards and past runs are unchanged; and
v3 colonies survive in most of 24 seeds, or the numbers are tuned until they do.

**Why it matters later.** "Attack it, avoid it or hide?" depends on its hunger, which the spider
cannot see directly but could infer from how it moves. That is a fair test of the world model.

## Design: a shadowbeast that hunts (built 2026-12-31, `shade.py`)

The first animal here that is more danger than dinner. **These are Claude's picks, made while Jeff was away. Any of them is easy to change.**

| Choice | Picked | Why, and the alternative |
|---|---|---|
| The courier | Stays as it is: it walks through, never fights and leaves a 2.5-meal carcass | The colony relies on that food. Making it fight back would change every earlier result |
| Hunger | None. It kills and does not eat | Its sheet says to attack, not to feed. The lizard already covers hunger |
| Targets | The weakest-looking animal nearby, from a hatched spider up to a grown one, and the lizard | From its sheet: "weaker party members first" |
| Attack | A claw, or a sweep that hits everything within 10 ft and slows it for a turn | From its sheet, with the same dice and saves |
| Retreat | After three attacks, a kill, losing half its health, or meeting three large animals. Then it rests 30 turns, 50 after a kill | From its sheet. The number of turns was tuned so most v3 colonies survive |
| Silence | Its steps cannot be felt through the ground | From its sheet: "movements are silent". So the spider can only see it |
| Shadow | Its purple sinks 85% into the rock's color until it strikes. Its shape and distance can still be seen | The caverns have no light levels, so real hiding is not possible |
| Death | It dissolves and leaves no food | From its sheet. The courier's carcass contradicts this, but is kept |
| Number | One at a time, replaced 40 turns after it dies | As for the lizard |

**Practice with it:** no gain, see the [results](experiments/djepa5a/README.md).

**In v3 colonies:** 31 of 36 survive it, against all 36 without it. The lizard cost nothing by the same measure.

## Design: smell (built 2026-12-31, `scent.py`)

Neither Driftmoor nor v3 says anything about smell. **These are Claude's picks, made while Jeff was away. Any of them is easy to change.**

| Choice | Picked | Why, and the alternative |
|---|---|---|
| How it travels | Through open air, around corners and through doorways, never through rock. No wind | Vibration already goes through rock, so this adds something different |
| How far | A dead rat or cricket is noticeable to about 30 ft, and larger bodies farther | Similar to sight, but it also works out of view |
| How long | A tenth fades every turn, so a walker leaves a trail about ten turns long | Long enough to follow, short enough to stay current |
| Kinds | Fur (rats), shell (crickets), scale (snakes and lizards), spider, meat (anything killed and not yet eaten) | Broad groups, not exact species. Fewer kinds would tell it less |
| Where | Eight feet, as for vibration. Each is compared with the average, so the spider can tell which side is stronger | Real spiders smell with hairs on their legs |
| Own smell | Left out | It would drown the rest |
| Shadowbeast | No smell alive, because it is made of shadow. The courier's carcass smells of meat | Its sheet says it is silent but does not mention smell |

The rule for keeping it is in `PROTOCOL_SCENT.md`. A cheap check beforehand suggests little to gain: a perfect guide to hidden food added no meals.

**Result:** not passed, so it stays switched off. See the [results](experiments/djepa5a/README.md).

## Design: looking ahead (started 2026-12-31)

**How much it could gain at most** (`foresee.py`, development rooms, `results/foresee/`). Before every decision the spider tried up to six
choices in the real simulator, four dice draws each, with the unchanged brain driving after the first one. It left its own choice only for a gain
that stood out from the dice. Two brains, 108 runs each way, 95% ranges over room and seed:

| Turns tried ahead | Alive | All food |
|---|---:|---:|
| None (today's brain) | 88.0% | 2.18 |
| 10 | 90.7% (+2.8 points, -3.7 to +8.3) | 2.23 (+0.05, -0.04 to +0.13) |
| 25 | 94.4% (+6.5 points, +1.9 to +11.1) | 2.29 (+0.11, +0.05 to +0.17) |

So looking ahead can help, but there is little room: today's brain already survives most runs. Nearly all of the 25-turn gain came from one of the two
brains. These numbers use the true cavern, hidden animals included, so a learned model should be expected to gain less. This is not the
unseen-room test.

A first quick try at learning which choice turns out better, from the memory alone, did not beat the brain's own choice. It could not see what lay in
the direction of each choice, so it does not settle the question. The design below can.

**Design picks, all Claude's, made while Jeff was away. Any of them is easy to change:**

- **What it predicts:** the next fused state (what the senses add up to), not the picture. The spider's own memory then carries it forward.
- **Actions:** the first choice is given, with its direction and what the eyes show there. Later turns are left to the spider's usual habits.
- **How far:** 25 turns, since 10 gained little even with the true cavern.
- **Costs:** the same as in practice from its own results: meals, less half for a whole body's health lost, less one for dying. What lies past the
  last turn comes from a learned estimate.
- **Choosing:** the brain suggests up to six choices. It keeps its own unless another is better by a margin fixed in development rooms.
- **The brain itself stays frozen,** so any difference comes from looking ahead.
- **Checks before the cavern test:** it must predict better than "nothing changes", and better than the same model given shuffled actions.
- **Limit:** the final score Jeff agreed on is surviving descendants. The visual spider doesn't mate or build webs yet, so for now the score is food and survival.
- **Open:** comparing with features from a pretrained V-JEPA is only a suggestion, and waits for Jeff.

**Result:** the forecasts pass, but choosing by them makes the spider worse, so looking ahead stays off. See the [results](experiments/djepa5a/README.md).

## Does body chemistry help? (tested 2026-12-30: the hurt trace does not)

Jeff agreed on 2026-12-30 to test this after the hunting lizard. The idea is the developer's, in Driftmoor's
`docs/neurotransmitters/SPIDER_AI_NEUROMODULATION_DESIGN.md`: four levels that rise with events and fade
over time. They are food drive (D), recent injury or danger (C), sudden change (N) and comfort (E), each computed from the
spider's own senses.

**Comments on that design**

1. **Too little danger.** It uses the v3 colony. In 70 logged runs of that colony's two earlier versions, all 19,454
   spider deaths were starvation. C and N respond to being hurt, so they would have little to do.
2. **No frozen-chemistry version.** It mainly asks whether multiplying the brain's signals by the levels beats adding
   them in. If both helped equally, its main test would still fail.
3. **It looks for a tiny effect.** It hopes for one more survivor per cavern, where the average is 93. By a rough
   estimate, 60 seeds can only measure that to within about 2 to 4 survivors either way.

**Test instead, in the visual brain, once rattlesnakes and the lizard are both in**

1. **Cheap check first.** Can recent attacks be read from the memory the brain already has? If they can, the levels may add nothing.
   *Done 2026-12-30: they cannot.* The memory reads an attack level at 0.19, below the 0.25 from current senses alone. The brain
   also plays the same when it cannot feel being hurt at all. So the levels would be new information, but a brain that only copies
   v3 has little reason to use them.
2. **Learning from results comes first,** without chemistry. A brain that only copies v3 would probably show no effect whatever the
   levels are worth. Then repeat the erased-bite and silenced-hurt checks. If it still ignores being hurt, find out why.

**Revised 2026-12-30** with the neurochemistry thread and the developer (last section of the design file). A recommendation, not yet confirmed by Jeff.

3. **One level, not four:** a fading "recently hurt" trace that jumps to 1 when hurt and halves every 6 turns.
4. **Three versions, trained equally:** the fading trace, current hurt only, and no level. The frozen version is dropped: every layer that
   reads the memory has its own bias, so a constant input adds nothing. Trace against current hurt shows whether *remembering* matters.
5. **Size.** The lizard test measured survival to about plus or minus 5 points with 12 room sets and three brains. Seeing a gain of 5
   points needs roughly 23 or more room sets and more than three training runs per version.
6. **Rule.** Pass if the survival gain is clearly above zero and food does not suffer. Drop the idea if the interval rules out a gain of 5 points. Anything else
   is inconclusive. Write the exact rule before training.

Most of the danger here is snakes, at about 2.4 bites per run after practice. In early checks the lizard bites about once every two runs.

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
- 2026-12-29: practice without lizards in 16 sets of rooms, with color, depth-only and blind
  brains. The rule for the Level 3 test was fixed first, in
  [PROTOCOL_COLOR.md](experiments/djepa5a/PROTOCOL_COLOR.md).
- 2026-12-29, **second correction:** an aiming bug sent repeat bites into the floor, so the results
  above understate the brain. Fixed, it ate 0.94 on Level 2 and 0.33 on Level 4, with 0.19 and 0.17
  from rats and crickets. See the README. The first practice run in the new rooms had the same bug and was restarted.
- **Reading the comparison:** v3 is told each prey's kind and position, so treat it as an upper
  reference. Judge the visual brain by its gain over the blind one and over its earlier versions.
- 2026-12-29, **Level 3 passed.** In rooms no brain had seen, the color brain ate 0.91 from rats and crickets,
  depth-only 0.56, blind 0 and v3 0.89. Both rules in PROTOCOL_COLOR.md are met. See the README for the limits.
- 2026-12-29, **vibration added and kept** (step 7, first sense). In twelve unseen sets of rooms the brain ate
  0.76 from rats and crickets, 0.56 with the same practice but no vibration, and v3 1.08. The gain is
  largest in big caverns. The Level 3 brains reach only 0.46 there, so their match with v3 was not general.
- 2026-12-29, **varied colors practised** (the requirement above). The first try missed its rule, keeping 30% of
  the catch with unfamiliar prey colors. The second, with far more color change, passed narrowly on new rooms: 55%
  kept (0.52 against 0.94), where the earlier brain caught almost nothing. Normal colors lost nothing. v3 is at 1.13.
- 2026-12-30, **rattlesnakes added**, in generated rooms only. After practice the brain hunted 0.92 among snakes (0.72 before,
  v3 1.23), and 50% were alive at the end (35% before, v3 77%). It lost nothing where there are no snakes.
- **Waiting for Jeff:** accept or change vibration through rock (60 ft).
- 2026-12-30, **hunting lizard added.** After practice the brain kills 0.41 a run, as many as v3 (0.39), where the same practice
  without lizards gives 0.24. Food hunted rose to 1.04 (0.94 for that control, v3 1.36). Nothing else got worse.
- 2026-12-30, **memory check done:** the brain does not keep track of recent attacks and hardly reacts to being hurt.
- 2026-12-30, **learning from its own results: passed.** In unseen rooms with snakes and the lizard, 84% alive against 63% before and 78% for
  v3; food hunted 1.47 against 1.17 and 1.44. Brains: `experiments/djepa5a/results/earn/earned-1..3.pt`.
- 2026-12-30, **hurt-trace test: drop the idea.** A fading "recently hurt" signal added 0.7 points of survival (−2.5 to +4.0) in 24 unseen sets of rooms.
  Forty more rounds of practice without it added about 5, to 89% alive against 81% for v3. Best brains: `experiments/djepa5a/results/trace/none-1..6.pt`.
- 2026-12-31, **shadowbeast built and tested: practice with it does not help.** In 24 unseen sets of rooms, 85.8% survive after practicing with it and 85.5% after the
  same practice without it (difference +0.3 points, −2.5 to +3.1). v3 is at 66.1%. The brains already move away from it, and bite back once hurt.
  Best brains: `experiments/djepa5a/results/shade/control-1..6.pt`.
- **For Jeff:** are the shadowbeast design picks above right? Is the lizard dangerous enough? It bites the spider less than once every two runs.
- 2026-12-31, **smell built and tested: not passed, so it stays off.** In 24 unseen sets of rooms, 90.9% survive with it and 90.2% with the same practice without it
  (+0.7 points, 98.75% −2.5 to +3.7). With colors never seen before, 81.3% against 78.3% (+3.0, −1.3 to +7.6): a small gain is possible there, but not shown.
  Best brains: `experiments/djepa5a/results/scent/control-1..6.pt`.
- 2026-12-31, **looking ahead, first check:** with the true cavern as its world model, looking 25 turns ahead takes survival from 88.0% to 94.4% in development
  rooms (+6.5 points, +1.9 to +11.1). Ten turns ahead shows no clear gain. The learned model (step 8) comes next. Level 1 is still the only authored map unseen.
- 2026-12-31, **world model built: it predicts well, but choosing by it does harm.** Its error is about half that of "nothing changes". In development rooms the best margin still
  lowers survival from 90.5% to 81.9%, so by the rule it was not taken to the unseen rooms. It stays off. See the README.
- **Next, suggested:** one more try at the weak half. Teach the costs from choices tried side by side in the simulator, from the same moment, which recorded play never shows.
- **Later:** other creatures, once Jeff has chosen from [this list](experiments/djepa5a/CREATURES.md).
