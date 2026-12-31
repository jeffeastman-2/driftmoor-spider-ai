# dJEPA-5A: a spider that hunts by sight

The first visual brain. It gets the 2° retina, its internal senses and a memory. It
never receives creature positions, names or tags. The plan is in
[VISUAL_BRAIN.md](../../VISUAL_BRAIN.md) and the test rules, fixed beforehand, in
[PROTOCOL.md](PROTOCOL.md).

## Latest result: the world model predicts well, but choosing by it makes the spider worse

A learned world model that looks 25 turns ahead ([model](ahead.py), [rule](PROTOCOL_AHEAD.md), [forecast errors and development runs](results/ahead)). One for each of the
six best brains, which stay frozen.

**Step 1, does it predict? Passed for all six.** Average error in the predicted memory state, in rooms kept out of training (lower is better):

| Turns ahead | 1 | 5 | 10 | 25 |
|---|---:|---:|---:|---:|
| World model | 0.21 | 0.54 | 0.70 | 0.81 |
| Trained on shuffled choices | 0.26 | 0.56 | 0.70 | 0.82 |
| "Nothing changes" | 0.47 | 1.20 | 1.37 | 1.57 |

Knowing the choice helps for the first few turns. By 10 turns it makes almost no difference to the forecast.

**Step 2, is it worth testing? No.** Development rooms, 432 episodes per version. Differences are from the same brains without looking ahead, with 95% ranges over room and seed:

| Leaves the brain's choice for a gain above | Alive | All food | Choices changed per run |
|---|---:|---:|---:|
| Never (today's brain) | 90.5% | 2.25 | 0 |
| 0.1 meals | 81.9% (−8.6 points, −13.9 to −3.5) | 2.07 | 13 |
| 0.05 meals | 78.5% (−12.0, −18.7 to −6.0) | 1.98 | 32 |
| 0.02 meals | 71.3% (−19.2, −28.5 to −10.9) | 1.83 | 72 |
| 0 | 53.9% (−36.6, −45.8 to −27.8) | 1.48 | 118 |

Every margin does harm, so by the rule the work stops here and the unseen rooms (g161–g172, w161–w172) were not used.

**Likely reason** (not tested): the simulator says the real difference between two sensible choices is small, usually about 0.03 meals, and the forecast of what a choice is worth is much
rougher than that. Picking the best-looking forecast then mostly picks its mistakes. The recorded play also never shows two choices tried from the same moment. This says nothing
against a better-trained one: with the true cavern as its model, looking ahead took survival from 88.0% to 94.4% ([check](results/foresee)).

## Earlier result: smell did not pass, though it may help a little when colors are unfamiliar

A sense of smell ([sense](scent.py), [rule](PROTOCOL_SCENT.md), [full output](results/scent/report.txt)). Six pairs of training runs, 60 rounds, with smell or with the
same network and every smell reading zero. One test in 24 unseen sets of rooms, 720 episodes per brain and condition, with snakes, the lizard and the shadowbeast.

| | Alive, normal colors | All food | Alive, new colors | All food |
|---|---:|---:|---:|---:|
| With smell | 90.9% | 2.23 | 81.3% | 2.03 |
| **Same practice without it** | **90.2%** | 2.22 | **78.3%** | 1.97 |
| Smell brains with the nose switched off | 89.9% | 2.20 | 77.2% | 1.94 |
| The brains they started from | 87.7% | 2.14 | 73.7% | 1.85 |
| v3 (told what each animal is, so colors do not matter) | 67.8% | 1.65 | 67.8% | 1.65 |

**By the rule: not passed.** Smell minus control, with the 98.75% intervals the rule asks for:

| | Survival, points | All food, meals |
|---|---:|---:|
| Normal colors | +0.7 (−2.5 to +3.7) | +0.01 (−0.05 to +0.07) |
| New colors | +3.0 (−1.3 to +7.6) | +0.05 (−0.04 to +0.15) |

None is clear of zero, so the first condition fails. The second holds: smell does no harm. Even the ordinary 95% interval for survival in new colors just includes
zero (−0.3 to +6.5). Five of those six pairs favor smell, one by 8.5 points and the rest by 1.5 to 4.4, so a small gain there is possible but not shown.

**The brains do use it.** Switching the nose off costs them 4.1 points of survival in new colors (95% +1.3 to +6.8) and 0.08 meals. That shows they lean on it, not that they are
better for having it: the control, which never had a nose, does about as well as they do without theirs.

**More practice helped again** (not part of the rule): the control gained 2.5 points over its start (+0.5 to +4.8) in normal colors and 4.5 (+2.0 to +7.2) in new ones.

**Limits.** One design of the sense, lit caverns, and most food in sight. It says nothing about the dark. Best brains now: `results/scent/control-1..6.pt`.
The smell brains are kept beside them, so a second look would not need new training. A rerun of 72 episodes from the saved brains matched exactly
(the brains with the nose off are the smell brains with `nose` set to `off`).

## Earlier result: practice with the shadowbeast does not help, but the brain already copes better than v3

A shadowbeast that hunts ([animal](shade.py), [rule](PROTOCOL_SHADE.md), [full output](results/shade/report.txt)). Six pairs of training runs, 40 rounds,
with it in every other cavern or without it. One test in 24 unseen sets of rooms, 720 episodes per brain.

| With snakes, the lizard and the shadowbeast | Alive at turn 200 | Food hunted | All food | Hits from it | Killed |
|---|---:|---:|---:|---:|---:|
| Practiced with it | 85.8% | 1.51 | 2.12 | 2.19 | 0.02 |
| **Same practice without it** | **85.5%** | 1.49 | 2.10 | 2.16 | 0.03 |
| The brains they started from | 81.7% | 1.47 | 2.03 | 2.12 | 0.02 |
| Coach | 63.6% | 1.22 | 1.63 | 1.75 | 0.30 |
| v3 | 66.1% | 1.24 | 1.64 | 1.49 | 0.54 |

| The same, without the shadowbeast | Alive at turn 200 | Food hunted | All food |
|---|---:|---:|---:|
| Practiced with it | 91.6% | 1.56 | 2.20 |
| **Same practice without it** | **91.5%** | 1.56 | 2.19 |
| The brains they started from | 88.1% | 1.52 | 2.11 |
| Coach | 75.7% | 1.42 | 1.84 |
| v3 | 74.9% | 1.36 | 1.74 |

**By the rule: not passed.** Practiced against control: +0.3 points of survival with it (95% −2.5 to +3.1), so the first condition fails. The other two hold:
food hunted +0.02 (−0.04 to +0.09), and survival without it +0.2 points (−1.7 to +2.1). Practice with it costs nothing and gains nothing.

**What they do about it** ([development rooms](results/shade/near.txt), [script](near_shade.py), not part of the rule). Both kinds act alike. Close to it but not lately hurt, they move
away on 34% of turns and bite at it on 4%. Just after it hurts them, they bite at it on about 36% and move away on 8%. So they already avoid it, then fight back.
v3 bites at it far more, 23% and 60%, and dies more.

**Against v3** (not part of the rule), the practiced brains survive 19.7 points more often with it (+15.8 to +23.5), though it hits them more. v3 has not been retrained
here, and it does not get to learn from its own results.

**More practice helped again** (not part of the rule): the control gained 3.7 points over its start (+0.7 to +6.9) with the shadowbeast it had never met,
and 3.4 (+0.6 to +6.0) without.

**Limits.** One design of the animal, one amount of practice, one reward. A gain under about 3 points would go unseen. Killing it earns no food, so the reward gives
little reason to fight it. Best brains then: `results/shade/control-1..6.pt`. The six practiced brains are not in the repo because of their size; `earn.py --shade` remakes them.
A rerun of 72 episodes from the saved brains matched exactly.

## Earlier result: remembering being hurt does not help, but more practice does

The body-chemistry test, in its simplest form ([rule](PROTOCOL_TRACE.md), [full output](results/trace/report.txt)). A fading "recently hurt" signal,
a signal only on the turn it is hurt, and no signal. Six training runs of each, 40 rounds, from the brains below. One test in 24
unseen sets of rooms, 360 episodes per brain.

| With snakes and the lizard | Alive at turn 200 | Food hunted | All food | Bites a run |
|---|---:|---:|---:|---:|
| Fading trace | 90.1% | 1.56 | 2.14 | 2.08 |
| Current hurt only | 89.7% | 1.56 | 2.14 | 2.11 |
| **No signal** | **89.4%** | 1.54 | 2.13 | 2.14 |
| The brains they started from | 84.6% | 1.51 | 2.02 | 2.51 |
| v3 | 80.6% | 1.44 | 1.85 | 1.94 |

**By the rule: drop the idea.** Trace against none: +0.7 points of survival (95% −2.5 to +4.0). It does not clear zero, and a gain of 5
points is out of range. Trace against current hurt: +0.4 (−2.5 to +3.3), so nothing suggests that remembering matters. Without enemies there is no
difference either.

The brains did learn to use the signal a little: it nudges them away from wrapping and feeding. It just did not pay. Of the 229 deaths
with no signal, 62 (27%) came without a single bite, so at most about 8 of the 11 points of deaths were within its reach.

**More practice helped.** This was not part of the rule ([numbers](results/trace/more-practice.txt)). Forty more rounds with no signal raised survival by
4.8 points (+1.2 to +8.5) with enemies and 6.2 (+1.9 to +10.7) without, in all six runs. Against v3 that is 8.8 points
more survival (+4.8 to +12.6) with enemies and 10.1 (+5.0 to +15.7) without. Food hunted is not clearly above v3's. v3 has not been retrained in these
rooms, so this says the visual brain now does better here, not that seeing beats being told.

**Limits.** This covers one signal, one way of training, these enemies, and brains that were already good. It does not test the other three levels. Best
brains now: `results/trace/none-1..6.pt`. The 12 brains with a signal are not in the repo because of their size; `earn.py --level` remakes them.

## Earlier result: learning from its own results closed the gap to v3

The brain now learns from what happens to it: food, injury and death ([method](earn.py), [rule](PROTOCOL_EARN.md)). 60 rounds of 192
episodes for each of three brains, about an hour in all. Then one test in twelve unseen sets of rooms, 360 episodes per brain.

| With snakes and the lizard | Food hunted | All food | Alive at turn 200 | Snake bites | Lizard bites |
|---|---:|---:|---:|---:|---:|
| **Learned from its own results** | **1.47** | **1.99** | **84%** | 1.89 | 0.56 |
| Before (copied v3) | 1.17 | 1.58 | 63% | 2.11 | 0.38 |
| Coach: v3 with the brain's senses | 1.43 | 1.85 | 76% | 1.91 | 0.53 |
| v3 | 1.44 | 1.83 | 78% | 1.48 | 0.42 |

| Without snakes or lizard | Food hunted | All food | Alive at turn 200 |
|---|---:|---:|---:|
| **Learned from its own results** | **1.08** | **1.84** | **81%** |
| Before | 0.88 | 1.50 | 65% |
| Coach | 1.23 | 1.82 | 81% |
| v3 | 1.14 | 1.75 | 80% |

**All three conditions passed.** Against before: survival +21 points (95% +15 to +26), food hunted +0.30 (+0.22 to +0.39), and without
enemies food hunted +0.21 (+0.14 to +0.28; allowed −0.10). With enemies, survival rose 19 to 24 points in every brain. Nine rerun episodes from
the saved files were identical.

**Against v3.** With enemies, survival is 6 points higher (+0.5 to +12) and food hunted is level (+0.02, −0.12 to +0.17). Read this as
"level with v3, perhaps a little better", not a win: it was not one of the conditions, the interval only just clears zero, and v3 never
practiced with snakes or this lizard. Without enemies it hunts less than the coach (−0.15, −0.27 to −0.04).

**How.** It bites empty air less (1.9 times a run, from 4.3), moves more and kills more of everything. It attacks nestmates no more than
before (0.03 bites a run). It takes more lizard bites, partly because it hunts lizards more and lives longer.

**Does it notice being hurt now?** Slightly. Without the feeling of being hurt it is bitten more (+0.24 a run, +0.06 to +0.44) and
survives a little less (−3 points, −6 to −0). Its memory still does not track attacks (0.24, against 0.30 from its
current senses), so the hurt trace would still tell it something new. These checks used development rooms.

**Limits.** Three training runs, and the intervals leave out variation between them. "Before" had less play in total, though three
earlier tests found more copying practice adds nothing. Training was still improving slowly at the end.

## Memory check: the brain does not keep track of recent attacks

The cheap check before the body-chemistry test ([rule](PROTOCOL_MEMORY.md), [full output](results/memory/report.txt)). 216
episodes in development rooms, 36,345 turns, 569 of them with a bite. How well a simple linear readout can tell
a fading "was I attacked lately" level, on rooms it was not fitted on (1 is perfect, 0 is no better than a constant):

| Read from | Attack level | "Recent danger" as the developer defines it |
|---|---:|---:|
| Current senses, which include health | 0.25 | 0.80 |
| **The brain's memory** | **0.19** (95% 0.16 to 0.22) | **0.21** |
| Memory of an untrained brain | 0.25 | 0.69 |

By the rule the answer is **no**: it is below 0.2 and worse than the senses alone. Training has made the memory drop
information that even an untrained one passes along.

**It hardly uses being hurt either.** Erasing the feeling of one bite changes 10% of actions that same turn, 3 to 5% for the next
three, and about 1% or less after that. With the hurt sense silenced for whole runs, or health hidden as well, food, bites
and survival do not measurably change: 1.19 meals, 2.87 bites and 63% alive normally, 1.20, 2.85 and 64% with both silenced.

**What it means.** The levels would tell the brain something new. But it already ignores the injuries it can feel, probably because
it learns by copying v3, and copying rewards only what v3 reacts to. If the chemistry test is trained the same way, the likely result is
no effect, whatever the levels are worth. It is a fairer test if the brain learns from its own results: food, injury and
survival.

**Limits.** A linear readout can miss what is stored in a tangled way. The rooms are development rooms, not unseen ones.

```sh
"$PY" -m experiments.djepa5a.memory_check OUT monitor-1=experiments/djepa5a/results/monitor/monitor-1.pt   # and 2, 3
```

## Earlier result: it learned to hunt the lizard that hunts

The cave monitor ([monitor.py](monitor.py)) roams, hunts when hungry, rests when full and runs when badly hurt. The brains
practised ten rounds with it, and a control had the same practice without it. Twelve unused sets of rooms, 360
episodes per brain and condition, run once under [this rule](PROTOCOL_MONITOR.md). Per episode, with the
lizard and three snakes about, three brains each:

| Driver | Lizards killed | Food hunted: lizard, snakes, rats, crickets | Bites from lizard | Alive at turn 200 |
|---|---:|---:|---:|---:|
| **Practised with the lizard (`monitor`)** | **0.41** | **1.04** | **0.42** | **61%** |
| Same practice, no lizard (`plain`) | 0.24 | 0.94 | 0.36 | 59% |
| Before (`snake`) | 0.20 | 0.92 | 0.34 | 57% |
| Coach: v3 with sight and vibration only | 0.41 | 1.34 | 0.42 | 80% |
| v3, told what and where prey is | 0.39 | 1.36 | 0.44 | 82% |

All three conditions are met:

1. With the lizard, food hunted, `monitor` minus `plain`: +0.10 (95% +0.04 to +0.16).
2. With the lizard, alive, `monitor` minus `snake`: +0.05 (−0.00 to +0.09), above the −0.05 allowed.
3. Without the lizard, food hunted, `monitor` minus `snake`: +0.01 (−0.04 to +0.08), above the −0.10 allowed.

**Reading it**

- It now kills as many lizards as v3 and the coach do. The control shows this comes from meeting the lizard, not from more practice.
- The lizard is more meal than threat. It bites the spider less than once every two runs, and is worth three rats. It
  takes a grown spider only when very hungry, as designed. A fiercer one is a matter of the numbers at the top of `monitor.py`.
- The gap to the coach has not closed: 0.30 less food and 19 points less survival, with the same senses. Rats, crickets and snakes make
  up all of it. Ten more rounds of ordinary practice again changed nothing (`plain` minus `snake` is +0.02), as in
  two earlier tests. More of the same practice will not close it.

**Limits.** The rooms come from the generator that made most practice rooms. The lizard's behavior is written here. The
monitor's sheet has to be in Driftmoor (`scenario/creatures/miscellaneous/cave_monitor/`). Rooms g81–g86 and w81–w86 with seeds
96101–96110 are used up. Rerunning nine test episodes gave identical results.

To score again: `python experiments/djepa5a/score_monitor.py experiments/djepa5a/results/monitor/trials`. The brains are
`results/monitor/monitor-1..3.pt`. To train: `record OUT --rooms --wide --snakes --monitor --paint mostly-new`, then `practise`
from `results/snakes/snake-N.pt` with `--rooms --wide --snakes --monitor --paint mostly-new --rounds 10 --steps 600 --caverns 192
--first-seed 190000 --seed N`.

## Rattlesnakes: it learned to hunt them

Rattlesnakes ([snakes.py](snakes.py)) are the first new animal: small prey that lies coiled, warns, then bites with
venom. Ten rounds of practice among them, then twelve unused sets of rooms, 360 episodes per brain and condition, run
once under [this rule](PROTOCOL_SNAKES.md). Per episode with three snakes about, three brains each:

| Driver | Food hunted: snakes, rats, crickets | Snakes killed | Bites taken | Alive at turn 200 |
|---|---:|---:|---:|---:|
| **After snake practice (`snake`)** | **0.92** | **1.47** | **2.4** | **50%** |
| Before it (`again`) | 0.72 | 0.75 | 3.9 | 35% |
| Coach: v3 with sight and vibration only | 1.36 | 2.33 | 2.1 | 77% |
| v3, told what and where prey is | 1.23 | 2.10 | 2.0 | 77% |

All three conditions are met:

1. Food hunted among snakes: +0.20 (95% +0.12 to +0.29).
2. Alive at turn 200 among snakes: +0.15 (+0.09 to +0.22).
3. Without snakes, rats and crickets: +0.02 (−0.03 to +0.08), 0.85 against 0.83. Nothing lost.

With unfamiliar colors on every animal and the rock, it still gained: 0.57 hunted against 0.33, and 35% alive against 17%.

**Reading it.** Before any practice the brain already killed some snakes, so what it knew of small prey carried over
in part. It is still well behind the coach, which has the same senses: 0.43 less food (0.33 to 0.51) and 27 points
less survival. So the shortfall is in what the brain has learned, not in what it can sense. Without snakes, 63% are alive
at the end, against 81% for v3.

**Limits**

- The rooms are new, but come from the generator that made most practice rooms.
- `again` had less practice in total. Earlier tests found that more ordinary practice adds nothing, but it was not repeated here.
- The snake's temper is written here, following its sheet. The spider cannot hear the rattle.
- Rooms g71–g76 and w71–w76 with seeds 96001–96010 are used up.

Rerunning nine test episodes gave identical results. To score again:
`python experiments/djepa5a/score_snakes.py experiments/djepa5a/results/snakes/trials`. The brains are
`results/snakes/snake-1..3.pt`. To train: `record OUT --rooms --wide --snakes --paint mostly-new`, then `practise` from
`results/palette2/again-N.pt` with `--rooms --wide --snakes --paint mostly-new --rounds 10 --steps 600 --caverns 192
--first-seed 170000 --seed N`.

## Varied colors, second try: it can hunt prey in colors it has never seen

The first try, below, missed the rule. In the second only one practice run in five had normal colors
([rule](PROTOCOL_PALETTE.md)). Twelve more unused sets of rooms, 360 episodes per brain and color set, run once.
Rats and crickets eaten per episode, three brains each:

| Brain | Normal colors | Prey in unfamiliar blues | Everything recolored |
|---|---:|---:|---:|
| **More varied practice (`again`)** | **0.94** | **0.52** | **0.36** |
| Before it (`feel`) | 0.89 | 0.01 | 0.00 |
| v3, which does not see color | 1.13 | | |

All three conditions are met:

1. With unfamiliar prey, the gain is +0.51 (95% +0.44 to +0.58).
2. It keeps 55% of its normal catch (51% to 59%). The rule asked for half, so this is a narrow pass.
3. With normal colors nothing is lost: +0.06 (+0.01 to +0.10).

**Version choice.** Starting fresh, with all senses learned together, was worse in the development rooms: 0.80 normal
and 0.17 unfamiliar, against 0.86 and 0.54. It was not tested further.

**Limits**

- This was the second attempt at the rule, on new rooms and seeds.
- One brain of the three is weaker: 0.53, 0.39 and 0.63 with unfamiliar prey.
- In development rooms (36 runs per color) strong prey colors gave 0.47 to 0.87. Pale green gave 0.41 and pale
  blue 0.20, so dull colors close to rock are still hard.
- Only colors changed. Shapes and sizes were the same, so this does not show it can handle a new animal.
- Rooms g51–g56, w51–w56 (seeds 87801–87810) and g61–g66, w61–w66 (seeds 87901–87910) are used up.

Rerunning nine test episodes gave identical results. To score again:
`python experiments/djepa5a/score_palette.py experiments/djepa5a/results/palette2/trials again feel`.
The brains are `results/palette2/again-1..3.pt`. To train: `record OUT --rooms --wide --paint mostly-new`, then `practise`
from `results/tremor/feel-N.pt` with `--rooms --wide --paint mostly-new --rounds 10 --steps 600 --caverns 192
--first-seed 150000 --seed N`.

## Varied colors, first try: rule not met

Ten more rounds of practice in which a third of runs shifted every color and a third replaced them
([rule](PROTOCOL_PALETTE.md)). Twelve new sets of rooms, 360 episodes per brain and color set, run once.
Rats and crickets eaten per episode, three brains each:

| Brain | Normal colors | Prey in unfamiliar blues | Everything recolored |
|---|---:|---:|---:|
| **Practised with varied colors** | **0.87** | **0.26** | **0.19** |
| Same practice, normal colors | 0.88 | 0.01 | 0.00 |
| Before this practice | 0.89 | 0.01 | 0.00 |
| v3, which does not see color | 1.15 | | |

1. **Met.** With unfamiliar prey, varied minus plain is +0.25 (95% +0.21 to +0.30).
2. **Not met.** It keeps 30% of its normal catch. The rule asked for half.
3. **Met.** With normal colors it loses nothing measurable: −0.02 (−0.05 to +0.02).

**Why.** In development rooms I gave prey one color at a time (36 runs each, everything else normal). It caught
0.7 to 0.9 with red, orange, yellow and pink prey, 0.4 with yellow-green, and only 0.1 to 0.3 with green, blue or
violet. Greens and violets were in practice, so the held-back blues are not the whole story. It has
learned that warm means prey, and hardly uses shape.

Ten more rounds with normal colors also added nothing (0.88 against 0.89), so plain practice has levelled off.

## Vibration: feeling footsteps helps, most of all in large caverns

Each of the three color brains got eight feet ([tremor.py](tremor.py)) and ten more rounds of practice. The same
brains had the same extra practice with feet that report nothing. Test: twelve generated sets of
rooms never used before, 360 episodes per brain, run once under [this rule](PROTOCOL_TREMOR.md).
Rats and crickets eaten per episode:

| Driver | All rooms | Small rooms | Large caverns | Alive at turn 200 |
|---|---:|---:|---:|---:|
| **Color and vibration** | **0.76** | **0.92** | **0.60** | **56%** |
| Color, same extra practice, no vibration | 0.56 | 0.75 | 0.36 | 48% |
| Color, as tested on Level 3 | 0.46 | 0.63 | 0.29 | 45% |
| Blind, with vibration | 0.00 | 0.00 | 0.00 | 1% |
| Sight-limited v3 | 0.67 | 0.99 | 0.36 | 55% |
| v3 told also the rough place of prey it can feel | 1.04 | 1.27 | 0.80 | 74% |
| v3, told what and where prey is | 1.08 | 1.26 | 0.90 | 76% |

- **The rule is passed, so vibration stays.** It adds +0.21 over the same practice without it (95% +0.16 to
  +0.25) and +0.31 over the Level 3 brains (+0.23 to +0.37). Both are up in all twelve sets of rooms.
- **It is still behind v3** by 0.32 (0.24 to 0.39), in every set of rooms.
- **The Level 3 match with v3 does not hold here.** The same color brains reach 0.46 against v3's 1.08. Level 3 was a
  favourable place for them.

**Checks.** The feet carry no names, positions or distances. In large development caverns (90 runs per
condition) the vibration brains caught 0.70. With feet silenced they caught 0.35, with the felt direction turned
around 0.07, and with colors turned gray nothing. Rerunning 27 test episodes gave identical results.

**Limits**

- The rooms are new but come from the generator that made most practice rooms.
- Sensing through rock to 60 ft, and telling spiders from other animals by gait, are modelling choices.
- The coach also differed: with vibration it could advise on prey the feet can feel. So the gain is for the sense and
  its lessons together. The silenced-feet check shows the brain does use the sense.
- A blind spider with feet learned nothing. Footsteps say where to look, not when to bite.
- Rooms g41–g46 and w41–w46 with seeds 87701–87710 are used up.

To repeat the test, with `W` a work folder, `R=experiments/djepa5a/results` and each `ROOM` in g41–g46 and w41–w46:

```sh
"$PY" -m experiments.djepa5a.live $W/$ROOM v3 coach=coach feeling=feeling-coach \
  feel-1=$R/tremor/feel-1.pt mute-1=$R/tremor/mute-1.pt color-1=$R/level3/color-1.pt \
  touch-1=$R/tremor/touch-1.pt --level $ROOM --moving --first-seed 87701 --seeds 10   # and 2, 3
"$PY" experiments/djepa5a/score_tremor.py $R/tremor/trials
```

Training: `record OUT --rooms --wide`, then `brain.add_touch` on a color brain, then `practise` with
`--rooms --wide --trained --rounds 10 --caverns 192 --first-seed 110000 --seed N`.

## Level 3: it catches rats and crickets in rooms it has never seen

Level 3, 60 episodes (seeds 87601–87620, layouts A, B and C), 200 turns, run once under
[this rule](PROTOCOL_COLOR.md). Color and depth-only are averages of three separately trained
brains. One spider is swapped and the rest stay v3. Means per episode:

| Driver | Rats and crickets eaten | All food | Caught any | Alive at turn 200 |
|---|---:|---:|---:|---:|
| v3, told what and where prey is | 0.89 | 1.70 | 80% | 68% |
| Sight-limited v3 | 1.09 | 1.99 | 88% | 85% |
| **Color brain** | **0.91** | **1.71** | **72%** | **75%** |
| Depth-only brain | 0.56 | 1.07 | 61% | 43% |
| Blind control | 0.00 | 0.02 | 0% | 2% |

- **Pass 1, it hunts by sight.** Color minus blind is +0.91 (95% +0.67 to +1.13), and it catches 83% as
  much as sight-limited v3. The rule asked for 25%.
- **Pass 2, color helps.** Color minus depth-only is +0.35 (+0.16 to +0.54). All three color brains
  (0.96, 0.78, 0.98) beat all three depth-only brains (0.59, 0.48, 0.60).
- **Against v3** the difference is +0.02 (−0.18 to +0.22): no measurable gap. This is not a claim that vision
  beats v3. v3 also mates and spins webs, and was never trained in this body.
- Most of the other food is shadowbeast carcass.

**Checks.** The brain gets no positions, names or tags. Rerunning 36 episodes gave identical results.
In spare rooms (60 runs per condition, two color brains) it caught 0.66 normally and nothing
when its colors were turned gray, when they were swapped, or when its view was turned to the wrong side.

**What this does not show**

- **It relies on these exact colors.** A creature with a new color may be ignored or mistaken. Each species
  having its own color makes telling them apart easy.
- **What made the difference is not separated.** Compared with the first brain, the aiming fix, the mouth,
  the coach's step back, the smaller cricket, 16 sets of rooms and more practice all changed.
- **Aim assist.** A bite, wrap or feed goes to the nearest visible creature within 15° of the chosen
  direction. Every trained brain has it.
- **Practice had stopped helping color** by about round five. Depth-only was still improving, so
  more practice might narrow the color advantage.
- Level 3 was changed for the test: Chainworks levelled, automatic walls and story webbing removed.
  Seeds 87601–87620 are used up, and Level 3 is no longer unseen.

To repeat it, with `W` a work folder and `R=experiments/djepa5a/results/level3`:

```sh
"$PY" -m experiments.djepa5a.record $W/corpus --rooms --workers 16
"$PY" -m experiments.djepa5a.learn $W/corpus $W/brains color --seed 1        # and depth, dark, seeds 2 and 3
"$PY" -m experiments.djepa5a.practise $W/corpus $W/brains/color-1.pt $W/color-1 \
  --rooms --rounds 10 --caverns 192 --seed 1
"$PY" -m experiments.djepa5a.live $W/level3 v3 coach=coach color-1=$R/color-1.pt color-2=$R/color-2.pt \
  color-3=$R/color-3.pt depth-1=$R/depth-1.pt depth-2=$R/depth-2.pt depth-3=$R/depth-3.pt \
  dark-1=$R/dark-1.pt --level 3 --moving --first-seed 87601 --seeds 20
"$PY" experiments/djepa5a/score.py $W/level3/trials.csv
```

## Correction, 2026-12-29: the brain was held back by an aiming bug

After a bite the body stays tipped forward. The code that turns the brain's chosen direction into
a target then took the nearest surface, which was the floor. The spider aimed at the prey and bit
the ground, often until it starved. Bites now go to the nearest thing standing on the floor.
The same brains, without new training, on the same episodes:

| Food per episode | As first reported | Aim fixed | Blind, aim fixed |
|---|---:|---:|---:|
| Level 2, all | 0.73 | 0.94 | 0.15 |
| Level 2, rats and crickets | 0.05 | 0.19 | 0.00 |
| Level 4, all | 0.18 | 0.33 | 0.04 |
| Level 4, rats and crickets | 0.03 | 0.17 | 0.00 |

With the fix, visual minus blind is +0.79 on Level 2 (95% +0.38 to +1.17) and +0.30 on Level 4
(+0.14 to +0.48). For rats and crickets it is +0.19 (+0.12 to +0.27) and +0.17 (+0.09 to +0.26).
These are reruns of used episodes, so they correct the record rather than count as a new test.
Data: `trials-aim-fixed.csv` and `level4-aim-fixed.csv`. The sections below are as first written.
To repeat their numbers, check out commit 22165ac.

## Milestone result as first reported: rule passed, but mostly on chained lizards

The visual brain ate more than the blind control, which was the rule fixed beforehand.
A later check of what it ate changes the meaning. **82% of its food came from Level 2's
three giant lizards, which are chained within 5 ft.** Rats and crickets gave it 0.05 of its 0.73.
It has learned to find and eat large, nearly still animals by sight. It has not learned
to catch small moving prey.

60 episodes (seeds 87401–87420, layouts A, B and C), 200 turns, one trained brain per
arm. One spider is swapped and every other spider stays v3. Means per episode:

| Driver | Food eaten | Episodes in which it ate | Bites on prey | Kills | Alive at turn 200 |
|---|---:|---:|---:|---:|---:|
| v3 | 2.06 | 60 of 60 | 5.27 | 4.00 | 93% |
| v3, told only about creatures its retina can see | 1.79 | 59 of 60 | 4.63 | 2.87 | 82% |
| **Visual brain** | **0.73** | **35 of 60** | **2.05** | **0.85** | **33%** |
| Blind control | 0.09 | 4 of 60 | 0.57 | 0.13 | 3% |

Visual minus blind food: **+0.64** (95% interval +0.35 to +0.95, resampling seeds). The
rule was that this interval stays above zero. Bites (+1.48, +0.27 to +2.65), kills and
survival point the same way.

Food by source, from an identical rerun of the same episodes:

| Driver | Rats and crickets | Chained lizards | Other |
|---|---:|---:|---:|
| v3 | 1.29 | 0.59 | 0.18 |
| Sight-limited v3 | 0.72 | 0.91 | 0.16 |
| Visual brain | 0.05 | 0.60 | 0.08 |
| Blind control | 0.00 | 0.09 | 0.00 |

For rats and crickets alone, visual minus blind is +0.05 (95% +0.02 to +0.09). That
breakdown was not planned beforehand. Most visual spiders die within 200 turns, and
they bite at nothing about 17 times an episode.

## Unseen rooms: Level 4

Same brains, no further training, 60 episodes under [this rule](PROTOCOL_LEVEL4.md):

| Driver | Food eaten | Rats and crickets | Episodes in which it ate | Alive at turn 200 |
|---|---:|---:|---:|---:|
| v3 | 1.95 | 1.60 | 60 of 60 | 98% |
| Sight-limited v3 | 1.98 | 1.63 | 60 of 60 | 92% |
| **Visual brain** | **0.18** | **0.03** | **13 of 60** | **5%** |
| Blind control | 0.04 | 0.00 | 2 of 60 | 3% |

Visual minus blind: +0.14 (95% +0.01 to +0.32). **The rule is met only barely, and the
skill mostly did not carry over.** It ate 9% as much as v3, against 35% on Level 2, and
survived no better than the blind control. In 24 separate development runs it spent
turns trying to wrap and feed on the living goblin, which was not a frequent target on
Level 2, and biting at prey it could not reach.

**What limited sight costs.** Sight-limited v3 is told only about creatures with a ray on
them, inside 30 ft. Compared with full v3 it lost 0.27 food on Level 2, about a fifth of
the visual brain's gap, and nothing measurable on Level 4 (+0.03, 95% −0.12 to +0.16).
So range is a small part of the gap. The rest is recognising, aiming at and
chasing prey from raw distances, plus what training has not yet taught.

## Limits

- **Two maps.** Level 2 is the training map. Level 4 is the only unseen one, and it is
  smaller with the same number of prey.
- **One training run per arm.** The interval covers episodes, not training luck.
- **Unequal jobs.** v3 also mates and spins webs. The visual spider does neither.
- **Flat floor assumed** by two of its six visual inputs. See the plan, step 6b onward.
- Practice stopped improving steadily after round nine, so more of the same is unlikely
  to close the gap to v3.

## Reproduce

Set up the shell as in `VISUAL_BRAIN.md`, then from the repo root, with `W` a work folder:

```sh
"$PY" -m experiments.djepa5a.record $W/corpus
for arm in history blind; do
  "$PY" -m experiments.djepa5a.learn $W/corpus $W/brains $arm --seed 1
  "$PY" -m experiments.djepa5a.practise $W/corpus $W/brains/$arm-1.pt $W/first-$arm
  "$PY" -m experiments.djepa5a.practise $W/corpus $W/first-$arm/round6.pt $W/last-$arm \
    --resume $W/first-$arm --rounds 6 --steps 700 --caverns 240 --workers 12
done
R=experiments/djepa5a/results
"$PY" -m experiments.djepa5a.live $W/milestone v3 coach=coach visual=$R/visual.pt \
  blind=$R/blind.pt --first-seed 87401 --seeds 20
"$PY" -m experiments.djepa5a.live $W/level4 v3 coach=coach visual=$R/visual.pt \
  blind=$R/blind.pt --level 4 --first-seed 87501 --seeds 20
```

`results/` holds both brains, their practice scores and every test episode. Seeds
87401–87420 and 87501–87520 are now used. Pick new ones for the next claim.
