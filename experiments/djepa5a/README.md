# dJEPA-5A: a spider that hunts by sight

The first visual brain. It gets the 2° retina, its internal senses and a memory. It
never receives creature positions, names or tags. The plan is in
[VISUAL_BRAIN.md](../../VISUAL_BRAIN.md) and the test rules, fixed beforehand, in
[PROTOCOL.md](PROTOCOL.md).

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
