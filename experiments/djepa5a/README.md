# dJEPA-5A: a spider that hunts by sight

The first visual brain. It gets the 2° retina, its internal senses and a memory. It
never receives creature positions, names or tags. The plan is in
[VISUAL_BRAIN.md](../../VISUAL_BRAIN.md) and the test rules, fixed beforehand, in
[PROTOCOL.md](PROTOCOL.md).

## Milestone result: passed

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

It is still a poor hunter. It eats about a third as much as v3, and most die within 200
turns. It also bites at nothing about 17 times an episode. The sight-limited v3 shows
that losing sight of distant prey explains little of the gap. That arm still gets exact
positions and identities for what it sees, so it is not a ceiling for a retina.

## Limits

- **One map.** All seeds share the same Level 2 rooms, so this shows hunting in a
  familiar place, not in an unseen one.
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
```

`results/` holds both brains, their practice scores and every test episode. Seeds
87401–87420 are now used. Pick new ones for the next claim.
