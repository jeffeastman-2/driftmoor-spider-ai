# The hunting lizard, fixed before training

A cave monitor (`monitor.py`) roams, gets hungry, hunts small animals and young spiders, rests when full and runs when badly
hurt. 19 HP, armor 12, bite +4 for 1d8+2. One at a time, replaced 40 turns after it dies. Three rattlesnakes stay in every
run as before. The chained giant lizards are not involved.

**Does it fit?** In 24 v3 colonies of 200 turns with it, 23 survived, the same as without it. Founders alive were 1.38 of 2
against 1.62. Per run it killed about 4.4 rats, crickets and snakes, 0.4 young spiders and 0.1 founders, and the colony
killed 0.9 of them.

**What today's brain does** (development rooms g31, g33, w31, w32; 72 episodes per brain; small rooms | large):

| | Lizards killed | Bitten by it | Food from lizard, snakes, rats, crickets | Alive at turn 200 |
|---|---:|---:|---:|---:|
| `snake`, three brains | 0.17 \| 0.31 | 0.3 \| 0.6 | 1.00 \| 1.17 | 67% \| 59% |
| Coach, sight and vibration only | 0.53 \| 0.64 | 0.4 \| 0.5 | 1.24 \| 1.69 | 78% \| 83% |
| v3 | 0.08 \| 0.72 | 0.3 \| 0.6 | 1.06 \| 1.71 | 67% \| 89% |

So this lizard is a rare threat and a large meal (1.5 against 0.5 for a rat). The room for gain is in hunting it.

**Practice.** The three `snake` brains each get ten more rounds, twice: 192 episodes and 600 training steps a round, the
same 24 sets of rooms, episode seeds and strongly varied colors, snakes in every run. The coach takes some turns in the
first two rounds.

- `monitor`: with the lizard in every run and in the recorded lessons.
- `plain`: the same without it. This separates learning about lizards from simply practising more.

**Test.** Twelve generated sets of rooms never used before (g81–g86 small, w81–w86 large), seeds 96101–96110, layouts A, B
and C: 360 episodes per brain and condition, 200 turns. Run once, last round, whatever practice shows.

- `lizard`: lizard and snakes, normal colors.
- `none`: snakes only, normal colors.

**Pass if all three hold**, averaging the three brains within an episode and resampling whole sets of rooms:

1. With the lizard, food from lizard, snakes, rats and crickets together: `monitor` minus `plain` stays above zero.
2. With the lizard, share alive at turn 200: `monitor` minus `snake` stays above −0.05.
3. Without the lizard, food from snakes, rats and crickets: `monitor` minus `snake` stays above −0.10.

Lizards killed, bites taken and the gaps to v3 and the coach are reported as well.

**Limits known in advance.** The lizard's behavior is written here, from the design in `VISUAL_BRAIN.md`. Other spiders in the
colony are v3 and also hunt it. Dead spiders feed only the lizard.
