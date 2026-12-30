# Rattlesnakes, fixed before training

The first new animal. Can the visual brain learn to hunt it and not be killed by it, without getting worse at rats
and crickets?

**The snake** (`snakes.py`). Three alive at a time in every run, replaced a few turns after dying. 2 HP, armor
13, worth 0.2 of a meal against 0.5 for a rat. It lies coiled, warns for a turn when something big comes within about
5 ft, then bites: +5 to hit, 1 damage plus 2d4 venom, or half on a DC 10 save. The authored maps in Driftmoor
have no snakes and are not changed.

**What today's brain does** (development rooms g31, g33, w31, w32; 72 episodes per brain, `again` from the color
test, which has never met a snake; small rooms | large):

| | Snakes killed | Bites taken | Rats and crickets eaten | Alive at turn 200 |
|---|---:|---:|---:|---:|
| `again`, three brains | 0.78 \| 0.63 | 3.8 \| 3.5 | 0.48 \| 0.51 | 44% \| 22% |
| Coach, sight and vibration only | 2.33 \| 2.03 | 3.3 \| 1.4 | 0.79 \| 1.05 | 69% \| 75% |
| v3 | 2.11 \| 2.25 | 1.9 \| 1.7 | 0.82 \| 1.16 | 89% \| 72% |
| `again`, same runs without snakes | | | 0.79 \| 0.88 | 83% \| 48% |

**Practice.** The three `again` brains each get ten more rounds (`snake`): 192 episodes and 600 training steps a
round, the same 24 sets of rooms, snakes in every run and in the recorded lessons, and the same strongly varied colors
as before. The coach takes some turns in the first two rounds.

**Test.** Twelve generated sets of rooms never used before (g71–g76 small, w71–w76 large), seeds 96001–96010, layouts
A, B and C: 360 episodes per brain and condition, 200 turns, no lizards. Run once, last round, whatever practice
shows. Conditions:

- `snakes`: snakes, normal colors.
- `none`: the same runs without snakes.
- `new-all`: snakes, with unfamiliar colors for every animal and the rock. Reported only.

**Pass if all three hold**, averaging the three brains within an episode and resampling whole sets of rooms:

1. With snakes, food from snakes, rats and crickets together: `snake` minus `again` stays above zero.
2. With snakes, share alive at turn 200: `snake` minus `again` stays above zero.
3. Without snakes, food from rats and crickets: `snake` minus `again` stays above −0.10.

Snakes killed, bites taken and the gaps to v3 and the coach are reported as well.

**Limits known in advance.** `again` has had less practice in total. In two earlier tests ten more ordinary rounds
changed nothing, so no separate control for that is run. The snake's temper and the way venom is applied are
written here, following its sheet. The spider cannot hear the rattle. The engine loads every creature with Constitution 10, so
spiders save at +0, not the +1 on their sheet.
