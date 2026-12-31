# Smell. Fixed before training

The sense is `scent.py`. The design choices are listed in `VISUAL_BRAIN.md`.

**Headroom check, done first.** Development rooms, seeds 99201–99204, 432 episodes per version, brains `results/shade/control-1..6.pt`, with snakes, the lizard and the
shadowbeast. Smell looks unlikely to help much:

- Nothing edible or alive to hunt is in sight on only 17% of turns.
- A rule that walks up the smell of food on those turns lowers food eaten by 0.07 to 0.11 meals, depending on the version.
- A perfect guide, which knows the shortest open way to the nearest uneaten body within 60 ft, changes food by −0.01 (95% −0.07 to +0.03) and survival by −0.5 points
  (−3.7 to +2.5).
- In the three turns before a first hit, the attacker was in sight for all lizard attacks, 99% of snake attacks and 95% of shadowbeast attacks.

So the likely result is no gain. The test is still worth running: it covers uses this check does not, such as telling animals apart when their colors are unfamiliar.

**Training.** By results alone (`earn.py`, rate 3e-4, other settings default, a shadowbeast in every other cavern), 60 rounds of 192 episodes. Six runs of each, each pair sharing
its starting brain (`results/shade/control-1..6.pt`), critic seed, caverns and new parts:

- **smell:** `--nose on`.
- **control:** `--nose off`. The same network and size, but every smell reads zero.

First seeds 1100000, 1150000 ... 1350000. The brain after round 60 is tested, whatever its score.

**Test.** Run once. 24 sets of rooms never used (g141–g152, w141–w152), layouts A, B and C, seeds 96501–96510, 200 turns, 720 episodes per brain and condition, with snakes, the
lizard and the shadowbeast. Two conditions: **normal** colors, and **new** colors (`new-all`), which practice never shows. The starting brains, v3, and the smell brains with
their nose switched off play the same episodes.

**Smell is kept if both hold.** Intervals resample whole sets of rooms and, separately, the six pairs of runs.

1. Smell minus control is above zero for survival or for all food eaten, in either condition. With four chances to pass, each interval is 98.75% wide.
2. In both conditions, smell minus control stays above −5 points of survival and −0.10 meals (95% intervals).

**Also reported:** each pair by itself, bites taken, and how much the smell brains lose with the nose switched off.

**Known limits.** These caverns are lit, and most food is in sight. A failure says smell is not worth its cost here, not that it is useless in the dark or in a larger world.
