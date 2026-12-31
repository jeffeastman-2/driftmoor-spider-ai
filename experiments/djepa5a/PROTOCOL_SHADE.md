# A shadowbeast that hunts. Fixed before training

The animal is `shade.py`, built from Driftmoor's own sheet. The design choices are listed in `VISUAL_BRAIN.md`.

**Tuning, done first.** In 36 v3 colonies (development rooms, seeds 98901–98936, snakes and lizard too), all 36 survive 200 turns without it. As first built,
78% survived with it. With rests of 30 turns (50 after a kill) in place of 15 and 25, 86% do. That is the version used.

**Today's best brains** (`results/trace/none-1..3.pt`) in development rooms, seeds 99001–99010: 84% alive with it, 90% without. They take 1.7 hits a
run from it and kill 0.02, where v3 takes 1.1 and kills 0.34.

**Training.** By results alone (`earn.py`, rate 3e-4, other settings default), 40 rounds of 192 episodes. Six runs of each, each pair sharing its starting
brain (`none-1..6.pt`), critic, seeds and rooms:

- **practiced:** a shadowbeast in every other cavern, besides snakes and the lizard.
- **control:** the same practice without it.

First seeds 800000, 850000 ... 1050000. The brain after round 40 is tested, whatever its score.

**Test.** Run once. 24 sets of rooms never used (g121–g132, w121–w132), layouts A, B and C, seeds 96401–96410, 200 turns, 720 episodes per brain, with
snakes and the lizard. Once with the shadowbeast, once without. The starting brains, the coach and v3 play the same episodes.

**It passes if all three hold.** Intervals (95%) resample whole sets of rooms and, separately, the six pairs of runs.

1. With the shadowbeast, survival: practiced minus control is above zero.
2. With the shadowbeast, food hunted (rats, crickets, snakes, lizard): practiced minus control stays above −0.10 meals.
3. Without it, survival: practiced minus control stays above −5 points.

**Also reported:** hits taken from it, how many are killed, each pair by itself, and the starting brains and v3.

**Known limit.** The shadowbeast costs today's brains about 6 points of survival, so that is roughly the most that practice can win back.
The test can see a gain of about 3 points or more.
