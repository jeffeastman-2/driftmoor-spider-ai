# Learning from its own results. Fixed before the real training

Until now the brain learned by copying v3. Here it plays, and choices that led to more food, less injury and longer life than
expected become more likely (`earn.py`, PPO). No coach is involved.

**Reward per turn:** food eaten in meals, minus 0.5 for a whole body's worth of health lost, minus 1 for dying. The brain is not told
that recording stops at turn 200.

**Training.** Three brains, each starting from one of today's (`results/monitor/monitor-1..3.pt`), which stay unchanged.
60 rounds of 192 episodes in the practice rooms, with snakes, the lizard and unfamiliar colors. Learning rate 3e-4, the rest at
the defaults in `earn.py`. First seeds 230000, 300000 and 370000. The brain after round 60 is the one tested, whatever its score.

**Why these settings.** A 16-round pilot on brain 1 in development rooms (g31–g33, w31–w33, seeds 98801–98810). Rate 1e-4 gained
little. Rate 3e-4 gave food 1.85 against 1.47 before, and 76% alive against 60%. That is the best of two and one brain only, so expect less.

**Test.** Run once. Twelve sets of rooms never used (g91–g96, w91–w96), layouts A, B and C, seeds 96201–96210, 200 turns, 360 episodes per
brain. The best choice is always taken, with no chance in it. Compared: *earned*, *before* (the brain it started from), the
coach with the brain's senses, and v3. Once with snakes and the lizard, once without either.

**It passes if all three hold,** averaging the three brains and resampling whole sets of rooms (95% intervals):

1. Survival with snakes and lizard: earned minus before is above zero.
2. Food hunted (rats, crickets, snakes, lizard) in the same runs: earned minus before is above zero.
3. Food hunted without snakes or lizard: earned minus before stays above −0.10 meals.

**Also reported:** each brain by itself, the remaining gap to the coach and to v3, bites taken, bites at nestmates, and the
erased-bite and silenced-hurt checks of `PROTOCOL_MEMORY.md` repeated in development rooms.

**What it cannot show.** Three brains is few, and resampling rooms leaves out variation between training runs. Earned has also had more play
than before. Three earlier tests found more copying practice adds nothing, so there is no separate control for that.
