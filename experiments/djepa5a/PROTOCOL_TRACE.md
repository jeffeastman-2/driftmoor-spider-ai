# Does a fading "recently hurt" signal help? Fixed before training

From the body-chemistry plan in `VISUAL_BRAIN.md`. The brain does not remember attacks. Here one signal is added to its memory just before every
decision, through one new layer that starts at zero and has no bias. The memory it carries to the next turn is untouched, and so is what the critic sees.

- **trace:** jumps to 1 when the spider is hurt by an attack, then halves every 6 turns. Starvation does not set it.
- **now:** 1 on the turn it is hurt, otherwise 0. It may only make a sense it already has easier to use.
- **none:** no signal.

**First question settled.** Does the brain that learned from its own results use its injuries at all? Yes, a little: with the feeling silenced
it is bitten more (+0.24 a run, +0.06 to +0.44) and survives slightly less (`results/earn/memory.txt`).

**Training.** Six runs of each version, 18 in all: two from each of the three best brains (`results/earn/earned-1..3.pt`). 40 rounds of 192 episodes by
`earn.py`, rate 3e-4, other settings at their defaults, in the practice rooms with snakes, the lizard and unfamiliar colors. The three versions of a run
share the starting brain, critic, seeds and rooms. First seeds 500000, 550000 ... 750000. The brain after round 40 is tested, whatever its score.

**Test.** Run once. 24 sets of rooms never used (g101–g112, w101–w112), layouts A, B and C, seeds 96301–96305, 200 turns, 360 episodes per brain, best
choice always taken. Once with snakes and the lizard, once without either. The starting brains and v3 play the same episodes for reference.

**Scoring.** The six runs are paired across versions. Intervals (95%) resample whole sets of rooms and, separately, the six runs, so they
include variation between training runs. Main measure: alive at turn 200 with snakes and the lizard.

1. **The trace helps** if trace minus none is above zero in survival, and food hunted stays above −0.10 meals both with enemies and without.
2. **Remembering helps** if, as well, trace minus now is above zero in survival.
3. **Drop the idea** if the upper end of trace minus none is below 5 points and condition 1 fails.
4. Anything else is **inconclusive.**

**Also reported:** now minus none, bites taken per turn alive, each run by itself, the size of the learned signal, and the erased-bite check.

**Known limits.** The starting brains already survive 84% of the time, so the most that can be gained is about 16 points, and some of
those deaths are starvation without a bite. The result will hold for this signal, this way of training and these enemies only.
