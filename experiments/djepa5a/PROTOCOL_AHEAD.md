# Looking ahead. Fixed before training

The world model is `ahead.py`, trained by `learn_ahead.py` on play from `record_ahead.py`. The design choices are listed in `VISUAL_BRAIN.md`.

**Headroom check, done first** (`foresee.py`, `results/foresee/`). With the true cavern as its world model, looking 25 turns ahead takes survival from 88.0% to 94.4%
in development rooms. A learned model cannot know about animals that are out of sight, so expect less.

**Training.** One world model for each of the six best brains (`results/scent/control-1..6.pt`), because each brain's memory works in its own way. The brains stay frozen.
Each learns from 3,840 practice caverns (first seeds 1414000, 1418000 ... 1434000), 20,000 steps, other settings default. Rooms g7 and w7 are kept out of training.
Six more are trained as a control, **shuffled**: the same model and data, but each choice is swapped with one from another moment.

**Step 1: does it predict?** In the rooms kept out, for each of the six brains, the error in the predicted memory state must be:

1. lower than "nothing changes" at 1, 5, 10 and 25 turns ahead;
2. lower than the shuffled model's error on true choices at 1 and 5 turns ahead.

**Step 2: is it worth testing?** Development rooms g31–g33 and w31–w33, seeds 99402–99405, 432 episodes per version, with snakes, the lizard and the shadowbeast. The
spider looks ahead with margins 0, 0.02, 0.05 and 0.1 meals. The margin with the highest mean of food eaten minus one per death is chosen. If no margin beats the same brains
without looking ahead, stop here and report that. The unseen rooms are then not used.

**Step 3: the test.** Run once. 24 sets of rooms never used (g161–g172, w161–w172), layouts A, B and C, seeds 96601–96610, 200 turns, 720 episodes per brain and condition.
Two conditions: **normal** colors, and **new** colors (`new-all`), which practice never shows and the world model has never seen. Three versions of each brain: without looking
ahead, looking ahead, and looking ahead with the shuffled model at the same margin. v3 plays the same episodes.

**Looking ahead is kept if all three hold.** Intervals resample whole sets of rooms and, separately, the six brains.

1. Looking ahead minus not looking is above zero for survival or for all food eaten, in either condition. With four chances to pass, each interval is 98.75% wide.
2. In both conditions, that difference stays above −5 points of survival and −0.10 meals (95% intervals).
3. On the measure and condition that passed, looking ahead also does better on average than looking ahead with the shuffled model. Otherwise the gain does not come from
   foreseeing what a choice leads to.

**Known limits.** Mating and webs are not part of this spider yet, so this does not measure descendants, the final score Jeff agreed on. The world model gives one expected
future, not a range of possible ones. It plans one choice and assumes its habits after that.
