# Looking ahead, second try. Fixed before recording

The first world model predicted well, but choosing by it did harm (`PROTOCOL_AHEAD.md`, README). This try changes one thing: it learns what choices are worth from choices
tried side by side. At a quarter of moments the simulator plays the brain's own choice and up to five others 25 turns ahead, with the same two sets of new dice for each, and the
model learns only the differences between them (`foresee.py --share 0.25 --sure inf`, `learn_compare.py`). The brains stay frozen and keep their own choice while recording.

**Step 1, a small sample.** Brains control-1 and control-4, about 400 practice caverns each, first seeds 1440000 and 1445000. Rooms g7 and w7 are kept out of training. In those
rooms, with both brains together and 95% ranges over whole caverns, **go on only if both hold:**

1. The predicted differences between choices rise with the real ones: the slope of real on predicted is above zero.
2. Following the model, at the margin chosen on other training caverns, gains more than nothing on average over the brain's own choice.

If either fails, stop and report. The night is then not spent.

**Step 2, the full set.** All six brains, as many caverns as fit in about ten hours, split evenly, first seeds 1450000 and up. The same training. The small sample is not reused for
the report. In the rooms kept out, all six brains together must pass both conditions of step 1 again, with the gain's 95% range above zero this time. If not, stop.

**Step 3, development rooms.** g31–g33 and w31–w33, seeds 99411–99414, 432 episodes per version: without looking ahead, and looking ahead with margins of 0.5, 1, 2 and 4 times the
one chosen in training (0.005, 0.01, 0.02 and 0.04 meals if that is zero). The margin with the highest mean of food eaten minus one per death is chosen. If none beats the same
brains without looking ahead, stop. The unseen rooms are then not used.

**Step 4, the unseen rooms.** As step 3 of `PROTOCOL_AHEAD.md`, still unused: g161–g172 and w161–w172, seeds 96601–96610, run once, with the same three conditions for keeping it.
The control there is this same model trained with the choices at each moment swapped among themselves.

**If this try stops at any step,** looking ahead is dropped for this spider and these caverns, and I suggest moving on. There is no third try without a new reason.
