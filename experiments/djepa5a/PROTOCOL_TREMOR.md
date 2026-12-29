# Vibration, fixed before training

Does feeling footsteps help a spider that already hunts by color?

**The sense** (`tremor.py`). Eight feet feel walking animals through rock, out to 60 ft, fading with
distance and blurred by noise. Three kinds: light steps, heavy steps, and spiders' patter. The dead
and the still are silent. No names, positions or distances reach the brain.

**Is it worth training?** Checked with the coach, on development and practice rooms only. A coach told the rough
place of prey it can feel (nearest 10 ft and 22.5 degrees) first did no better overall: it walked into
walls toward prey next door. So it follows a footstep only when it sees no animal or meal, and only
where its own retina shows at least 8 ft of open floor. Gain in rats and crickets over the sight-limited coach:

| Rooms | Gain (95%) |
|---|---|
| Level 2, and its mirror image | +1.14 (+0.82 to +1.41), +0.78 (+0.64 to +0.94) |
| Level 4, and its mirror image | +0.12 (−0.11 to +0.34), +0.60 (+0.23 to +0.97) |
| Small generated, g31 and g33 | +0.13 (−0.09 to +0.39), −0.09 (−0.24 to +0.07) |
| Large generated, w31 to w33 | +0.30, +0.23, +0.71 (the second interval includes zero) |

In small rooms prey is nearly always in view, so vibration has little to add. An earlier scratch figure of
+0.52 was wrong: that trial also passed on exact positions.

**Brains.** Each of the three color brains tested on Level 3 gets feet and ten more rounds of
practice (192 episodes, same rooms, episode seeds and steps). Practice adds eight sets of large
caverns, w1–w8, to the sixteen used before:

- `feel`: feet work, and the coach may also advise on prey the feet can feel.
- `mute`: same network and practice, but the feet report nothing and the coach is limited to sight.
  This shows what more practice alone does.
- `color`: today's brains, unchanged.
- `touch-only`: one blind brain given working feet. Reported, not part of the rule.

`v3`, the sight-limited coach and the feeling coach are references.

**Test.** Twelve generated sets of rooms never used before: six small (g41–g46) and six large
(w41–w46), with rooms 30 to 80 ft across. Seeds 87701–87710, layouts A, B and C: 360 episodes per arm, 200 turns,
no lizards. One spider is swapped. Run once, last round, whatever practice shows. Development checks
use g31–g33 and w31–w33 only.

**Measure.** Food from rats and crickets. The three brains are averaged within an episode. Intervals
resample whole sets of rooms.

**Keep vibration if** `feel` minus `mute` **and** `feel` minus `color` both stay above zero over all
twelve sets of rooms. Small and large are also reported apart. I expect the gain in the large ones.

**Limits known in advance.** The rooms are new but come from the same generator as twenty of the
practice sets, so this is an easier test of new places than Level 3 was. Levels 2, 3 and 4 are all used, and
Level 1 needs the slope work first. `feel` and `mute` differ in coach as well as in sense, because
advice about prey a brain cannot sense is noise to it.
