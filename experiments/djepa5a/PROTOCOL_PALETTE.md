# Varied colors, fixed before training

The color brains catch nothing when colors change. Does practising with changing colors fix that,
without costing them what they do with normal colors?

**Colors** (`palette.py`). In practice a third of runs use the normal colors, a third shift every color, and a
third give every animal and the rock new ones. Practice never shows a clear blue or cyan. Within a run
each species keeps one color, distinct from the others and the rock.

**Brains.** The three color-and-vibration brains (`feel`) each get ten more rounds of practice (192 episodes,
the 24 sets of rooms used last time, same episode seeds, steps and coach). The coach takes some
turns in the first two rounds.

- `varied`: changing colors, in the recorded lessons as well.
- `plain`: the same, with normal colors throughout.
- `feel`: unchanged, as tested on vibration.

**Test.** Twelve generated sets of rooms never used before (g51–g56 small, w51–w56 large), seeds 87801–87810,
layouts A, B and C: 360 episodes per brain and color set, 200 turns, no lizards. Run once, last round, whatever
practice shows. Development checks use g31–g33 and w31–w33 only. Three color sets:

- `normal`.
- `new-prey`: rats and crickets in blues practice never showed, everything else normal. This is the closest to
  meeting a new creature.
- `new-all`: those blues for prey, and new colors for all other animals and the rock.

`v3` does not see color and is run once as a reference.

**Measure.** Food from rats and crickets, averaging the three brains within an episode. Intervals resample
whole sets of rooms.

**Pass if all three hold:**

1. With `new-prey` colors, `varied` minus `plain` stays above zero.
2. With `new-prey` colors, `varied` catches at least half of what it catches with normal colors.
3. With normal colors, `varied` minus `plain` stays above −0.10, so little is lost.

`new-all` is reported and not part of the rule.

**Limits known in advance.** The rooms come from the generator used for most practice rooms. Shapes and sizes stay
the same, so this tests new colors on known animals, not new animals. No creature is added.

## Second try, fixed before its training

The first try met conditions 1 and 3 and missed 2 (30% kept, half required). It had learned that warm colors
mean prey. In the second try only one practice run in five has normal colors. In two of five everything is
new, and in two of five only the prey is. Clear blues are still held back. Two versions, three brains each,
ten rounds of 192 episodes and 600 training steps a round, coach helping in the first two rounds:

- `again`: from the color-and-vibration brains (`feel`).
- `fresh`: all senses learned together from the start, 1,200 steps of lessons and then practice.

**Choice.** The version with the higher average of its catch with `normal` and with `new-prey` colors, in the
development rooms g31–g33 and w31–w33.

**Test.** The chosen version only, once, in twelve more unused sets of rooms (g61–g66, w61–w66), seeds
87901–87910, layouts A, B and C. The same three conditions, with `feel` in place of `plain`, because ten more
rounds with normal colors made no difference. This is a second attempt at the same rule, and will be reported as one.
