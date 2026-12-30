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
