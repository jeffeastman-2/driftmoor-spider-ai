"""Change what colors the animals and rock have, for a whole run.

  normal     every species as authored in Driftmoor
  mix        for practice: by run, a third normal, a third shifted, a third all new
  mostly-new for practice: one in five normal, the rest all new or with only the prey new
  new-prey   for tests: rats and crickets in blues that practice never shows, the rest normal
  new-all    for tests: those blues for prey, and every other animal and the rock all new

Within a run a species keeps one color, and species stay distinct from each other and
from the rock. Practice never gives anything a clear blue or cyan, so the test colors are
unfamiliar in kind and not just new mixtures. v3 does not see color and is unaffected.
"""

from colorsys import hsv_to_rgb, rgb_to_hsv

import numpy as np

from .appearance import FLOOR, PLAIN, WALL, authored

HOWS = ("normal", "mix", "mostly-new", "new-prey", "new-all")
APART = 0.2  # Least distance between two colors, in red-green-blue from 0 to 1.


def blue(tone):
    """In the band held back from practice, with a margin."""
    hue, strength, _ = rgb_to_hsv(*np.clip(tone, 0, 1))
    return 165 <= hue * 360 <= 255 and strength > 0.2


def tones(world):
    """The authored colors in play, by the creatures that wear them."""
    found = {}
    for cid, c in sorted(world.config.characters.items()):
        found.setdefault(authored(c.identity) or PLAIN, []).append(cid)
    return found


def repaint(world, how):
    """Sets `world.palette`: authored color to the color used in this run."""
    if how not in HOWS:
        raise ValueError(f"Unknown palette {how}")
    rng = np.random.default_rng((world.seed, 5))
    kind = ("normal", "shifted", "new")[rng.integers(3)] if how == "mix" else how
    if how == "mostly-new":
        kind = ("normal", "new", "new", "prey", "prey")[rng.integers(5)]
    world.palette = {}
    if kind == "normal":
        return
    animals = tones(world)
    prey = {t for t, who in animals.items() if any(c.startswith("cave_") for c in who)}
    used = [np.array(WALL), np.array(FLOOR)] if kind in ("new-prey", "prey") else []
    if kind in ("new-prey", "prey"):
        used += [np.array(t) for t in animals if t not in prey]

    def pick(draw, fits):
        for _ in range(20000):
            tone = np.asarray(draw())
            if tone.min() >= 0 and tone.max() <= 1 and fits(tone) and all(
                    np.linalg.norm(tone - u) >= APART for u in used):
                used.append(tone)
                return tone
        raise RuntimeError("No distinct color left")

    def bright():
        return hsv_to_rgb(rng.uniform(180, 240) / 360, rng.uniform(0.4, 0.9), rng.uniform(0.35, 0.95))

    if kind not in ("new-prey", "prey"):  # Rock first, always dull, as rock is.
        for name, old in (("Wall", WALL), ("Floor", FLOOR)):
            draw = ((lambda: old + rng.normal(0, 0.1, 3)) if kind == "shifted" else
                    (lambda: hsv_to_rgb(rng.random(), rng.uniform(0, 0.35), rng.uniform(0.2, 0.75))))
            used, held = [], used  # Wall and floor may be alike.
            world.palette[name] = pick(draw, lambda t: not blue(t))
            used = held + [world.palette[name]]
    for old in animals:
        if kind in ("new-prey", "new-all") and old in prey:
            world.palette[old] = pick(bright, blue)
        elif kind == "shifted":
            world.palette[old] = pick(lambda: old + rng.normal(0, 0.15, 3), lambda t: not blue(t))
        elif kind == "prey" and old in prey:
            world.palette[old] = pick(lambda: rng.random(3), lambda t: not blue(t))
        elif kind not in ("new-prey", "prey"):
            world.palette[old] = pick(lambda: rng.random(3), lambda t: not blue(t))
