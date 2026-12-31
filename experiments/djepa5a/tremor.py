"""What eight feet feel through the ground: how hard it shakes, and from which side.

A living animal shakes the ground when it walks. Standing still, being dead and turning
on the spot are silent, and so is a hunting shadowbeast (`shade.py`). The shaking spreads through rock, so walls do not block it, and
fades to nothing at 60 ft. Each foot feels sources on its own side more strongly.

There are three kinds of shaking: light steps, heavy steps and the quick patter of many
legs. Every spider makes the third kind, so gait separates spiders from the rest. Rats and
crickets weigh the same here and feel alike. Sources in one kind add up. Noise grows with
the spider's own last step.

These are modelling choices, not measured biology. In the game silk already carries an
exact-room version of this sense, rounded to 5 ft and 45 degrees.
"""

from math import atan2, degrees, hypot
from zlib import crc32

import numpy as np

FEET = np.array((-155.0, -115.0, -65.0, -25.0, 25.0, 65.0, 115.0, 155.0))  # Right is positive.
KINDS = ("light", "heavy", "patter")
SIZE = len(FEET) * len(KINDS)
RANGE_FT = 60.0


def strength(body, step_ft, gap_ft):
    """Shaking at a distance, for a step of up to 10 ft."""
    size = (body.width * body.depth * body.height) ** (1 / 3)
    fade = np.clip((RANGE_FT - gap_ft) / 10, 0, 1) / (1 + gap_ft / 10)
    return size * min(step_ft, 10.0) / 5 * fade


class Tremor:
    """One per run. `feel` is read once per spider per turn and then repeated."""

    def __init__(self, run):
        self.run, self.before, self.now = run, {}, {}

    def feel(self, cid):
        """24 values for the brain, and the creatures felt, which only the coach may read."""
        turn = self.run.round
        if self.now.get(cid, (None,))[0] == turn:
            return self.now[cid][1:]
        w = self.run.world
        here, old = w.positions[cid], self.before.get(cid, {})
        self.before[cid] = {c: tuple(w.positions[c][:2]) for c in w.active}
        power, felt = np.zeros((len(FEET), len(KINDS))), {}
        own = hypot(here[0] - old[cid][0], here[1] - old[cid][1]) if cid in old else 0.0
        for c in sorted(w.active):
            if c == cid or c not in old or c in getattr(w, "silent", ()):
                continue
            x, y = w.positions[c][:2]
            step = hypot(x - old[c][0], y - old[c][1])
            gap = hypot(x - here[0], y - here[1])
            if step < 0.5 or gap >= RANGE_FT:
                continue
            body = w.bodies[c]
            push = strength(body, step, gap)
            side = degrees(atan2(y - here[1], x - here[0]))
            azimuth = w.orientations[cid].heading - side
            near = ((1 + np.cos(np.radians(FEET - azimuth))) / 2) ** 2
            if c in w.spiders:
                power[:, 2] += push * near
            else:
                v = (body.width * body.depth * body.height) ** 2
                heavy = v / (v + 16)
                power[:, 0] += push * (1 - heavy) * near
                power[:, 1] += push * heavy * near
            felt[c] = push
        rng = np.random.default_rng((crc32(f"tremor:{w.seed}:{cid}".encode()), turn))
        power = power * rng.normal(1, 0.05, power.shape)
        power = np.maximum(power + rng.normal(0, 0.01 * (1 + own / 2.5), power.shape), 0)
        values = (np.log1p(20 * power) / 3).T.reshape(-1)  # Kind by kind, foot by foot.
        # A tiny shake is lost in the noise, so the coach may not use it either.
        felt = {c for c, p in felt.items() if p > 0.05}
        self.now[cid] = (turn, values, felt)
        return values, felt


def tremor(run):
    """The run's one Tremor, so recorder, coach and pupil feel the same thing."""
    if not hasattr(run, "tremor"):
        run.tremor = Tremor(run)
    return run.tremor
