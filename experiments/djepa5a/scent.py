"""What eight feet smell in the air: how strong, of what kind, and stronger on which side.

Real spiders smell with hairs on their legs. Living animals and uneaten bodies give off scent
every turn. It spreads through open air only, so it goes around corners and through doorways but
never through rock, unlike vibration. It thins out with distance and fades with time, so a
walking animal leaves a short trail. There is no wind.

There are five kinds: fur (rats), shell (crickets), scale (snakes and lizards), spider, and meat.
A killed animal smells of meat until it is eaten. The spider does not smell itself. A shadowbeast
is made of shadow and has no smell alive, but the courier's body smells of meat.

These are modelling choices, not measured biology, and nothing in Driftmoor describes smell.
"""

from math import cos, radians, sin
from zlib import crc32

import numpy as np

from .tremor import FEET

KINDS = ("fur", "shell", "scale", "spider", "meat")
SIZE = len(KINDS) * (len(FEET) + 1)
CELL_FT = 2.0
FOOT_FT = 4.0  # How far each foot stands from the middle of the body.
STEPS, SHARE = 24, 0.2  # Spreading steps per turn, and the share passed to each neighbor.
KEEP = 0.9 ** (1 / STEPS)  # A tenth of it is lost every turn.
FAINT = 0.002  # The weakest scent that stands out from nothing.
WARM_UP = 40  # Turns of scent already in the air when a run starts.
OPEN = {}


def kind(world, cid):
    """What it smells of, or None."""
    if world.food.get(cid, {}).get("remaining", 0) > 0 and cid not in world.retired_carcasses:
        return "meat"
    if cid not in world.active:
        return None
    if cid in world.spiders:
        return "spider"
    for word, smell in (("snake", "scale"), ("lizard", "scale"), ("monitor", "scale"),
                        ("rat", "fur"), ("cricket", "shell")):  # "Rattlesnake" contains "rat".
        if word in cid:
            return smell
    return None


def open_air(g):
    """Which two-foot cells are open, with a closed rim. Rows are y."""
    key = g.name, g.width, g.height
    if key not in OPEN:
        from models.space_time import Position

        from .places import rock

        solid = rock(g)
        tall, wide = int(g.height // CELL_FT) + 3, int(g.width // CELL_FT) + 3
        air = np.zeros((tall, wide), bool)
        for i in range(1, tall - 1):
            for j in range(1, wide - 1):
                p = Position((j - 0.5) * CELL_FT, (i - 0.5) * CELL_FT)
                air[i, j] = g.zone_at(p) is not None and not any(r.contains(p) for r in solid)
        OPEN[key] = air
    return OPEN[key]


def cell(x, y):
    return int(y // CELL_FT) + 1, int(x // CELL_FT) + 1


class Air:
    """One per run. It moves on one turn whenever `smell` is first asked for in a new turn."""

    def __init__(self, run):
        self.run, self.turn, self.now = run, None, {}
        self.open = open_air(run.world.geometry)
        self.c = np.zeros((len(KINDS), *self.open.shape), np.float32)
        o = self.open.astype(np.float32)
        self.across, self.down = SHARE * o[:, 1:] * o[:, :-1], SHARE * o[1:] * o[:-1]

    def near(self, x, y):
        """The open cell at a place, or the closest one within two cells."""
        i, j = cell(x, y)
        best = [(a * a + b * b, i + a, j + b) for a in range(-2, 3) for b in range(-2, 3)
                if 0 <= i + a < self.open.shape[0] and 0 <= j + b < self.open.shape[1]
                and self.open[i + a, j + b]]
        return min(best)[1:] if best else None

    def spread(self, sources, turns=1):
        c = self.c
        for _ in range(turns * STEPS):
            for k, at, size in sources:
                c[k][at] += size / STEPS
            flow = self.across * (c[:, :, 1:] - c[:, :, :-1])
            fall = self.down * (c[:, 1:] - c[:, :-1])
            c[:, :, :-1] += flow
            c[:, :, 1:] -= flow
            c[:, :-1] += fall
            c[:, 1:] -= fall
            c *= KEEP

    def sources(self, skip=None):
        w, out = self.run.world, []
        for cid in sorted(w.positions):
            smell = kind(w, cid)
            at = self.near(*w.positions[cid][:2]) if smell and cid != skip else None
            if at:
                body = w.bodies[cid]
                out.append((KINDS.index(smell), at,
                            (body.width * body.depth * body.height) ** (2 / 3)))
        return out

    def smell(self, cid):
        """For each kind, eight feet compared with their average, then the average.

        One field per run leaves out one spider's own scent, so only one spider can smell.
        """
        w, turn = self.run.world, self.run.round
        if turn != self.turn:
            self.spread(self.sources(cid), WARM_UP if self.turn is None else 1)
            self.turn = turn
            x, y = w.positions[cid][:2]
            facing = w.orientations[cid].heading
            body = self.near(x, y)
            feet = np.zeros((len(KINDS), len(FEET)))
            for n, side in enumerate(FEET):  # Azimuths run clockwise, headings the other way.
                a = radians(facing - side)
                i, j = cell(x + FOOT_FT * cos(a), y + FOOT_FT * sin(a))
                inside = 0 <= i < self.open.shape[0] and 0 <= j < self.open.shape[1]
                at = (i, j) if inside and self.open[i, j] else body
                if at:
                    feet[:, n] = self.c[(slice(None), *at)]
            rng = np.random.default_rng((crc32(f"scent:{w.seed}:{cid}".encode()), turn))
            feet = feet * rng.normal(1, 0.03, feet.shape) + rng.normal(0, FAINT / 4, feet.shape)
            loud = np.log1p(np.maximum(feet, 0) / FAINT)
            mean = loud.mean(1, keepdims=True)
            self.now = np.concatenate(((loud - mean) * 2, mean / 4), 1).reshape(-1)
        return self.now


def air(run):
    if not hasattr(run, "air"):
        run.air = Air(run)
    return run.air
