"""Act on a direction instead of a creature tag.

A direction is (azimuth, elevation) in retinal degrees: 0 is straight ahead,
positive azimuth is to the right, positive elevation is up. The adapter resolves
it to a solid thing the spider's own retina can see. The identity stays here
and never reaches the brain.
"""

from functools import lru_cache
from math import asin, atan2, cos, degrees, radians, sin

import numpy as np

from spider_sim.retina import capture
from spider_sim.retina_batch import _batch
from spider_sim.retina_grids import grid

TOLERANCE = 15.0  # A bite sweeps this far around the chosen direction.
REACH = 8.0  # Eye to surface. The engine still decides whether contact is made.
TARGETED = ("attack", "wrap", "feed")


def unit(azimuth, elevation):
    """Retinal angles to local forward, left, up."""
    a, h = np.radians(azimuth), np.radians(elevation)
    return np.stack((np.cos(h) * np.cos(a), -np.cos(h) * np.sin(a), np.sin(h)), -1)


def angles(vector):
    x, y, z = vector
    n = max((x * x + y * y + z * z) ** 0.5, 1e-9)
    return degrees(atan2(-y, x)), degrees(asin(max(-1.0, min(1.0, z / n))))


@lru_cache
def rays():
    """Unit vectors in the order of a packed view: forward rows, then rear rows."""
    return np.concatenate(
        [unit(*np.meshgrid(az, el)).reshape(-1, 3) for az, el in grid(2)]
    )


class View:
    """One rendered moment. `depth`, `silk` and `gravity` are senses. `hits` is not."""

    def __init__(self, world, visible, actor):
        self.frame = capture(world, visible)
        hits = []
        packed = _batch(
            world.geometry, self.frame, [actor], workers=1, packed=True,
            observer_hits=hits,
        )
        self.actor = actor
        self.depth = np.array(packed.depth)
        self.silk = np.array(packed.silk, dtype=bool)
        self.gravity = packed.gravity[0]
        self.limit = self.frame[0][actor].limit
        self.hits = np.array(hits, dtype=object)

    @property
    def blank(self):
        return not self.depth.any()

    def seen(self, cid):
        """Indices of the rays that land on one creature."""
        return np.flatnonzero(self.hits == cid)

    def toward(self, cid):
        """Direction to a creature: the ray nearest its visible middle, else its box center."""
        index = self.seen(cid)
        if len(index):
            r = rays()[index]
            return angles(r[np.argmax(r @ r.mean(0))])
        me, it = self.frame[0][self.actor], self.frame[0][cid]
        eye = me.orientation.rotate((0, 0, me.body.height / 2))
        middle = it.orientation.rotate((0, 0, it.body.height / 2))
        delta = [b + m - a - e for a, e, b, m in zip(me.anchor, eye, it.anchor, middle)]
        return angles(me.orientation.inverse(tuple(delta)))

    def at(self, azimuth, elevation, *, reach=REACH, tolerance=TOLERANCE):
        """The creature whose visible surface is closest to a direction, or None."""
        near = self.depth <= reach
        solid = near & np.array([h in self.frame[0] for h in self.hits])
        if not solid.any():
            return None
        closeness = np.where(solid, rays() @ unit(azimuth, elevation), -2.0)
        best = int(closeness.argmax())
        return self.hits[best] if closeness[best] >= cos(radians(tolerance)) else None


def command(world, view, action):
    """Translate a brain action into an engine command.

    {"action": "wait"}
    {"action": "move", "azimuth": degrees, "distance_ft": feet}  travels and faces there
    {"action": "attack" | "wrap" | "feed", "azimuth": degrees, "elevation": degrees}
    """
    kind = action["action"]
    if kind == "wait":
        return {"action": "wait"}
    if kind == "move":
        heading = world.orientations[view.actor].heading - action["azimuth"]
        return {
            "action": "move", "heading_deg": heading % 360,
            "distance_ft": action["distance_ft"],
        }  # Plain moves face the travel direction and level the body after a bite.
    if kind not in TARGETED:
        raise ValueError(f"Unknown visual action {kind}")
    cid = view.at(action["azimuth"], action["elevation"])
    if cid is None:
        return {"action": "wait"}  # Snapped at empty air.
    return {"action": kind, "target": world.tokens[view.actor][cid]}


def describe(world, view, cmd):
    """The reverse: an engine command as a brain action, or None if it has no equivalent."""
    kind = cmd["action"]
    if kind == "wait":
        return {"action": "wait"}
    if kind == "move":
        turn = world.orientations[view.actor].heading - cmd["heading_deg"]
        return {
            "action": "move", "azimuth": (turn + 180) % 360 - 180,
            "distance_ft": cmd.get("distance_ft", 10),
        }
    if kind in TARGETED:
        cid = world._target(view.actor, cmd["target"])
        if cid is None or cid not in view.frame[0]:
            return None
        az, el = view.toward(cid)
        return {"action": kind, "azimuth": az, "elevation": el}
    return None
