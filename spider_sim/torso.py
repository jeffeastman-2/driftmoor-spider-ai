"""Opt-in 4A.4 spider-only collision geometry in the planar ecology."""

from collections import Counter
from dataclasses import replace
from math import hypot, sqrt

GAP = 1e-6


def radius(body):
    return 0.30 * body.width


def clip(origin, target, r, others):
    """Sweep a disk to first contact, allowing tangential and separating motion."""
    x, y = origin[:2]
    dx, dy = target[0] - x, target[1] - y
    length = hypot(dx, dy)
    if not length:
        return target
    dx /= length
    dy /= length
    stop = length
    for (u, v, _), other in others:
        a, b = u - x, v - y
        along = a * dx + b * dy
        if along <= 0:
            continue
        combined = r + other
        cross = a * dy - b * dx
        if abs(cross) >= combined:
            continue
        entry = along - sqrt(max(0, combined**2 - cross**2))
        stop = min(stop, max(0, entry - GAP))
    if stop == length:
        return target
    return x + stop * dx, y + stop * dy, target[2]


class Torsos:
    def __init__(self, world):
        self.radii = {}
        self.stats = Counter()
        self.fit(world)

    def others(self, w, cid):
        for key, r in self.radii.items():
            if key != cid and key in w.active:
                yield w.positions[key], r

    def fit(self, w):
        """Reserve existing radii before growing. Retry constrained growth each turn."""
        for cid in w.spiders:
            if cid not in w.active:
                continue
            goal = radius(w.bodies[cid])
            old = self.radii.get(cid, 0.0)
            if old >= goal:
                continue
            x, y = w.positions[cid][:2]
            available = min(
                (hypot(x - u, y - v) - r for (u, v, _), r in self.others(w, cid)),
                default=goal + GAP,
            )
            if not old and available < goal - 1e-8:
                raise ValueError(f"Overlapping spider placement: {cid}")
            size = goal if available >= goal else max(old, available)
            self.radii[cid] = size
            if size < goal - 1e-8:
                self.stats["limited_growth"] += 1

    def move(self, w, cid, origin, target):
        safe = clip(origin, target, self.radii[cid], self.others(w, cid))
        if safe is not target:
            self.stats["contacts"] += 1
        return safe

    def clear_birth(self, w, x, y, body):
        return all(
            hypot(x - u, y - v) >= r + radius(body) + GAP
            for (u, v, _), r in self.others(w, None)
        )

    def visual(self, cid, pose):
        return visual_pose(pose, self.radii[cid])


def visual_pose(pose, r):
    """Inscribed box centered over the support point, even when looking down."""
    body = replace(
        pose.body, width=r, depth=4 * r / 3, height=r, source="4A.4 solid torso"
    )
    x, y, z = pose.anchor
    dx, dy, dz = pose.orientation.rotate((0, 0, r / 2))
    return replace(
        pose, anchor=(x - dx, y - dy, z + pose.body.height / 2 - dz), body=body
    )
