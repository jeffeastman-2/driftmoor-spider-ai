"""Paired per-target detail counts. Only use trusted local samples."""

import math
import pickle
import sys
from pathlib import Path
from spider_sim.retina import _render, add, subtract
from spider_sim.retina_grids import grid, _pool
from experiments.djepa4a.audit import measure
from .bench import geometry, run

EXTRA = tuple(field for s in (4, 2, 1) for field in grid(s))


def crop(fields, me, p):
    """Conservative angular bounds. Retain entire 2x2 pooling blocks."""
    eye = add(me.anchor, me.orientation.rotate((0, 0, me.body.height / 2)))
    b = p.body
    center = add(p.anchor, p.orientation.rotate((0, 0, b.height / 2)))
    x, y, z = me.orientation.inverse(subtract(center, eye))
    az = math.degrees(math.atan2(-y, x))
    el = math.degrees(math.atan2(z, math.hypot(x, y)))
    radius = math.hypot(b.width, b.height, b.depth) / 2

    def bound(d):
        return math.degrees(math.asin(radius / d)) + 1e-6 if d > radius else 180

    w, h = bound(math.hypot(x, y)), bound(math.hypot(x, y, z))

    def pairs(seq, keep):
        return tuple(
            v for pair in zip(seq[::2], seq[1::2]) if any(map(keep, pair)) for v in pair
        )

    return tuple(
        (
            pairs(a, lambda t: abs((az - t + 180) % 360 - 180) <= w),
            pairs(e, lambda t: abs(el - t) <= h),
        )
        for a, e in fields
    )


def detail(g, frame, actor, target, *, prune=True):
    result = {}
    for step in (0, 4, 2, 1):
        fields = grid(step)
        if prune and step in (2, 1):
            fields = crop(fields, frame[0][actor], frame[0][target])
        hits = []
        view = _render(g, frame, actor, fields=fields, observer_hits=hits)
        result["ray" + str(step) if step else "original"] = hits.count(target)
        if step in (2, 1):
            _pool(view, hits)
            result["area" + str(2 * step)] = hits.count(target)
    return result


def analyze(path):
    g = geometry()
    layout, seed = path.parent.name.split("-")
    with path.open("rb") as f:
        frames = pickle.load(f)
    rows = []
    for turn, actors, prey, frame in frames:
        for actor in actors:
            for target in prey:
                m = measure(g, frame[0], actor, target, extra_fields=EXTRA)
                counts = dict.fromkeys(
                    ("original", "ray4", "ray2", "area4", "ray1", "area2"), ""
                )
                if m["status"] == "visible":
                    counts = detail(g, frame, actor, target)
                    assert bool(counts["original"]) == bool(m["current"])
                    assert (
                        counts["area2"] <= counts["ray1"]
                        and counts["area4"] <= counts["ray2"]
                    )
                rows.append(
                    dict(
                        layout=layout,
                        seed=seed,
                        turn=turn,
                        actor=actor,
                        target=target,
                        species=target.split("_")[1],
                        distance=m.get("distance", ""),
                        status=m["status"],
                        **counts,
                    )
                )
    return rows


if __name__ == "__main__":
    run(Path(sys.argv[1]), analyze, "detail.csv")
