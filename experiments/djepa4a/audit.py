"""Offline hit audit. Read only trusted local pose files from sample.py."""

import csv
import math
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from spider_sim.retina import (
    FORWARD,
    REAR,
    ray_box,
    _terrain_hit,
    game_root,
    add,
    subtract,
)
from models.geometry_loader import load_geometry


def uniform(step):
    return tuple(i * step for i in range(int(-90 / step), int(270 / step)))


def span(a):
    return 30 if abs((a + 180) % 360 - 180) <= 90 else 20


def layouts():
    current = FORWARD[0] + REAR[0]

    def base(a):
        return FORWARD[1] if span(a) == 30 else REAR[1]

    def low(a):
        return base(a) + (-2, -3, -4, -6, -8, -14)

    return dict(
        current=(current, base),
        horizontal=(uniform(5), base),
        vertical=(current, low),
        both=(uniform(5), low),
        fine=(uniform(2.5), low),
        dense=(uniform(1.25), low),
    )


def box(eye, p):
    o = p.orientation
    axes = [o.rotate(a) for a in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    b = p.body
    origin = o.inverse(subtract(eye, p.anchor))

    def cast(d, limit):
        x, y, z = d
        local = tuple(x * i + y * j + z * k for i, j, k in axes)
        return ray_box(
            origin,
            local,
            (-b.depth / 2, -b.width / 2, 0),
            (b.depth / 2, b.width / 2, b.height),
            limit,
        )

    return cast


def measure(g, poses, actor, target, *, extra_fields=()):
    me = poses[actor]
    p = poses[target]
    b = p.body
    eye = add(me.anchor, me.orientation.rotate((0, 0, me.body.height / 2)))
    nearest = p.body.closest_point(eye, p.anchor, p.orientation)
    distance = math.dist(eye, nearest)
    if distance < 1e-8:
        return dict(status="overlap")
    if distance >= me.limit:
        return dict(status="range")
    center = add(p.anchor, p.orientation.rotate((0, 0, b.height / 2)))
    delta = subtract(center, eye)
    x, y, z = me.orientation.inverse(delta)
    bearing = math.degrees(math.atan2(-y, x))
    radius = math.hypot(b.width, b.height, b.depth) / 2
    width = (
        math.degrees(math.asin(radius / math.hypot(x, y)))
        if radius < math.hypot(x, y)
        else 180
    )
    row = dict(
        distance=round(distance, 3), side="front" if abs(bearing) <= 90 else "rear"
    )
    cast = box(eye, p)
    blockers = []
    for key, q in poses.items():
        if (
            key not in (actor, target)
            and math.dist(eye, q.body.closest_point(eye, q.anchor, q.orientation))
            <= math.hypot(*delta) + radius
        ):
            blockers.append(box(eye, q))
    # Check only rays intersecting the prey, with identical slab and terrain rules.
    in_field = False

    def visible(d):
        nonlocal in_field
        t = cast(d, me.limit)
        if t >= me.limit:
            return False
        in_field = True
        if any(other(d, t) < t for other in blockers):
            return False
        return _terrain_hit(g, eye, d, me.limit)[0] > t

    def reference():
        # Center first, then a lattice across all six faces just inside the box.
        grid = (0, -0.999, 0.999, -0.5, 0.5)
        for i in grid:
            for j in grid:
                for k in grid:
                    if (i or j or k) and max(abs(i), abs(j), abs(k)) < 0.99:
                        continue
                    d = add(
                        delta,
                        p.orientation.rotate(
                            (i * b.depth / 2, j * b.width / 2, k * b.height / 2)
                        ),
                    )
                    length = math.hypot(*d)
                    if not length:
                        continue
                    u, v, h = me.orientation.inverse(d)
                    if abs(math.degrees(math.atan2(h, math.hypot(u, v)))) > (
                        30 if u >= 0 else 20
                    ):
                        continue
                    if visible(tuple(n / length for n in d)):
                        return True
        return False

    cache = {}

    def sees(a, h):
        if (a, h) not in cache:
            r, e = math.radians(a), math.radians(h)
            d = me.orientation.rotate(
                (math.cos(e) * math.cos(r), -math.cos(e) * math.sin(r), math.sin(e))
            )
            cache[a, h] = visible(d)
        return cache[a, h]

    def gap(a):
        return abs((a - bearing + 180) % 360 - 180)

    for name, (angles, rows) in layouts().items():
        row[name] = int(
            any(
                sees(a, h)
                for a in sorted(angles, key=gap)
                if gap(a) <= width + 1e-7
                for h in rows(a)
            )
        )
    for step, name in [(5, "band5"), (2.5, "band25"), (1.25, "band125")]:
        row[name] = int(
            row["current"]
            or any(
                sees(a, h)
                for a in sorted(uniform(step), key=gap)
                if gap(a) <= width + 1e-7
                for h in (-2, -3.5, -6, -11)
            )
        )
    # Exploratory gravity-aligned supplement. Retain the original angular envelope.
    world_bearing = me.orientation.heading - math.degrees(
        math.atan2(delta[1], delta[0])
    )

    def level_gap(a):
        return abs((a - world_bearing + 180) % 360 - 180)

    spread = math.hypot(*delta[:2])
    half = math.degrees(math.asin(radius / spread)) if spread > radius else 180

    def level_hit(a, h):
        r, e = math.radians(me.orientation.heading - a), math.radians(h)
        d = (math.cos(r) * math.cos(e), math.sin(r) * math.cos(e), math.sin(e))
        u, v, w = me.orientation.inverse(d)
        return abs(math.degrees(math.asin(w))) <= (30 if u >= 0 else 20) and visible(d)

    for step, name in [(5, "level5"), (2.5, "level25"), (1.25, "level125")]:
        row[name] = int(
            row["current"]
            or any(
                level_hit(a, h)
                for a in sorted(uniform(step), key=level_gap)
                if level_gap(a) <= half + 1e-7
                for h in (-1.6, -2.8, -5, -9, -16)
            )
        )
    for step, name in [(2.5, "symmetric25"), (1.25, "symmetric125")]:
        row[name] = int(
            row["current"]
            or any(
                sees(a, h)
                for a in sorted(uniform(step), key=gap)
                if gap(a) <= width + 1e-7
                for h in range(-12, 13)
            )
        )
    found = any(cache.values()) or reference()
    if not found:
        found = any(
            sees(a, h)
            for angles, elevations in extra_fields
            for a in angles
            if gap(a) <= width + 1e-7
            for h in elevations
        )
    row["status"] = "visible" if found else "blocked" if in_field else "outside"
    return row


def analyze(path):
    g = load_geometry(
        game_root()
        / "scenario/places/obelisk_reach/echoing_caverns/level-2/GEOMETRY.md"
    )
    layout, seed = path.parent.name.split("-")
    with path.open("rb") as f:
        frames = pickle.load(f)
    from spider_sim.retina import _render

    rows = []
    for turn, actors, prey, poses in frames:
        for actor in actors:
            hits = []
            for target in prey:
                observation = measure(g, poses, actor, target)
                if observation["status"] not in ("range", "overlap"):
                    if not hits:
                        _render(g, (poses, []), actor, observer_hits=hits)
                    assert (target in hits) == bool(observation["current"]), (
                        path,
                        turn,
                        actor,
                        target,
                        observation,
                    )

                rows.append(
                    dict(
                        layout=layout,
                        seed=seed,
                        turn=turn,
                        actor=actor,
                        target=target,
                        species=target.split("_")[1],
                        **observation,
                    )
                )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1])
    paths = sorted(root.glob("*/poses.pkl"))
    assert len(paths) == 30, len(paths)
    with ProcessPoolExecutor(12) as pool, (root / "results.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "layout",
                "seed",
                "turn",
                "actor",
                "target",
                "species",
                "status",
                "distance",
                "side",
                *layouts(),
                "band5",
                "band25",
                "band125",
                "level5",
                "level25",
                "level125",
                "symmetric25",
                "symmetric125",
            ],
        )
        writer.writeheader()
        for rows in pool.map(analyze, paths):
            writer.writerows(rows)
