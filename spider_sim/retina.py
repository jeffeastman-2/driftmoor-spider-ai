"""Passive egocentric first-surface distances in feet, sampled top to bottom."""

import json
from dataclasses import dataclass
from math import sin, cos, radians, dist
from spider_sim.runtime import game_root

game_root()
from engine.webs import live_webs  # noqa: E402
from models.body_geometry import Orientation, add, subtract  # noqa: E402
from models.space_time import Position  # noqa: E402

# Display angles increase to the right. Engine local +Y points left.
FORWARD = (
    (-90, -70, -50, -40, -30, -20, -15, -10, -5, 0, 5, 10, 15, 20, 30, 40, 50, 70, 90),
    (30, 10, 0, -10, -30),
)
REAR = ((105, 125, 145, 165, 180, 195, 215, 235, 255), (20, 0, -20))
EPS = 1e-9


def ray_box(origin, direction, low, high, limit):
    """Clip the ray against three slabs. Overlapping bodies give zero range."""
    near, far = 0.0, limit
    for x, d, a, b in zip(origin, direction, low, high):
        if abs(d) < EPS:
            if not a <= x <= b:
                return limit
            continue
        u, v = (a - x) / d, (b - x) / d
        near = max(near, min(u, v))
        far = min(far, max(u, v))
        if far < near:
            return limit
    return near


@dataclass(frozen=True)
class Pose:
    anchor: tuple
    body: object
    orientation: Orientation
    limit: float


def capture(world, visible):
    """Copy changing values only. Bodies and orientations are immutable."""
    g = world.geometry
    poses = {}
    for key in visible:
        if key not in world.bodies:
            continue
        x, y, zone = world.positions[key]
        z = g.floor_z_at(Position(x, y)) + world.heights.get(key, 0.0)
        poses[key] = Pose(
            (x, y, z),
            world.bodies[key],
            world.orientations.get(key, Orientation()),
            max(30.0, g.ambient_sight_range(zone) or 0.0),
        )
        if getattr(world, "torsos", None) and key in world.spiders:
            poses[key] = world.torsos.visual(key, poses[key])
    webs = []
    for item in live_webs(world.config.items).values():
        a, b, c, d, e, f = json.loads(item.state["web_bounds"])
        webs.append(((a, b, e), (c, d, f)))
    return poses, webs


def _terrain_hit(g, eye, direction, limit):
    """Traverse intervals between polygon edges, including open zone seams."""
    x, y, z = eye
    dx, dy, dz = direction
    cuts = {0.0, limit}
    for poly in (*g.zones.values(), *g.impassable):
        prev = poly.vertices[-1]
        for cur in poly.vertices:
            u, v = prev[:2]
            a, b = cur[0] - u, cur[1] - v
            det = dx * b - dy * a
            if abs(det) > EPS:
                t = ((u - x) * b - (v - y) * a) / det
                s = ((u - x) * dy - (v - y) * dx) / det
                if 0 < t < limit and -EPS <= s <= 1 + EPS:
                    cuts.add(t)
            prev = cur
    edges = sorted(cuts)
    for start, end in zip(edges, edges[1:]):
        if end - start < EPS:
            continue
        mid = (start + end) / 2
        p = Position(x + mid * dx, y + mid * dy)
        if not g.zone_at(p):
            return start, "Wall"
        # Driftmoor includes a scene-enclosing polygon among the obstacles.
        if any(
            poly.contains(p)
            and not all(poly.contains(zone.centroid()) for zone in g.zones.values())
            for poly in g.impassable
        ):
            return start, "Wall"
        floor, roof = g.floor_z_at(p), g.ceiling_z_at(p)
        if not floor - EPS <= z + start * dz <= roof + EPS:
            return start, "Wall"
        if abs(dz) > EPS:
            hit = ((roof if dz > 0 else floor) - z) / dz
            if start - EPS <= hit <= end:
                return max(start, hit), "Ceiling" if dz > 0 else "Floor"
    return limit, "No hit within range"


def gravity(orientation):
    """Unit down in local forward, left, up coordinates."""
    return orientation.inverse((0.0, 0.0, -1.0))


def render(g, frame, actor):
    """Public sensory output never includes hit identities."""
    return _render(g, frame, actor)


def _render(g, frame, actor, *, observer_hits=None, fields=(FORWARD, REAR)):
    poses, webs = frame
    me = poses[actor]
    eye = add(me.anchor, me.orientation.rotate((0, 0, me.body.height / 2)))
    boxes = []
    for key, pose in poses.items():
        b = pose.body
        if (
            key == actor
            or dist(eye, pose.anchor) > me.limit + b.width + b.depth + b.height
        ):
            continue
        rot = pose.orientation
        axes = [rot.rotate(axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
        boxes.append(
            (
                key,
                rot.inverse(subtract(eye, pose.anchor)),
                axes,
                (-b.depth / 2, -b.width / 2, 0),
                (b.depth / 2, b.width / 2, b.height),
            )
        )

    def sample(az, el):
        a, h = radians(az), radians(el)
        d = me.orientation.rotate((cos(h) * cos(a), -cos(h) * sin(a), sin(h)))
        depth, hit = _terrain_hit(g, eye, d, me.limit)
        for key, origin, axes, lo, hi in boxes:
            local = tuple(sum(i * j for i, j in zip(axis, d)) for axis in axes)
            candidate = ray_box(origin, local, lo, hi, depth)
            if candidate < depth:
                depth, hit = candidate, key
        if observer_hits is not None:
            observer_hits.append(hit)
        # Silk sheets are transparent. Separate diagnostic overlay only.
        silk = any(ray_box(eye, d, lo, hi, depth) < depth for lo, hi in webs)
        return depth, silk

    def field(angles):
        az, el = angles
        rows = [[sample(x, y) for x in az] for y in el]
        return dict(
            azimuth=az,
            elevation=el,
            depth=[[d for d, _ in row] for row in rows],
            silk=[[s for _, s in row] for row in rows],
        )

    return dict(
        forward=field(fields[0]),
        rear=field(fields[1]),
        gravity=gravity(me.orientation),
        limit=me.limit,
        heading=me.orientation.heading % 360,
    )
