"""Run the 4A.4 ecology in another level's rooms. Rules, bodies and residents are unchanged.

Level 2 is the training map. Other levels have authored rooms but no residents, so
this file supplies fixed starting places, prey factories and the courier's two stops.
It also makes extra rooms to practise in: mirror images and generated ones.
"""

import copy
import math
import random
from functools import lru_cache
from unittest.mock import patch

from spider_sim.torso import radius

from .record import world_run
from .world_copy import prepare

# As on Level 2, layout B uses the first half of each list and C uses all of it.
LEVELS = {
    "4": dict(
        starts={
            "freight_spider": (84, 84),
            "freight_master_goblin": (60, 88),
            "cave_rat_1": (37, 94),
            "cave_rat_2": (66, 40),
            "cave_cricket_1": (86, 75),
            "cave_cricket_2": (33, 76),
            "pen_lizard_1": (18, 36),
            "pen_lizard_2": (30, 36),
            "pen_lizard_3": (32, 45),
        },
        factories={
            "rat": [
                (82, 92, "Court Kitchens"),
                (37, 94, "Royal Guard Barracks"),
                (25, 40, "Royal Treasury"),
                (52, 111, "Royal Guard Checkpoint"),
                (66, 40, "Throne of Seven Chains"),
                (60, 72, "Hall of Unchosen Queens"),
            ],
            "cricket": [
                (60, 126, "Stairs from City"),
                (54, 50, "Throne of Seven Chains"),
                (86, 75, "Court Kitchens"),
                (33, 76, "Royal Guard Barracks"),
                (18, 45, "Royal Treasury"),
                (56, 98, "Hall of Unchosen Queens"),
                (33, 57, "Treasury Antechamber"),
                (70, 111, "Royal Guard Checkpoint"),
            ],
        },
        courier=("throne_of_seven_chains", "stairs_from_city_entrance"),
    ),
}


STILL = ("pen_lizard", "freight_master_goblin")  # Chained, or never awake.


def rock(g):
    """Obstacles inside the rooms, leaving out the solid rock around them."""
    return [p for p in g.impassable
            if not all(p.contains(z.centroid()) for z in g.zones.values())]


def clear(g, x, y, half=2):
    """Name of the room if a whole body stands on open floor inside it, else None."""
    from models.space_time import Position

    spots = [Position(x + a, y + b) for a in (-half, 0, half) for b in (-half, 0, half)]
    names = {g.zone_at(p) for p in spots}
    if len(names) > 1 or any(r.contains(p) for r in rock(g) for p in spots):
        return None
    return names.pop()


def authored(level):
    from spider_sim.runtime import game_root

    root = game_root()
    from models.geometry_loader import load_geometry

    return load_geometry(
        root / f"scenario/places/obelisk_reach/echoing_caverns/level-{level}/GEOMETRY.md"
    )


def mirrored(g):
    """Left becomes right. A spider has no compass, so turning a map would change nothing."""
    flip = lambda p: [(g.width - v[0], *v[1:]) for v in reversed(p.vertices)]
    for p in (*g.zones.values(), *g.impassable, *(b.perimeter for b in g.boundaries)):
        p.vertices[:] = flip(p)
    for p in g.landmarks.values():
        p.x = g.width - p.x
    g.name += " mirrored"
    return g


def generated(number, wide=False):
    """Seven to nine rectangular rooms sharing part of a wall, with a few boulders.

    `wide` rooms are 30 to 80 ft across, like the authored levels, so prey is often out of sight.
    """
    low_ft, high_ft = (30, 80) if wide else (14, 42)
    g = authored(4)
    from models.space_time import Polygon, Position

    rng = random.Random(f"{'wide ' * wide}rooms {number}")
    first = max(low_ft, 24), high_ft
    done = [(100, 100, 100 + rng.randint(*first), 100 + rng.randint(*first))]
    want = rng.randint(7, 9)
    while len(done) < want:
        a, b, c, d = rng.choice(done)
        w, h = rng.randint(low_ft, high_ft), rng.randint(low_ft, high_ft)
        if rng.random() < 0.5:  # Left or right of an existing room.
            x = rng.choice((a - w, c))
            y = rng.randint(b - h + 8, d - 8)
        else:
            x = rng.randint(a - w + 8, c - 8)
            y = rng.choice((b - h, d))
        new = (x, y, x + w, y + h)
        if all(new[2] <= q[0] or q[2] <= new[0] or new[3] <= q[1] or q[3] <= new[1] for q in done):
            done.append(new)
    left, low = min(q[0] for q in done) - 10, min(q[1] for q in done) - 10
    done = [(a - left, b - low, c - left, d - low) for a, b, c, d in done]
    g.name = f"Practice rooms {number}"
    g.width, g.height = (float(max(q[i] for q in done) + 10) for i in (2, 3))
    box = lambda a, b, c, d, *z: Polygon([(float(x), float(y), *z)
                                          for x, y in ((a, b), (c, b), (c, d), (a, d))])
    g.zones = {f"Room {i + 1}": box(*q, -55.0) for i, q in enumerate(done)}
    g.zone_floor_z = dict.fromkeys(g.zones, 0.0)
    g.zone_ceiling_z = dict.fromkeys(g.zones, 8.0)
    g.zone_visibility_ft, g.boundaries = {}, []
    g.impassable = [box(0, 0, g.width, g.height)]
    for a, b, c, d in rng.sample([q for q in done if min(q[2] - q[0], q[3] - q[1]) >= 22],
                                 k=min(3, sum(min(q[2] - q[0], q[3] - q[1]) >= 22 for q in done))):
        s, t = rng.randint(3, 8), rng.randint(3, 8)
        x, y = rng.randint(a + 6, c - 6 - s), rng.randint(b + 6, d - 6 - t)
        g.impassable.append(box(x, y, x + s, y + t))
    middle = [((a + c) / 2, (b + d) / 2) for a, b, c, d in done]
    ends = max(((p, q) for p in middle for q in middle), key=lambda e: math.dist(*e))
    g.landmarks = {k: Position(*p) for k, p in zip(("one_end", "other_end"), ends)}
    return g


def planned(g, name, courier):
    """Repeatable starting places and factories, spread over the rooms in turn."""
    rng = random.Random(f"plan {name}")
    names = sorted(g.zones)

    def spot(half, apart, taken, room=None):
        for _ in range(20000):
            x, y = rng.uniform(0, g.width), rng.uniform(0, g.height)
            here = clear(g, x, y, half)
            if here and room in (None, here) and all(math.dist((x, y), p[:2]) >= apart for p in taken):
                return round(x, 1), round(y, 1), here
        raise RuntimeError(f"No open floor left in {name}")

    starts = []
    for _ in range(9):
        starts.append(spot(2.1, 6, starts))
    who = ("freight_spider", "freight_master_goblin", "cave_rat_1", "cave_rat_2",
           "cave_cricket_1", "cave_cricket_2", "pen_lizard_1", "pen_lizard_2", "pen_lizard_3")
    factories = {}
    for kind, count in (("rat", 6), ("cricket", 8)):
        order = rng.sample(names, len(names))
        factories[kind] = [spot(1.1, 0, (), order[i % len(order)]) for i in range(count)]
    return dict(starts={k: p[:2] for k, p in zip(who, starts)}, factories=factories,
                courier=courier)


@lru_cache(maxsize=None)
def _place(name):
    if name[0] in "gw":
        g, courier = generated(int(name[1:]), name[0] == "w"), ("one_end", "other_end")
    else:
        g = authored(int(name[0]))
        if name.endswith("m"):
            g = mirrored(g)
        if name == "3":
            # Chainworks slopes, which the fast retina cannot draw, so level it. The
            # automatic walls have no doors and seal four of the six rooms, so keep only
            # the two authored obstacles. The temporal webbing is story magic that would
            # stop animals entering most of the level.
            corners = g.zones["Chainworks"].vertices
            corners[:] = [(x, y, -95.0) for x, y, _ in corners]
            g.boundaries = []
            g.impassable = g.impassable[:2]
        courier = {"2": ("gate_of_two_peoples_entrance", "broken_lift_shaft"),
                   "3": ("stairway_threshold", "avenue_threshold"),
                   "4": ("throne_of_seven_chains", "stairs_from_city_entrance")}[name[0]]
    return g, LEVELS.get(name) or planned(g, name, courier)


def rooms(name):
    """(rooms, plan). "2", "3" and "4" are authored, "2m" and "4m" mirrored, "g7" generated,
    "w7" generated with large rooms."""
    g, plan = copy.deepcopy(_place(str(name)))
    from models.space_time import Position  # Importable once the game is located.

    # The runner finds the courier's stops by their Level 2 names.
    for here_name, here in zip(
        ("gate_of_two_peoples_entrance", "broken_lift_shaft"),
        [copy.copy(g.landmarks[k]) for k in plan["courier"]],
    ):
        g.landmarks[here_name] = here
    starts = {k: Position(*p) for k, p in plan["starts"].items()}
    starts["freight_shadowbeast"] = g.landmarks["gate_of_two_peoples_entrance"]
    g.starting_positions = starts
    return g, plan


class TorsoMouths(dict):
    """Spider mouths at the front of the drawn torso instead of the bounding box.

    The box includes the legs, so its front edge is 2 ft ahead of an adult's middle, out
    at the leg tips. The torso ends 0.8 ft ahead. Reach stays 5 ft from the mouth.
    Read through the body, so young spiders' mouths move as they grow.
    """

    def __init__(self, world):
        super().__init__(world.sockets)
        self.world = world

    def __getitem__(self, cid):
        from models.body_geometry import ActionSocket

        held, w = super().__getitem__(cid), self.world
        if cid not in w.spiders:
            return held
        b = w.bodies[cid]
        front = 2 * radius(b) / 3  # Half the torso's length, as `visual_pose` draws it.
        return dict(held, bite=ActionSocket((front, 0, b.height / 2), (1, 0, 0)))


def run_in(folder, layout, seed, place="2", moving=False, mouth=None, cricket=None,
           snakes=False, monitor=False, shade=False):
    """`moving` leaves out the chained lizards and the goblin, who never wakes.

    `mouth` is "torso", or "box" for the position used before 2026-12-29. By default
    `moving` runs use the torso and the older tests keep the box. `cricket` is "small"
    (a rat's size, food unchanged) or "authored" (1 x 2 x 1 ft), with the same default.
    `snakes` adds rattlesnakes, see `snakes.py`. `monitor` adds a hunting lizard, see `monitor.py`.
    `shade` adds a hunting shadowbeast, see `shade.py`.
    """
    prepare()
    r = _run_in(folder, layout, seed, place, moving, snakes, monitor, shade)
    r.beasts = []
    if snakes:
        from .snakes import Den

        r.den = Den(r)
        r.beasts.append(r.den)
    if monitor:
        from .monitor import Lair

        r.lair = Lair(r)
        r.beasts.append(r.lair)
    if shade:
        from .shade import Gloom

        r.gloom = Gloom(r)
        r.beasts.append(r.gloom)
    if (mouth or ("torso" if moving else "box")) == "torso":
        r.world.sockets = TorsoMouths(r.world)
    if (cricket or ("small" if moving else "authored")) == "small":
        from models.body_geometry import Body, body_sockets

        for cid in r.world.prey_roots:  # Replacements copy these.
            if cid.startswith("cave_cricket"):
                r.world.bodies[cid] = Body(0.5, 1, 0.5, "dJEPA-5A half-size cricket")
                r.world.sockets[cid] = body_sockets(r.world.bodies[cid])
    return r


def _run_in(folder, layout, seed, place, moving, snakes=False, monitor=False, shade=False):
    place = str(place)
    if place == "2" and not (moving or snakes or monitor or shade):
        return world_run(folder, layout, seed)
    from spider_sim import ecology

    load = ecology.configure_from_md
    g, plan = rooms(place) if place != "2" else (None, None)

    def moved(path):
        config = load(path)
        if g is not None:
            config.scene_geometry = g
            config.items.clear()  # Level 2's props and authored webs stay on Level 2.
        if moving:
            for cid in [c for c in config.characters if c.startswith(STILL)]:
                del config.characters[cid]
                config.scene_geometry.starting_positions.pop(cid, None)
        if snakes:
            from .snakes import add

            add(config, seed)
        if monitor:
            from .monitor import add as add_monitor

            add_monitor(config, seed)
        if shade:
            from .shade import add as add_shade

            add_shade(config, seed)
        return config

    with patch.object(ecology, "configure_from_md", moved):
        r = world_run(folder, layout, seed)
    if g is None:
        return r
    w = r.world
    w.messengers.stops = {
        k: (x, y, g.zone_at(g.landmarks[name])) for (k, (x, y, _)), name in zip(
            w.messengers.stops.items(), ("gate_of_two_peoples_entrance", "broken_lift_shaft"))}
    w.positions[w.messengers.actor] = w.messengers.stops[w.messengers.origin]
    if w.sources:
        w.sources.layout = {k: v[: len(v) // 2] if layout == "B" else v
                            for k, v in plan["factories"].items()}
    return r
