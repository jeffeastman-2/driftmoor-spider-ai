"""Every set of rooms must be playable, flat and otherwise the same game as Level 2."""

import numpy as np
import pytest

from experiments.djepa3a0.state import step
from spider_sim.retina_batch import _scene

from .places import clear, rooms, run_in
from .record import ROOMS, WIDE

ALL = ["3", *(p for v in WIDE.values() for p in v if p != "2")]


def connected(g):
    """Every room can be walked to on a one-foot grid."""
    from models.space_time import Position

    from .places import rock

    rocks = rock(g)
    spots = {(x, y) for x in range(int(g.width) + 1) for y in range(int(g.height) + 1)
             if g.zone_at(p := Position(x + 0.5, y + 0.5)) and not any(r.contains(p) for r in rocks)}
    todo, seen = [next(iter(spots))], set()
    while todo:
        x, y = here = todo.pop()
        if here in spots and here not in seen:
            seen.add(here)
            todo += [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    return {g.zone_at(Position(x + 0.5, y + 0.5)) for x, y in seen} == set(g.zones)


def test_places_are_flat_joined_and_on_open_floor():
    for name in ("4", *ALL):
        g, plan = rooms(name)
        assert _scene(g) is not None, name  # The fast retina accepts only flat rooms.
        assert connected(g), name
        assert all(clear(g, x, y) for x, y in plan["starts"].values()), name
        for x, y, room in sum(plan["factories"].values(), []):
            assert clear(g, x, y, 1) == room, name


def test_level_three_is_not_practised_on():
    assert not any(p.startswith("3") or p[1:] in map(str, range(41, 47)) for v in WIDE.values() for p in v)


def test_rooms_differ():
    shapes = {str([z.vertices for z in rooms(p)[0].zones.values()]) for p in ("4", *ALL)}
    assert len(shapes) == len(set(("4", *ALL)))


@pytest.mark.parametrize("place", ["4", "3", "4m", "g5", "w5"])
def test_rooms_run_and_prey_return_at_factories(tmp_path, place):
    r = run_in(tmp_path / "b", "B", 99011, place, moving=place != "4")
    w = r.world
    plan = rooms(place)[1]["factories"]
    births, eaten = [], 0
    for _ in range(150):
        for q in step(r):
            if q["actor"] in w.spiders:
                eaten += q["result"].get("consumed") or 0
        births += w.last_births
        assert all(p[2] in w.geometry.zones for k, p in w.positions.items() if k in w.active)
    assert eaten > 0 and births and w.messengers.sent >= 1
    for kind, i, _, x, y in w.sources.events:
        sx, sy, _ = plan[kind][i]
        assert i < len(plan[kind]) // 2 and (x - sx) ** 2 + (y - sy) ** 2 <= 16
    if place != "4":
        assert not any(c.startswith(("pen_lizard", "freight_master")) for c in w.positions)


def test_level_two_is_untouched(tmp_path):
    from .record import world_run

    a, b = world_run(tmp_path / "a", "B", 99012), run_in(tmp_path / "b", "B", 99012)
    for _ in range(15):
        step(a), step(b)
    assert a.world.positions == b.world.positions and a.world.hunger == b.world.hunger


def test_looking_does_not_disturb_the_game_and_species_colors_are_distinct(tmp_path):
    from .aim import View
    from .appearance import FLOOR, WALL, authored, coat, colors

    a, b = (run_in(tmp_path / k, "A", 99013, "4", True) for k in "ab")
    for _ in range(20):
        v = View(a.world, a.visible_positions(), "freight_spider")
        one = colors(a.world, v)
        assert (one == colors(a.world, v)).all() and one.shape == (4500, 3)
        step(a), step(b)
    assert a.world.positions == b.world.positions
    kinds = ("cave_rat_1", "cave_cricket_1", "freight_spider", "freight_shadowbeast")
    who = b.world.config.characters
    tones = [np.array(authored(who[k].identity)) for k in kinds] + [WALL, FLOOR]
    for i, p in enumerate(tones):
        assert all(np.linalg.norm(p - q) > 0.2 for q in tones[:i])
    one, two = coat(b.world, "cave_rat_1")[0], coat(b.world, "cave_rat_2")[0]
    assert 0 < np.linalg.norm(one - two) < 0.15  # Same species, slightly different animals.
