"""Level 4 must be playable, flat and otherwise the same game as Level 2."""

from experiments.djepa3a0.state import step
from spider_sim.retina_batch import _scene

from .places import LEVELS, rooms, run_in


def clear(g, x, y, half=2):
    """A whole 4 ft body stands inside one room, off every obstacle."""
    from models.space_time import Position

    rock = [p for p in g.impassable
            if not all(p.contains(z.centroid()) for z in g.zones.values())]
    corners = [Position(x + a, y + b) for a in (-half, 0, half) for b in (-half, 0, half)]
    return (len({g.zone_at(p) for p in corners}) == 1 and g.zone_at(corners[0])
            and not any(r.contains(p) for r in rock for p in corners))


def test_places_are_on_open_floor():
    from models.space_time import Position

    g = rooms(4)
    plan = LEVELS[4]
    assert _scene(g) is not None  # The fast retina accepts only flat rooms.
    for x, y in plan["starts"].values():
        assert clear(g, x, y), (x, y)
    for x, y, room in sum(plan["factories"].values(), []):
        assert clear(g, x, y) and g.zone_at(Position(x, y)) == room


def test_level_four_runs_and_prey_return_at_factories(tmp_path):
    r = run_in(tmp_path / "b", "B", 99011, 4)
    w = r.world
    assert not any("web_bounds" in i.state for i in w.config.items.values())
    births, eaten = [], 0
    for _ in range(150):
        for q in step(r):
            if q["actor"] in w.spiders:
                eaten += q["result"].get("consumed") or 0
        births += [w.positions[b["actor"]] for b in w.last_births]
        assert all(p[2] in w.geometry.zones for k, p in w.positions.items() if k in w.active)
    assert eaten > 0 and births
    kinds = {k for k, *_ in w.sources.events}
    assert kinds <= set(LEVELS[4]["factories"])
    for kind, i, _, x, y in w.sources.events:
        sx, sy, _ = LEVELS[4]["factories"][kind][i]
        assert i < len(LEVELS[4]["factories"][kind]) // 2 and (x - sx) ** 2 + (y - sy) ** 2 <= 16
    assert w.messengers.sent >= 2


def test_level_two_is_untouched(tmp_path):
    from .record import world_run

    a, b = world_run(tmp_path / "a", "B", 99012), run_in(tmp_path / "b", "B", 99012, 2)
    for _ in range(15):
        step(a), step(b)
    assert a.world.positions == b.world.positions and a.world.hunger == b.world.hunger
