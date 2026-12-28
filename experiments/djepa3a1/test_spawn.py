import math
import pytest
from experiments.test_lifecycle import world_and_policies
from experiments.djepa2g1.factories import Sources, replace_with_sources
from models.space_time import Position


@pytest.mark.parametrize("layout", "ABC")
@pytest.mark.parametrize("root", ["cave_rat_1", "cave_cricket_1"])
def test_occupied_spawn(layout, root):
    w, _ = world_and_policies()
    w.allow_prey_overlap = True
    src = Sources(layout) if layout != "A" else None
    state = w.spawn_random.getstate()
    body = w.bodies[root]
    expected = (
        src.birthplace(w, root)
        if src
        else w.random_floor_position(body, avoid_creatures=False)
    )
    w.spawn_random.setstate(state)
    w.positions["freight_spider"] = expected
    w.config.characters[root].character.current_hp = 0
    births = replace_with_sources(w, type(w).replace_dead_prey, src)
    assert len(births) == 1
    x, y, z = w.positions[births[0]["actor"]]
    assert (x, y, z) == expected
    if src:
        kind, i, *_ = src.events[-1]
        assert math.dist((x, y), src.layout[kind][i][:2]) <= 4
    for dx in (-body.width / 2, 0, body.width / 2):
        for dy in (-body.depth / 2, 0, body.depth / 2):
            p = Position(x + dx, y + dy)
            assert w.geometry.zones[z].contains(p)
            assert not any(
                o.contains(p)
                for o in w.geometry.impassable
                if not all(
                    o.contains(zone.centroid()) for zone in w.geometry.zones.values()
                )
            )
    w.spawn_random.setstate(state)
    w.allow_prey_overlap = False
    occupied = src.birthplace(w, root) if src else w.random_floor_position(body)
    assert occupied != expected


def test_overlap_does_not_allow_rock():
    w, _ = world_and_policies()
    w.allow_prey_overlap = True
    src = Sources("B")
    src.layout["rat"] = [(23, 63, "Cistern")]
    with pytest.raises(RuntimeError, match="blocked"):
        src.birthplace(w, "cave_rat_1")
