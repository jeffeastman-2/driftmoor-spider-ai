from types import SimpleNamespace
import math
import pytest
from spider_sim.torso import Torsos, clip, visual_pose
from spider_sim.retina import Pose, Orientation, add
from models.body_geometry import Body


def test_first_contact_and_escape():
    origin = (0, 0, "")
    end = (30, 0, "")
    obstacles = [((12, 0, ""), 1), ((6, 0, ""), 1)]
    assert clip(origin, end, 1, obstacles)[0] == pytest.approx(4)
    assert clip(origin, end, 1, reversed(obstacles))[0] == pytest.approx(4)
    assert clip(origin, end, 1, [((0, 2, ""), 1)]) == end
    assert clip(origin, end, 1, [((-2, 0, ""), 1)]) == end
    assert clip(origin, end, 1, [((2, 0, ""), 1)])[:2] == origin[:2]
    assert clip(origin, end, 1, [((6, 1, ""), 1)])[0] == pytest.approx(6 - math.sqrt(3))


def test_growth_and_nursery():
    adult = Body(4, 4, 2, "adult")
    baby = Body(1, 1, 0.5, "baby")
    world = SimpleNamespace(
        spiders=["a", "b"],
        active={"a", "b"},
        bodies={"a": adult, "b": baby},
        positions={"a": (0, 0, ""), "b": (1.6, 0, "")},
    )
    physics = Torsos(world)
    assert physics.clear_birth(world, 0, 1.6, baby)
    assert not physics.clear_birth(world, 0, 1.3, baby)
    world.bodies["b"] = adult
    physics.fit(world)
    assert physics.radii["b"] == pytest.approx(0.4)
    world.positions["b"] = (3, 0, "")
    physics.fit(world)
    assert physics.radii["b"] == pytest.approx(1.2)
    world.active.remove("a")
    assert physics.move(world, "b", world.positions["b"], (-1, 0, "")) == (-1, 0, "")


def test_tilted_box_stays_inside_disk():
    p = Pose(
        (1, 2, -55), Body(4, 4, 2, "leg span"), Orientation(heading=45, pitch=60), 30
    )
    q = visual_pose(p, 1.2)
    assert add(
        q.anchor, q.orientation.rotate((0, 0, q.body.height / 2))
    ) == pytest.approx((1, 2, -54))
    assert math.hypot(q.body.width, q.body.depth, q.body.height) / 2 < 1.2
    assert p.body.width == 4


def test_headless_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTMOOR_WORLD_DB", str(tmp_path / "world.sqlite3"))
    from experiments.djepa3a0.state import start, step, freeze, restore
    from experiments.djepa3a.run import allow_deferred
    from experiments.djepa3a0.verify import check as verify
    from .frames import check

    r = start(tmp_path / "live", "B", 85104)
    allow_deferred(r)
    w = r.world
    assert not hasattr(w, "torsos")
    w.allow_prey_overlap = True
    w.torsos = Torsos(w)
    for _ in range(80):
        step(r)
    copy, _ = restore(freeze(r))
    for _ in range(12):
        assert step(r) == step(copy)
        check(w, sorted(set(w.spiders) & w.active))
    assert w.torsos.stats["contacts"] > 0
    assert w.torsos.radii == copy.world.torsos.radii
    verify(r, copy)
