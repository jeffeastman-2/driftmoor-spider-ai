import pytest
from spider_sim.retina import Pose, capture, render, ray_box
from models.body_geometry import Body, Orientation
from models.space_time import Polygon, Position, SceneGeometry


def test_fields():
    g = SceneGeometry("room", "room", 0, 80, 80, Position(0, 0))
    g.zones = {"room": Polygon([(-40, -40), (40, -40), (40, 40), (-40, 40)])}

    def pose(x, heading=0):
        return Pose((x, 0, 0), Body(2, 4, 2, "test"), Orientation(heading=heading), 30)

    poses = {"eye": pose(0), "far": pose(12), "near": pose(6, 90), "behind": pose(-7)}
    frame = (poses, [((2, -1, 0), (3, 1, 2))])
    view = render(g, frame, "eye")
    front, rear = view["forward"], view["rear"]
    assert [len(row) for row in front["depth"]] == [19] * 5
    assert [len(row) for row in rear["depth"]] == [9] * 3
    assert front["depth"][2][9] == 5
    assert front["silk"][2][9]
    assert front["depth"][4][9] == pytest.approx(2)
    assert front["depth"][0][0] == pytest.approx(14)
    assert rear["depth"][1][4] == 5
    from .spectator import spectator_view

    annotated = spectator_view(
        g,
        frame,
        "eye",
        {"near": "Ms Spider"},
        {"near": "female"},
        resolution="original",
    )
    assert annotated["objects"]["near"] == {"name": "Ms Spider", "kind": "female"}
    assert annotated["forward"]["hits"][2][9] == "near"
    assert annotated["forward"]["hits"][4][9] == "Floor"
    assert annotated["forward"]["hits"][0][0] == "Ceiling"
    assert annotated["rear"]["hits"][1][4] == "behind"
    assert not annotated.pop("occluded")
    annotated.pop("objects")
    for side in ("forward", "rear"):
        annotated[side].pop("hits")
    assert annotated == view == render(g, frame, "eye")
    poses["eye"] = pose(0, 180)
    assert render(g, frame, "eye")["rear"]["silk"][1][4]
    g.impassable = [Polygon([(1, -2), (1, 2), (2, 2), (2, -2)])]
    rear = render(g, frame, "eye")["rear"]
    assert rear["depth"][1][4] == 1
    assert not rear["silk"][1][4]


def test_parallel_and_overlap():
    for y, expected in [(0, 0), (2, 30)]:
        assert ray_box((0, y, 0), (1, 0, 0), (-1, -1, -1), (1, 1, 1), 30) == expected


def test_passive_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTMOOR_WORLD_DB", str(tmp_path / "world.sqlite3"))
    from experiments.djepa3a0.state import start, step, restore, freeze
    from experiments.djepa3a0.verify import check
    from experiments.djepa3a.run import allow_deferred

    baseline = start(tmp_path / "run", "B", 691)
    allow_deferred(baseline)
    baseline.world.allow_prey_overlap = True
    observed, _ = restore(freeze(baseline))
    w = observed.world
    from spider_sim.retina_grids import render_grid

    from spider_sim.retina_batch import render_batch

    original = capture(w, observed.visible_positions())
    first = render(w.geometry, original, "freight_spider")
    for _ in range(100):
        assert step(baseline) == step(observed)
        frame = capture(w, observed.visible_positions())
        render(w.geometry, frame, "freight_spider")
        if observed.round in (1, 50, 90, 100):
            render_batch(
                w.geometry, frame, sorted(set(w.spiders) & w.active), workers=4
            )
        if observed.round == 50:
            for step_size, area in [
                (4, False),
                (2, False),
                (1, False),
                (4, True),
                (2, True),
            ]:
                render_grid(w.geometry, frame, "freight_spider", step_size, area=area)
    assert render(w.geometry, original, "freight_spider") == first
    check(baseline, observed)


def test_full_spectator_labels_and_occlusion():
    from .spectator import spectator_view
    from spider_sim.retina_grids import grid
    from spider_sim.retina import _render

    g = SceneGeometry("room", "room", 0, 100, 100, Position(0, 0))
    g.zones = {"room": Polygon([(-50, -50), (50, -50), (50, 50), (-50, 50)])}
    pose = Pose((0, 0, 0), Body(2, 3, 2, "test"), Orientation(heading=17, pitch=5), 30)
    target = Pose((6, 2, 0), pose.body, Orientation(), 30)
    for other in (target, pose):
        frame = ({"eye": pose, "other": other}, [((2, -3, 0), (3, 3, 2))])
        data = spectator_view(g, frame, "eye", {"other": "Neighbor"}, {"other": "male"})
        expected = []
        original = _render(g, frame, "eye", fields=grid(2), observer_hits=expected)
        assert data.pop("occluded") == (other == pose)
        assert data.pop("objects")["other"]["name"] == "Neighbor"
        assert [
            h
            for side in ("forward", "rear")
            for row in data[side].pop("hits")
            for h in row
        ] == expected
        assert data == original
        assert len(expected) == 4500
        if other != pose:
            assert "No hit within range" in expected
