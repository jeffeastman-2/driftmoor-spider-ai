import pytest
from spider_sim.retina import Pose, Orientation, Position
from spider_sim.retina_batch import render_batch, _library
from spider_sim.retina_grids import render_grid
from models.body_geometry import Body
from models.space_time import Polygon, SceneGeometry


def fixture():
    g = SceneGeometry("room", "room", 0, 60, 60, Position(0, 0))
    g.zones = {
        "left": Polygon([(-22, -21), (0, -21), (0, 21), (-22, 21)]),
        "right": Polygon([(0, -21), (20, -21), (20, 21), (0, 21)]),
    }
    g.impassable = [Polygon([(4, 2), (7, 3), (8, 6), (4, 7)])]
    b = Body(2, 3, 2, "test")
    p = {
        "a": Pose((-2, 1, 0), b, Orientation(heading=8, pitch=-6), 30),
        "b": Pose((3, 0, 5), b, Orientation(heading=147, roll=180), 30),
        "c": Pose((1, -5, 0), b, Orientation(roll=18, pitch=13, heading=61), 30),
    }
    return g, (p, [((2, -2, 0), (4, 2, 4))])


def test_order_and_fallback():
    g, f = fixture()
    assert render_batch(g, f, []) == []
    with pytest.raises(ValueError):
        render_batch(g, f, ["a"], workers=0)
    g.zone_z_explicit.add("left")
    assert render_batch(g, f, ["a"]) == [render_grid(g, f, "a", 2, native=False)]


@pytest.mark.skipif(
    _library() is None, reason="Run python -m spider_sim.retina_batch to build"
)
def test_native_exact():
    g, f = fixture()
    actors = ["b", "a", "c", "a"]
    refs = [render_grid(g, f, k, 2, native=False) for k in actors]
    assert any(any(row) for row in refs[1]["forward"]["silk"])
    assert render_batch(g, f, actors, workers=1) == refs
    assert render_batch(g, f, actors, workers=4) == refs
    assert render_grid(g, f, "a", 2) == refs[1]
    data = render_batch(g, f, actors, packed=True)
    assert list(data.depth) == [
        d
        for v in refs
        for side in ("forward", "rear")
        for row in v[side]["depth"]
        for d in row
    ]
    f[0]["overlap"] = f[0]["a"]
    assert render_grid(g, f, "a", 2) == render_grid(g, f, "a", 2, native=False)
