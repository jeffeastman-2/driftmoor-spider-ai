import pytest
from spider_sim.retina import gravity, Pose
from spider_sim.retina_grids import grid, render_grid
from models.body_geometry import Body, Orientation
from models.space_time import SceneGeometry, Position, Polygon
from .compare import detail


@pytest.mark.parametrize(
    "pitch,roll,expected",
    [
        (0, 0, (0, 0, -1)),
        (30, 0, (0.5, 0, -0.8660254)),
        (0, 180, (0, 0, 1)),
        (0, 90, (0, -1, 0)),
    ],
)
def test_down(pitch, roll, expected):
    assert gravity(Orientation(pitch=pitch, roll=roll, heading=72)) == pytest.approx(
        expected
    )


def test_grid_and_crop():
    g = SceneGeometry("room", "room", 0, 80, 80, Position(0, 0))
    g.zones = {"room": Polygon([(-40, -40), (40, -40), (40, 40), (-40, 40)])}
    frame = (
        {
            "eye": Pose(
                (0, 0, 0), Body(4, 4, 2, "test"), Orientation(pitch=7, heading=91), 30
            ),
            "rat": Pose(
                (6, 0, 0), Body(0.5, 1, 0.5, "test"), Orientation(heading=10), 30
            ),
        },
        [],
    )
    full = detail(g, frame, "eye", "rat", prune=False)
    assert full == detail(g, frame, "eye", "rat")
    assert full["ray1"] > 0
    for step in (2, 4):
        data = render_grid(g, frame, "eye", step, area=True)
        assert data["gravity"] == gravity(frame[0]["eye"].orientation)
        for side, (a, e) in zip(("forward", "rear"), grid(step)):
            f = data[side]
            assert set(f) == {"depth", "silk", "azimuth", "elevation"}
            assert (f["azimuth"], f["elevation"]) == (a, e)
            assert [len(row) for row in f["depth"]] == [len(a)] * len(e)
