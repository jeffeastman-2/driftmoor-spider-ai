from dataclasses import replace
from .inspect_frames import containers, origin, moved, reduced
from .witness import positive_ray
from spider_sim.retina import Pose, Orientation, render
from models.body_geometry import Body
from models.space_time import SceneGeometry, Polygon, Position


def test_containment_is_not_just_contact():
    g = SceneGeometry("room", "room", 0, 60, 60, Position(0, 0))
    g.zones = {"room": Polygon([(-20, -20), (20, -20), (20, 20), (-20, 20)])}
    eye = Pose((0, 0, 0), Body(2, 2, 1, "fixture"), Orientation(), 30)
    other = Pose((1.8, 0, 0), Body(4, 2, 2, "fixture"), Orientation(heading=90), 30)
    poses = {"me": eye, "freight_spider": other}
    assert containers(poses, "me", origin(eye)) == (["freight_spider"], [])
    assert not positive_ray(g, poses, "me")
    assert positive_ray(g, {"me": eye}, "me")
    fixed = {**poses, "freight_spider": reduced(other)}
    assert positive_ray(g, fixed, "me")
    assert poses["freight_spider"].body.width == 4
    shifted = moved(eye)
    assert origin(shifted) == (0.7, 0, 0.75)
    poses["freight_spider"] = replace(other, anchor=(2.1, 0, 0))
    assert containers(poses, "me", origin(eye)) == ([], [])
    assert containers(poses, "me", origin(shifted))[0]
    assert render(g, (poses, []), "me")["forward"]["depth"][2][9] > 0


def test_other_bodies_remain_opaque():
    p = Pose((0, 0, 0), Body(2, 2, 1, "fixture"), Orientation(roll=180), 30)
    poses = {"me": p, "cave_rat": p, "freight_spider": p}
    assert containers(poses, "me", origin(p)) == (
        ["cave_rat", "freight_spider"],
        ["cave_rat", "freight_spider"],
    )
