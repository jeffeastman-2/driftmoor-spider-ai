import numpy as np
import pytest

from .aim import View, angles, command, describe, rays, unit
from .tremor import SIZE
from .record import INNER, Recorder, inner, world_run


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTMOOR_WORLD_DB", str(tmp_path / "world.sqlite3"))
    return world_run(tmp_path / "live", "B", 87001)


def test_angles_round_trip():
    for az, el in [(0, 0), (90, 10), (-135, -20), (179, 5)]:
        assert angles(unit(az, el)) == pytest.approx((az, el))
    assert unit(90, 0)[1] == pytest.approx(-1)  # Right is negative left.
    assert rays().shape == (4500, 3)


def test_recording_leaves_simulation_unchanged(tmp_path, monkeypatch):
    from experiments.djepa3a0.state import freeze, restore, step

    monkeypatch.setenv("DRIFTMOOR_WORLD_DB", str(tmp_path / "world.sqlite3"))
    run = world_run(tmp_path / "live", "B", 87102)  # Hatches at turn 83.
    twin, _ = restore(freeze(run))
    rec = Recorder(run)
    for _ in range(110):
        rows = step(run, rec)
        rec.finish(rows)
        assert rows == step(twin)
    assert run.world.juveniles
    assert {len(x["inner"]) for x in rec.rows} == {len(INNER) + SIZE}


def test_direction_finds_same_target(run):
    w = run.world
    cid = "freight_spider"
    prey = next(iter(w.prey_roots))
    x, y, zone = w.positions[cid]
    for dx, dy in [(4, 0), (0, -4), (-4, 1)]:
        w.positions[prey] = (x + dx, y + dy, zone)
        view = View(w, run.visible_positions(), cid)
        cmd = {"action": "attack", "target": w.tokens[cid][prey]}
        act = describe(w, view, cmd)
        assert set(act) == {"action", "azimuth", "elevation"}
        assert command(w, view, act) == cmd
        away = dict(act, azimuth=act["azimuth"] + 60)
        assert command(w, view, away) != cmd


def test_move_faces_travel_and_levels_body(run):
    from models.body_geometry import Orientation

    w, cid = run.world, "freight_spider"
    w.orientations[cid] = Orientation(heading=30, pitch=-70)
    view = View(w, run.visible_positions(), cid)
    cmd = command(w, view, {"action": "move", "azimuth": 20, "distance_ft": 2})
    assert cmd["heading_deg"] == pytest.approx(10)
    w.act(cid, cmd)
    assert w.orientations[cid] == Orientation(heading=10)


def test_inner_senses_ignore_other_creatures(run):
    w, cid = run.world, "freight_spider"
    view = View(w, run.visible_positions(), cid)
    obs = w.observation_for(cid)
    obs["self"].update(speed_ft=30, max_hp=26)
    full = inner(w, view, obs, None)
    assert full == inner(w, view, dict(obs, contacts=[], food_in_view=[]), None)
    assert np.isfinite(full).all()


def test_live_brain_reads_only_senses(run, tmp_path):
    """Hiding every contact and tag from the policy must not change its choice."""
    import torch

    from .brain import Brain
    from .live import ACTOR, VisualPolicy

    torch.manual_seed(1)
    net = Brain()
    torch.save(dict(config=net.config, frame=False, state=net.state_dict()), tmp_path / "b.pt")
    obs = run.world.observation_for(ACTOR)
    obs["self"].update(speed_ft=30, max_hp=26)
    a = VisualPolicy(run, ACTOR, tmp_path / "b.pt")
    b = VisualPolicy(run, ACTOR, tmp_path / "b.pt")
    a.choose(obs)
    b.choose(dict(obs, contacts=[], food_in_view=[], own_webs_in_view=[]))
    assert a.act == b.act
    assert torch.equal(a.hidden, b.hidden)


def test_ring_columns_match_retinal_azimuths():
    import torch

    from .brain import center, column

    az = torch.tensor([-89.0, -1.0, 1.0, 89.0, 91.0, 179.0, -179.0, -91.0])
    assert column(az).tolist() == [0, 22, 22, 44, 45, 67, 67, 89]
    assert ((center(column(az)) - az + 180) % 360 - 180).abs().max() <= 2


def test_coach_advises_from_the_pupils_heading(run):
    """With nothing in sight, a roaming coach says "carry on", whatever it did before."""
    from .live import ACTOR
    from .practise import follow

    coach = run.policies[ACTOR]
    coach.hunter.locomotion.roam_heading = 0.0
    obs = {"self": {"heading_deg": 140.0, "local_clearance_ft": [10.0] * 8}}
    follow(coach, obs, {"action": "move", "heading_deg": 140.0, "distance_ft": 5.0})
    cmd, _ = coach.hunter.locomotion.roam(obs)
    assert abs(cmd["heading_deg"] - 140) <= 4


def test_flat_floor_does_not_stand_out(run):
    """Bare floor reads zero, so whatever remains is something."""
    import torch

    from .brain import ground
    from .live import ACTOR

    w = run.world
    view = View(w, run.visible_positions(), ACTOR)
    obs = w.observation_for(ACTOR)
    obs["self"].update(speed_ft=30, max_hp=26)
    senses = torch.tensor([inner(w, view, obs, None)], dtype=torch.float32)
    depth = torch.tensor(view.depth / view.limit, dtype=torch.float32)[None]
    raised, height = ground(depth, senses, torch.tensor(rays(), dtype=torch.float32))
    floor = torch.from_numpy(view.hits == "Floor")[None]
    wall = torch.from_numpy(view.hits == "Wall")[None]
    assert floor.any() and raised[floor].max() < 1e-3 and height[floor].abs().max() < 1e-2
    assert wall.any() and height[wall].max() > 0.3


def test_only_the_color_brain_reads_paint():
    import torch

    from .brain import Brain
    from .record import INNER

    n = len(INNER)
    depth, silk = torch.rand(1, 2, 4500), torch.zeros(1, 2, 4500)
    inner, paint = torch.zeros(1, 2, n), torch.rand(1, 2, 4500, 3)
    for color in (True, False):
        torch.manual_seed(0)
        net = Brain(paint=True, color=color, senses=n)
        a = net(depth, silk, inner, color=paint)[0]["act"]
        b = net(depth, silk, inner, color=1 - paint)[0]["act"]
        assert torch.equal(a, b) != color


def test_coach_only_advises_bites_that_can_land():
    from types import SimpleNamespace

    from .practise import make_room
    from models.body_geometry import ActionSocket, Body, Orientation

    rat = Body(0.5, 1, 0.5, "test")
    for front in (2.0, 0.8):  # Old and new mouth.
        w = SimpleNamespace(
            positions={"me": (0, 0, "")}, orientations={"me": Orientation(), "rat": Orientation()},
            bodies={"rat": rat}, _target=lambda *_: "rat",
            sockets={"me": {"bite": ActionSocket((front, 0, 1), (1, 0, 0))}})
        bite = {"action": "attack", "target": "x"}
        w.positions["rat"] = (0.3, 0, "")
        step = make_room(w, "me", bite)
        assert step["action"] == "move" and step["heading_deg"] == 180
        w.positions["rat"] = (0.3 + step["distance_ft"], 0, "")
        assert make_room(w, "me", bite) == bite
        w.positions["rat"] = (front + 6.5, 0, "")
        step = make_room(w, "me", bite)
        assert step["heading_deg"] == 0
        w.positions["rat"] = (front + 6.5 - step["distance_ft"], 0, "")
        assert make_room(w, "me", bite) == bite


def test_mouth_follows_the_torso_as_spiders_grow(tmp_path):
    from .places import run_in

    r = run_in(tmp_path / "a", "A", 99101, "4", True)
    w = r.world
    assert abs(w.sockets["freight_spider"]["bite"].origin[0] - 0.8) < 1e-9
    assert run_in(tmp_path / "b", "A", 99101, "4", True, mouth="box").world.sockets[
        "freight_spider"]["bite"].origin[0] == 2
    from models.body_geometry import Body

    for span in (1, 2, 3, 4):  # A growing spider keeps its mouth on its torso.
        w.bodies["freight_spider"] = Body(span, span, span / 2, "spiderling")
        front = w.sockets["freight_spider"]["bite"].origin[0]
        assert abs(front - 0.2 * span) < 1e-9


def test_bite_direction_finds_prey_when_the_body_is_tipped(tmp_path):
    from models.body_geometry import Orientation

    from .aim import View
    from .live import low
    from .places import run_in

    r = run_in(tmp_path / "a", "A", 99101, "4", True)
    w, me, rat = r.world, "freight_spider", "cave_rat_1"
    x, y, z = w.positions[me]
    w.positions[rat] = (x + 4.5, y, z)
    for pitch in (0, 10, 20, 30):
        w.orientations[me] = Orientation(heading=0, pitch=pitch)
        view = View(w, r.visible_positions(), me)
        assert len(view.seen(rat))
        assert view.at(0, low(view, 0)) == rat, pitch
