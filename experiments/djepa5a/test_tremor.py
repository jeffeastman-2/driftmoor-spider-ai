import numpy as np
import torch

from .tremor import FEET, SIZE, Tremor


def quiet(tmp_path, seed=99101):
    from .places import run_in

    return run_in(tmp_path / "live", "A", seed, "4", True)


def walk(r, cid, frm, to):
    """Feel one creature's walk while everything else stands still."""
    me, w = "freight_spider", r.world
    t = Tremor(r)
    x, y, z = w.positions[me]
    w.positions[cid] = (x + frm[0], y + frm[1], z)
    r.round = 1
    t.feel(me)
    w.positions[cid] = (x + to[0], y + to[1], z)
    r.round = 2
    values, felt = t.feel(me)
    return values.reshape(3, 8), felt


def test_direction_distance_and_silence(tmp_path):
    r = quiet(tmp_path)
    w, rat = r.world, "cave_rat_1"
    heading = w.orientations["freight_spider"].heading
    for side in (0, 90, 180, 270):
        a = np.radians(heading - side)  # Right of the heading is positive.
        far = np.array((np.cos(a), np.sin(a)))
        light, heavy, patter = walk(r, rat, far * 20, far * 15)[0]
        guess = np.degrees(np.angle((light * np.exp(1j * np.radians(FEET))).sum()))
        assert abs((guess - side + 180) % 360 - 180) < 25
        assert light.max() > 3 * max(heavy.max(), patter.max())
    near = walk(r, rat, (10, 0), (5, 0))[0][0].max()
    assert near > walk(r, rat, (45, 0), (40, 0))[0][0].max() > 0
    still, felt = walk(r, rat, (10, 0), (10, 0))
    assert still.max() < 0.25 and not felt
    assert not walk(r, rat, (70, 0), (65, 0))[1]
    w.active.discard(rat)  # Dead.
    assert not walk(r, rat, (10, 0), (5, 0))[1]


def test_kinds_and_repeat_reads(tmp_path):
    r = quiet(tmp_path)
    me = "freight_spider"
    assert walk(r, "freight_shadowbeast", (20, 0), (15, 0))[0].max(1).argmax() == 1
    assert walk(r, "freight_spider_female", (20, 0), (15, 0))[0].max(1).argmax() == 2
    # Rats and crickets cannot be told apart by one step.
    rat = walk(r, "cave_rat_1", (20, 0), (15, 0))[0]
    cricket = walk(r, "cave_cricket_1", (20, 0), (15, 0))[0]
    assert np.abs(rat - cricket).max() < 0.1
    t = Tremor(r)
    r.round = 5
    assert t.feel(me)[0] is t.feel(me)[0]


def test_new_feet_change_nothing_until_trained_and_mute_feet_never_do():
    from .brain import Brain, add_touch
    from .record import INNER

    torch.manual_seed(0)
    n = len(INNER)
    old = Brain(paint=True, color=True, senses=n)
    saved = dict(config=old.config, frame=False, state=old.state_dict())
    depth, silk, paint = torch.rand(1, 3, 4500), torch.zeros(1, 3, 4500), torch.rand(1, 3, 4500, 3)
    x = torch.rand(1, 3, n + SIZE)
    y = torch.cat((x[..., :n], torch.rand(1, 3, SIZE)), -1)
    before = old(depth, silk, x, color=paint)[0]
    for feel in (True, False):
        new = add_touch(saved, feel)
        net = Brain(**new["config"])
        net.load_state_dict(new["state"])
        after = net(depth, silk, x, color=paint)[0]
        assert all(torch.allclose(before[k], after[k], atol=1e-5) for k in before)
        for p in (net.shake.weight, net.heed.weight, net.inner[0].weight):
            torch.nn.init.normal_(p)
        a, b = (net(depth, silk, v, color=paint)[0]["travel"] for v in (x, y))
        assert torch.equal(a, b) != feel


def test_coach_follows_footsteps_only_when_nothing_is_in_view_and_the_way_is_open(tmp_path):
    from .practise import in_view

    r = quiet(tmp_path)
    w, me = r.world, "freight_spider"
    from .places import clear

    x, y, z = w.positions[me]
    while clear(w.geometry, x + 1, y, 2):  # Stand beside a wall.
        x += 1
    w.positions[me] = (x, y, z)
    for cid in w.active - {me, "cave_rat_1"}:
        w.positions[cid] = (x + 500, y, z)
    obs = lambda: w.observation_for(me)
    results = set()
    for side in range(0, 360, 15):
        step = np.array((np.cos(np.radians(side)), np.sin(np.radians(side))))
        walk(r, "cave_rat_1", step * 50, step * 45)
        r.tremor = Tremor(r)
        r.tremor.before[me] = {me: (x, y), "cave_rat_1": (x + step[0] * 50, y + step[1] * 50)}
        r.round += 1
        told = in_view(r, me, obs(), True)["contacts"]
        assert not in_view(r, me, obs(), False)["contacts"]
        results.add(len(told))
        for c in told:  # Rounded, never exact.
            assert c["range_ft"] % 10 == 0 and c["body_dimensions_ft"] == [0.5, 1.0, 0.5]
    assert results == {0, 1}  # Open one way, walled another.
