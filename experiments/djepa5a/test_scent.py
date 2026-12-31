from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from .brain import Brain, add_nose
from .scent import KINDS, SIZE, Air
from .tremor import FEET

BOX = NS(width=2, depth=2, height=2)


def air(wall=True):
    """A 60 by 40 ft room, with a wall across the middle that leaves a gap at the far end."""
    a = Air.__new__(Air)
    a.open = np.zeros((22, 32), bool)
    a.open[1:-1, 1:-1] = True
    if wall:
        a.open[1:17, 15] = False
    a.c = np.zeros((len(KINDS), *a.open.shape), np.float32)
    o = a.open.astype(np.float32)
    a.across, a.down = 0.2 * o[:, 1:] * o[:, :-1], 0.2 * o[1:] * o[:-1]
    a.turn, a.now = None, {}
    return a


def test_scent_goes_around_a_wall_and_never_into_it():
    a, clear = air(), air(wall=False)
    for x in (a, clear):
        x.spread([(0, (3, 12), 1.0)], 40)
    assert (a.c[0][~a.open] == 0).all() and (a.c >= 0).all()
    assert 0 < a.c[0, 3, 18] < clear.c[0, 3, 18]  # Behind the wall it is weaker, but there.
    assert a.c[0, 18, 18] > a.c[0, 3, 18]  # Stronger by the gap.
    assert (a.c[1:] == 0).all()


def test_scent_keeps_its_amount_apart_from_fading():
    a = air()
    a.spread([(0, (3, 12), 1.0)])
    before = a.c.sum()
    a.spread([])
    assert a.c.sum() == pytest.approx(0.9 * before, rel=1e-3)


def test_feet_on_the_near_side_smell_more_and_a_carcass_smells_of_meat():
    w = NS(positions={"me": (30, 20, 0), "cave_rat_1": (30, 10, 0)}, orientations={"me": NS(heading=0)},
           food={}, retired_carcasses=set(), active={"me", "cave_rat_1"}, spiders={"me": "female"},
           bodies={"me": BOX, "cave_rat_1": BOX}, seed=1)
    a = air(wall=False)
    a.run = NS(world=w, round=0)
    smell = a.smell("me").reshape(len(KINDS), -1)  # Facing +x, so the rat is on the right.
    fur = smell[KINDS.index("fur")]
    assert fur[-1] > 0.3 and fur[:-1][FEET > 0].min() > fur[:-1][FEET < 0].max()
    assert abs(smell[KINDS.index("spider")][-1]) < 0.1  # Not itself.
    assert a.smell("me") is a.smell("me")  # Once a turn.
    w.active.remove("cave_rat_1")
    w.food["cave_rat_1"] = dict(remaining=0.2, wrap_turns=0)
    a.run.round = 1
    a.smell("me")
    a.run.round = 30
    a.spread(a.sources("me"), 28)
    smell = a.smell("me").reshape(len(KINDS), -1)
    assert smell[KINDS.index("meat")][-1] > 0.3 > smell[KINDS.index("fur")][-1]
    w.food["cave_rat_1"]["remaining"] = 0
    assert a.sources("me") == []


@torch.no_grad()
def test_nose_starts_with_no_effect_and_an_off_nose_never_has_one():
    torch.manual_seed(1)
    d, s, c = torch.rand(2, 5, 4500), torch.zeros(2, 5, 4500), torch.rand(2, 5, 4500, 3)
    i, scent = torch.rand(2, 5, 54), torch.rand(2, 5, SIZE)
    old = Brain(paint=True, color=True, senses=30, touch=True, feel=True)
    saved = dict(config=old.config, frame=False, state=old.state_dict())
    was = old(d, s, i, color=c)[0]
    for nose in ("on", "off"):
        new = add_nose(saved, nose)
        net = Brain(**new["config"])
        net.load_state_dict(new["state"])
        out = net(d, s, torch.cat((i, scent), -1), color=c)[0]
        assert all(torch.allclose(out[k], v, atol=1e-5) for k, v in was.items())
        for x in (net.sniff.weight, net.track.weight, net.inner[0].weight[:, -SIZE:]):
            x.fill_(0.1)
        out = net(d, s, torch.cat((i, scent), -1), color=c)[0]
        still = net(d, s, torch.cat((i, 0 * scent), -1), color=c)[0]
        for k in ("act", "step", "travel", "aim"):
            assert torch.equal(out[k], still[k]) == (nose == "off")
