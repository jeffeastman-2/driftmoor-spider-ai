import pytest
import torch

from .brain import FADE, HURT, Brain, add_level


def scene(turns=9):
    torch.manual_seed(1)
    i = torch.rand(2, turns, 54)
    i[..., HURT] = 0
    i[0, 2, HURT] = 0.1
    return torch.rand(2, turns, 4500), torch.zeros(2, turns, 4500), i, torch.rand(2, turns, 4500, 3)


@torch.no_grad()
def test_level_starts_with_no_effect_then_reaches_every_decision():
    d, s, i, c = scene()
    old = Brain(paint=True, color=True, senses=30, touch=True, feel=True)
    saved = dict(config=old.config, frame=False, state=old.state_dict())
    was, _ = old(d, s, i, color=c)
    for kind in ("trace", "now"):
        new = add_level(saved, kind)
        net = Brain(**new["config"])
        net.load_state_dict(new["state"])
        assert all(torch.equal(net(d, s, i, color=c)[0][k], v) for k, v in was.items())
        net.tell.weight.fill_(0.5)
        out, _ = net(d, s, i, color=c)
        for k in ("act", "step", "travel", "aim"):
            change = (out[k] - was[k]).abs().amax(-1)
            assert change[1].max() == 0 and change[0, :2].max() == 0  # Never hurt, or not yet.
            assert change[0, 2] > 0
            assert (change[0, 3:] > 0).all() == (kind == "trace")
        assert torch.equal(out["state"], was["state"])  # The memory itself is untouched.
        first, h = net(d[:, :4], s[:, :4], i[:, :4], color=c[:, :4])
        rest, _ = net(d[:, 4:], s[:, 4:], i[:, 4:], h, c[:, 4:])
        assert torch.allclose(torch.cat((first["act"], rest["act"]), 1), out["act"], atol=1e-5)


def test_trace_halves_every_six_turns_and_jumps_again():
    net = Brain(level="trace")
    x, last = net.signal(torch.tensor([[0, 0.2, 0, 0, 0, 0, 0, 0, 0.1]]), None)
    assert x[0, :2].tolist() == [0, 1] and x[0, 7].item() == pytest.approx(0.5)
    assert last.item() == 1 and FADE < 1
