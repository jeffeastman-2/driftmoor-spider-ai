import numpy as np
import pytest
import torch

from .brain import Brain
from .earn import DEATH, GAMMA, HURT, advantages, drift, log_chance, rewards


def test_rewards_count_food_injury_and_death_once():
    r = rewards([0, 0.1, 0], np.array([1.0, 0.5, 0.6, 0.0]), True)
    assert np.allclose(r, [-HURT / 2, 0.1, -HURT * 0.6 - DEATH])


def test_advantage_is_zero_when_everything_went_as_expected():
    r = np.array([0.0, 0.0, 1.0])
    v = np.array([GAMMA**2, GAMMA, 1.0, 5.0])
    assert np.allclose(advantages(r, v, True), 0)  # Dead: nothing after the end counts.
    assert advantages(r, v, False)[-1] == pytest.approx(5 * GAMMA)


@torch.no_grad()
def test_thinking_in_two_steps_is_the_same_brain():
    torch.manual_seed(0)
    net = Brain(paint=True, color=True, senses=30, touch=True, feel=True).eval()
    d, s, i, c = torch.rand(2, 5, 4500), torch.zeros(2, 5, 4500), torch.rand(2, 5, 54), torch.rand(2, 5, 4500, 3)
    a, h = net(d, s, i, color=c)
    ring = net.see_ring(d, s, i, c)
    b, k = net.think(ring[:, :3], i[:, :3])
    e, k = net.think(ring[:, 3:], i[:, 3:], k)
    assert torch.allclose(torch.cat((b["travel"], e["travel"]), 1), a["travel"], atol=1e-5)
    assert torch.allclose(h, k, atol=1e-5)
    pick = torch.tensor([[[0, 1, 2, 3], [1, 1, 2, 3], [2, 1, 2, 3], [4, 0, 0, 9], [3, 0, 0, 9]]] * 2)
    logs = log_chance(a, pick, 0.5)
    assert logs[0, 0] == pytest.approx((a["act"][0, 0] * 2).log_softmax(-1)[0].item(), abs=1e-5)
    want = sum((a[n][0, 1] * 2).log_softmax(-1)[j].item() for n, j in (("act", 1), ("step", 1), ("travel", 2)))
    assert logs[0, 1].item() == pytest.approx(want, abs=1e-5)
    assert drift(a, a, 0.5).abs().max() < 1e-5
