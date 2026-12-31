import numpy as np
import torch

from .ahead import TURNS, Ahead, describe
from .learn_ahead import BEYOND, LENGTH, SCALE, targets, usable


def test_a_choice_shows_only_the_parts_it_uses():
    travel, aim = torch.ones(3, 5, 64), 2 * torch.ones(3, 5, 64)
    one = describe(torch.tensor([[0, 3, 10, 20], [1, 3, 10, 20], [2, 3, 10, 20]]), travel, aim)
    two = describe(torch.tensor([[0, 5, 70, 80], [1, 3, 10, 80], [2, 5, 70, 20]]), travel, aim)
    assert all(torch.equal(x, y) for x, y in zip(one, two))
    assert [float(x.mean()) for x in one[1]] == [0, 1, 2]


def test_an_untrained_model_repeats_the_fused_state():
    gru, model = torch.nn.GRU(8, 8, batch_first=True), Ahead(8, 4, 16).eval()
    now, fused = torch.randn(2, 8), torch.rand(2, 8)
    code, seen = describe(torch.tensor([[1, 0, 5, 5], [0, 0, 0, 0]]), torch.randn(2, 5, 4), torch.randn(2, 5, 4))
    states, cost, after = model(gru, now, fused, code, seen)
    want = gru(fused[:, None].expand(-1, TURNS, -1), now[None].contiguous())[0]
    assert torch.allclose(states, want, atol=1e-5) and cost.shape == (2, TURNS) and after.shape == (2,)


def test_targets_stop_at_death_and_the_cut_off_is_left_out():
    n = TURNS + BEYOND + 5
    end, died = np.r_[np.full(10, 10), np.full(n, 10 + n)], np.r_[np.full(10, True), np.full(n, False)]
    assert list(np.flatnonzero(usable(end, died))) == [*range(10), *range(10, 16)]
    late = usable(np.full(150, 150), np.full(150, True))  # Died at turn 150, so turns past 125 are left out.
    assert late.sum() == LENGTH - TURNS - BEYOND + 1
    data = dict(state=torch.arange(10. + n)[:, None], reward=torch.zeros(10 + n))
    data["reward"][9], data["reward"][10] = -1, 5  # The first cavern ends in death. The next must not leak in.
    state, there, cost, after = targets(data, torch.from_numpy(end), torch.tensor([7]))
    assert there[0].sum() == 2 and state[0, :2, 0].tolist() == [8, 9]
    assert np.isclose(float(cost.sum()), -0.99**2 / SCALE) and after == 0
