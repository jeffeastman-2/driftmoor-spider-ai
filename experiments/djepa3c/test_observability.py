import numpy as np
import pytest

from .run import balanced, operators, read


@pytest.mark.parametrize("rbf", [False, True])
def test_leave_seed_out(rbf):
    keys, x, p, _, _ = read()
    groups = np.array([s for s, g in keys])
    y = p["oracle"]
    hold = groups == groups[0]
    changed = dict(x)
    changed["senses"] = x["senses"].copy()
    changed["senses"][1] += 1000
    for name, m in operators(x, groups, rbf).items():
        assert not m[groups[:, None] == groups[None, :]].any()
        np.testing.assert_allclose(m.sum(1), 1)
        np.testing.assert_allclose((m @ y)[hold], (m @ np.where(hold, 1 - y, y))[hold])
    # Another layout of the test seed cannot change scaling or inference.
    np.testing.assert_allclose(
        operators(x, groups, rbf)["combined"][0],
        operators(changed, groups, rbf)["combined"][0],
    )


def test_control_reconstruction():
    keys, blocks, p, plan, test = read()
    assert len(keys) == 60 and plan.shape == (60, 20) and test.shape == (60, 2)
    assert set(blocks) == {"actions", "senses", "lifecycle", "pursuit"}
    assert (
        p["oracle"].sum() == 25 and p["longer"].sum() == 53 and p["placebo"].sum() == 21
    )
    assert balanced(p["oracle"], p["original"]) == 0.5
