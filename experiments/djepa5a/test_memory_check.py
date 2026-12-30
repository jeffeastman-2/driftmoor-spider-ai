import numpy as np

from .memory_check import HEALTH, HURT, levels, rank, ridge


def test_attack_level_jumps_and_halves_in_six_turns():
    senses = np.zeros((14, 54))
    senses[:, HEALTH] = 1
    senses[2, HURT] = 0.2
    level = levels(senses, np.zeros(14))
    assert level["attack"][1] == 0 and level["attack"][2] == 1
    assert np.isclose(level["attack"][8], 0.5)
    assert level["danger"][2] == 1 and 0 < level["danger"][13] < 0.5


def test_readout_finds_what_is_there_and_nothing_else():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4000, 20))
    y = 2 * x[:, 3] - x[:, 7]
    assert np.corrcoef(ridge(x[:3000], y[:3000], x[3000:]), y[3000:])[0, 1] > 0.99
    noise = rng.normal(size=4000)
    assert abs(np.corrcoef(ridge(x[:3000], noise[:3000], x[3000:]), noise[3000:])[0, 1]) < 0.1
    assert rank(np.arange(10.0), np.arange(10) > 6) == 1
