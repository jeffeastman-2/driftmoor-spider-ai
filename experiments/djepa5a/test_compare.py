import numpy as np
import torch

from .learn_compare import center, gains, interval


def test_only_differences_within_a_moment_count():
    moment = np.array([4, 4, 7, 7, 7])
    x = center(torch.tensor([1.0, 3.0, 10.0, 11.0, 12.0]), moment)
    assert x.tolist() == [-1, 1, -1, 0, 1]


def test_gain_is_measured_from_the_brains_own_choice():
    moment, worth = np.array([0, 0, 1, 1, 1]), np.array([1.0, 3.0, 5.0, 1.0, 9.0])
    gain, left, first = gains(np.array([0.0, 0.2, 0.0, 0.3, 0.1]), worth, moment, 0.1)
    assert gain.tolist() == [2, -4] and left.all() and first.tolist() == [0, 2]
    assert not gains(np.array([0.0, 0.2, 0.0, 0.3, 0.1]), worth, moment, 0.5)[1].any()


def test_interval_covers_a_constant():
    assert interval(np.ones(6) * 2, np.ones(6), np.array([0, 0, 1, 1, 2, 2])) == [2, 2]
