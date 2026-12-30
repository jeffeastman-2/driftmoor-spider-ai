from collections import Counter

import numpy as np
import pytest

from .appearance import colors
from .palette import APART, blue, repaint, tones


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from .places import run_in

    return run_in(tmp_path_factory.mktemp("palette") / "live", "A", 99101, "4", True)


def test_practice_never_shows_the_held_back_blues_and_tests_do(run):
    w, first = run.world, run.world.seed
    kinds = Counter()
    try:
        for seed in range(150):
            w.seed = seed
            repaint(w, "mix")
            kinds[len(w.palette) > 0] += 1
            assert not any(blue(t) for t in w.palette.values())
            repaint(w, "mostly-new")
            assert not any(blue(t) for t in w.palette.values())
            for how in ("new-prey", "new-all"):
                repaint(w, how)
                for old, who in tones(w).items():
                    if any(c.startswith("cave_") for c in who):
                        assert blue(w.palette[old])
                    elif how == "new-prey":
                        assert old not in w.palette
                seen = [np.array(w.palette.get(t, t)) for t in tones(w)]
                assert all(np.linalg.norm(p - q) >= APART for i, p in enumerate(seen) for q in seen[:i])
    finally:
        w.seed = first
    assert 30 < kinds[False] < 70


def test_repaint_changes_only_color(run):
    from .aim import View

    w = run.world
    view = View(w, run.visible_positions(), "freight_spider")
    repaint(w, "normal")
    plain = colors(w, view)
    repaint(w, "new-all")
    assert not np.array_equal(plain, colors(w, view))
    repaint(w, "normal")
    assert np.array_equal(plain, colors(w, view))
