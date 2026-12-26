from types import SimpleNamespace
import pytest
from .dispersal import Control, Growth
from .report import metrics


def test_moving_together_is_not_spreading_out():
    arm = Growth("B", 691)
    w = SimpleNamespace(
        active={"one", "two"},
        positions={"one": (30, 0, "room"), "two": (33, 4, "room")},
    )
    arm.measure(w, 20, {"one": (0, 0), "two": (3, 4), "dead": (20, 0)})
    r = arm.metrics()
    r["eligible"] = 3
    m = metrics([r], 20)
    assert m["displacement_ft"] == 30
    assert m["sibling_ft"] == 5
    assert m["close_pct"] == 100
    assert m["survival_pct"] == pytest.approx(200 / 3)


def test_separate_sacs_and_lone_survivors():
    arm = Control("A", 691)
    w = SimpleNamespace(active={"a", "b"}, positions={"a": (0, 1), "b": (1, 1)})
    arm.measure(w, 100, {"a": (0, 1)})
    arm.measure(w, 100, {"b": (1, 1)})
    r = arm.metrics()
    assert r["age100_alive"] == 2 and r["age100_pairs"] == 0
    assert metrics([dict(r, eligible=2)], 100)["close_pct"] is None


def test_only_the_growth_arm_changes_movement():
    a, b = Control("C", 727), Growth("C", 727)
    assert a.mask_juveniles and b.mask_juveniles
    assert not hasattr(a, "movement_cap")
    w = SimpleNamespace(elapsed_seconds=600, juveniles={"x": {"born": 600}})
    assert b.movement_cap(w, "x") == 5
    w.elapsed_seconds += 40 * 6
    assert b.movement_cap(w, "x") == 10
    w.elapsed_seconds += 160 * 6
    assert b.movement_cap(w, "x") == 30
