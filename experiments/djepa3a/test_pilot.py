import pytest

from .report import paired, rate
from .run import decisions, score


def test_survival_dominates_and_food_does_not_double_count():
    readings = {h: dict(food=1.0, hunger=0.0, alive=True) for h in (10, 25, 100)}
    assert score(readings) == 110
    readings[10]["food"] = 999
    readings[100].update(alive=False, hunger=1.0)
    assert score(readings) == 5
    readings[10]["hunger"] = 0.5
    assert score(readings) == 4


def test_different_preferences_and_near_ties():
    def pair(i, j):
        return {"stay": {"B1": 0, "B2": 0}, "depart": {"B1": i, "B2": j}}

    assert decisions([pair(0, 1), pair(0, -1), pair(1e-10, 2)]) == {
        "B1": False,
        "B2": True,
    }
    assert decisions([pair(1, -1)] * 3) == {"B1": True, "B2": False}


def test_cavern_rates_and_seed_weighting():
    def case(s, n, a, b):
        return dict(
            seed=s,
            arms={"A": dict(eligible=n, alive=a), "B2": dict(eligible=n, alive=b)},
        )

    cases = [
        case(1, 10, 3, 4),
        case(1, 100, 30, 25),
        case(2, 10, 3, 2),
        case(2, 0, 0, 0),
    ]
    assert paired(cases, "B2") == pytest.approx({1: 2.5, 2: -10})
    assert rate(dict(eligible=0, alive=0)) is None


def test_exhausted_factory_retries_without_a_phantom_prey(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTMOOR_WORLD_DB", str(tmp_path / "world.sqlite3"))
    from experiments.djepa2g1.factories import Sources
    from experiments.djepa3a0.state import start

    from .run import allow_deferred

    r = start(tmp_path / "new", "B", 53003)
    allow_deferred(r)
    w = r.world
    rat = "cave_rat_1"
    w.config.characters[rat].character.current_hp = 0
    before = set(w.config.characters)

    def blocked(*args):
        raise RuntimeError("All sites blocked for rat")

    with monkeypatch.context() as m:
        m.setattr(Sources, "birthplace", blocked)
        assert w.replace_dead_prey() == []
    assert set(w.config.characters) == before
    assert rat not in w.replaced_prey
    assert len(w.sources.delays) == 1
    w.elapsed_seconds += 6
    rows = w.replace_dead_prey()
    assert len(rows) == 1 and rows[0]["replaces"] == rat
    assert w.replace_dead_prey() == []
