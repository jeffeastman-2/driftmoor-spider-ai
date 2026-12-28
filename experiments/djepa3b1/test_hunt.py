import pytest

from .report import gate
from .run import RULES, SEEDS, anchor, choose, fixed


def case():
    return dict(
        seed=63101,
        group="A",
        speed=5,
        original=dict(action="move", distance_ft=6),
        alternative=dict(action="move", distance_ft=10),
    )


def test_anchor_coverage():
    for s in SEEDS:
        assert sorted((anchor(s, g) - 1) // 333 for g in "ABC") == [0, 1, 2]


def test_longer_and_bite():
    c = case()
    assert fixed(c)["longer"] == 0
    c["original"]["distance_ft"] = 4
    assert fixed(c)["longer"] == 1
    c["alternative"] = dict(action="attack")
    assert fixed(c)["longer"] == 0 and fixed(c)["bite"] == 1
    c["original"], c["alternative"] = c["alternative"], c["original"]
    assert fixed(c)["longer"] == 1 and fixed(c)["bite"] == 0


def test_planning_only():
    pairs = [[dict(individual=0, colony=1), dict(individual=1, colony=0)]] * 20
    p = choose(case(), pairs)
    assert p["individual"]["oracle"] == 1 and p["colony"]["oracle"] == 0
    # This seed swaps exactly ten draw labels, yielding a tie.
    assert p["individual"]["placebo"] == p["colony"]["placebo"] == 0
    assert p == choose(case(), pairs)
    with pytest.raises(AssertionError):
        choose(case(), pairs * 2)


def test_best_comparator_and_seed_gate():
    rows = [
        dict(seed=s, layout=g, rule=k, score=float(k == "oracle"))
        for s in SEEDS
        for g in "ABC"
        for k in RULES
    ]
    assert gate(rows, 100)["passed"]
    assert not gate(rows[18:], 100)["passed"]
    for r in rows:
        if r["rule"] == "longer":
            r["score"] = 1.0
    assert not gate(rows, 100)["passed"]
    for r in rows:
        if r["rule"] == "placebo":
            r["score"] = 2.0
    assert gate(rows, 100)["lower"] == -1.0
