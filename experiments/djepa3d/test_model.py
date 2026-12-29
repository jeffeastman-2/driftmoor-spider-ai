import pytest
import torch

from .corpus import TEST, TRAIN, protocol
from .data import archive, inputs
from .evaluate import RULES, gate
from .model import fit, loss, net, predict, raw_targets, vector


def test_partitions_and_archived_endpoints():
    assert protocol() and not set(TEST).intersection(TRAIN)
    rows = list(archive())
    assert len(rows) == 60 and not set(r["seed"] for r in rows).intersection(TEST)
    for r in rows:
        assert raw_targets(r).shape == (25, 2, 4)
        assert (raw_targets(r)[..., 3] == -1).all()
    with pytest.raises(ValueError):
        fit([dict(seed=TEST.start)], True)


def test_food_scale_and_missing_end_mask():
    y = raw_targets(
        dict(juvenile=True, targets=[[[0.05, 0.7, None], [0.0, 0.9, None]]])
    )
    assert y[0, 0, 1].item() == pytest.approx(0.2)
    assert not y[0, 1, 0]
    logits = torch.zeros((1, 2, 4), requires_grad=True)
    loss(logits, y).backward()
    assert (logits.grad[..., 3] == 0).all()
    assert (logits.grad[..., 0] != 0).all()


def test_candidate_isolation():
    f = dict(
        senses=list(range(93)),
        actions=list(range(12)),
        lifecycle=[0] * 64,
        pursuit=[0] * 48,
    )
    x = inputs(f, False)
    assert x["state"][:89] == list(range(89))
    assert x["actions"][0][-2:] == [89, 90]
    assert x["actions"][1][-2:] == [91, 92]
    assert vector(x, False)[0] == vector(x, False)[1]
    for conditioned, width in [(False, 202), (True, 210)]:
        model = dict(
            conditioned=conditioned,
            mu=torch.zeros(width),
            sd=torch.ones(width),
            members=[net(width).state_dict() for _ in range(2)],
        )
        a, b = predict(model, [x, dict(x, actions=x["actions"][::-1])])
        assert a["predictions"] == b["predictions"][::-1]
        if not conditioned:
            assert a["delta"] == 0 and a["choice"] == 0


def test_requires_control_win():
    rows = [
        dict(seed=s, layout=g, rule=k, utility=float(k in ("conditioned", "oracle")))
        for s in TEST
        for g in "ABC"
        for k in RULES
    ]
    assert gate(rows)["passed"]
    for r in rows:
        if r["rule"] == "placebo":
            r["utility"] = 1.0
    assert not gate(rows)["passed"]


def test_empty_juvenile_registry_means_adult():
    f = dict(senses=[0] * 93, actions=[0] * 12, lifecycle=[0] * 64, pursuit=[0] * 48)
    assert inputs(f, {}) == inputs(f, False)
