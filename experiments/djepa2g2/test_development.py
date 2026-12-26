from types import SimpleNamespace

import pytest
import torch

from experiments.test_lifecycle import world_and_policies
from spider_sim.ecology import FEMALE_SPIDER
from spider_sim.learned_lifecycle import (
    GOALS,
    REPRODUCTIVE_GOALS,
    LearnedLifecyclePolicy,
    developmental_logits,
)
from .development import Development


def test_probabilities_renormalize_without_changing_original():
    logits = torch.randn(3, 2, len(GOALS))
    before = logits.clone()
    result = developmental_logits(logits)
    assert torch.equal(logits, before)
    for i, name in enumerate(GOALS):
        if name in REPRODUCTIVE_GOALS:
            assert torch.isneginf(result[..., i]).all()
        else:
            assert torch.equal(result[..., i], logits[..., i])
    assert torch.allclose(result.softmax(-1).sum(-1), torch.ones(3, 2))


@pytest.mark.parametrize("goal", REPRODUCTIVE_GOALS)
def test_juvenile_uses_runner_up_then_adult_can_select_mate(goal):
    w, policies = world_and_policies()
    actor = FEMALE_SPIDER
    scores = torch.zeros(1, 1, len(GOALS))
    scores[:, :, GOALS.index(goal)] = 10
    scores[:, :, GOALS.index("hunt")] = 5
    calls = []

    def step(obs, h):
        calls.append(h)
        return scores, len(calls)

    policy = LearnedLifecyclePolicy(
        policies[actor].hunter, SimpleNamespace(step=step), "female"
    )
    from spider_sim.djepa_ecology import senses

    obs = senses(w, actor)
    policy.choose(dict(obs, development={"juvenile": True, "mask": True}))
    assert policy.goal == "hunt" and policy.raw_goal == goal
    assert all(
        policy.last_probabilities[GOALS.index(g)] == 0 for g in REPRODUCTIVE_GOALS
    )
    policy.choose(obs)
    assert policy.goal == goal and calls == [None, 1]


def test_age_and_food_both_required():
    w, _ = world_and_policies()
    t = w.treatment = Development("B", 691)
    cid = FEMALE_SPIDER
    t.newborn(w, cid)
    w.juveniles[cid]["food"] = 0.5
    w.elapsed_seconds = 199 * 6
    t.grow(w)
    assert cid in w.juveniles
    w.juveniles[cid]["food"] = 0.49
    w.elapsed_seconds = 200 * 6
    t.grow(w)
    assert cid in w.juveniles
    w.juveniles[cid]["food"] = 0.5
    w.elapsed_seconds += 6
    t.grow(w)
    assert cid not in w.juveniles
    assert t.metrics()["alive_immature_200"] == 1 and t.metrics()["alive_200"] == 1


def test_growth_stride_and_adult_reset():
    from .stride import GrowingStride, speed
    from spider_sim.djepa_ecology import senses

    w, _ = world_and_policies()
    t = w.treatment = GrowingStride("B", 691)
    cid = FEMALE_SPIDER
    t.newborn(w, cid)
    assert senses(w, cid)["self"]["speed_ft"] == 5
    assert speed(100) == 17.5 and speed(300) == 30
    assert speed(199) == 29.875 and speed(200) == 30
    roam = dict(action="move", distance_ft=5, heading_deg=0)
    chase = dict(roam, distance_ft=10)
    w.positions[cid] = (90, 131, "Fungal Stores")
    assert w.act(cid, chase)["distance_ft"] == pytest.approx(5)
    assert t.stride(dict(roam, turn_reason="roam_drift"), 5)["distance_ft"] == 2.5
    assert t.stride(chase, 5)["distance_ft"] == 5
    w.elapsed_seconds = 14 * 6
    for heading in (12, 27, 43, 71):
        w.positions[cid] = (90, 131, "Fungal Stores")
        distance = w.act(cid, dict(chase, heading_deg=heading))["distance_ft"]
        assert distance <= 6.625 + 1e-9
    w.elapsed_seconds = 101 * 6
    assert senses(w, cid)["self"]["speed_ft"] == 17.5
    w.elapsed_seconds = 200 * 6
    w.juveniles[cid]["food"] = 0.5
    t.grow(w)
    assert cid not in w.juveniles and senses(w, cid)["self"]["speed_ft"] == 30
