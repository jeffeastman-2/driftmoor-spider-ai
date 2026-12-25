import pytest

from experiments.djepa2e.run import treatment
from experiments.test_lifecycle import lay, world_and_policies
from spider_sim.ecology import ecology_round
from spider_sim.lifecycle import finish_round


def hatch(group):
    w, policies = world_and_policies()
    w.treatment = treatment(group, 631)
    sac = w.egg_sacs[lay(w)]
    assert sac["hatch_at"] - sac["laid_at"] == 50*6
    w.elapsed_seconds = sac["hatch_at"]-6
    finish_round(w, policies)
    w.elapsed_seconds += 6
    assert len(sac["children"]) == 16
    return w, sac["children"]


class Wait:
    def choose(self, observation):
        return {"action": "wait"}


@pytest.mark.parametrize("group,start,death", [("2D-C", .9, 10), ("2E", .4, 65)])
def test_unfed_lifetime(group, start, death):
    w, children = hatch(group)
    assert all(w.hunger[c] == start for c in children)
    policies = {cid: Wait() for cid in w.active}
    for turn in range(death):
        assert set(children) <= w.active
        ecology_round(w, policies, turn)
    assert not w.juveniles
    assert sum(e["event"] == "starvation_death" and e["actor"] in children
               for e in w.lifecycle_events) == 16


def test_maturity_requires_age_and_food():
    w, children = hatch("2E")
    c, sibling = children[:2]
    w.juveniles[c]["food"] = .5
    w.elapsed_seconds += 198*6
    w.treatment.grow(w)
    assert c in w.juveniles
    w.elapsed_seconds += 6
    w.treatment.grow(w)
    assert c not in w.juveniles and sibling in w.juveniles
