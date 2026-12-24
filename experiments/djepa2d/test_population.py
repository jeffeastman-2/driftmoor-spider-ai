import pytest

from experiments.djepa2d.run import Population, BROODS
from experiments.test_lifecycle import world_and_policies, lay
from spider_sim.ecology import SPIDER
from spider_sim.lifecycle import finish_round


def hatch(group):
    w, policies = world_and_policies()
    w.treatment = Population(group, 631)
    sac = w.egg_sacs[lay(w)]
    w.elapsed_seconds = (2 if group == "A" else 50)*6 - 6
    finish_round(w, policies)
    assert not sac["hatched"]
    w.elapsed_seconds += 6
    finish_round(w, policies)
    return w, sac["children"]


@pytest.mark.parametrize("group", BROODS)
def test_brood(group):
    w, children = hatch(group)
    assert len(children) == len({w.positions[c] for c in children}) == BROODS[group]
    for c in children:
        assert w.hunger[c] == (.8 if group == "A" else .9)
        assert w.bodies[c].width == (4 if group == "A" else 1)
        assert (c in w.juveniles) == (group != "A")


def test_feeding_and_maturity():
    w, children = hatch("B")
    c, sibling = children[:2]
    rat = "cave_rat_1"
    w.positions[c] = (103,140,"Fungal Stores")
    w.positions[rat] = (107,140,"Fungal Stores")
    w.config.characters[rat].character.current_hp = 0
    w.active.discard(rat)
    w.food[rat] = dict(wrap_turns=3, remaining=.5)
    result = w.act(c, dict(action="feed", target=w.tokens[c][rat]))
    assert result["consumed"] == pytest.approx(.025)
    assert w.food[rat]["remaining"] == pytest.approx(.475)
    assert w.hunger[c] == pytest.approx(.8)
    assert w.juveniles[c]["food"] == pytest.approx(.025)
    w.positions[SPIDER] = (107,140,"Fungal Stores")
    w.hunger[c] = 0
    assert w.act(c, dict(action="court", target=w.tokens[c][SPIDER]))["status"] == "immature"
    w.juveniles[c]["food"] = .5
    w.elapsed_seconds += 99*6
    w.treatment.grow(w)
    assert c in w.juveniles and w.bodies[c].width == 3
    w.elapsed_seconds += 6
    w.treatment.grow(w)
    assert c not in w.juveniles and w.bodies[c].width == 4
    assert sibling in w.juveniles
