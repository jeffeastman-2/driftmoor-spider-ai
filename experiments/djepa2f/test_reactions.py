import pytest
from experiments.test_lifecycle import world_and_policies
from experiments.djepa2f.run import Reactions
from spider_sim.ecology import SPIDER, FEMALE_SPIDER, Orientation
from spider_sim.lifecycle import BEAST
from spider_sim.messengers import MessengerSchedule

ZONE = "Fungal Stores"
MOVE = dict(action="move", heading_deg=0, distance_ft=30)


@pytest.fixture
def w():
    world, policies = world_and_policies()
    world.messengers = MessengerSchedule(world, policies)
    world.treatment = Reactions("2F", 42)
    world.positions[BEAST] = (86,140,ZONE)
    world.positions[SPIDER] = (96,140,ZONE)
    world.positions[FEMALE_SPIDER] = (100,160,ZONE)
    world.orientations[SPIDER] = Orientation(heading=0)
    return world


def test_pass_through_uses_real_resolver(w):
    result = w.act(BEAST, MOVE)
    assert len(result["reactions"]) == 1
    event = result["reactions"][0]
    assert 100 < event["position"][0] < 116
    assert event["actor"] == SPIDER
    assert w.treatment.spent == {SPIDER}


def test_no_exit_and_wrong_facing(w):
    assert not w.treatment.opportunities(w, BEAST, (101,140,ZONE))
    w.orientations[SPIDER] = Orientation(heading=180)
    assert not w.act(BEAST, MOVE).get("reactions")
    assert not w.treatment.spent


def test_miss_spends_reaction_only_this_round(w, monkeypatch):
    def miss(*args):
        return "miss", dict(attempted=True, hit=False, damage=0), []
    monkeypatch.setattr(w, "_stationary_attack", miss)
    start = w.positions[BEAST]
    assert w.act(BEAST, MOVE)["reactions"][0]["status"] == "miss"
    w.positions[BEAST] = start
    assert not w.act(BEAST, MOVE).get("reactions")
    w.treatment.finish(w)
    w.positions[BEAST] = start
    assert w.act(BEAST, MOVE)["reactions"]


def test_first_lethal_bite_stops_travel_and_leaves_food(w, monkeypatch):
    w.positions[FEMALE_SPIDER] = (94,140,ZONE)
    def lethal(actor, target):
        assert actor == FEMALE_SPIDER
        w.config.characters[target].character.current_hp = 0
        w.active.discard(target)
        return "hit", dict(attempted=True, hit=True, damage=12), []
    monkeypatch.setattr(w, "_stationary_attack", lethal)
    r = w.act(BEAST, MOVE)
    assert len(r["reactions"]) == 1
    assert list(w.positions[BEAST]) == r["reactions"][0]["position"]
    assert r["distance_ft"] < 30 and w.food[BEAST]["remaining"] == 2.5
    w.messengers.finish(w)
    assert w.messengers.lost == 1 and w.messengers.next_round == 101


def test_silk_clips_before_reach_exit(w, monkeypatch):
    rat = "cave_rat_1"
    w.physical_silk = True
    w.zone_webs = True
    w.positions[SPIDER] = (90,130,ZONE)
    w.positions[rat] = (89,130,ZONE)
    assert w.act(SPIDER, dict(action="spin_web", direction="east"))["status"] == "spun"
    monkeypatch.setattr(w.treatment.rng, "random", lambda: 0.)
    monkeypatch.setattr(w, "_stationary_attack", lambda *a: pytest.fail("bite after capture"))
    assert w.treatment.opportunities(w, rat, (105,130,ZONE))
    end = w.treatment.crossing(w, rat, w.positions[rat], (105,130,ZONE), {})
    assert w.treatment.holding(w, rat) and end[0] < 100
