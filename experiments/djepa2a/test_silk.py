import pytest

from experiments.djepa2a.teacher import placement_options, SilkTeacher
from experiments.test_lifecycle import world_and_policies
from spider_sim.ecology import SPIDER, FEMALE_SPIDER, ecology_round


@pytest.fixture
def world():
    w, policies = world_and_policies()
    w.zone_webs = True
    w.physical_silk = True
    w.positions[SPIDER] = (90, 130, "Fungal Stores")
    w.positions[FEMALE_SPIDER] = (94, 130, "Fungal Stores")
    w.hunger[SPIDER] = .05
    return w, policies


def test_physical_contacts_replace_zone_sensing_without_changing_mating(world):
    w, _ = world
    def web_contact():
        return any(c["modality"] == "web" and c["track"] == w.tokens[SPIDER][FEMALE_SPIDER]
                   for c in w.observation_for(SPIDER)["contacts"])
    assert not web_contact()
    w.physical_silk = False
    assert web_contact()
    w.physical_silk = True
    assert not w.observation_for(SPIDER)["self"]["touching_web"]
    assert w.act(SPIDER, {"action":"spin_web", "direction":"east"})["status"] == "spun"
    assert w.zone_webs and web_contact()
    assert w.hunger[SPIDER] == pytest.approx(.06)
    assert w.act(SPIDER, {"action":"spin_web", "direction":"east"})["status"] == "spin_rejected"
    assert w.hunger[SPIDER] == pytest.approx(.06)


def test_trampling_repair_and_private_probes(world):
    w, _ = world
    w.act(SPIDER, {"action":"spin_web", "direction":"east"})
    w.positions["cave_rat_1"] = (89, 130, "Fungal Stores")
    result = w.act("cave_rat_1", {"action":"move", "heading_deg":0, "distance_ft":7})
    assert result["silk_damage"] == pytest.approx(.5)
    old = {k: v.state.copy() for k, v in w.config.items.items()}
    assert placement_options(w, SPIDER)["east"] == "repair"
    assert old == {k: v.state for k, v in w.config.items.items()}
    assert w.hunger[SPIDER] == pytest.approx(.06)
    w.last_results[SPIDER] = {"status":"fed"}
    choice = SilkTeacher()(w, SPIDER, w.observation_for(SPIDER), 1)
    assert choice == {"action":"spin_web", "direction":"east"}
    assert w.act(SPIDER, choice)["status"] == "reinforced"


def test_teacher_spends_a_turn_and_clock_runs_once(world):
    w, policies = world
    w.silk_teacher = SilkTeacher()
    w.last_results[SPIDER] = {"status":"fed"}
    sheet = w.config.items["store_web_west"]
    sheet.state["web_minutes"] = "1439.9"
    rows = ecology_round(w, policies, 0)
    assert [r["result"]["status"] for r in rows if r["actor"] == SPIDER] == ["spun"]
    assert w.elapsed_seconds == 6
    assert float(sheet.state["web_hp"]) <= 4
    assert float(sheet.state["web_minutes"]) == pytest.approx(0)
    obs = w.observation_for(SPIDER)
    obs["last_result"] = {"status":"fed"}
    assert w.silk_teacher(w, SPIDER, obs, 1) is None
    obs["incoming_damage"] = [{"damage_hp": 1}]
    assert w.silk_teacher(w, SPIDER, obs, 101) is None


def test_legacy_mode_cannot_spin(world):
    w, _ = world
    w.physical_silk = False
    with pytest.raises(ValueError, match="Unknown"):
        w.act(SPIDER, {"action":"spin_web", "direction":"east"})


def test_long_connected_run_can_deliver_an_exclusively_silk_contact(world):
    """Positive control beyond 60 ft of darkvision in the actual Receiving Floor."""
    from engine.webs import damage_web
    w, _ = world
    w.hunger[SPIDER] = .05
    target = "cave_rat_1"
    zone = "Receiving Floor"
    w.positions[target] = (60, 139, zone)
    origin = (60, 70, zone)

    def modalities():
        return {c["modality"] for c in w.observation_for(SPIDER)["contacts"]
                if c["track"] == w.tokens[SPIDER][target]}

    w.positions[SPIDER] = origin
    assert not modalities()
    for y in range(70, 140, 5):
        w.positions[SPIDER] = (60, y, zone)
        result = w.act(SPIDER, {"action":"spin_web", "direction":"north"})
        assert result["status"] == "spun", result
        if y == 100:
            bridge = w.config.items[next(reversed(w.config.items))]
    w.positions[SPIDER] = origin
    assert modalities() == {"web"}
    damage_web(bridge, 5)
    assert not modalities()


def test_teacher_leaves_hungry_and_courting_spiders_in_control(world):
    w, _ = world
    teacher = SilkTeacher()
    obs = w.observation_for(SPIDER)
    obs["last_result"] = {"status": "fed"}
    obs["self"]["hunger"] = .4
    assert teacher(w, SPIDER, obs, 10) is None
    obs["self"]["hunger"] = .05
    obs["contacts"] = [{"courtship_signal":True}]
    assert teacher(w, SPIDER, obs, 10) is None
    obs["contacts"] = []
    assert teacher(w, SPIDER, obs, 10)["action"] == "spin_web"
    assert teacher(w, SPIDER, obs, 109) is None
    assert teacher(w, SPIDER, obs, 110)["action"] == "spin_web"
