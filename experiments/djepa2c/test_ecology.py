"""Use the real cavern, hit points, movement, signals and prey replacement."""
import pytest

from experiments.djepa2c.ecology import Treatment, GROUPS, DELAY
from experiments.test_lifecycle import world_and_policies
from spider_sim.ecology import SPIDER

RAT = "cave_rat_1"
CRICKET = "cave_cricket_1"
ZONE = "Fungal Stores"
MOVE = {"action": "move", "heading_deg": 0, "distance_ft": 7}


@pytest.fixture
def w():
    world, _ = world_and_policies()
    world.physical_silk = True
    world.zone_webs = True
    world.treatment = Treatment("C-on", 631)
    world.positions[SPIDER] = (90,130,ZONE)
    world.positions[RAT] = (89,130,ZONE)
    world.positions[CRICKET] = (89,130,ZONE)
    assert world.act(SPIDER, {"action":"spin_web", "direction":"east"})["status"] == "spun"
    return world


def rolls(world, *values):
    world.treatment.rng.random = iter(values).__next__


@pytest.mark.parametrize("group", GROUPS)
def test_factors_are_independent(group):
    t = Treatment(group, 631)
    assert t.delay == (DELAY if group[0] in "BD" else 0)
    assert t.trapping == (group[0] in "CD")
    assert t.building == group.endswith("-on")


@pytest.mark.parametrize("actor,chance,wear", [(RAT,.45,1), (CRICKET,.8,.5)])
def test_path_capture_struggle_and_escape(w, actor, chance, wear):
    rolls(w, chance-.01, .95, 0)
    outcome = w.act(actor, MOVE)
    assert outcome["status"] == "entangled"
    assert 1 < outcome["distance_ft"] < 1.1
    assert 90 < w.positions[actor][0] < 90.1
    assert outcome["silk_damage"] < .02
    contacts = w.observation_for(SPIDER)["contacts"]
    assert any(c.get("struggling") and c["track"] == w.tokens[SPIDER][actor]
               and c["modality"] == "web" for c in contacts)
    w.positions[SPIDER] = (86,130,ZONE)
    assert not any(c.get("struggling") for c in w.observation_for(SPIDER)["contacts"])
    stuck = w.positions[actor]
    result = w.act(actor, MOVE)
    assert result["status"] == "struggling" and result["silk_damage"] == pytest.approx(wear)
    assert w.act(actor, MOVE)["status"] == "escaped"
    assert w.positions[actor] == stuck
    assert w.act(actor, MOVE)["distance_ft"] == pytest.approx(7)
    assert w.treatment.metrics()["escaped"] == 1


def test_break_and_external_destruction(w):
    rolls(w, 0, 0)
    w.act(RAT, MOVE)
    w.act(CRICKET, MOVE)
    key = w.treatment.held[RAT]
    w.config.items[key].state["web_hp"] = ".1"
    assert w.act(RAT, MOVE)["silk_destroyed"] == 1
    assert w.act(CRICKET, MOVE)["status"] == "moved"
    assert w.treatment.metrics()["released_break"] == 2


def test_entry_only_and_reentry(w):
    rolls(w, .5, .1)
    short = dict(MOVE, distance_ft=2)
    assert w.act(RAT, short)["status"] == "moved"
    assert w.act(RAT, short)["status"] == "moved"
    assert w.act(RAT, MOVE)["status"] == "moved"
    assert w.act(RAT, dict(MOVE, heading_deg=180))["status"] == "entangled"
    assert w.treatment.metrics()["rat_entries"] == 2


def test_nonprey_and_original_physics(w):
    rolls(w)
    for actor in (SPIDER, "freight_shadowbeast"):
        w.positions[actor] = (89,130,ZONE)
        assert w.act(actor, MOVE)["status"] == "moved"
    w.treatment = Treatment("A-on", 42)
    rolls(w)
    assert w.act(RAT, MOVE)["distance_ft"] == pytest.approx(7)
    assert not w.treatment.held


def test_stopped_path_does_not_capture(w):
    from models.space_time import Polygon
    w.geometry.impassable.append(Polygon([(89.4,127),(89.6,127),(89.6,132),(89.4,132)]))
    rolls(w)
    assert w.act(RAT, MOVE)["distance_ft"] < 1
    assert w.treatment.metrics()["rat_entries"] == 0


@pytest.mark.parametrize("group,delay", [("A-on",0), ("B-on",20), ("D-off",20)])
def test_replacement_is_delayed_once_per_lineage(w, group, delay):
    w.treatment = Treatment(group, 42)
    w.config.characters[RAT].character.current_hp = 0
    w.active.discard(RAT)
    w.food[RAT] = {"remaining":.5, "wrap_turns":0}
    for _ in range(delay):
        assert not w.replace_dead_prey()
        w.elapsed_seconds += 6
    newborn, = w.replace_dead_prey()
    assert newborn["replaces"] == RAT
    assert w.food[RAT]["remaining"] == .5
    assert not w.replace_dead_prey()
    assert w.prey_roots[newborn["actor"]] == RAT


def test_held_meal_attribution(w):
    rolls(w, 0)
    w.act(RAT, MOVE)
    track = w.tokens[SPIDER][RAT]
    w.treatment.record(w, SPIDER, dict(status="hit", target_defeated=True, target=track))
    w.treatment.record(w, SPIDER, dict(status="fed", target=track, consumed=.1))
    m = w.treatment.metrics()
    assert m["spider_held_kills"] == m["held_kills"] == m["new_catches"] == 1
    assert m["rat_food"] == m["held_food"] == .1


def test_predictable_routes_are_opt_in_and_preserve_flight(w):
    from experiments.djepa2c.routes import ForagingRoutes
    assert w.prey_routes is None
    routes = ForagingRoutes(w)
    assert routes.patches.keys() == w.prey_homes.keys()
    home = w.prey_homes[RAT]
    w.positions[RAT] = home
    wander = dict(MOVE, distance_ft=5)
    outbound = routes.choose(w, RAT, wander)
    assert outbound["foraging_route"]
    w.positions[RAT] = routes.patches[RAT]
    inbound = routes.choose(w, RAT, wander)
    assert (outbound["heading_deg"]-inbound["heading_deg"]) % 360 == pytest.approx(180)
    flight = dict(MOVE, distance_ft=10)
    assert routes.choose(w, RAT, flight) is flight


def test_group_viewer_resets_catches_and_chosen_profile(tmp_path, monkeypatch):
    import sys
    from aiohttp import web
    from experiments.djepa2a import view
    from experiments import watch_level2
    from spider_sim.runtime import game_root
    game_root()
    monkeypatch.setattr(view, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["viewer", "--ecology", "D-on", "--routes"])
    monkeypatch.setattr(watch_level2, "create_app", lambda run, interval:run)
    def inspect(run, host, port):
        assert run.world.treatment.delay == DELAY
        assert run.world.silk_teacher and run.world.prey_routes
        run.step()
        run.world.treatment.stats["new_catches"] += 10
        run.restart(seed=647)
        assert run.world.treatment.trapping and run.world.prey_routes
        assert "catches 0" in run.status()["message"]
    monkeypatch.setattr(web, "run_app", inspect)
    view.main()
