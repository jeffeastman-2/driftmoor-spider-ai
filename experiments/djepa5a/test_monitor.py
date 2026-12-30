import pytest

from .monitor import BACK_AFTER, FULL, HUNGRY, STARVING, Lair, Monitor

RAT, YOUNG, SPIDER = (0.5, 1, 0.5), (2, 2, 1), (4, 4, 2)


def sees(*animals, health=1.0, last=None):
    return dict(self=dict(hp_fraction=health, body_dimensions_ft=[2, 5, 1.5]), last_result=last,
                contacts=[dict(track=f"contact_{i}", modality="vision", range_ft=gap,
                               relative_position_ft=[gap, 0, 0], body_dimensions_ft=size)
                          for i, (size, gap) in enumerate(animals)])


def lizard(hunger, **state):
    m = Monitor(1)
    m.hunger = hunger
    vars(m).update(state)
    return m


def test_it_hunts_only_when_hungry_and_grown_spiders_only_when_starving():
    full = lizard(FULL - 0.05)
    assert full.choose(sees((RAT, 5)))["action"] == "wait" and full.goal == "rest"
    full.hunger = HUNGRY - 0.05  # Still resting until it is properly hungry.
    assert full.choose(sees((RAT, 5)))["action"] == "wait"
    full.hunger = HUNGRY
    assert full.choose(sees((RAT, 5)))["action"] == "attack"
    for size in (RAT, YOUNG):
        assert lizard(HUNGRY).choose(sees((size, 5)))["action"] == "attack"
    assert lizard(HUNGRY).choose(sees((SPIDER, 5)))["action"] == "move"
    assert lizard(STARVING).choose(sees((SPIDER, 5)))["action"] == "attack"
    assert lizard(STARVING).choose(sees((SPIDER, 4), (RAT, 6)))["target"] == "contact_1"


def test_it_bites_back_and_runs_when_badly_hurt():
    m = lizard(0.05)
    assert m.choose(sees((SPIDER, 5), health=0.8)) == {"action": "attack", "target": "contact_0"}
    act = m.choose(sees((SPIDER, 5), health=0.3))
    assert m.goal == "flee" and act["action"] == "move" and act["heading_deg"] == 180


def test_it_cannot_see_past_thirty_feet():
    m = lizard(1.0)
    m.choose(sees((RAT, 35)))
    assert m.goal == "roam"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from .places import run_in

    return run_in(tmp_path_factory.mktemp("monitor") / "live", "A", 99301, "g31", True,
                  snakes=True, monitor=True)


def test_it_eats_heals_dies_and_comes_back_slowly(run):
    from experiments.djepa3a0.state import step

    w, lair = run.world, run.lair
    assert isinstance(lair, Lair) and w.max_hp["monitor_1"] == 19
    assert w.config.characters["monitor_1"].weapons[0].damage_dice.startswith("1d8")
    x, y, room = w.positions["monitor_1"]
    rat = "cave_rat_1"
    w.positions[rat] = (x + 3, y, room)
    w.config.characters[rat].character.current_hp = 1
    me = run.policies["monitor_1"]
    for _ in range(30):
        lair.act_and_eat("monitor_1", {"action": "attack", "target": w.tokens["monitor_1"][rat]})
        if rat in lair.killed:
            break
    assert lair.kill == rat and w.food[rat]["remaining"] == 0.5
    me.goal, me.hunger = "eat", 0.5
    lair.act_and_eat("monitor_1", {"action": "wait"})
    assert w.food[rat]["remaining"] == pytest.approx(0.4) and me.hunger == pytest.approx(0.4)
    w.config.characters["monitor_1"].character.current_hp = 0
    w.active.discard("monitor_1")
    for _ in range(BACK_AFTER):
        step(run)
    assert "monitor_2" not in w.config.characters
    for _ in range(3):
        step(run)
    assert w.positions["monitor_2"][2] and "monitor_2" in run.policies


def test_dead_spiders_feed_only_the_monitor(run):
    w, lair = run.world, run.lair
    young = "freight_spider"
    x, y, room = w.positions[lair.now]
    w.active.add(young)
    w.positions[young] = (x + 4, y, room)
    w.config.characters[young].character.current_hp = 1
    for _ in range(60):
        if young in lair.killed:
            break
        lair.act_and_eat(lair.now, {"action": "attack", "target": w.tokens[lair.now][young]})
    assert lair.carrion[young] > 0 and young not in w.food
