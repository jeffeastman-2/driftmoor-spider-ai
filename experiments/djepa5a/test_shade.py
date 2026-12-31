import numpy as np
import pytest

from .shade import BACK_AFTER, STRIKES, Shade

RAT, YOUNG, SPIDER, OWN = (0.5, 1, 0.5), (2, 2, 1), (4, 4, 2), (2, 5, 3)


def sees(*animals, health=1.0, last=None):
    return dict(self=dict(hp_fraction=health, body_dimensions_ft=list(OWN)), last_result=last,
                contacts=[dict(track=f"contact_{i}", modality="vision", range_ft=gap,
                               relative_position_ft=[gap, 0, 0], body_dimensions_ft=list(size))
                          for i, (size, gap) in enumerate(animals)])


def beast(**state):
    b = Shade(1)
    vars(b).update(dict(ready=False), **state)
    b.random.randint = lambda *_: 1  # The sweep never comes back.
    return b


def test_it_picks_the_weakest_and_ignores_small_animals_and_its_own_kind():
    assert beast().choose(sees((SPIDER, 4), (YOUNG, 6)))["target"] == "contact_1"
    b = beast()
    b.choose(sees((RAT, 5), (OWN, 5)))
    assert b.goal == "prowl"
    b.choose(sees((SPIDER, 50)))
    assert b.goal == "stalk"


def test_it_strikes_a_few_times_then_slips_away():
    b = beast()
    for _ in range(STRIKES):
        assert b.choose(sees((SPIDER, 5)))["action"] == "attack"
    act = b.choose(sees((SPIDER, 5)))
    assert b.goal == "vanish" and act["heading_deg"] == 180
    b.choose(sees())
    assert b.goal == "lurk"
    hurt = beast()
    hurt.choose(sees((SPIDER, 5), health=0.4))
    assert hurt.goal == "vanish"
    crowd = beast()
    crowd.choose(sees((SPIDER, 5), (SPIDER, 9), (SPIDER, 12)))
    assert crowd.goal == "vanish"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from .places import run_in

    return run_in(tmp_path_factory.mktemp("shade") / "live", "A", 99401, "g31", True, shade=True)


def test_sweep_shadow_silence_and_dissolving(run):
    from experiments.djepa3a0.state import step

    from .aim import View
    from .appearance import colors
    from .tremor import tremor

    w, gloom, me = run.world, run.gloom, run.policies["shade_1"]
    assert w.max_hp["shade_1"] == 12 and w.config.characters["shade_1"].weapons
    assert any("piercing" in r.lower() for r in w.config.characters["shade_1"].character.damage_resistances)
    spider = "freight_spider_female"
    x, y, room = w.positions[spider]
    w.positions["shade_1"] = (x + 6, y, room)

    def tone():
        view = View(w, run.visible_positions(), spider)
        return colors(w, view)[view.seen("shade_1")].mean(0) / 255

    from models.body_geometry import Orientation

    w.orientations[spider] = Orientation(heading=0)
    hidden = tone()
    me.goal, me.ready = "sweep", False
    before, speed = w.config.characters[spider].character.current_hp, w.config.characters[spider].character.speed
    for _ in range(30):
        gloom.act_and_sweep("shade_1", {"action": "wait"})
        if w.config.characters[spider].character.current_hp < before:
            break
    assert w.config.characters[spider].character.current_hp < before
    assert w.config.characters[spider].character.speed != speed
    assert w.incoming_damage[spider]
    shown = tone()
    assert "shade_1" not in w.veiled and shown[2] - shown[1] > hidden[2] - hidden[1] + 0.15
    feel = tremor(run)
    feel.feel(spider)
    run.round += 1
    w.positions["shade_1"] = (x + 12, y, room)
    assert "shade_1" not in feel.feel(spider)[1]
    w.config.characters["shade_1"].character.current_hp = 1
    w.positions["shade_1"] = (x + 4, y, room)
    for _ in range(60):
        got = w.act(spider, {"action": "attack", "target": w.tokens[spider]["shade_1"]})
        if got.get("target_defeated"):
            break
    assert got["target_defeated"] and w.food["shade_1"]["remaining"] == 0
    assert "shade_1" not in run.visible_positions()
    for _ in range(BACK_AFTER + 4):
        step(run)
    assert w.positions["shade_2"][2] and w.silent == {"shade_2"}
    assert spider in run.gloom.slowed or w.config.characters[spider].character.speed == speed


def test_courier_is_untouched(run):
    assert "freight_shadowbeast" in run.world.config.characters
    assert np.isclose(run.world.max_hp["freight_shadowbeast"], 12)
