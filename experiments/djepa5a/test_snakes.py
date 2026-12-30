from math import dist

import pytest

from .palette import blue, repaint, tones
from .snakes import ALIVE, BACK_AFTER, Coiled


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from .places import run_in

    return run_in(tmp_path_factory.mktemp("snakes") / "live", "A", 99201, "g31", True, snakes=True)


def test_a_snake_is_not_counted_as_a_rat():
    from .live import meal

    assert [meal(c) for c in ("rattlesnake_3", "cave_rat_1", "cave_cricket_2", "egg")] == [
        "snake", "rat", "cricket", "other"]


def seen(gap, track="contact_1", size=(4, 4, 2)):
    return dict(self=dict(body_dimensions_ft=[1, 1, 0.5]), contacts=[dict(
        track=track, modality="vision", range_ft=gap, body_dimensions_ft=size)])


def test_it_warns_before_it_bites_and_leaves_others_alone():
    s = Coiled(1)
    assert s.choose(seen(5))["action"] == "wait"
    assert s.choose(seen(5)) == {"action": "attack", "target": "contact_1"}
    s = Coiled(1)
    s.choose(seen(5))
    assert s.choose(seen(9))["action"] == "wait"  # It backed off, so no bite.
    assert s.choose(seen(5))["action"] == "wait"  # And the next visit is warned afresh.
    s = Coiled(1)
    assert all(s.choose(seen(4, size=(0.5, 1, 0.5)))["action"] != "attack" for _ in range(20))


def test_bite_venom_death_and_replacement(run):
    from experiments.djepa3a0.state import step

    w, den = run.world, run.den
    snakes = [c for c in den.snakes() if c in w.active]
    assert len(snakes) == ALIVE and w.max_hp[snakes[0]] == 2
    snake, spider = snakes[0], "freight_spider"
    x, y, room = w.positions[snake]
    w.positions[spider] = (x + 3, y, room)
    full, total = w.max_hp[spider], 0
    for _ in range(40):
        w.config.characters[spider].character.current_hp = full
        w.incoming_damage.clear()
        q = w.act(snake, {"action": "attack", "target": w.tokens[snake][spider]})
        lost = full - w.config.characters[spider].character.current_hp
        assert q["damage"] == lost <= 1 + 8
        if lost:
            assert w.incoming_damage[spider][-1]["damage_hp"] == lost
        total += lost
    assert total > 40  # The weapon alone does 1 a hit.
    assert len(den.bites) > 10
    w.config.characters[snake].character.current_hp = 0
    w.active.discard(snake)
    for _ in range(BACK_AFTER + 1):
        step(run)
    alive = [c for c in den.snakes() if c in w.active]
    assert f"rattlesnake_{ALIVE + 1}" in w.config.characters
    assert len(alive) <= ALIVE
    assert w.geometry.zone_at is not None and all(w.positions[c][2] for c in alive)


def test_snakes_get_their_own_color_and_practice_stays_off_blue(run):
    w, first = run.world, run.world.seed
    assert len(tones(w)) == 5  # Spider, rat, cricket, shadowbeast and snake.
    try:
        for seed in range(150):
            w.seed = seed
            repaint(w, "mostly-new")
            assert not any(blue(t) for t in w.palette.values())
            repaint(w, "new-all")
    finally:
        w.seed = first
        repaint(w, "normal")
