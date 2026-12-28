from experiments.djepa3a.report import paired

from .run import choose, offer, utility


def obs(x):
    return dict(
        self={"speed_ft": 5},
        contacts=[dict(track="t", modality="vision", relative_position_ft=[x, 0, 0])],
    )


def test_bite_and_reposition():
    attack = dict(action="attack", target="t")
    assert offer(obs(5), dict(action="wait"), "t") == attack
    move = offer(obs(4), attack, "t")
    assert move["distance_ft"] == 1 and move["face_track"] == "t"
    assert offer(obs(30), dict(action="wait"), "t")["distance_ft"] == 5
    assert (
        offer(obs(8), dict(action="move", heading_deg=359, distance_ft=5), "t") is None
    )


def test_private_hunt_only():
    cmd = dict(action="wait")
    assert offer(obs(6), cmd, "other") is None
    for changes in [dict(modality="web"), dict(conspecific=True)]:
        scene = obs(4)
        scene["contacts"][0].update(changes)
        assert offer(scene, cmd, "t") is None
    assert offer(dict(obs(4), incoming_damage=[1]), cmd, "t") is None
    assert offer(obs(4), dict(action="feed"), "t") is None


def test_frozen_weights_and_ties():
    readings = {
        t: dict(alive=True, hunger=0, hp=1, food=100, kills=10) for t in (10, 25, 100)
    }
    assert utility(readings) == 115
    readings[100].update(alive=False, hunger=1, hp=0)
    assert utility(readings) == 5
    pairs = [
        dict(original={"B1": 1, "B2": 0}, alternative={"B1": 1 + 1e-10, "B2": 2})
    ] * 3
    assert not choose(pairs, "B1") and choose(pairs, "B2")


def test_hatch_change_is_unpaired():
    rows = [
        dict(
            seed=1,
            arms={"A": dict(alive=0, eligible=0), "B2": dict(alive=3, eligible=16)},
        )
    ]
    assert paired(rows, "B2") == {}
