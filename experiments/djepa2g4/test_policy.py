from types import SimpleNamespace
from .policy import Explore, Growth, Learned, scene, offer


def observation():
    return dict(
        self=dict(heading_deg=0, speed_ft=5, hunger=0, local_clearance_ft=[10] * 8),
        contacts=[
            dict(track=i, modality="vision", range_ft=3, relative_position_ft=[3, 0])
            for i in range(5)
        ],
    )


def test_visual_recognition():
    obs = observation()
    obs["contacts"][0]["modality"] = "sound"
    obs["contacts"][1]["range_ft"] = 13
    assert [c["track"] for c in scene(obs, {0, 1, 2})[0]] == [2]
    assert not offer(obs, scene(obs, {0, 1, 2}), dict(action="wait"))


def test_preserve_motor_choices():
    obs = observation()

    def propose(action="wait"):
        return offer(obs, scene(obs, set(range(5))), dict(action=action))

    assert not propose("attack")
    assert not propose("feed")
    assert propose()[1]["heading_deg"] == 180
    obs["food_in_view"] = [dict(range_ft=9, remaining=1)]
    assert not propose()
    obs["food_in_view"] = [dict(range_ft=4, remaining=0.01)]
    assert not propose()
    obs["food_in_view"] = []
    obs["incoming_damage"] = 1
    assert not propose()
    obs["incoming_damage"] = 0
    obs["self"]["local_clearance_ft"] = [0] * 8
    assert not propose()


def test_decision_and_cooldown():
    obs = observation()
    w = SimpleNamespace(tokens={"a": {i: i for i in range(5)}})
    cmd = dict(action="wait")
    for cls in (Explore, Learned):
        policy = cls("B", 691)
        policy.births["a"] = 0
        policy.siblings["a"] = range(5)
        obs["self"]["hunger"] = 0
        trial = policy.consider_dispersal(w, "a", obs, cmd, 1)
        if cls is Learned:
            assert trial["turn_reason"] == "disperse"
        assert policy.consider_dispersal(w, "a", obs, cmd, 8) is cmd
        obs["self"]["hunger"] = 1
        trial = policy.consider_dispersal(w, "a", obs, cmd, 9)
        if cls is Learned:
            assert trial is cmd
        assert policy.impact["opportunities"] == 2
        assert policy.rng.getstate() == Growth("B", 691).rng.getstate()
