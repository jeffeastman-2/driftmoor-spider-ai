import pytest
from experiments.test_lifecycle import world_and_policies
from spider_sim.ecology import ecology_round
from spider_sim.lifecycle import BEAST
from spider_sim.messengers import MessengerSchedule, GATE, LIFT


def setup_route(interval):
    w, policies = world_and_policies()
    w.physical_silk = True
    w.messengers = MessengerSchedule(w, policies, interval)
    return w, policies, w.messengers


def test_only_founders_start_at_half_hunger():
    from experiments.test_lifecycle import lay
    w, policies, _ = setup_route(100)
    assert list(w.hunger.values()) == [.5, .5]
    sac = lay(w)
    for t in range(3):
        ecology_round(w, policies, t)
    assert [w.hunger[c] for c in w.egg_sacs[sac]["children"]] == [.8, .8]


def test_round_trip_crossings_and_clean_exits():
    w, policies, m = setup_route(10)
    events = []
    for t in range(16):
        ecology_round(w, policies, t)
        events.extend((t+1, e["event"],e["destination"]) for e in w.lifecycle_events
                      if e["event"].startswith("courier"))
        if t in (0,10):
            assert w.positions[m.actor][2] == "Receiving Floor"
        if 4 <= t <= 9:
            assert not any(k.startswith(BEAST) for k in w.active)
    assert events == [(1,"courier_arrived",LIFT),(5,"courier_delivered",LIFT),
                      (11,"courier_arrived",GATE),(15,"courier_delivered",GATE)]
    assert len(m.departed) == 2
    assert not (m.departed & (set(w.food) | w.active))


def test_kill_keeps_carcass_and_does_not_reschedule():
    w, policies, m = setup_route(10)
    ecology_round(w,policies,0)
    w.config.characters[BEAST].character.current_hp = 0
    w.active.discard(BEAST)
    w.food[BEAST] = dict(remaining=2.5,wrap_turns=0)
    for t in range(1,10):
        ecology_round(w,policies,t)
        assert m.actor is None and m.next_round == 11
        assert not any(k.startswith(BEAST) for k in w.active)
    assert m.lost == 1 and BEAST not in m.departed and BEAST in w.food
    ecology_round(w,policies,10)
    assert (m.origin,m.destination) == (LIFT,GATE)
    assert m.actor != BEAST and m.actor in w.active


def test_busy_route_skips_slots_and_never_overlaps():
    w, policies, m = setup_route(2)
    for t in range(6):
        ecology_round(w,policies,t)
        assert m.sent == 1
    ecology_round(w,policies,6)
    assert m.sent == 2 and m.destination == GATE


def test_invalid_schedule():
    with pytest.raises(ValueError):
        setup_route(0)
