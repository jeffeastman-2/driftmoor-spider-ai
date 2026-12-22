"""Route tests execute Driftmoor moves and construction, without teleporting between sheets."""
import pytest
from experiments.djepa2b.strategies import ConnectedTeacher
from experiments.test_lifecycle import world_and_policies
from spider_sim.ecology import SPIDER
from engine.webs import _bounds, _overlap


@pytest.fixture
def world():
    w, _ = world_and_policies()
    w.physical_silk = True
    w.zone_webs = True
    w.hunger[SPIDER] = .05
    w.positions[SPIDER] = (60, 70, "Receiving Floor")
    w.last_results[SPIDER] = {"status": "fed"}
    return w


def observe_crossing(teacher):
    for t,x in enumerate((58, 60, 62)):
        contact = dict(track="nearby", modality="vision", body_dimensions_ft=[.5,1,.5],
                       relative_position_ft=[x-60,0,0])
        teacher.observe_traffic(SPIDER, (60,70), {"contacts":[contact]}, t)


@pytest.mark.parametrize("strategy,count", [("perimeter",8), ("tripwire",14), ("interception",5)])
def test_connected_layouts(world, strategy, count):
    teacher = ConnectedTeacher(strategy)
    if strategy == "interception":
        observe_crossing(teacher)
    for turn in range(3,40):
        obs = world.observation_for(SPIDER)
        cmd = teacher(world, SPIDER, obs, turn)
        if cmd is None:
            break
        result = world.act(SPIDER, cmd)
        assert result["status"] in ("spun","moved")
    sheets = [item for k,item in world.config.items.items() if k.startswith("silk_")]
    assert len(sheets) == count
    assert teacher.stats["finished"] == 1
    assert world.hunger[SPIDER] == pytest.approx(.05 + count*.01)
    assert all(_overlap(_bounds(a), _bounds(b)) for a,b in zip(sheets,sheets[1:]))
    if strategy == "perimeter":
        assert _overlap(_bounds(sheets[0]), _bounds(sheets[-1]))
        assert all((s.position.x,s.position.y) != (60,70) for s in sheets)
    else:
        assert all(s.position.x == pytest.approx(60) for s in sheets)
    if strategy == "tripwire":
        assert teacher.stats["long_starts"] == 1
        assert _bounds(sheets[-1])[3] == pytest.approx(140)


def test_interception_needs_recent_repeated_traffic(world):
    teacher = ConnectedTeacher("interception")
    assert teacher.route(world.geometry, SPIDER, (60,70)) == []
    observe_crossing(teacher)
    assert teacher.route(world.geometry, SPIDER, (60,70))
    teacher.observe_traffic(SPIDER, (60,70), {"contacts":[]}, 44)
    assert not teacher.route(world.geometry, SPIDER, (60,70))


@pytest.mark.parametrize("hazard", ["damage","hunger","courtship","obstacle"])
def test_interrupted_route_returns_control(world, hazard):
    teacher = ConnectedTeacher("perimeter")
    cmd = teacher(world, SPIDER, world.observation_for(SPIDER), 0)
    assert cmd["action"] == "move"
    if hazard != "obstacle":
        world.act(SPIDER, cmd)
    else:
        world.last_results[SPIDER] = {"action":"move","status":"blocked"}
    obs = world.observation_for(SPIDER)
    if hazard == "damage":
        obs["incoming_damage"] = [{"damage_hp":1}]
    if hazard == "hunger":
        obs["self"]["hunger"] = .75
    if hazard == "courtship":
        obs["contacts"].append({"courtship_signal":True})
    assert teacher(world, SPIDER, obs, 1) is None
    assert SPIDER not in teacher.plans
