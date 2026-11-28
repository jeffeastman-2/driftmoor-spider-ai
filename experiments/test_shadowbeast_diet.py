from spider_sim.ecology import EcologyEncounter,baseline_policies,SPIDER,SHADOWBEAST_MIN_PREY_VOLUME_FT3
from spider_sim.lifecycle import finish_round


def setup_world():
    w=EcologyEncounter(42,feeding_cycle=True,spider_pair=True,lifecycle=True,replenish_prey=True)
    beast='freight_shadowbeast';w.positions[beast]=(103,140,'Fungal Stores')
    w.positions['cave_rat_1']=(104,140,'Fungal Stores')
    w.positions['cave_cricket_1']=(105,140,'Fungal Stores')
    w.active={beast,'cave_rat_1','cave_cricket_1'}
    return w,baseline_policies(w,42),beast


def test_beast_does_not_kill_or_generate_food_from_small_prey():
    w,ps,beast=setup_world();before={a:w.config.characters[a].character.current_hp for a in w.active}
    for _ in range(20):
        cmd=ps[beast].choose(w.observation_for(beast))
        assert cmd['action']=='wait'
        w.act(beast,cmd)
    assert not w.food and not w.replace_dead_prey()
    assert all(w.config.characters[a].character.current_hp==hp for a,hp in before.items())


def test_beast_chooses_spider_over_nearer_rat_and_cricket():
    w,ps,beast=setup_world();w.positions[SPIDER]=(108,140,'Fungal Stores');w.active.add(SPIDER)
    cmd=ps[beast].choose(w.observation_for(beast))
    assert cmd=={'action':'attack','target':w.tokens[beast][SPIDER]}


def test_small_contacts_still_available_for_wounded_avoidance():
    w,ps,beast=setup_world();w.config.characters[beast].character.current_hp=1
    assert ps[beast].choose(w.observation_for(beast))['action']=='move'
    assert ps[beast].goal=='survive'


def test_replacement_beast_inherits_large_prey_diet():
    w,ps,beast=setup_world();w.config.characters[beast].character.current_hp=0;w.active.discard(beast)
    finish_round(w,ps)
    replacement=next(a for a in w.active if a.startswith('freight_shadowbeast_'))
    assert ps[replacement].min_prey_volume_ft3==SHADOWBEAST_MIN_PREY_VOLUME_FT3
