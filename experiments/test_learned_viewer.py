from experiments.watch_learned_lifecycle import LearnedLiveRun
from spider_sim.lifecycle_model import LifecycleModel,feature_names,GOALS
from spider_sim.pursuit import PursuitModel,save
from spider_sim.learned_lifecycle import LearnedLifecyclePolicy
import torch


def test_learned_viewer_starts_paused_replays_and_restarts_with_profile(tmp_path):
    actor=LifecycleModel(True,feature_version='v3');model=tmp_path/'actor.pt'
    torch.save({'state_dict':actor.state_dict(),'features':feature_names('v3'),'goals':GOALS,'recurrent':True},model)
    motor=PursuitModel(21);motor.value_kind='negative_action_logit';pursuit=tmp_path/'pursuit.pt';save(motor,pursuit)
    run=LearnedLiveRun(tmp_path/'live',model,pursuit,42,20)
    assert not run.running and run.round==0
    assert all(isinstance(run.policies[a],LearnedLifecyclePolicy) for a in run.world.spiders)
    assert run.world.mate_hunger_limit==.3 and run.world.healing_hunger_limit==.1
    for _ in range(5):run.step()
    restored=LearnedLiveRun(run.output,model,pursuit,42,20,resume=True)
    assert restored.round==5 and restored.world.positions==run.world.positions
    assert restored.world.hunger==run.world.hunger and not restored.running
    restored.restart()
    assert restored.round==0 and restored.episode==2 and not restored.running
    assert all(restored.policies[a].hidden is None for a in restored.world.spiders)
    assert restored.world.healing_hp_per_round==1

    assert restored.seed==42
    restored.restart(seed=43)
    assert restored.seed==43 and restored.round==0 and restored.episode==3
    assert not restored.running
    assert all(restored.policies[a].hidden is None for a in restored.world.spiders)
    assert 'seed 43' in restored.status()['message']
    assert (restored.output/'previous_episodes'/'episode-0002'/'day1_00000.json').exists()
    fresh=LearnedLiveRun(tmp_path/'fresh',model,pursuit,43,20)
    assert restored.world.positions==fresh.world.positions
    restored.step();fresh.step()
    assert restored.world.positions==fresh.world.positions
    assert restored.world.hunger==fresh.world.hunger

    # A queued checkpoint must not alter the resumed episode or its memory.
    candidate=tmp_path/'corrected'/'gru.pt';candidate.parent.mkdir()
    actor.actor[-1].bias.data[0]+=1
    torch.save({'state_dict':actor.state_dict(),'features':feature_names('v3'),'goals':GOALS,'recurrent':True},candidate)
    staged=LearnedLiveRun(restored.output,model,pursuit,43,20,resume=True,next_model=candidate)
    old_hash=staged.lifecycle_hash
    assert staged.world.positions==restored.world.positions
    assert staged.lifecycle_path==model.resolve()
    assert staged.status()['next_checkpoint']==str(candidate.resolve())
    staged.restart(seed=44)
    assert staged.lifecycle_hash!=old_hash and staged.next_model is None
    assert staged.lifecycle_path==candidate.resolve() and staged.seed==44 and staged.round==0
    assert all(staged.policies[a].hidden is None for a in staged.world.spiders)
    assert 'corrected' in staged.status()['message']
