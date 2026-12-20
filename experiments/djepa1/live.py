"""Closed-loop transfer, identical frozen linear policy protocol in every arm."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import json,math,torch
from experiments.djepa1.fit import ROOT,MODES,INITS,MASK,LifecycleModel
from experiments.djepa1.collect import MOTOR
from experiments.watch_level2 import LiveRun
from experiments.lifecycle_rules import current_rules
from experiments.run_lifecycle_long import cache_static_geometry
from spider_sim.learned_lifecycle import LearnedLifecyclePolicy,load
from spider_sim.ecology import ecology_round

SEEDS=range(32101,32111)
TURNS=500

class Readout(LifecycleModel):
    def __init__(self,path):
        super().__init__(feature_version='v3')
        saved=torch.load(path,weights_only=True)
        self.encoder.load_state_dict(saved['encoder'])
        self.memory.load_state_dict(saved['memory'])
        self.actor=torch.nn.Linear(64,11)
        self.actor.load_state_dict(saved['probe'])
        self.mu,self.sd=saved['mu'],saved['sd']
        self.eval().requires_grad_(False)

    def step(self,x,hidden=None):
        x=x.clone()
        x[:,:,MASK]=0.
        h,hidden=self.memory(self.encoder(x),hidden)
        return self.actor((h-self.mu)/self.sd)[:,:,:9],hidden

class NearestPolicy(LearnedLifecyclePolicy):
    def choose(self,obs):
        self.meal=None
        return super().choose(obs)

def trial(job, *, root=ROOT):
    mode,init,seed=job
    torch.set_num_threads(1)
    folder=root/f'{mode}-{init}'
    dest=folder/f'live-{seed}'
    path=dest/'outcome.json'
    if path.exists():return json.loads(path.read_text())
    if mode=='v4':
        folder.mkdir(exist_ok=True)
        model=load(MOTOR.parent/'gru.pt')
        controller=LearnedLifecyclePolicy
    else:
        model=Readout(folder/'probe.pt')
        controller=NearestPolicy
    run=LiveRun(dest,seed,TURNS,spider_model=MOTOR,spider_facing='track',spider_local_motion=True,
                replenish_prey=True,feeding_cycle=True,random_prey=True,spider_pair=True,lifecycle=True)
    w=run.world
    cache_static_geometry(w.geometry)
    for a in w.spiders:
        run.policies[a]=controller(run.policies[a].hunter,model,w.spiders[a])
    pops=[]
    first=None
    events=Counter()
    goals=Counter()
    fed=0
    for t in range(TURNS):
        current_rules(run,t)
        for a in w.active.intersection(w.spiders):
            policy=run.policies[a]
            assert isinstance(policy,controller)
            policy.proprioception=lambda a=a:dict(sex=w.spiders[a],mate_cooldown_turns=math.ceil(max(0,w.mate_cooldown.get(a,0)-w.elapsed_seconds)/6))
        records=ecology_round(w,run.policies,t)
        for r in records:
            if r['actor'] in w.spiders:
                goals[r['goal']]+=1
                fed+=int(r['result'].get('consumed',0)>0)
        events.update(e['event'] for e in w.lifecycle_events)
        if first is None and events['egg_sac_laid']:first=t+1
        pops.append(len(w.active.intersection(w.spiders)))
    (dest/'population.json').write_text(json.dumps(pops))
    (dest/'goals.json').write_text(json.dumps(goals))
    result=dict(mode=mode,init=init,seed=seed,turns=len(pops),first_egg=first,eggs=events['egg_sac_laid'],
                living=pops[-1],peak=max(pops),tail=sum(pops[-100:])/100,
                extinction=pops.index(0)+1 if 0 in pops else None,
                starvation=events['starvation_death'],feeds=fed,decisions=sum(goals.values()))
    path.write_text(json.dumps(result))
    return result

if __name__=='__main__':
    with ProcessPoolExecutor(10) as pool:
        futures=[pool.submit(trial,(m,i,s)) for s in SEEDS for i in INITS for m in MODES]
        for f in as_completed(futures):
            print(f.result(),flush=True)
