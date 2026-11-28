"""Paused viewer for an explicitly selected experimental lifecycle checkpoint."""
import argparse,hashlib,math
from pathlib import Path
import torch
from aiohttp import web
from experiments.watch_level2 import LiveRun,create_app
from experiments.lifecycle_rules import RULES
from spider_sim.learned_lifecycle import LearnedLifecyclePolicy,load


class LearnedLiveRun(LiveRun):
    def __init__(self,output,model,pursuit,seed=42,rounds=1000,*,resume=False,next_model=None):
        self.next_model=Path(next_model).resolve() if next_model else None
        if self.next_model:load(self.next_model)  # Validate before touching an existing episode.
        self.lifecycle_path=Path(model).resolve();self.lifecycle_network=load(self.lifecycle_path)
        self.lifecycle_hash=hashlib.sha256(self.lifecycle_path.read_bytes()).hexdigest()
        super().__init__(output,seed,rounds,resume=resume,spider_model=pursuit,spider_facing='track',
            spider_local_motion=True,replenish_prey=True,feeding_cycle=True,random_prey=True,spider_pair=True,lifecycle=True)

    def make_policies(self,world):
        policies=super().make_policies(world)
        for actor in world.spiders:
            policies[actor]=LearnedLifecyclePolicy(policies[actor].hunter,self.lifecycle_network,world.spiders[actor])
        self.controller_signature.update(lifecycle_goal_sha256=self.lifecycle_hash,lifecycle_rules=dict(RULES))
        self.mode=f'dJEPA learned lifecycle {self.lifecycle_network.feature_version} · {self.lifecycle_path.parent.name} · experimental · learned pursuit · other creatures scripted · recovery below10% / mating cutoff30%'
        return policies

    def status(self):
        result=super().status()
        result['checkpoint']=str(self.lifecycle_path)
        if self.next_model:
            result['next_checkpoint']=str(self.next_model)
            result['message']+=f' · next Restart: {self.next_model.parent.name}'
        return result

    def restart(self,seed=None):
        if not self.next_model:return super().restart(seed=seed)
        previous=(self.lifecycle_path,self.lifecycle_network,self.lifecycle_hash,self.mode,dict(self.controller_signature))
        candidate=self.next_model
        self.lifecycle_network=load(candidate);self.lifecycle_path=candidate
        self.lifecycle_hash=hashlib.sha256(candidate.read_bytes()).hexdigest()
        try:super().restart(seed=seed)
        except Exception:
            self.lifecycle_path,self.lifecycle_network,self.lifecycle_hash,self.mode,self.controller_signature=previous
            raise
        self.next_model=None

    def apply_profile(self):
        w=self.world
        w.healing_hp_per_round=1;w.healing_hunger_limit=.1;w.mate_hunger_limit=.3
        for actor in w.spiders:
            p=self.policies[actor];p.mate_hunger_threshold=.1;p.resume_hunting=.3;p.mate_hunger_limit=.3
            p.proprioception=lambda actor=actor,w=w:{'sex':w.spiders[actor],
                'mate_cooldown_turns':math.ceil(max(0,w.mate_cooldown.get(actor,0)-w.elapsed_seconds)/6)}

    def set_hunger_rate(self,turn):
        super().set_hunger_rate(turn);self.apply_profile()

    def publish(self,records):
        self.apply_profile();super().publish(records)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--pursuit',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--rounds',type=int,default=1000)
    p.add_argument('--port',type=int,default=8082);p.add_argument('--interval',type=float,default=1.)
    p.add_argument('--next-model',type=Path,help='Use this checkpoint on the next Restart; preserve current episode weights')
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 1<=a.rounds<=5000 or not .1<=a.interval<=60:p.error('Use 1..5000 rounds and interval .1..60 seconds')
    torch.set_num_threads(1)
    run=LearnedLiveRun(a.output,a.model,a.pursuit,a.seed,a.rounds,resume=a.resume,next_model=a.next_model)
    print(f'Open http://localhost:{a.port}/ — paused; {run.mode}',flush=True)
    web.run_app(create_app(run,a.interval),host='127.0.0.1',port=a.port)

if __name__=='__main__':main()
