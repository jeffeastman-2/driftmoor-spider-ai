"""Isolated RL-1 runner. No changes to the engine or upstream policy."""
import os,sys,json,hashlib,math,random,gzip
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
ROOT=Path(os.environ.get('RL1_OUT',HERE/'runs')).expanduser().resolve()
ENGINE=Path(os.environ.get('DRIFTMOOR_ROOT',REPO.parent/'Driftmoor')).expanduser().resolve()
os.environ['DRIFTMOOR_ROOT']=str(ENGINE)
sys.path.insert(0,str(REPO))
import torch
from spider_sim.runtime import game_root
assert game_root()==ENGINE
from experiments.watch_learned_lifecycle import LearnedLiveRun
from experiments.run_lifecycle_long import cache_static_geometry
from spider_sim.ecology import ecology_round
from spider_sim.learned_lifecycle import LearnedLifecyclePolicy,load,GOALS,select_meal,encode_observation
BASE=REPO/'models/original-v4'
ORIG=BASE/'gru.pt'
MOTOR=BASE/'spider.pt'
OLD=[631,647,659,673,691,709,727,743,761,773]
NEW=list(range(91301,91311))
TEMP=.5
def check():
    ref=json.loads((HERE/'results'/'baseline.json').read_text())
    for path,key in [(ORIG,'model'),(MOTOR,'pursuit')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==ref[key+'_sha256']
    assert Path(sys.modules['engine.md_loader'].__file__).resolve().is_relative_to(ENGINE)

class Policy(LearnedLifecyclePolicy):
    @torch.no_grad()
    def choose(self,obs):
        meal=select_meal(obs,self.meal)
        private=dict(obs,self={**obs['self'],**self.proprioception(),'last_goal':self.goal},selected_meal=meal)
        x=torch.tensor(encode_observation(private,'v3'),dtype=torch.float32)
        logits,self.hidden=self.model.step(x[None,None],self.hidden)
        z=logits[0,0]
        greedy=int(z.argmax())
        if self.model.sample:
            logp=(z/TEMP).log_softmax(0)
            action=self.model.rng.choices(range(len(GOALS)),weights=logp.exp().tolist())[0]
        else:
            logp=z.log_softmax(0)
            action=greedy
        self.last_probabilities=logp.exp().tolist()
        self.transition=(self.hidden.flatten(),action,float(logp[action]))
        selected=GOALS[action]
        command=self.execute(selected,obs,meal=meal)
        self.goal=selected
        self.hunter.task.previous=command
        if selected!='hunt':
            self.hunter.task.track=None
            self.hunter.task.last=None
        return command

def simulate(job):
    folder,model,seed,turns,sample,training=job
    torch.set_num_threads(1)
    check()
    out=Path(folder)/str(seed)
    run=LearnedLiveRun(out,model,MOTOR,seed,turns)
    w=run.world
    cache_static_geometry(w.geometry)
    net=run.lifecycle_network
    net.sample=sample
    net.rng=random.Random(seed+8310000)
    original=load(ORIG)
    for a in w.spiders:
        run.policies[a]=Policy(run.policies[a].hunter,net,w.spiders[a])
    paths=defaultdict(list)
    stats=Counter()
    pops=[]
    first=None
    changes=Counter()
    distribution=Counter()
    log=gzip.open(out/'changes.jsonl.gz','wt',compresslevel=1)
    for t in range(turns+int(training)):
        run.set_hunger_rate(t)
        before=set(w.spiders)&w.active
        records=ecology_round(w,run.policies,t)
        if t==turns:
            # One extra observation for truncation bootstrap, never scored.
            next_state={r['actor']:run.policies[r['actor']].transition[0] for r in records if r['actor'] in before}
            break
        parents=Counter()
        for e in w.lifecycle_events:
            stats[e['event']]+=1
            if e['event']=='egg_sac_laid':
                parents.update(e['parents'])
                if first is None:first=t+1
        alive=w.active&set(w.spiders)
        dead=before-alive
        stats['deaths']+=len(dead)
        pops.append(len(alive))
        acted=set()
        for r in records:
            a=r['actor']
            if a not in before:continue
            acted.add(a)
            state,action,lp=run.policies[a].transition
            reward=(.001 if a in alive else -1.)+parents[a]
            stats['decisions']+=1
            distribution[GOALS[action]]+=1
            if training:
                paths[a].append([state,action,lp,reward,t+1])
            elif model!=ORIG:
                # Both policies share a frozen representation on this actual history.
                with torch.no_grad():base=int(original.actor(state).argmax())
                if base!=action:
                    changes[GOALS[base]+' -> '+GOALS[action]]+=1
                    own=r['observation']['self']
                    log.write(json.dumps([t+1,a,GOALS[base],GOALS[action],own['hunger'],own['hp_fraction'],r['result'].get('status'),
                        bool(r['observation'].get('food_in_view')),bool(r['observation'].get('incoming_damage')),
                        len(r['observation'].get('contacts',[]))])+'\n')
        assert set(parents)<=acted
        if training:
            for a in dead-acted:
                if paths[a]:paths[a][-1][3]-=1.001
        if (t+1)%100==0:(out/'progress').write_text(str(t+1))
    log.close()
    if training:
        packed=[]
        for a,rows in paths.items():
            if not rows:continue
            h,i,l,r,t=zip(*rows)
            # Terminal unless a surviving actor can act at the next boundary.
            packed.append((a,torch.stack(h),torch.tensor(i),torch.tensor(l),torch.tensor(r),torch.tensor(t),next_state.get(a)))
        torch.save(packed,out/'rollout.pt')
    summary=dict(seed=seed,turns=turns,living=pops[-1],first_egg=first,eggs=stats['egg_sac_laid'],hatches=stats['egg_sac_hatched'],
        deaths=stats['deaths'],starvation=stats['starvation_death'],decisions=stats['decisions'],goals=distribution,
        changes=changes,population=pops)
    assert pops[-1]==2+2*summary['hatches']-summary['deaths']
    (out/'summary.json').write_text(json.dumps(summary))
    return seed,pops[-1],summary['eggs'],summary['decisions']
