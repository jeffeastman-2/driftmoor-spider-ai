"""Focused engine episodes for wounded feeding and conservative threat response.

World interventions set initial conditions only. Senses, actions, wrapping,
nutrition, healing and starvation are resolved by the existing engine.
"""
import argparse,gzip,itertools,json,random,shutil,math
from pathlib import Path
from collections import Counter
import torch
from experiments.game_runtime import game_root
from experiments.collect_lifecycle_experience import SPLITS
from experiments.lifecycle_experience import ExperienceRecorder
from experiments.run_lifecycle_long import cache_static_geometry
from spider_sim.ecology import EcologyEncounter,SPIDER,FEMALE_SPIDER,ecology_round
from spider_sim.feeding import FeedingPolicy
from spider_sim.pursuit import PursuitPolicy,load as load_motor
from spider_sim.learned_lifecycle import LearnedLifecyclePolicy


class Wait:
    def choose(self,obs):return {'action':'wait'}


def cases():
    result=[dict(hp=hp,hunger=hunger,wrapped=wrapped,distance=distance,threat=False)
        for hp,hunger,wrapped,distance in itertools.product((3,5,8),(.4,.875,1.),(False,True),(4.,12.))]
    result += [{**c,'threat':True} for c in result[::3]]
    return result


def make_case(seed,index,case,motor,model=None):
    w=EcologyEncounter(seed+index*1000,feeding_cycle=True,spider_pair=True,lifecycle=True)
    cache_static_geometry(w.geometry)
    rng=random.Random(seed+index*1000)
    x,y=103+rng.uniform(-.5,.5),140+rng.uniform(-.5,.5)
    angle=math.radians(rng.uniform(-20,20))
    w.active={SPIDER};w.positions[SPIDER]=(x,y,'Fungal Stores')
    w.config.characters[SPIDER].character.current_hp=case['hp'];w.hunger[SPIDER]=case['hunger']
    w.healing_hp_per_round=1;w.healing_hunger_limit=.1;w.hunger_per_round=.01
    w.starvation_interval=1;w.modern_pacing=True;w.zone_webs=True;w.mate_hunger_limit=.3
    # An existing dead Shadowbeast is food, not an active target. Suppress its
    # replacement only in these isolated initial-condition probes.
    food='freight_shadowbeast';w.positions[food]=(x+case['distance']*math.cos(angle),y+case['distance']*math.sin(angle),'Fungal Stores')
    w.config.characters[food].character.current_hp=0;w.replaced_beasts.add(food)
    w.food={food:{'wrap_turns':3 if case['wrapped'] else 0,'remaining':2.5}}
    if case['threat']:
        threat='cave_rat_1';w.positions[threat]=(x-4,y,'Fungal Stores');w.active.add(threat)
    elif index%3==0:
        w.positions[FEMALE_SPIDER]=(x,y+4,'Fungal Stores');w.active.add(FEMALE_SPIDER)
        w.hunger[FEMALE_SPIDER]=.5
    hunter=PursuitPolicy(motor,approach=True,facing='track',rest_without_goal=True,local_motion=True,seed=seed+index)
    p=FeedingPolicy(hunter) if model is None else LearnedLifecyclePolicy(hunter,model,'male')
    p.mate_hunger_threshold=.1;p.resume_hunting=.3;p.mate_hunger_limit=.3
    p.proprioception=lambda:{'sex':'male','mate_cooldown_turns':0}
    policies={a:Wait() for a in w.positions};policies[SPIDER]=p
    return w,policies


def collect(ordinary,output,pursuit,turns=24):
    output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((ordinary/'manifest.json').read_text())
    manifest.update(origin='corrected ordinary teacher episodes plus focused engine initial conditions',
        focused_cases=cases(),focused_turns=turns,ordinary_source=str(ordinary),
        teacher_correction='critical HP can approach/wrap/feed perceived food without sensed non-conspecific contacts or recent damage')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    motor=load_motor(pursuit);summary=[]
    for split,seeds in SPLITS.items():
        for seed in seeds:
            root=output/f'seed-{seed}';root.mkdir();counts=Counter();n=0
            shutil.copyfile(ordinary/f'seed-{seed}'/'decisions.jsonl.gz',root/'decisions.jsonl.gz')
            with gzip.open(root/'decisions.jsonl.gz','at',compresslevel=1) as log:
                for index,case in enumerate(cases()):
                    w,policies=make_case(seed,index,case,motor);recorder=ExperienceRecorder(w,policies)
                    for turn in range(turns):
                        recorder.prepare();records=ecology_round(w,policies,turn)
                        for row in recorder.decisions(seed,turn+1,records):
                            if row['actor']!=SPIDER:continue
                            row.update(split=split,actor=f'focused-{index}-{SPIDER}',initial_condition=case)
                            log.write(json.dumps(row,separators=(',',':'))+'\n');n+=1;counts[row['teacher_goal']]+=1
                        if SPIDER not in w.active:break
            summary.append(dict(seed=seed,split=split,focused_decisions=n,goals=dict(counts)))
            print(json.dumps(summary[-1]),flush=True)
    (output/'focused-summary.json').write_text(json.dumps(summary,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ordinary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--pursuit',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);collect(a.ordinary,a.output,a.pursuit)

if __name__=='__main__':main()
