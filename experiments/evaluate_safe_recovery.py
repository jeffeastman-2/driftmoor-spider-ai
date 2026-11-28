"""Frozen-model recovery probes on fresh seeds; no changes to the live run."""
import argparse,json,time,hashlib,math
from pathlib import Path
from collections import Counter
import torch
from experiments.safe_recovery_cases import cases,make_case
from spider_sim.ecology import ecology_round,SPIDER
from spider_sim.feeding import safe_recovery_meal
from spider_sim.learned_lifecycle import load
from spider_sim.pursuit import load as load_motor
from spider_sim.meal_target import select_meal
from spider_sim.lifecycle_model import encode_observation,GOALS


def evaluate(model,motor,seeds,turns=24):
    results=[]
    for seed in seeds:
        for index,case in enumerate(cases()):
            w,policies=make_case(seed,index,case,motor,model);goals=Counter();waits=0;food=0.;first_feed=None;first=None
            for turn in range(turns):
                rows=ecology_round(w,policies,turn)
                row=next((r for r in rows if r['actor']==SPIDER),None)
                if row is None:break
                if first is None:first=row['goal']
                goals[row['goal']]+=1;consumed=row['result'].get('consumed',0);food+=consumed
                if consumed>0 and first_feed is None:first_feed=turn+1
                if safe_recovery_meal(row['observation']) and row['result']['status']=='waited':waits+=1
                if SPIDER not in w.active:break
            results.append(dict(seed=seed,case=index,initial=case,first_goal=first,first_feed=first_feed,
                food_consumed=food,safe_critical_waits=waits,goals=dict(goals),
                final_hp=w.config.characters[SPIDER].character.current_hp,alive=SPIDER in w.active))
    safe=[r for r in results if not r['initial']['threat']];threat=[r for r in results if r['initial']['threat']]
    return dict(cases=len(results),safe_cases=len(safe),safe_cases_fed=sum(r['first_feed'] is not None for r in safe),
        safe_initial_food_choice=sum(r['first_goal'] in ('approach_meal','wrap','feed') for r in safe),
        safe_critical_waits=sum(r['safe_critical_waits'] for r in safe),
        safe_alive=sum(r['alive'] for r in safe),threat_cases=len(threat),
        threat_initial_retreat=sum(r['first_goal']=='survive' for r in threat),details=results)



@torch.no_grad()
def recorded_probe(model,directory,turn=140):
    """Teacher-force the recorded past; this probe does not execute new actions."""
    hidden=None;previous='hunt';meal=None;prior=None;answer=None
    for file in sorted(Path(directory).glob('day1_*.json')):
        snapshot=json.loads(file.read_text())
        if snapshot['turn']>turn:break
        for row in snapshot['ecology_decisions']:
            if row['actor']!=SPIDER:continue
            obs=dict(row['observation'],self=dict(row['observation']['self']))
            until=(prior or {}).get('ecology_mate_cooldown',{}).get(SPIDER,0)
            obs['self'].update(sex='male',last_goal=previous,
                mate_cooldown_turns=math.ceil(max(0,until-(snapshot['turn']-1)*6)/6))
            selected=select_meal(obs,meal);obs['selected_meal']=selected
            logits,hidden=model.step(torch.tensor(encode_observation(obs,model.feature_version))[None,None],hidden)
            probs=logits[0,0].softmax(-1).tolist()
            answer=dict(turn=snapshot['turn'],goal=GOALS[int(logits[0,0].argmax())],
                probabilities=dict(zip(GOALS,probs)),recorded_probabilities=row['plan']['lifecycle_probabilities'])
            if row['goal'] in ('approach_meal','wrap','feed') and selected:meal=selected['track']
            previous=row['goal']
        prior=snapshot
    return answer

def main():
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',required=True);p.add_argument('--pursuit',required=True)
    p.add_argument('--recording',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[503,521,541,557]);a=p.parse_args()
    torch.set_num_threads(1);motor=load_motor(a.pursuit);result={'schema':'safe-recovery-v4','seeds':a.seeds,'models':{}}
    for item in ['teacher=',*a.models]:
        name,path=item.split('=',1);start=time.monotonic()
        r=evaluate(load(path) if path else None,motor,a.seeds)
        if path and a.recording:r['recorded_turn140_probe']=recorded_probe(load(path),a.recording)
        r['seconds']=time.monotonic()-start;r['sha256']=hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
        result['models'][name]=r;a.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({'model':name,**{k:v for k,v in r.items() if k not in ('details','recorded_turn140_probe')}}),flush=True)

if __name__=='__main__':main()
