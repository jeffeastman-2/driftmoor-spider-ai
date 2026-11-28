"""Compact evidence for wounded-food corrective training, with explicit limits."""
import argparse,gzip,json
from pathlib import Path
from collections import Counter
from spider_sim.feeding import safe_recovery_meal


def report(root):
    training=json.loads((root/'safe-recovery-model-v4/results.json').read_text())
    probes=json.loads((root/'safe-recovery-probes-v4.json').read_text())
    heldout=json.loads((root/'safe-recovery-model-v4/heldout-assessment.json').read_text())
    trials=[]
    for f in sorted((root/'safe-recovery-closed-loop-v4').glob('*/summary.json')):
        s=json.loads(f.read_text());counts=Counter()
        with gzip.open(f.parent/'decisions.jsonl.gz','rt') as log:
            for line in log:
                row=json.loads(line)
                if safe_recovery_meal(row['observation']):
                    counts['safe_critical_food_decisions']+=1
                    counts['safe_critical_waits']+=row['result']['status']=='waited'
                    counts['safe_critical_survive_choices']+=row['teacher_goal']=='survive'
        trials.append({**{k:s[k] for k in ('seed','mode','turns','living_spiders','eggs','deaths','starvation_deaths','food_consumed')},**dict(counts)})
    aggregate={}
    for mode in ('teacher','previous','corrected'):
        rows=[r for r in trials if r['mode']==mode]
        aggregate[mode]={'runs':len(rows),'established_groups':sum(r['living_spiders']>2 for r in rows),
            **{key:sum(r.get(key,0) for r in rows) for key in ('living_spiders','eggs','safe_critical_food_decisions','safe_critical_waits','safe_critical_survive_choices')}}
    return {'schema':'safe-recovery-v4','change':'Teacher allows low-HP food recovery without sensed non-conspecific threats or incoming damage; network learns from examples, no runtime goal override.',
        'architecture':training['architecture'],'initial_sha256':training['initial_sha256'],
        'training':{'corpus':training['corpus'],'counts':training['counts'],'unique_student_correction_decisions':training['unique_recovery_decisions'],
                    'correction_repeat':training['recovery_repeat'],'epochs':training['epochs'],'selected_epoch':training['models']['gru']['best_epoch'],
                    'selection':training['selection'],'updated':'encoder, GRU and goal head; fixed pursuit motor'},
        'heldout_copying':{name:{key:r[key] for key in ('accuracy','macro_f1_present')} for name,r in heldout.items()},
        'focused_seeds':probes['seeds'],
        'focused':{name:{k:v for k,v in r.items() if k not in ('details','seconds')} for name,r in probes['models'].items()},
        'closed_loop':{'seeds':[571,587,601,613],'turns':500,'trials':trials,'aggregate':aggregate},
        'limitations':['Recorded turn-140 replay fixes past actions; it is a decision probe, not a rescued live encounter.',
            'Focused cases share scenario families with training and vary seed-derived placements; they are mechanism checks, not broad landscape generalization.',
            'Twelve already-starving cases cannot finish approaching/wrapping before starvation with their starting HP; teacher and corrected model both lose them.',
            'The corrected model still waits in some post-combat recovery contexts; the focused success does not eliminate this failure generally.',
            'One training initialization and four short population seeds do not establish general superiority or long-run equilibrium.',
            'This is corrective imitation, not reward learning or an operational JEPA world-model planner.']}


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=report(a.root);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['closed_loop']['aggregate'],indent=2))

if __name__=='__main__':main()
