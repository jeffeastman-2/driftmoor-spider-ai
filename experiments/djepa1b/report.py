"""Summarize runs with paired, within-initialization changes against one turn."""
import json
import csv
import torch
from statistics import mean
from experiments.djepa1b.run import OUT, HORIZONS, MODES, fit, live, folder

def read(path):
    return json.loads(path.read_text())

def save(path, rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def eligibility():
    data=torch.load(fit.ROOT/'dataset.pt',weights_only=True)
    records=[]
    for horizon in (0,*HORIZONS):
        labels=torch.cat([r[3][:max(len(r[3])-horizon,0)] for r in data['train']])
        known=labels[labels[:,0]>=0]
        records.append(dict(horizon=horizon,total=len(labels),observable=len(known),
                            deaths_within_10=int(known[:,0].sum()),feeds_within_10=int(known[:,1].sum())))
    return records

def report():
    info=read(OUT/'manifest.json')
    rows, probes, summary=[],[],[]
    for m in MODES:
        for regime in ('natural','matched'):
            control={}
            for h in HORIZONS:
                c=25 if regime=='matched' and h!=25 else None
                trials=[]
                scores=[]
                for i in fit.INITS:
                    name=f'{m}-{i}'
                    d=folder(h,c)/name
                    metrics=read(d/'metrics.json')
                    assert metrics['test']['n']==info['pairs']['test']['0']
                    reference=fit.ROOT/name
                    if regime=='natural' and h==1 and (reference/'metrics.json').exists():
                        assert metrics==read(reference/'metrics.json')
                    score=dict(init=i,rank=metrics['rank'],**metrics['test'])
                    scores.append(score)
                    if not (regime=='matched' and h==25):
                        probes.append(dict(regime=regime,mode=m,h=h,**score))
                    for seed in live.SEEDS:
                        path=d/f'live-{seed}'
                        result=read(path/'outcome.json')
                        pop=read(path/'population.json')
                        assert (result['seed'],result['init'],result['mode'])==(seed,i,m)
                        assert len(pop)==result['turns']==live.TURNS and pop[-1]==result['living']
                        assert sum(read(path/'goals.json').values())==result['decisions']
                        if regime=='natural' and h==1 and (reference/path.name/'population.json').exists():
                            assert pop==read(reference/path.name/'population.json')
                        if not (regime=='matched' and h==25):
                            rows.append(dict(regime=regime,h=h,**result))
                        trials.append(result)
                        if h==1:control[i,seed]=result
                gains=losses=0
                counts=[]
                for i in fit.INITS:
                    sub=[r for r in trials if r['init']==i]
                    counts.append(sum(r['living']>2 for r in sub))
                    for r in sub:
                        prior=control[i,r['seed']]
                        gains+=int(r['living']>2 and prior['living']<=2)
                        losses+=int(r['living']<=2 and prior['living']>2)
                s=dict(mode=m,regime=regime,h=h,pairs=info['pairs']['train'][str(c or h)])
                for k in ['accuracy','f1','death_ap','feed_ap','death_brier','feed_brier','rank']:
                    s[k]=round(mean(b[k] for b in scores),5)
                summary.append(dict(**s,established=sum(counts),by_init='/'.join(map(str,counts)),gains=gains,losses=losses,
                    extinct=sum(r['living']==0 for r in trials),reproduced=sum(r['eggs']>0 for r in trials),
                    eggs=sum(r['eggs'] for r in trials),living=sum(r['living'] for r in trials),
                    tail_mean=round(mean(r['tail'] for r in trials),3)))
    assert len(rows)==420 and len(probes)==42
    dest=OUT/'report'
    dest.mkdir(exist_ok=True)
    save(dest/'summary.csv',summary)
    save(dest/'eligibility.csv',eligibility())
    save(dest/'live.csv',rows)
    save(dest/'probes.csv',probes)
    (dest/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print((dest/'summary.csv').read_text())

if __name__=='__main__':report()
