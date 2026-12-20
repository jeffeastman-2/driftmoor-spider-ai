"""Verify complete runs and summarize matched trials. No simulator required."""
import json,csv,os
from statistics import mean
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('DJEPA_OUT',HERE/'runs')).resolve()
out=ROOT/'report'
out.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_text())
def write(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
spec=read(ROOT/'data/manifest.json')
spec['counts']={split:sum(read(ROOT/f'data/seed-{s}/summary.json')['decisions'] for s in seeds)
                for split,seeds in spec['splits'].items()}
(out/'data.json').write_text(json.dumps(spec,indent=2)+'\n')
metrics=[];live=[];summary=[];detailed=[]
for mode in ['random','imitation','predictive','hybrid','v4']:
    for init in ([0] if mode=='v4' else [83,137,251]):
        folder=ROOT/f'{mode}-{init}'
        if mode!='v4':
            m=read(ROOT/f'random-{init}.json' if mode=='random' else folder/'metrics.json')
            assert m['test']['n']==spec['counts']['test']
            assert m['rank']>1 and m['mean_sd']>0.
            for seed,row in m['by_seed'].items():
                detailed.append(dict(mode=mode,init=init,seed=seed,**row))
            row=dict(mode=mode,init=init,rank=m['rank'],mean_sd=m['mean_sd'],**m['test'])
            a=read(ROOT/f'action-{init}.json').get(mode,{})
            row.update(actual=a.get('actual'),shuffled=a.get('shuffled'))
            metrics.append(row)
        if mode=='random':continue
        for seed in range(32101,32111):
            d=folder/f'live-{seed}'
            s=read(d/'outcome.json')
            pop=read(d/'population.json')
            assert len(pop)==s['turns']==500 and s['living']==pop[-1]
            assert sum(read(d/'goals.json').values())==s['decisions']
            assert (s['mode'],s['init'],s['seed'])==(mode,init,seed)
            live.append(s)
    r=[x for x in metrics if x['mode']==mode]
    p=[x for x in live if x['mode']==mode]
    s=dict(mode=mode)
    for key in ['accuracy','f1','death_ap','feed_ap','death_brier','feed_brier','rank']:
        s[key]=round(mean(x[key] for x in r),5) if r else None
    s.update(trials=len(p),established=sum(x['living']>2 for x in p) if p else None,
             extinct=sum(x['living']==0 for x in p) if p else None,
             reproduced=sum(x['eggs']>0 for x in p) if p else None,
             eggs=sum(x['eggs'] for x in p) if p else None,
             mean_living=round(mean(x['living'] for x in p),2) if p else None)
    summary.append(s)
write('summary.csv',summary)
write('probes.csv',metrics)
write('by_seed.csv',detailed)
write('live.csv',live)
print((out/'summary.csv').read_text())
