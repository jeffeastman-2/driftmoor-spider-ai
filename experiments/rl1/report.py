import os
"""Matched outcomes, split by historical benchmark and holdout."""
import json,csv,statistics as st
from pathlib import Path
from collections import Counter
ROOT=Path(os.environ.get('RL1_OUT',Path(__file__).resolve().parent/'runs')).expanduser().resolve()
rows=[]
for g in 'ABC':
    for f in sorted((ROOT/g).glob('*/summary.json')):
        r=json.loads(f.read_text())
        p=r.pop('population')
        assert len(p)==1000 and p[-1]==r['living']
        r.update(group=g,split='fresh' if r['seed']>=91301 else 'historical',established=int(p[-1]>2),tail=st.mean(p[-200:]),peak=max(p))
        rows.append(r)
assert len(rows)==60
def save(name,rows):
    with (ROOT/name).open('w') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
save('trials.csv',[{k:v for k,v in r.items() if k not in ('goals','changes')} for r in rows])
stats=[]
for split in ['historical','fresh','all']:
    for group in 'ABC':
        pool=[r for r in rows if (split=='all' or r['split']==split) and r['group']==group]
        def total(k):return sum(r[k] for r in pool)
        stats.append(dict(split=split,group=group,established=total('established'),extinct=sum(r['living']==0 for r in pool),
            reproduced=sum(bool(r['eggs']) for r in pool),living=total('living'),median=st.median(r['living'] for r in pool),
            last200=round(st.mean(r['tail'] for r in pool),3),eggs=total('eggs'),hatches=total('hatches'),
            first_egg_median=st.median([r['first_egg'] for r in pool if r['first_egg']] or [0]),
            starvation_per_1000_decisions=round(1000*total('starvation')/total('decisions'),3),
            decisions=total('decisions'),changes=sum(sum(r['changes'].values()) for r in pool)))
        print(stats[-1])
save('summary.csv',stats)
changes=Counter()
for r in rows:changes.update(r['changes'])
print(changes.most_common(10))
save('changes.csv',[dict(switch=k,count=v) for k,v in changes.most_common()])
pairs=[]
for seed in sorted(set(r['seed'] for r in rows)):
    a,b,c=sorted([r for r in rows if r['seed']==seed],key=lambda r:r['group'])
    pairs.append(dict(seed=seed,split=a['split'],v4=a['living'],explore=b['living'],ppo=c['living'],delta=c['living']-a['living'],v4_eggs=a['eggs'],ppo_eggs=c['eggs'],v4_first=a['first_egg'],ppo_first=c['first_egg']))
save('paired.csv',pairs)
print('wins/losses',sum(p['delta']>0 for p in pairs),sum(p['delta']<0 for p in pairs))
