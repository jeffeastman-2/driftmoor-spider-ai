import os
"""Summarize disagreements by context and their first occurrence per cavern."""
from collections import defaultdict,Counter
from pathlib import Path
import gzip,csv,json,statistics
root=Path(os.environ.get('RL1_OUT',Path(__file__).resolve().parent/'runs')).expanduser().resolve()
groups=defaultdict(list)
first=[]
for d in sorted((root/'C').iterdir()):
    s=json.loads((d/'summary.json').read_text())
    a=json.loads((root/'A'/d.name/'summary.json').read_text())
    records=list(map(json.loads,gzip.open(d/'changes.jsonl.gz')))
    assert len(records)==sum(s['changes'].values())
    for r in records:groups[r[2],r[3]].append((s['seed'],*r))
    different=next((t for t,(x,y) in enumerate(zip(s['population'],a['population']),1) if x!=y),None)
    if different:
        assert records and records[0][0]<=different
    first.append([s['seed'],*(records[0] if records else ['']*10),different])
with (root/'first-change.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['seed','turn','actor','original','ppo','hunger','hp_fraction','status','food_visible','incoming_damage','contacts','first_population_difference'])
    w.writerows(first)
with (root/'behavior.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['original','ppo','decisions','caverns','individuals','median_hunger','median_hp_fraction','outcomes'])
    for (old,new),rows in sorted(groups.items(),key=lambda x:-len(x[1])):
        w.writerow([old,new,len(rows),len({r[0] for r in rows}),len({r[:1]+r[2:3] for r in rows}),statistics.median(r[5] for r in rows),statistics.median(r[6] for r in rows),json.dumps(Counter(r[7] for r in rows))])
