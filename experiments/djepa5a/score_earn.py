"""Score the learning-from-results test. See PROTOCOL_EARN.md. Run from the repo root.

python -m experiments.djepa5a.score_earn
"""

import collections as C
import csv
import glob

import numpy as np

rng=np.random.default_rng(0)
K=("hunted","food","alive","food_rat","food_cricket","food_snake","food_monitor","food_shadowbeast","snakes_killed","monitors_killed","snake_bites","monitor_bites","bites_spider","empty_bites","move","turns","hunger")
for c in("danger","calm"):
    t=C.defaultdict(lambda:C.defaultdict(list))
    fs=sorted(glob.glob(f"experiments/djepa5a/results/earn/{c}/*.csv"))
    for f in fs:
        for r in csv.DictReader(open(f)):
            r["hunted"]=sum(float(r["food_"+k]) for k in("rat","cricket","snake","monitor"))
            t[r["arm"]][f].append([float(r[k]) for k in K])
    m={a:np.array([np.mean(v[f],0) for f in fs]) for a,v in t.items()}
    n={a:sum(map(len,v.values())) for a,v in t.items()}
    for g in("before","earned"):m[g]=np.mean([m[f"{g}-{i}"] for i in(1,2,3)],0)
    print("\n==",c,len(fs),"room sets; episodes per arm",set(n.values()))
    print("".ljust(10),*K)
    for a in sorted(m):print(a.ljust(10),*(f"{x:.2f}" for x in m[a].mean(0)))
    pick=rng.integers(0,len(fs),(20000,len(fs)))
    def ci(a,b):
        d=m[a]-m[b];z=d[pick].mean(1);print(f"{a} - {b}:",*(f"{K[i]} {d[:,i].mean():+.3f} ({np.percentile(z[:,i],2.5):+.3f},{np.percentile(z[:,i],97.5):+.3f})" for i in(0,1,2,10,11)))
    for p in(("earned","before"),("earned","coach"),("earned","v3"),("before","coach"),*((f"earned-{i}",f"before-{i}") for i in(1,2,3))):ci(*p)
