"""Score a color, depth and dark test: python -m experiments.djepa5a.score TRIALS.csv"""

import csv,os,sys
import numpy as np
R=list(csv.DictReader(open(sys.argv[1])));rng=np.random.default_rng(0)
G=dict(v3=["v3"],coach=["coach"],color=["color-1","color-2","color-3"],depth=["depth-1","depth-2","depth-3"],dark=["dark-1"])
seeds=sorted({r["seed"] for r in R});I=rng.integers(0,len(seeds),(10000,len(seeds)))
f=dict(prey=lambda r:float(r["food_rat"])+float(r["food_cricket"]),rat=lambda r:float(r["food_rat"]),cricket=lambda r:float(r["food_cricket"]),food=lambda r:float(r["food"]),beast=lambda r:float(r["food_shadowbeast"]),alive=lambda r:float(r["alive"]),turns=lambda r:float(r["turns"]),kills=lambda r:float(r["kills"]),bites=lambda r:float(r["bites_prey"]),empty=lambda r:float(r["empty_bites"]),onsp=lambda r:float(r["bites_spider"]),ate=lambda r:float(float(r["food_rat"])+float(r["food_cricket"])>0))
def by(arms,k):return np.array([np.mean([f[k](r) for r in R if r["arm"] in arms and r["seed"]==s]) for s in seeds])
for a in list(G)+G["color"]+G["depth"]:print(a.ljust(8),{k:round(by(G.get(a,[a]),k).mean(),2) for k in f})
for k in("prey","food","alive"):
    for a,b in(("color","dark"),("depth","dark"),("color","depth"),("color","v3"),("color","coach")):
        d=by(G[a],k)-by(G[b],k);print(k,a,"-",b,round(d.mean(),2),np.percentile(d[I].mean(1),(2.5,97.5)).round(2))
