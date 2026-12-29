"""Can v3 hunt each engine creature on Level 4, and can the creature hurt it?

The two rats become the species (a * makes it hunt). Exploratory: twelve seeds each.
python -m experiments.djepa5a.creatures
"""
import os,sys,tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
S=Path(tempfile.mkdtemp())
M="scenario/creatures/miscellaneous/";X="scenario/creatures/monsters/"
ZOO={"cave_rat":(M,0),"rattlesnake":(M,0),"giant_lizard":(M,0),"wolf":(M,0),"darkmantle":(X,0),"spider_swarm":(M,0),
 "rattlesnake*":(M,1),"giant_lizard*":(M,1),"darkmantle*":(X,1),"spider_swarm*":(M,1),"wolf*":(M,1),"dire_wolf*":(M,1),"shadowbeast*":(X,1),"giant_boar*":(M,1),"brown_bear*":(M,1),"will_o_wisp*":(X,1)}
def one(a):
    kind,seed=a;base,bites=ZOO[kind];name=kind.strip("*")
    d=Path(tempfile.mkdtemp(dir=S));os.environ["DRIFTMOOR_WORLD_DB"]=str(d/"w.sqlite3")
    from experiments.djepa5a.places import run_in
    from experiments.djepa3a0.state import step
    import engine.md_loader as L
    from spider_sim import feeding,ecology
    rec=L._actor_record
    swap=lambda p,k:rec(Path(str(p).replace(M+"cave_rat/",base+name+"/")),k)
    try:
        with patch.object(L,"_actor_record",swap): r=run_in(d/"l","A",seed,4)
    except Exception as e: return kind,dict(error=repr(e)[:200])
    w=r.world;c=w.config.characters["cave_rat_1"];b=w.bodies["cave_rat_1"]
    value=feeding.food_value if name=="cave_rat" else (lambda i,b,f=feeding.food_value:f("x" if i.startswith("cave_rat") else i,b))
    n=Counter();adults=["freight_spider","freight_spider_female"];n["value"]=value("cave_rat_1",b);n["hp"]=c.character.current_hp
    def arm():
        for k in w.prey_roots:
            if k.startswith("cave_rat_") and bites and not isinstance(r.policies.get(k),ecology.GoalBaseline):r.policies[k]=ecology.GoalBaseline(seed=seed+len(k))
    arm()
    with patch.object(feeding,"food_value",value):
        for t in range(200):
            for q in step(r):
                a,q=q["actor"],q["result"];v=w._target(a,q["target"]) if q.get("target") else None
                if a in w.spiders:
                    if q["action"]=="attack" and v and v.startswith("cave_rat_"):n["att"]+=1;n["hit"]+=bool(q.get("hit"));n["kill"]+=bool(q.get("target_defeated"))
                    if q["action"]=="feed" and v and v.startswith("cave_rat_"):n["ate_it"]+=q.get("consumed") or 0
                    n["food"]+=q.get("consumed") or 0
                elif a.startswith("cave_rat_") and q["action"]=="attack":
                    who="adult" if v in adults else "young" if v in w.spiders else "other"
                    n["bites_"+who]+=bool(q.get("hit"));n["dmg_"+who]+=q.get("damage") or 0;n["kills_"+who]+=bool(q.get("target_defeated"))
            n["young"]=max(n["young"],len(set(w.juveniles or {})&w.active))
            arm()
    n["founders_alive"]=sum(x in w.active for x in adults)
    return kind,dict(n,body=(b.width,b.depth,b.height))
if __name__=="__main__":
    J=[(k,s) for k in ZOO for s in range(99101,99113)]
    with ProcessPoolExecutor(8) as p:R=list(p.map(one,J))
    for k in ZOO:
        q=[r for a,r in R if a==k]
        if "error" in q[0]:print(k,q[0]);continue
        m=lambda x:round(sum(r.get(x,0) for r in q)/len(q),2)
        print(f"{k:14s} body {q[0]['body']} hp {m('hp')} food worth {m('value')} | v3 attacks {m('att')} hits {m('hit')} kills {m('kill')} eaten {m('ate_it')} (all food {m('food')}) | bites adults {m('bites_adult')} young {m('bites_young')} others {m('bites_other')} | damage to adults {m('dmg_adult')} young {m('dmg_young')} | kills adults {m('kills_adult')} young {m('kills_young')} others {m('kills_other')} | most young alive {m('young')} | founders alive {m('founders_alive')}/2")
