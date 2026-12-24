"""Validate 80 trajectories and report paired effects per seed."""
import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from statistics import mean, median

from experiments.djepa2a.report import table
from experiments.djepa2a.run import SEEDS
from experiments.djepa2c.ecology import GROUPS, DELAY, RULES

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "djepa2a" / "results"
FOOD = ("rat_food", "cricket_food", "shadowbeast_food", "other_food")
COUNTS = ("established", "living", "eggs", "hatches", "deaths", "starvation", "feeds",
          "actions", "touching", "web_only", "built", "repairs", "rejected", "destroyed",
          "live_sheets", "births", "prey_rounds", "cricket_entries", "rat_entries",
          "cricket_catches", "rat_catches", "authored_catches", "new_catches", "struggles",
          "escaped", "released_break", "held_kills", "spider_held_kills", "held_final")


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def validate(data):
    g = data["group"]
    population = data["population"]
    assert len(population) == data["turns"] == 1000
    assert data["living"] == population[-1] == 2+2*data["hatches"]-data["deaths"]
    assert data["established"] == int(data["living"] > 2)
    assert data["mean_last_200"] == mean(population[-200:])
    assert data["rejected"] == 0
    assert len(data["spins"]) == data["built"]+data["repairs"]
    catches = data["cricket_catches"] + data["rat_catches"]
    assert catches == data["authored_catches"] + data["new_catches"]
    assert catches == sum(data[k] for k in ("held_kills","escaped","released_break","held_final"))
    assert data["spider_held_kills"] <= data["held_kills"]
    assert data["held_food"] <= data["rat_food"] + data["cricket_food"] + 1e-6
    if g.endswith("off"):
        assert not data["spins"] and data["new_catches"] == 0
    if g[0] in "AB":
        assert not catches and not data["struggles"]
    if g[0] in "AC":
        assert data["prey_rounds"] == 4000
    else:
        # Each replaced lineage spent exactly DELAY rounds absent. At the
        # cutoff up to four further replacements can still be pending.
        missing = 4000-data["prey_rounds"]-DELAY*data["births"]
        assert 0 <= missing <= 4*DELAY, missing


def aggregate(group, trials):
    sums = {k:sum(r[k] for r in trials) for k in COUNTS}
    for k in (*FOOD, "held_food"):
        sums[k] = round(sum(r[k] for r in trials),6)
    total = sum(sums[k] for k in FOOD)
    return dict(group=group, **sums, final_median=median(r["living"] for r in trials),
                mean_last_200=round(sum(r["mean_last_200"] for r in trials),3),
                mean_live_prey=sums["prey_rounds"]/(1000*len(trials)),
                catches=sums["authored_catches"]+sums["new_catches"],
                total_food=round(total,6),
                shadowbeast_pct=round(100*sums["shadowbeast_food"]/total,3) if total else None,
                held_pct=round(100*sums["held_food"]/total,3) if total else None)


def pair_rows(data):
    pairs = []
    for g in "ABCD":
        for seed in SEEDS:
            off, on = [data[f"{g}-{mode}",seed] for mode in ("off","on")]
            pairs.append(dict(group=g,seed=seed,off=off["living"],on=on["living"],
                              final_delta=on["living"]-off["living"],
                              off_last_200=off["mean_last_200"],on_last_200=on["mean_last_200"],
                              late_delta=round(on["mean_last_200"]-off["mean_last_200"],3),
                              established_delta=on["established"]-off["established"]))
    return pairs


def effects(pairs):
    """Contrast the effect of the builder with/without traps on the same seeds."""
    result = []
    for label, a, b in (("A", "A", None), ("B","B",None), ("C","C",None), ("D","D",None),
                        ("C-A","C","A"), ("D-B","D","B")):
        for key in ("final_delta","late_delta"):
            lookup = {(r["group"],r["seed"]):r[key] for r in pairs}
            delta = [round(lookup[a,s]-(lookup[b,s] if b else 0),3) for s in SEEDS]
            result.append(dict(contrast=label,metric=key,total=round(sum(delta),3),
                               median=round(median(delta),4),positive=sum(x>0 for x in delta),
                               tied=delta.count(0),negative=sum(x<0 for x in delta),
                               min_without_one=round(sum(delta)-max(delta),3),
                               max_without_one=round(sum(delta)-min(delta),3)))
    return result


def report(runs, results):
    meta = json.loads((runs/"manifest.json").read_text())
    ref = json.loads((REF/"manifest.json").read_text())
    assert meta["groups"] == list(GROUPS)
    assert meta["treatments"]["delay_rounds"] == DELAY
    assert meta["treatments"]["rules"] == json.loads(json.dumps(RULES))
    for key in ("turns","seeds","model","pursuit"):
        assert meta[key] == ref[key]
    data = {}
    for row in read_csv(runs/"trials.csv"):
        g, seed = row["group"], int(row["seed"])
        trial = json.loads((runs/f"{g}-{seed}"/"summary.json").read_text())
        assert (g,seed) not in data
        assert all(str(trial[k] if trial[k] is not None else "") == v for k,v in row.items())
        validate(trial)
        data[g,seed] = trial
    assert set(data) == {(g,s) for g in GROUPS for s in SEEDS}
    # Compare every common stored trial statistic, not just the final count.
    for old in read_csv(REF/"trials.csv"):
        if old["group"] not in ("B","C"):
            continue
        g = "A-off" if old["group"] == "B" else "A-on"
        new = data[g,int(old["seed"])]
        for key,v in old.items():
            if key != "group":
                assert (new[key] is None if not v else math.isclose(float(v),new[key],abs_tol=1e-6)), (g,old["seed"],key,v,new[key])
    summary = [aggregate(g,[data[g,s] for s in SEEDS]) for g in GROUPS]
    pairs = pair_rows(data)
    history = [dict(turn=i+1, **{g:sum(data[g,s]["population"][i] for s in SEEDS)
                               for g in GROUPS}) for i in range(1000)]
    for old,new in zip(read_csv(REF/"population.csv"),history,strict=True):
        assert new["A-off"] == int(old["B"]) and new["A-on"] == int(old["C"])
    results.mkdir(parents=True,exist_ok=True)
    for file in ("trials.csv","manifest.json"):
        shutil.copyfile(runs/file,results/file)
    table(results/"summary.csv",summary)
    table(results/"paired.csv",pairs)
    table(results/"effects.csv",effects(pairs))
    table(results/"population.csv",history)
    plot(results,history)
    diagnostics(results,pairs,summary)


def plot(results,history):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(11,6.5),sharex=True,sharey=True)
    fig.suptitle("dJEPA-2C   /   Living spiders across ten caverns",x=.07,ha="left",
                 fontsize=17,weight="bold",color="#152e42")
    for ax,g in zip(axes.flat,"ACBD"):
        ax.set_title(f"{g}    "+("Immediate" if g in "AC" else "Delayed")+" prey replacement   ·   "
                     +("trapping" if g in "CD" else "ordinary silk"),loc="left",fontsize=11,pad=9)
        for mode,name,color in (("off","No building","#576580"),("on","Building","#007862")):
            curve = [row[f"{g}-{mode}"] for row in history]
            ax.plot(range(1,1001),curve,lw=1.6,color=color,label=f"{name}   {curve[-1]}")
        ax.set(xlim=(0,1000),ylim=(0,1.25*max(max(r[g] for g in GROUPS) for r in history)))
        ax.axvspan(801,1000,color="#8899aa",alpha=.10,lw=0)
        ax.grid(axis="y",alpha=.18)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.legend(loc="upper left",ncol=2,fontsize=9,frameon=False)
    fig.text(.07,.035,"Turn 1 to 1,000   /   Shading marks the final 200 turns. Legend counts are survivors at turn 1,000.",fontsize=10,color="#435466")
    fig.subplots_adjust(top=.85,bottom=.13,left=.07,right=.97,wspace=.13,hspace=.29)
    fig.savefig(results/"comparison.png",dpi=150)
    plt.close(fig)


def diagnostics(results, pairs, summary):
    """Show diet composition and paired outcomes, with the seed as the unit."""
    import matplotlib.pyplot as plt
    fig, (diet,paired) = plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={"width_ratios":[1.1,1]})
    fig.suptitle("dJEPA-2C   /   Where the food comes from and when building helps",
                 x=.09,ha="left",fontsize=16,weight="bold",color="#152e42")
    diet.set_title("Nutrition consumed by spiders",loc="left",fontsize=12,pad=14)
    y = [0,1,2.6,3.6,5.2,6.2,7.8,8.8]
    left = [0.]*8
    labels = ["Shadowbeast","Rat","Cricket","Other"]
    for key, label, color in zip(("shadowbeast_food","rat_food","cricket_food","other_food"),
                                  labels,("#423565","#24847a","#efb454","#b7c4d6")):
        pct = [100*d[key]/d["total_food"] for d in summary]
        diet.barh(y,pct,left=left,height=.83,label=label,color=color)
        if key == "shadowbeast_food":
            for i, v in enumerate(pct):
                diet.text(2,y[i],f"{v:.1f}%",color="white",va="center",fontsize=9)
        left = [a+b for a,b in zip(left,pct)]
    diet.set_yticks(y,[r["group"].replace("-","  ·  ") for r in summary])
    diet.set(xlim=(0,100),ylim=(9.6,-.8))
    diet.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
    diet.legend(loc="upper left",bbox_to_anchor=(-.03,-.09),ncol=4,frameon=False,
                fontsize=8,handlelength=1.1,columnspacing=.9)
    paired.set_title("Building effect over the last 200 turns",loc="left",fontsize=12,pad=14)
    mx = max(abs(r["late_delta"]) for r in pairs) or 1
    for i,s in enumerate(SEEDS):
        for j,g in enumerate("ABCD"):
            n = next(r["late_delta"] for r in pairs if r["seed"]==s and r["group"]==g)
            color = "#007862" if n>0 else "#c75324"
            paired.barh(i,.98,left=j,height=.96,color=color,alpha=.045+.72*abs(n)/mx)
            paired.text(j+.49,i,f"{n:+.1f}" if abs(n)>=.05 else "0",ha="center",va="center",fontsize=9)
    paired.set(ylim=(9.5,-.5),xlim=(0,4),ylabel="Seed")
    paired.set_yticks(range(len(SEEDS)),[str(s) for s in SEEDS])
    paired.set_xticks([.5,1.5,2.5,3.5],list("ABCD"))
    paired.set_xlabel("Mean living spiders with building minus without",labelpad=10,fontsize=9)
    for ax in (diet,paired):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
    fig.subplots_adjust(left=.09,right=.97,wspace=.29,top=.80,bottom=.21)
    fig.text(.09,.035,"A   Current food     B   Delayed prey     C   Current food + traps     D   Delayed prey + traps      /      On and off refer to building.",fontsize=9,color="#435466")
    fig.savefig(results/"diagnostics.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE/"runs")
    parser.add_argument("--results", type=Path, default=HERE/"results")
    args = parser.parse_args()
    report(args.runs,args.results)
