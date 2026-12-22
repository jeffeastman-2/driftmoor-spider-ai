"""Validate per-cavern outcomes and compare scripted strategies to 2A."""
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import median

from experiments.djepa2a.report import table
from experiments.djepa2a.run import SEEDS
from experiments.djepa2b.strategies import NAMES

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "djepa2a" / "results"
GROUPS = ("B", "C", *NAMES)
LABELS = ["No building", "Single sheets", "Perimeter", "Tripwire", "Interception"]


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def long_lines(events):
    """Count uninterrupted same-direction runs of at least 13 new sheets per actor."""
    last = {}
    total = 0
    for t, actor, direction, status in events:
        prev, heading, length = last.get(actor, (-10,None,0))
        if t != prev+2 or heading != direction:
            length = 0
        length = length+1 if status == "spun" else 0
        total += int(length == 13)
        last[actor] = t, direction, length
    return total


def report(runs, results):
    meta = json.loads((runs/"manifest.json").read_text())
    ref = json.loads((BASE/"manifest.json").read_text())
    for key in ("model", "pursuit", "turns", "seeds"):
        assert meta[key] == ref[key], key
    assert meta["groups"] == list(NAMES)
    rows = defaultdict(dict)
    for r in read_csv(BASE/"trials.csv"):
        if r["group"] in ("B","C"):
            rows[r["group"]][int(r["seed"])] = r
    curves = {k:[int(r[k]) for r in read_csv(BASE/"population.csv")] for k in ("B","C")}
    for k in NAMES:
        curves[k] = [0]*1000
    for r in read_csv(runs/"trials.csv"):
        k, seed = r["group"], int(r["seed"])
        assert k in NAMES and seed not in rows[k]
        data = json.loads((runs/f"{k}-{seed}"/"summary.json").read_text())
        assert all(str(data[n] if data[n] is not None else "") == v for n,v in r.items())
        assert len(data["population"]) == data["turns"] == 1000
        assert data["population"][-1] == data["living"] == 2+2*data["hatches"]-data["deaths"]
        assert int(data["living"]>2) == data["established"]
        assert data["completed"] <= data["starts"] and not data["rejected"]
        assert len(data["spins"]) == data["built"] + data["repairs"]
        r["lines_65ft"] = long_lines(data["spins"])
        rows[k][seed] = r
        curves[k] = [a+b for a,b in zip(curves[k],data["population"])]
    results.mkdir(parents=True, exist_ok=True)
    totals = []
    for k in GROUPS:
        assert set(rows[k]) == set(SEEDS)
        def values(field):
            return [int(rows[k][s][field]) for s in SEEDS]
        sums = {field:sum(values(field)) for field in (
            "living","established","eggs","hatches","deaths","starvation","actions","feeds",
            "touching","web_only","built","repairs","destroyed","live_sheets")}
        for field in ("starts","completed","moves","long_starts","lines_65ft"):
            sums[field] = sum(values(field)) if k in NAMES else ""
        assert sums["living"] == curves[k][-1]
        totals.append(dict(group=k, **sums, median_living=median(values("living")),
                           mean_last_200=sum(curves[k][-200:])/200,
                           touch_pct=round(100*sums["touching"]/sums["actions"],2),
                           feeding_pct=round(100*sums["feeds"]/sums["actions"],2),
                           wins_vs_B=sum(int(rows[k][s]["living"])>int(rows["B"][s]["living"]) for s in SEEDS),
                           wins_vs_C=sum(int(rows[k][s]["living"])>int(rows["C"][s]["living"]) for s in SEEDS)))
    paired = [dict(seed=s, **{k:int(rows[k][s]["living"]) for k in GROUPS}) for s in SEEDS]
    table(results/"paired.csv", paired)
    table(results/"summary.csv", totals)
    table(results/"trials.csv", [rows[k][s] for k in NAMES for s in SEEDS])
    table(results/"population.csv",[dict(turn=t+1, **{k:curves[k][t] for k in GROUPS}) for t in range(1000)])
    shutil.copyfile(runs/"manifest.json", results/"manifest.json")
    plot(results, paired, curves)


def plot(results, paired, curves):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    colors = ["#6d788e","#293143","#00847e","#c6561e","#7152a3"]
    fig, (left,right) = plt.subplots(1,2,figsize=(12,5.1),gridspec_kw={"width_ratios":[1.45,1]})
    fig.suptitle("dJEPA-2B   /   Connected webs in ten caverns", x=.065, ha="left",
                 fontsize=17, weight="bold", color="#1c3348")
    left.set_title("Living spiders across ten seeds", loc="left", pad=13)
    for k,label,color in zip(GROUPS,LABELS,colors):
        left.plot(range(1,1001),curves[k],color=color,lw=1.7,ls="--" if k in ("B","C") else "-",
                  label=f"{label}  {curves[k][-1]}")
    left.set(xlim=(0,1000),ylim=(0,1.35*max(map(max,curves.values()))),xlabel="Turn")
    left.legend(frameon=False,ncol=2,loc="upper left",fontsize=9)
    left.grid(axis="y",alpha=.2)
    right.set_title("Final population by seed", loc="left", pad=13)
    for j,k in enumerate(GROUPS):
        for i,r in enumerate(paired):
            n = r[k]
            right.barh(i,1,left=j,height=.95,color=colors[j],alpha=.06+.68*n/max(row[key] for row in paired for key in GROUPS))
            right.text(j+.5,i,str(n),ha="center",va="center",fontsize=10,weight="bold" if n==max(r[key] for key in GROUPS) else "normal")
    right.set_xticks([i+.5 for i in range(5)],["None","Single","Perimeter","Tripwire","Intercept"],fontsize=9)
    right.set_yticks(range(10),[str(s) for s in SEEDS])
    right.set(xlim=(0,5),ylim=(9.5,-.5))
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
    fig.subplots_adjust(top=.79,bottom=.15,wspace=.18,left=.065,right=.98)
    fig.savefig(results/"comparison.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE/"runs")
    parser.add_argument("--results", type=Path, default=HERE/"results")
    args = parser.parse_args()
    report(args.runs, args.results)
