"""Validate complete matched trials and publish compact tables and a paired plot."""
import csv
import json
import shutil
import statistics
from pathlib import Path

from experiments.djepa2a.run import HERE, SEEDS


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(folder, results):
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["turns"] == 1000 and manifest["seeds"] == list(SEEDS)
    by_key = {}
    with (folder / "trials.csv").open() as f:
        for row in csv.DictReader(f):
            g, seed = row["group"], int(row["seed"])
            data = json.loads((folder / f"{g}-{seed}" / "summary.json").read_text())
            assert (g, seed) not in by_key
            assert all(str(data[k] if data[k] is not None else "") == v for k,v in row.items())
            assert data["turns"] == len(data["population"]) == 1000
            assert data["living"] == data["population"][-1] == 2+2*data["hatches"]-data["deaths"]
            assert data["established"] == int(data["living"] > 2)
            assert len(data["spins"]) == data["built"] + data["repairs"] + data["rejected"]
            if g != "C":
                assert not data["spins"]
            if g == "A":
                assert data["damage"] == 0 and data["touching"] == data["actions"]
            by_key[g,seed] = data
    assert set(by_key) == {(g,s) for g in "ABC" for s in SEEDS}
    results.mkdir(exist_ok=True, parents=True)
    for filename in ["trials.csv","manifest.json"]:
        shutil.copyfile(folder / filename, results / filename)
    paired = []
    for seed in SEEDS:
        a,b,c = [by_key[g,seed]["living"] for g in "ABC"]
        paired.append(dict(seed=seed, A=a, B=b, C=c, B_minus_A=b-a, C_minus_B=c-b))
    table(results / "paired.csv", paired)
    totals = []
    curves = {}
    for g in "ABC":
        rows = [by_key[g,s] for s in SEEDS]
        sums = {k:sum(r[k] for r in rows) for k in (
            "established","living","eggs","hatches","deaths","starvation","feeds","actions",
            "touching","web_only","built","repairs","rejected","destroyed","live_sheets")}
        totals.append(dict(group=g, **sums, median_living=statistics.median(r["living"] for r in rows),
                           touching_pct=round(100*sums["touching"]/sums["actions"],3),
                           feeds_per_100=round(100*sums["feeds"]/sums["actions"],3)))
        curves[g] = [sum(values) for values in zip(*(r["population"] for r in rows))]
        assert curves[g][-1] == sums["living"]
        print(totals[-1])
    table(results / "summary.csv", totals)
    table(results / "population.csv", [dict(turn=i+1, **{g:curves[g][i] for g in "ABC"})
                                        for i in range(1000)])
    plot(results, paired, curves)


def plot(results, paired, curves):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    colors = ["#637595","#137671","#c25720"]
    labels = ["A   Zone sensing", "B   Physical silk", "C   Physical silk + builder"]
    fig, (pop, delta) = plt.subplots(1,2, figsize=(11,4.7), gridspec_kw={"width_ratios":[1.48,1]})
    fig.suptitle("dJEPA-2A   /   Does building silk help spiders survive?", x=.07, ha="left",
                 fontsize=16, weight="bold", color="#1c3348")
    for g, col, label in zip("ABC", colors, labels):
        pop.plot(range(1,1001), curves[g], color=col, label=label, lw=1.6)
    pop.legend(frameon=False, fontsize=9, loc="upper left")
    pop.set(xlabel="Turn", xlim=(0,1000), ylim=(0,max(map(max,curves.values()))*1.35))
    pop.set_title("Living spiders across all ten caverns",loc="left",pad=13)
    delta.set_title("Builder effect at turn 1,000  (C − B)",loc="left",pad=13)
    delta.axvline(0,color="#567",lw=.8)
    limit = max(1,max(abs(r["C_minus_B"]) for r in paired))
    for i,r in enumerate(paired):
        n = r["C_minus_B"]
        delta.barh(i,n,color=colors[2] if n>0 else colors[1],height=.62)
        delta.annotate(f"{n:+d}" if n else "0", (n,i), xytext=(4 if n>=0 else -4,0),
                       textcoords="offset points", va="center",ha="right" if n<0 else "left",
                       fontsize=9)
    delta.set_yticks(range(len(paired)), [str(r["seed"]) for r in paired])
    delta.invert_yaxis()
    delta.set(xlabel="Difference in living spiders",ylabel="Seed",xlim=(-1.28*limit,1.28*limit))
    for ax in pop,delta:
        ax.spines[["top","right","left","bottom"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is pop else "x",alpha=.22)
        ax.tick_params(length=0, pad=6)
    fig.subplots_adjust(top=.79,bottom=.16,wspace=.3,left=.07,right=.98)
    fig.savefig(results/"comparison.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE/"runs")
    parser.add_argument("--results", type=Path, default=HERE/"results")
    args = parser.parse_args()
    report(args.runs, args.results)
