"""Verify 2F trials against the archived 2E manifest and compare by seed."""
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).parent


def trials(folder, group):
    with (folder/"trials.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == group]
    assert len(rows) == 10
    data = {}
    for row in rows:
        d = {k:float(v) for k,v in row.items() if k != "group" and v}
        assert d["turns"] == 1000
        assert d["born"] == d["hatches"]*16 == d["juveniles"]+d["matured"]+d["juvenile_deaths"]
        assert d["living"] == d["adults"]+d["juveniles"] == 2+d["born"]-d["deaths"]
        assert d["matured"] <= d["eligible"] <= d["born"]
        assert d["couriers"] == d["lost"]+d["delivered"]+d["in_transit"]
        d["captures"] = d["rat_catches"]+d["cricket_catches"]
        if group == "2F":
            for kind in ("rat","cricket","shadowbeast"):
                assert d[kind+"_attempts"] >= d[kind+"_hits"] >= d[kind+"_kills"]
            assert d["lost"] >= d["shadowbeast_kills"]
        data[int(d["seed"])] = d
    return data


def report(folder):
    reference = HERE.parent/"djepa2e"/"results"
    old, new = [json.loads((p/"manifest.json").read_text()) for p in (reference, folder)]
    for k in ("engine","model","pursuit","seeds","turns"):
        assert old[k] == new[k], k
    a,b = trials(reference,"2E"), trials(folder,"2F")
    assert sorted(a) == sorted(b) == old["seeds"]
    lines = ["# dJEPA-2F opportunity attacks", "",
             "Ten matched 1,000-turn runs per group. The archived 2E controls match the engine, model hashes and seeds.",
             "", "| Measure | 2E | 2F |", "|---|---:|---:|"]
    def add(label, fn):
        lines.append("| "+label+" | "+" | ".join(str(fn(list(s.values()))) for s in (a,b))+" |")
    for key in ("living","adults","juveniles","mean_last_200","eggs","built","captures","consumed","shadowbeast_food"):
        add("Mean "+key.replace("_"," ").removeprefix("mean "),lambda rows: format(mean(r[key] for r in rows),".2f"))
    add("Median final adults", lambda rows: format(median(r["adults"] for r in rows),"g"))
    for key in ("born","eligible","matured","juvenile_starved","delivered","lost","extinct"):
        add("Total "+key.replace("_"," "),lambda rows: int(sum(r[key] for r in rows)))
    add("Matured / eligible",lambda rows: format(sum(r["matured"] for r in rows)/sum(r["eligible"] for r in rows),".2%"))
    add("Both adult sexes at end", lambda rows: sum(r["pairs"] > 0 for r in rows))
    lines += ["","Eligibility counts offspring hatched by turn 800. Captures count web entanglements. Deaths and deliveries cover the entire run.",
              "", "## Reaction totals", "", "| Mover | Attempts | Hits | Kills |","|---|---:|---:|---:|"]
    for kind in ("rat","cricket","shadowbeast"):
        totals = [sum(r[kind+"_"+k] for r in b.values()) for k in ("attempts","hits","kills")]
        lines.append(f"| {kind} | {totals[0]:g} | {totals[1]:g} | {totals[2]:g} |")
    lines += ["", f'Juveniles attempted {sum(r["juvenile_attempts"] for r in b.values()):g} bites.',
              "", "| Seed | Adults 2E | Adults 2F | Living 2F | Courier reactions | Couriers lost |","|---|---:|---:|---:|---:|---:|"]
    for seed in sorted(b):
        r=b[seed]
        lines.append(f'| {seed} | {a[seed]["adults"]:g} | {r["adults"]:g} | {r["living"]:g} | {r["shadowbeast_attempts"]:g} | {r["lost"]:g} |')
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
