"""Check paired controls and summarize the 2E results."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

from experiments.djepa2a.run import SEEDS

HERE = Path(__file__).parent


def load(folder):
    with (folder/"trials.csv").open() as f:
        return list(csv.DictReader(f))


def report(folder):
    reference = HERE.parent/"djepa2d"/"results"
    old = json.loads((reference/"manifest.json").read_text())
    new = json.loads((folder/"manifest.json").read_text())
    for k in ("engine", "model", "pursuit", "seeds", "turns"):
        assert old[k] == new[k], k
    controls = [r for r in load(reference) if r["group"] == "C"]
    data = load(folder)
    assert len(data) == 20
    assert [dict(r, group="C") for r in data if r["group"] == "2D-C"] == controls
    lines = ["# Matched 1,000-turn trials", "",
             "All ten controls reproduced the archived Group C rows exactly. The engine and model hashes match.",
             "", "| Measure | 2D-C | 2E |", "|---|---:|---:|"]
    sets = []
    for group in ("2D-C", "2E"):
        rows = [{k: float(v) for k,v in r.items() if k != "group" and v}
                for r in data if r["group"] == group]
        assert [r["seed"] for r in rows] == list(SEEDS)
        for r in rows:
            assert r["turns"] == 1000
            assert r["born"] == r["hatches"]*16 == r["juveniles"]+r["matured"]+r["juvenile_deaths"]
            assert r["living"] == r["adults"]+r["juveniles"] == 2+r["born"]-r["deaths"]
            assert r["matured"] <= r["eligible"] <= r["born"]
            r["captures"] = r["rat_catches"]+r["cricket_catches"]
        sets.append(rows)
    def add(label, fn):
        lines.append("| "+label+" | "+" | ".join(str(fn(s)) for s in sets)+" |")
    for key in ("born","juvenile_deaths","juvenile_starved","eligible","matured"):
        add(key.replace("_"," ").capitalize(), lambda s: int(sum(r[key] for r in s)))
    add("Matured / eligible", lambda s: format(sum(r["matured"] for r in s)/sum(r["eligible"] for r in s), ".2%"))
    for key in ("living","adults","juveniles","mean_last_200","eggs","built","captures","consumed"):
        add("Mean "+key.replace("_"," ").removeprefix("mean "), lambda s: format(mean(r[key] for r in s), ".2f"))
    add("Both adult sexes", lambda s: sum(r["pairs"] > 0 for r in s))
    add("Eggs only", lambda s: sum(r["pending"] > 0 and not r["living"] for r in s))
    add("Extinct", lambda s: sum(bool(r["extinct"]) for r in s))
    lines += ["", "Eligibility requires hatching by turn 900 in 2D-C and 800 in 2E. Juvenile deaths cover all broods. Adult counts include founders. Both sexes indicates potential mates irrespective of hunger and distance. Extinction excludes incubating sacs.", "",
              "| Seed | Adults 2D-C | Adults 2E | Matured 2D-C | Matured 2E |", "|---|---:|---:|---:|"]
    for a,b in zip(*sets):
        lines.append(f'| {a["seed"]:g} | {a["adults"]:g} | {b["adults"]:g} | {a["matured"]:g} | {b["matured"]:g} |')
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
