"""Verify and summarize a complete matched benchmark."""
import csv
import json
from pathlib import Path
import sys

from experiments.djepa2a.run import SEEDS
from experiments.djepa2d.run import BROODS


def report(folder):
    with (folder / "trials.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 40
    lines = ["# dJEPA-2D results", "",
             "Each row covers ten matched 1,000-turn trials. Counts are pooled except for means and colony outcomes.",
             "", "| Group | Hatched spiders | Died young | Starved young | Matured / eligible | Mean living | Mean adults | Both adult sexes | Eggs only | Extinct |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ecology = ["| Group | Mean sacs laid | Mean food consumed | Mean sheets built | Mean captures | Mean captures on new silk | Mean population, final 200 turns |",
               "|---|---:|---:|---:|---:|---:|---:|"]
    for g, size in BROODS.items():
        data = [{k:float(v) for k,v in row.items() if k != "group" and v}
                for row in rows if row["group"] == g]
        assert sorted(r["seed"] for r in data) == list(SEEDS)
        for r in data:
            assert r["turns"] == 1000
            assert r["born"] == size*r["hatches"]
            assert r["living"] == r["adults"]+r["juveniles"] == 2+r["born"]-r["deaths"]
            assert r["eggs"] == r["pending"]+r["hatches"]
            assert r["juvenile_starved"] <= r["juvenile_deaths"]
            if g != "A":
                assert r["born"] == r["matured"]+r["juvenile_deaths"]+r["juveniles"]
                assert r["matured"] <= r["eligible"]
        def total(key):
            return sum(r[key] for r in data)
        matured = "—" if g == "A" else f'{total("matured"):g} / {total("eligible"):g} ({total("matured")/total("eligible"):.1%})'
        both = sum(r["pairs"] > 0 for r in data)
        eggs = sum(r["living"] == 0 and r["pending"] > 0 for r in data)
        lines.append(f'| {g} | {total("born"):g} | {total("juvenile_deaths"):g} | {total("juvenile_starved"):g} | {matured} | {total("living")/10:.1f} | {total("adults")/10:.1f} | {both} | {eggs} | {total("extinct"):g} |')
        catches = total("rat_catches")+total("cricket_catches")
        ecology.append(f'| {g} | {total("eggs")/10:.1f} | {total("consumed")/10:.2f} | {total("built")/10:.1f} | {catches/10:.1f} | {total("new_catches")/10:.1f} | {total("mean_last_200")/10:.2f} |')
    lines += ["", "Eligible offspring hatched by turn 900. Death counts include later broods. A hatches directly into adulthood. Both adult sexes indicates potential mates, without checking proximity or readiness. Extinction requires no living spiders and no incubating eggs.", ""] + ecology
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
