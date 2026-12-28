"""Score only untouched action pairs and bootstrap whole seed clusters."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from .run import FIXED, HERE, OBJECTIVES, RULES, SEEDS, anchor, choose, protocol


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cluster(rows, field):
    groups = {}
    for r in rows:
        groups.setdefault(r["seed"], []).append(r[field])
    return {k: mean(v) for k, v in groups.items()}


def gate(rows, replicates=10000):
    seeds = sorted(set(x["seed"] for x in rows))
    byrule = {k: cluster([x for x in rows if x["rule"] == k], "score") for k in RULES}
    table = [[byrule[k][s] for k in RULES] for s in seeds]

    def means(indices):
        return [sum(col) / len(indices) for col in zip(*(table[i] for i in indices))]

    scores = dict(zip(RULES, means(range(len(seeds))), strict=True))
    best = max(FIXED, key=scores.get)
    rng = random.Random(310031)
    margins = []
    for _ in range(replicates):
        v = means([rng.randrange(len(seeds)) for s in seeds])
        margins.append(v[-1] - max(v[:-1]))
    margins.sort()
    lo, hi = [margins[int(p * replicates)] for p in (0.025, 0.975)]
    return dict(
        scores=scores,
        best=best,
        vs_best=scores["oracle"] - scores[best],
        vs_placebo=scores["oracle"] - scores["placebo"],
        margin=scores["oracle"] - max(scores[k] for k in RULES[:-1]),
        lower=lo,
        upper=hi,
        passed=lo > 0
        and len(seeds) >= 20
        and {r["layout"] for r in rows} == set("ABC"),
    )


def collect(root):
    assert (root / "protocol.sha256").read_text() == protocol()
    records = []
    cases = []
    draws = []
    missing = []
    for s in SEEDS:
        for g in "ABC":
            folder = root / f"{g}-{s}"
            c = json.loads((folder / "case.json").read_text())
            assert (c["seed"], c["group"], c["anchor"]) == (s, g, anchor(s, g))
            if not c["turn"]:
                missing.append(folder.name)
                continue
            pairs = [
                json.loads((folder / f"draw{i}.json").read_text()) for i in range(25)
            ]
            pick = json.loads((folder / "choices.json").read_text())
            assert pick == choose(c, pairs[:20])
            assert (
                10 <= c["turn"] <= 990
                and 2 <= c["distance"] <= 20
                and 0.1 <= c["hunger"] <= 0.9
            )
            common = dict(seed=s, layout=g)
            fields = dict(
                **common,
                turn=c["turn"],
                anchor=c["anchor"],
                fallback=c["turn"] < c["anchor"],
                actor=c["actor"],
                juvenile=c["actor"] in c["young"],
                prey=c["prey"],
                distance=c["distance"],
                initial_hunger=c["hunger"],
                spiders=len(c["ids"]),
                original=c["original"]["action"],
                alternative=c["alternative"]["action"],
            )
            for i, p in enumerate(pairs):
                for a, v in enumerate(p):
                    assert 0 <= v["hunger"] <= 1 and 0 <= v["survival"] <= 1
                    scale = 4 if fields["juvenile"] else 1
                    assert (
                        abs(
                            v["individual"]
                            - 0.5 * (scale * v["food"] + 1 - v["hunger"])
                        )
                        < 1e-9
                    )
                    draws.append(
                        dict(
                            **common,
                            draw=i,
                            split="test" if i >= 20 else "plan",
                            action=a,
                            **v,
                        )
                    )
            for obj in OBJECTIVES:
                ds = [b[obj] - a[obj] for a, b in pairs]
                fields[obj + "_plan_delta"] = mean(ds[:20])
                fields[obj + "_test_delta"] = mean(ds[20:])
                fields[obj + "_mixed"] = min(ds[:20]) < -1e-9 and max(ds[:20]) > 1e-9
                fields[obj + "_different"] = any(abs(d) > 1e-9 for d in ds[20:])
                for rule, action in pick[obj].items():
                    selected = [p[action] for p in pairs[20:]]
                    records.append(
                        dict(
                            **common,
                            objective=obj,
                            rule=rule,
                            action=action,
                            score=mean(r[obj] for r in selected),
                            food=mean(
                                r["food" if obj == "individual" else "mean_food"]
                                for r in selected
                            ),
                            hunger=mean(
                                r["hunger" if obj == "individual" else "mean_hunger"]
                                for r in selected
                            ),
                            survival=mean(
                                r["alive" if obj == "individual" else "survival"]
                                for r in selected
                            ),
                        )
                    )
            cases.append(fields)
    return cases, missing, records, draws


def report(root, out):
    cases, missing, records, draws = collect(root)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in [("hunts", cases), ("heldout", records), ("draws", draws)]:
        write(out / (name + ".csv"), rows)
    lines = [
        "# dJEPA-3B.1 · Hunt-level evaluation",
        "",
        f"{len(cases)} hunts on {len(set(c['seed'] for c in cases))} seeds. Each hunt used 20 planning pairs and five held-out pairs. Only the held-out draws enter the comparisons. Each seed carries equal weight.",
        "",
        f"Missing opportunities — {', '.join(missing) or 'none'}.",
        "",
        "| Layout | Hunts | Turns 10–333 / 334–666 / 667–990 | Fallbacks | Juveniles | Rats / crickets | Attack offered |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ("A", "B", "C", "All"):
        sub = [c for c in cases if g in (c["layout"], "All")]
        times = Counter(min(2, (c["turn"] - 1) // 333) for c in sub)
        rats = sum(c["prey"].startswith("cave_rat") for c in sub)
        lines.append(
            f"| {g} | {len(sub)} | {times[0]} / {times[1]} / {times[2]} | {sum(c['fallback'] for c in sub)} | {sum(c['juvenile'] for c in sub)} | {rats} / {len(sub) - rats} | {sum('attack' in (c['original'], c['alternative']) for c in sub)} |"
        )
    results = {}
    for obj in OBJECTIVES:
        rows = [r for r in records if r["objective"] == obj]
        result = gate(rows)
        results[obj] = result
        lines += [
            "",
            f"## {obj.title()} objective · {'pass' if result['passed'] else 'no pass'}",
            "",
            f"The oracle scored {result['vs_best']:+.6f} against the best fixed rule ({result['best']}) and {result['vs_placebo']:+.6f} against placebo. The central 95% seed bootstrap interval for the difference from the strongest comparator was [{result['lower']:+.6f}, {result['upper']:+.6f}]. Each resample reselects the comparator.",
            "",
            f"Planning draws favored different actions within {sum(c[obj + '_mixed'] for c in cases)} hunts. At least one held-out pair differed in {sum(c[obj + '_different'] for c in cases)} hunts.",
            "",
            "| Rule | Alternatives | Utility | Raw food | Mean hunger | Survival | A utility | B utility | C utility |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rule in RULES:
            sub = [r for r in rows if r["rule"] == rule]
            values = [
                mean(cluster(sub, k).values())
                for k in ("score", "food", "hunger", "survival")
            ]
            layouts = [mean(r["score"] for r in sub if r["layout"] == g) for g in "ABC"]
            lines.append(
                f"| {rule} | {sum(r['action'] for r in sub)} | "
                + " | ".join(f"{x:.6f}" for x in values + layouts)
                + " |"
            )
    lines += [
        "",
        "Food is in meal units per spider. Survival is the fraction alive at the tenth turn. Colony readings use the spiders alive at the decision. The utility normalizes food for juvenile meal size.",
        "",
        "[Protocol](../PROTOCOL.md) · [Hunts](hunts.csv) · [Held-out rule scores](heldout.csv) · [All action draws](draws.csv)",
    ]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    (out / "gate.json").write_text(
        json.dumps(dict(protocol=protocol(), results=results), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "runs")
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    report(a.root, a.out)
