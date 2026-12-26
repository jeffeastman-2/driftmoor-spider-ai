"""Validate matched runs and regenerate the comparison from raw summaries."""

import csv
import json
import math
import statistics as st
from collections import Counter

from .chart import chart
from .factories import sites
from .run import ARCH, HERE, manifest


def collect(folder_root):
    with (ARCH / "trials.csv").open() as f:
        old = {int(r["seed"]): r for r in csv.DictReader(f)}
    rows = []
    counts = Counter()
    groups = {}
    for group in "ABC":
        folder = folder_root / group
        groups[group] = {}
        for seed in manifest["seeds"]:
            raw = json.loads((folder / f"{group}-{seed}/summary.json").read_text())
            p = raw.pop("population")
            raw.pop("spins")
            assert len(p) == raw["turns"] == 1000 and p[-1] == raw["living"]
            assert raw["group"] == group and raw["seed"] == seed
            if group == "A":
                for k, v in old[seed].items():
                    if k != "group":
                        assert (raw[k] is None and not v) or float(v) == raw[k], (
                            seed,
                            k,
                            v,
                            raw[k],
                        )
            assert (
                raw["living"]
                == raw["adults"] + raw["juveniles"]
                == 2 + raw["born"] - raw["deaths"]
            )
            assert raw["couriers"] == raw["lost"] + raw["delivered"] + raw["in_transit"]
            assert (
                raw["born"]
                == raw["hatches"] * 16
                == raw["juveniles"] + raw["matured"] + raw["juvenile_deaths"]
            )
            extra = json.loads((folder / f"{seed}.json").read_text())
            s = Counter(extra["stats"])
            assert s["builds"] == raw["built"]
            assert s["cricket_replaced"] + s["rat_replaced"] == raw["births"]
            assert len(extra["events"]) == (0 if group == "A" else raw["births"])
            assert raw["prey_rounds"] == 4000
            for kind, i, rank, x, y in extra["events"]:
                assert math.dist((x, y), sites(group)[kind][i][:2]) <= 4.00001
                counts[group + kind + str(i + 1)] += 1
                counts["fallback"] += int(rank > 0)
            for g in "BC":
                for key in ("builds", "spiders"):
                    for suffix in ("distance", "near"):
                        name = g + key + "_" + suffix
                        s[name] += 0
            raw["peak"] = max(p)
            raw["first_peak_turn"] = p.index(max(p)) + 1
            raw["mean_living"] = st.mean(p)
            raw.update(s)
            raw["captures"] = raw["rat_catches"] + raw["cricket_catches"]
            for event in ("attempts", "kills"):
                raw[event] = sum(
                    raw[k + "_" + event] for k in ("rat", "cricket", "shadowbeast")
                )
            groups[group][seed] = raw
            rows.append(raw)
    return rows, groups, counts


def metrics(rows):
    def total(k):
        return sum(r.get(k, 0) for r in rows)

    def avg(k):
        return total(k) / len(rows)

    def rate(a, b, m=1):
        return m * total(a) / total(b) if total(b) else math.nan

    return {
        "Final spiders": avg("living"),
        "Living across all turns": avg("mean_living"),
        "Peak population": avg("peak"),
        "Largest single peak": max(r["peak"] for r in rows),
        "Median final spiders": st.median(r["living"] for r in rows),
        "Final adults": avg("adults"),
        "Final juveniles": avg("juveniles"),
        "Living over last 200 turns": avg("mean_last_200"),
        "Extinctions (total)": total("extinct"),
        "Egg sacs": avg("eggs"),
        "Juveniles reaching maturity (%)": rate("matured", "eligible", 100),
        "Starvations per 1,000 actions": rate("starvation", "actions", 1000),
        "Food consumed": avg("consumed"),
        "Food per 1,000 actions": rate("consumed", "actions", 1000),
        "Webs built": avg("built"),
        "Web captures": avg("captures"),
        "Opportunity attempts": avg("attempts"),
        "Opportunity kills": avg("kills"),
        "Juvenile attempts": avg("juvenile_attempts"),
        "Couriers lost (total)": total("lost"),
        "Prey replacements": avg("births"),
        "Rat lifespan (turns)": rate("rat_life", "rat_replaced"),
        "Cricket lifespan (turns)": rate("cricket_life", "cricket_replaced"),
        "Spiders within 10 ft of B sites (%)": rate("Bspiders_near", "spiders", 100),
        "Builders within 10 ft of B sites (%)": rate("Bbuilds_near", "builds", 100),
        "Builder distance to B sites (ft)": rate("Bbuilds_distance", "builds"),
        "Spiders within 10 ft of C sites (%)": rate("Cspiders_near", "spiders", 100),
        "Builders within 10 ft of C sites (%)": rate("Cbuilds_near", "builds", 100),
        "Builder distance to C sites (ft)": rate("Cbuilds_distance", "builds"),
    }


def report(folder_root, output):
    rows, groups, counts = collect(folder_root)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            restval=0,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    measures = [metrics(list(g.values())) for g in groups.values()]
    lines = [
        "# dJEPA-2G.1 · Prey sources",
        "",
        "All ten control runs match the archived 2F trial fields. Each group covers ten matched caverns of 1,000 turns.",
        "",
        "| Measure | A · Random | B · 3 + 4 | C · 6 + 8 |",
        "|---|---:|---:|---:|",
    ]
    for name in measures[0]:
        lines.append(
            "| " + name + " | " + " | ".join(f"{m[name]:.2f}" for m in measures) + " |"
        )
    lines += [
        "",
        "Counts are means per cavern unless marked total. Rates pool their denominators. Lifespans include completed lives only. Builder distances use the spider position when spinning a new web. Spider positions are sampled every ten turns. Distances are planar, including across walls.",
        "",
        "## Matched final populations",
        "",
        "| Seed | A | B | C |",
        "|---|---:|---:|---:|",
    ]
    for seed in manifest["seeds"]:
        lines.append(
            f"| {seed} | "
            + " | ".join(str(g[seed]["living"]) for g in groups.values())
            + " |"
        )
    for group in "BC":
        for k in ("living", "mean_last_200", "adults"):
            diff = [groups[group][s][k] - groups["A"][s][k] for s in manifest["seeds"]]
            lines += [
                "",
                f"{group} versus A, {k}. Higher in {sum(d > 0 for d in diff)}, tied in {diff.count(0)}, lower in {sum(d < 0 for d in diff)}. Mean difference {st.mean(diff):+.2f}, median {st.median(diff):+.2f}.",
            ]
    lines += ["", f"Blocked-site reroutes across B and C totaled {counts['fallback']}."]
    with (output / "population.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        paths = [
            folder_root / g / f"{g}-{s}" / "summary.json"
            for g in "ABC"
            for s in manifest["seeds"]
        ]
        writer.writerow(["turn"] + [p.parent.name for p in paths])
        for t, values in enumerate(
            zip(*(json.loads(p.read_text())["population"] for p in paths), strict=True),
            1,
        ):
            writer.writerow([t, *values])
    (output / "matched.svg").write_text(chart(groups))
    lines[2:2] = ["![Paired colony outcomes](matched.svg)", ""]
    (output / "results.md").write_text("\n".join(lines) + "\n")
    (output / "manifest.json").write_text(
        json.dumps(
            dict(
                baseline=manifest,
                layouts={g: sites(g) for g in "BC"},
                radius_ft=4,
                emissions=counts,
            ),
            indent=2,
        )
    )
    print("\n".join(lines))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="?", default=HERE / "runs")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report(args.runs, args.out or args.runs / "results")
