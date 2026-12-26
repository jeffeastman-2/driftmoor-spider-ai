"""Paired juvenile survival in complete 200-turn follow-up cohorts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from .chart import render

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "djepa2g1/results"
ARMS = ("control", "masked")


def read_runs(folder):
    with (BASE / "trials.csv").open() as f:
        ref = {(r["group"], int(r["seed"])): r for r in csv.DictReader(f)}
    with (BASE / "population.csv").open() as f:
        history = list(csv.DictReader(f))
    assert len(ref) == 30 and len(history) == 1000
    rows = []
    for (g, seed), old in ref.items():
        for arm in ARMS:
            path = folder / arm / g / f"{g}-{seed}" / "summary.json"
            row = json.loads(path.read_text())
            pop = row.pop("population")
            row.pop("spins")
            assert (row["group"], row["seed"], row["turns"]) == (g, seed, 1000)
            assert len(pop) == 1000 and pop[-1] == row["living"]
            assert row["alive_200"] + row["died_by_200"] == row["eligible"]
            assert (
                row["born"]
                == row["juveniles"] + row["matured"] + row["juvenile_deaths"]
            )
            assert (
                row["living"]
                == row["adults"] + row["juveniles"]
                == 2 + row["born"] - row["deaths"]
            )
            assert row["mature_at_200"] <= row["matured"] <= row["alive_200"]
            assert row["prey_rounds"] == 4000
            assert row["reproductive_selected"] == (
                0 if arm == "masked" else row["reproductive_top"]
            )
            if arm == "control":
                for k in row.keys() & old.keys() - {"group"}:
                    assert (row[k] is None and not old[k]) or float(old[k]) == row[k], (
                        g,
                        seed,
                        k,
                        row[k],
                        old[k],
                    )
                assert pop == [int(r[f"{g}-{seed}"]) for r in history], (g, seed)
            rows.append(dict(arm=arm, **row))
    return rows


def ratio(rows, n, d="eligible"):
    total = sum(r[d] for r in rows)
    return 100 * sum(r[n] for r in rows) / total if total else None


def fmt(v):
    return "—" if v is None else f"{v:.2f}%"


def report(folder, output):
    rows = read_runs(folder)
    output.mkdir(exist_ok=True, parents=True)
    lines = [
        "# dJEPA-2G.2 · Juvenile survival",
        "",
        "Each layout uses ten matched 1,000-turn seeds. Every replay reproduced its 2G.1 population history. The only decision change is masking three reproductive goals while the spider is juvenile.",
        "",
        "## Survival through age 200",
        "",
        "Only broods hatched by turn 800 have 200 full turns of follow-up. A spider still immature at 200 counts as alive. Rates pool hatchlings. Paired differences give each seed equal weight and omit pairs with an empty cohort.",
        "",
        "| Layout | 2G.1 alive / eligible | 2G.2 alive / eligible | Change (pp) | Paired mean (pp) | Median (pp) | Higher / same / lower |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    pairs = []
    outcomes = []
    for g in ("A", "B", "C", "All"):
        a, b = (
            [r for r in rows if r["arm"] == arm and g in (r["group"], "All")]
            for arm in ARMS
        )
        diff = []
        for x, y in zip(a, b, strict=True):
            assert x["seed"] == y["seed"] and x["group"] == y["group"]
            u, v = (ratio([z], "alive_200") for z in (x, y))
            d = None if u is None or v is None else v - u
            if d is not None:
                diff.append(d)
            if g != "All":
                pairs.append(
                    dict(
                        group=g,
                        seed=x["seed"],
                        control_pct=u,
                        masked_pct=v,
                        change_pp=d,
                    )
                )
        cells = []
        for subset in (a, b):
            n = sum(r["eligible"] for r in subset)
            alive = sum(r["alive_200"] for r in subset)
            cells.append(f"{alive}/{n} ({fmt(ratio(subset, 'alive_200'))})")
        change = ratio(b, "alive_200") - ratio(a, "alive_200")
        lines.append(
            f"| {g} | {cells[0]} | {cells[1]} | {change:+.2f} | {mean(diff):+.2f} | {median(diff):+.2f} | {sum(d > 0 for d in diff)} / {diff.count(0)} / {sum(d < 0 for d in diff)} |"
        )
        for ver, s in zip(("2G.1", "2G.2"), (a, b)):

            def total(k):
                return sum(r[k] for r in s)

            def avg(k):
                return total(k) / len(s)

            outcomes.append(
                f"| {g} | {ver} | {total('born')} | {total('juvenile_starved')} | {total('juvenile_deaths')} | {total('alive_immature_200')} | {fmt(ratio(s, 'matured'))} | {avg('adults'):.1f} | {avg('mean_last_200'):.1f} | {total('lost')} | {total('reproductive_selected')} / {total('juvenile_choices')} |"
            )
    lines += [
        "",
        "## Other outcomes",
        "",
        "| Layout | Version | Born | Juvenile starvation | Juvenile deaths | Still juvenile at 200 | Matured / eligible | Final adults | Last 200 living | Couriers lost | Mate goals / juvenile choices |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *outcomes,
        "",
        "Final adults and last-200 living are means per run. Other counts are totals. Juvenile starvation and death counts include late broods. Matured counts individuals that matured by the trial end. Silk-rule turns bypass neural selection. A is random placement, B has seven factories and C has fourteen.",
        "",
        "## Matched seeds",
        "",
        "| Layout | Seed | 2G.1 | 2G.2 | Difference (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for d in pairs:
        delta = "—" if d["change_pp"] is None else f"{d['change_pp']:+.2f}"
        lines.append(
            f"| {d['group']} | {d['seed']} | {fmt(d['control_pct'])} | {fmt(d['masked_pct'])} | {delta} |"
        )
    lines += [
        "",
        "There are ten distinct initial seeds reused across layouts. Changes in feeding alter future brood sizes, prey replacement and competition. These are whole-colony effects with correlated offspring. The comparisons are descriptive.",
    ]
    for name, table in [("trials", rows), ("paired", pairs)]:
        with (output / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, lineterminator="\n", fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (output / "paired.svg").write_text(render(pairs))
    lines[2:2] = ["![Changes in survival by seed](paired.svg)", ""]
    (output / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:25]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE / "runs")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    report(args.folder, args.out)
