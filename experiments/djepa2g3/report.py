"""Validate matched control replays and compare survival and dispersal."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
from .chart import render
from .dispersal import AGES

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "djepa2g2"
ARMS = ("control", "growth")


def collect(folder, base=BASE, reference="masked", arms=ARMS):
    with (base / "results/trials.csv").open() as f:
        old = [r for r in csv.DictReader(f) if r["arm"] == reference]
    assert len(old) == len({(r["group"], r["seed"]) for r in old}) == 30
    rows = []
    for ref in old:
        g, seed = ref["group"], int(ref["seed"])
        key = Path(g) / f"{g}-{seed}" / "summary.json"
        for arm in arms:
            r = json.loads((folder / arm / key).read_text())
            if arm == "control":
                for k, v in ref.items():
                    if k not in ("group", "arm"):
                        assert (r[k] is None and v == "") or r[k] == float(v), (
                            key,
                            k,
                            v,
                            r[k],
                        )
                original = base / "runs" / reference / key
                if original.exists():
                    assert (
                        json.loads(original.read_text())["population"]
                        == r["population"]
                    ), key
            p = r.pop("population")
            r.pop("spins")
            assert (r["group"], r["seed"], r["turns"]) == (g, seed, 1000)
            assert len(p) == 1000 and p[-1] == r["living"]
            assert (
                r["living"]
                == 2 + r["born"] - r["deaths"]
                == r["adults"] + r["juveniles"]
            )
            assert r["born"] == r["juvenile_deaths"] + r["juveniles"] + r["matured"]
            assert r["prey_rounds"] == 4000 and r["reproductive_selected"] == 0
            assert r["age0_alive"] == r["eligible"] == r["alive_200"] + r["died_by_200"]
            assert r["age0_pairs"] == r["eligible"] * 15 // 2
            assert r["age0_displacement"] == 0 and r["age200_alive"] == r["alive_200"]
            last = r["eligible"]
            for age in AGES:
                k = f"age{age}_"
                assert 0 <= r[k + "beyond20"] <= r[k + "alive"] <= last
                assert 0 <= r[k + "close"] <= r[k + "pairs"] <= r[k + "alive"] * 15 / 2
                last = r[k + "alive"]
            rows.append(dict(arm=arm, **r))
    return rows


def ratio(rows, num, den, scale=100):
    n = sum(r[den] for r in rows)
    return scale * sum(r[num] for r in rows) / n if n else None


def metrics(rows, age):
    k = f"age{age}_"
    return dict(
        survival_pct=ratio(rows, k + "alive", "eligible"),
        displacement_ft=ratio(rows, k + "displacement", k + "alive", 1),
        beyond20_pct=ratio(rows, k + "beyond20", k + "alive"),
        sibling_ft=ratio(rows, k + "separation", k + "pairs", 1),
        close_pct=ratio(rows, k + "close", k + "pairs"),
    )


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, lineterminator="\n", fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def compare(rows, labels=ARMS):
    pooled = []
    paired = []
    for group in ("A", "B", "C", "All"):
        arms = [
            [r for r in rows if r["arm"] == a and group in (r["group"], "All")]
            for a in labels
        ]
        for age in AGES:
            for arm, subset in zip(labels, arms, strict=True):
                pooled.append(
                    dict(
                        group=group,
                        arm=arm,
                        age=age,
                        eligible=sum(r["eligible"] for r in subset),
                        alive=sum(r[f"age{age}_alive"] for r in subset),
                        **metrics(subset, age),
                    )
                )
            if group == "All":
                continue
            for a, b in zip(*arms, strict=True):
                assert a["seed"] == b["seed"]
                m, n = metrics([a], age), metrics([b], age)
                paired.append(
                    dict(
                        group=group,
                        seed=a["seed"],
                        age=age,
                        **{
                            key: n[key] - m[key]
                            if m[key] is not None and n[key] is not None
                            else None
                            for key in m
                        },
                    )
                )
    return pooled, paired


def report(folder, out):
    rows = collect(folder)
    pooled, paired = compare(rows)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "trials.csv", rows)
    write_csv(out / "ages.csv", pooled)
    write_csv(out / "paired.csv", paired)
    lines = [
        "# dJEPA-2G.3 · Survival and dispersal",
        "",
        "Ten matched 1,000-turn seeds per layout. Both arms exclude juvenile reproductive goals. A uses random replacements, B has seven factories and C has fourteen. All 30 control replays matched the archived 2G.2 trial fields.",
        "",
        "## Alive through 200 turns",
        "",
        "| Layout | 2G.2 | 2G.3 | Difference (pp) | Paired mean (pp) | Median (pp) | Higher / tied / lower |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in ("A", "B", "C", "All"):
        a, b = [r for r in pooled if r["age"] == 200 and r["group"] == group]
        d = [
            r["survival_pct"]
            for r in paired
            if r["age"] == 200
            and group in (r["group"], "All")
            and r["survival_pct"] is not None
        ]
        cells = [
            f"{r['alive']}/{r['eligible']} ({r['survival_pct']:.2f}%)" for r in [a, b]
        ]
        lines.append(
            f"| {group} | {cells[0]} | {cells[1]} | {b['survival_pct'] - a['survival_pct']:+.2f} | {mean(d):+.2f} | {median(d):+.2f} | {sum(x > 0 for x in d)} / {d.count(0)} / {sum(x < 0 for x in d)} |"
        )
    lines += [
        "",
        "Survival uses all hatchlings born by turn 800. An immature spider still alive at 200 counts as surviving. Paired summaries weight each matched seed equally and omit empty cohorts. The same ten initial seeds recur across layouts.",
        "",
        "## Movement from hatching and spacing within broods",
        "",
        "Each cell shows 2G.2 → 2G.3. Distances are straight-line feet between positions, including across walls. Displacement is from each survivor’s own hatch point. Spacing and proximity pool unordered living sibling pairs within one egg sac. Larger surviving broods contribute more pairs. Later ages measure a changing set of survivors.",
        "",
        "| Layout | Age | Alive (%) | Displacement | Beyond 20 ft (%) | Sibling spacing | Within 10 ft (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a, b in zip(pooled[::2], pooled[1::2]):
        cells = [f"{fmt(a[k])} → {fmt(b[k])}" for k in metrics(rows, 0)]
        lines.append(f"| {a['group']} | {a['age']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Colony effects",
        "",
        "| Layout | Version | Born | Juvenile starvation | Matured / eligible | Mean final adults | Mean population, last 200 | Juvenile reactions | Couriers lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ("A", "B", "C", "All"):
        for arm, label in zip(ARMS, ["2G.2", "2G.3"]):
            subset = [r for r in rows if r["arm"] == arm and g in (r["group"], "All")]

            def total(k):
                return sum(r[k] for r in subset)

            lines.append(
                f"| {g} | {label} | {total('born')} | {total('juvenile_starved')} | {ratio(subset, 'matured', 'eligible'):.2f}% | {total('adults') / len(subset):.1f} | {total('mean_last_200') / len(subset):.1f} | {total('juvenile_attempts')} | {total('lost')} |"
            )
    lines += [
        "",
        "Births, starvation, reaction attempts and courier losses are totals across the full runs, including late broods. Maturation uses all eligible births and counts growth by trial end. These are exploratory colony comparisons. Proximity cannot establish coordinated hunting or identify a shared target.",
    ]
    (out / "comparison.svg").write_text(render(pooled))
    lines[2:2] = ["![Survival and spacing by layout](comparison.svg)", ""]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12] + lines[-18:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="?", type=Path, default=HERE / "runs")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    report(args.runs, args.out)
