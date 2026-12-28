"""Validate all paired trials against archived growth controls."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from experiments.djepa2g3.report import collect, compare, write_csv, ratio, fmt

HERE = Path(__file__).resolve().parent
ARMS = ("control", "learned")


def report(folder, out):
    manifest = (folder / "manifest.json").read_text()
    assert (
        hashlib.sha256((HERE / "model.json").read_bytes()).hexdigest()
        == json.loads(manifest)["policy"]
    )
    rows = collect(folder, HERE.parent / "djepa2g3", "growth", ARMS)
    pooled, paired = compare(rows, ARMS)
    out.mkdir(exist_ok=True, parents=True)
    (out / "manifest.json").write_text(manifest)
    for name, data in [("trials", rows), ("paired", paired), ("ages", pooled)]:
        write_csv(out / (name + ".csv"), data)
    lines = [
        "# dJEPA-2G.4 · Learned dispersal",
        "",
        "Ten matched seeds per layout, 1,000 turns each. Control replays match the archived 2G.3 trial metrics. Survival counts hatchlings born through turn 800. Each layout uses the same seed list. Later births and brood sizes can differ between arms.",
        "",
        "| Layout | 2G.3 alive at 200 | 2G.4 alive at 200 | Change (pp) | Higher / tied / lower by seed | Median change (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def select(group, data):
        return [r for r in data if group in (r["group"], "All")]

    def alive(r):
        return f"{r['alive']}/{r['eligible']} ({fmt(r['survival_pct'])}%)"

    impact = []
    for g in ("A", "B", "C", "All"):
        a, b = [r for r in pooled if r["group"] == g and r["age"] == 200]
        delta = [
            r["survival_pct"]
            for r in select(g, paired)
            if r["age"] == 200 and r["survival_pct"] is not None
        ]
        lines.append(
            f"| {g} | {alive(a)} | {alive(b)} | {b['survival_pct'] - a['survival_pct']:+.2f} | {sum(d > 0 for d in delta)} / {delta.count(0)} / {sum(d < 0 for d in delta)} | {median(delta):+.2f} |"
        )
        for arm in ARMS:
            subset = [r for r in select(g, rows) if r["arm"] == arm]

            def total(key):
                return sum(r[key] for r in subset)

            assert 0 <= total("departures") <= total("opportunities")
            if arm == "control":
                assert total("departures") == 0
            impact.append(
                dict(
                    layout=g,
                    arm=arm,
                    steps=total("departures"),
                    options=total("opportunities"),
                    crowded_pct=ratio(subset, "scarce", "observations"),
                    pressure=ratio(subset, "pressure_sum", "observations", 1),
                    food_per_1000=ratio(subset, "juvenile_food", "observations", 1000),
                    born=total("born"),
                    adults=total("adults"),
                )
            )
    write_csv(out / "competition.csv", impact)
    lines += [
        "",
        "## Where survivors went",
        "",
        "Values show 2G.3 → 2G.4 across all layouts. Distance from hatch counts individuals. Spacing and proximity count living same-sac pairs. Changes can reflect which spiders survived.",
        "",
        "| Age | Survival (%) | From hatch (ft) | Sibling spacing (ft) | Within 10 ft (%) |",
        "|---:|---:|---:|---:|---:|",
    ]
    allages = [r for r in pooled if r["group"] == "All"]
    for a, b in zip(allages[::2], allages[1::2], strict=True):
        lines.append(
            f"| {a['age']} | "
            + " | ".join(
                f"{fmt(a[k])} → {fmt(b[k])}"
                for k in ("survival_pct", "displacement_ft", "sibling_ft", "close_pct")
            )
            + " |"
        )
    lines += [
        "",
        "## Competition and feeding",
        "",
        "All juvenile decisions, including late broods. Crowded means at least two visible siblings and insufficient visible food. Steps count selected actions, which can be blocked. Food is measured in meal units per 1,000 juvenile decisions.",
        "",
        "| Layout | Arm | Steps / opportunities | Crowded (%) | Food | Hatchlings | Final adults (sum) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in impact:
        lines.append(
            "| {layout} | {arm} | {steps}/{options} | {crowded_pct:.2f} | {food_per_1000:.2f} | {born} | {adults} |".format(
                **r
            )
        )
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=HERE / "runs")
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    report(args.folder, args.out)
