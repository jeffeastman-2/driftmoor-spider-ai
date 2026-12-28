"""Compare geometry-only replacements with the original 3A pilot."""

import argparse
import json
from pathlib import Path
from statistics import mean
from experiments.djepa3a.report import report as oracle_report, rate, write, fmt, paired
from .run import HERE


def summarize(root, out):
    oracle_report(root, out)
    old = json.loads((HERE.parent / "djepa3a/results/audit.json").read_text())
    new = json.loads((out / "audit.json").read_text())
    assert new["protocol"] == old["protocol"]
    previous = {(c["group"], c["seed"]): c for c in old["cases"]}
    cases = new["cases"]
    assert len(previous) == len(cases) == 15
    comparisons = []
    for c in cases:
        g, s = c["group"], c["seed"]
        a = previous[g, s]["arms"]["A"]
        b = c["arms"]["A"]
        assert all(
            m["alive"] <= m["juvenile_survivors_100"] <= m["eligible"]
            for m in c["arms"].values()
        )
        assert b == json.loads((root / f"{g}-{s}/baseline.json").read_text())
        comparisons.append(
            dict(
                layout=g,
                seed=s,
                old_alive=a["alive"],
                old_eligible=a["eligible"],
                old_rate=rate(a),
                new_alive=b["alive"],
                new_eligible=b["eligible"],
                new_rate=rate(b),
                delta=rate(b) - rate(a) if a["eligible"] and b["eligible"] else None,
                old_born=a["born"],
                new_born=b["born"],
                old_adults=a["adults"],
                new_adults=b["adults"],
                rats=b["rats"],
                crickets=b["crickets"],
                deferred=len(b["deferred"]),
            )
        )
    write(out / "baseline.csv", comparisons)
    lines = [
        "# dJEPA-3A.1 · Prey replacement without creature clearance",
        "",
        "The reactive controller is unchanged. Only replacement rats and crickets can spawn on occupied floor. All runs start at turn zero. Each layout uses the same five seeds as 3A.",
        "",
        "## Reactive baseline for 3B",
        "",
        "Survival counts hatchlings born through turn 800 and alive 200 turns later. Pooled rates weight hatchlings. Paired changes average layout differences within a seed and then weight seeds equally. Caverns without eligible births have no rate. Counts include all caverns.",
        "",
        "| Layout | 3A survival | 3A.1 survival | Paired change (pp) | Higher / tied / lower | Hatchlings (old → new) | Final adults (old → new) | Rat / cricket replacements |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ("A", "B", "C", "All"):
        rows = [r for r in comparisons if g in ("All", r["layout"])]

        def total(k):
            return sum(r[k] for r in rows)

        def pool(prefix):
            a, n = total(prefix + "_alive"), total(prefix + "_eligible")
            return f"{a}/{n} ({100 * a / n:.2f}%)" if n else "—"

        diffs = {}
        for r in rows:
            if r["delta"] is not None:
                diffs.setdefault(r["seed"], []).append(r["delta"])
        ds = [d for v in diffs.values() for d in v]
        change = mean(mean(v) for v in diffs.values()) if diffs else None
        lines.append(
            f"| {g} | {pool('old')} | {pool('new')} | {fmt(change)} | {sum(d > 0 for d in ds)} / {ds.count(0)} / {sum(d < 0 for d in ds)} | {total('old_born')} → {total('new_born')} | {total('old_adults')} → {total('new_adults')} | {total('rats')} / {total('crickets')} |"
        )
    lines += [
        "",
        f"Deferred placements across reactive runs — {sum(r['deferred'] for r in comparisons)}.",
        "",
        "## Controllers in the revised ecology",
        "",
        "Pooled survival rates by layout. The last columns use the revised reactive controller as reference.",
        "",
        "| Layout | Reactive | Individual oracle | Colony oracle | Individual paired (pp) | Colony paired (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g in ("A", "B", "C", "All"):
        selected = [c for c in cases if g in ("All", c["group"])]

        def pct(arm):
            denom = sum(c["arms"][arm]["eligible"] for c in selected)
            return (
                f"{100 * sum(c['arms'][arm]['alive'] for c in selected) / denom:.2f}%"
                if denom
                else "—"
            )

        effects = [paired(selected, a) for a in ("B1", "B2")]
        lines.append(
            f"| {g} | "
            + " | ".join(
                [pct(a) for a in ("A", "B1", "B2")]
                + [fmt(mean(e.values()) if e else None) for e in effects]
            )
            + " |"
        )
    lines += [
        "",
        "[Matched baseline trials](baseline.csv) · [Oracle choices and forecast checks](results.md) · [Controller trials](trials.csv)",
    ]
    (out / "baseline.md").write_text("\n".join(lines) + "\n")
    path = out / "results.md"
    path.write_text(
        path.read_text()
        .replace(
            "# dJEPA-3A · Sparse dispersal pilot",
            "# dJEPA-3A.1 · Dispersal oracles with prey overlap",
        )
        .replace("../PROTOCOL.md", "../../djepa3a/PROTOCOL.md")
        .replace("| 2G.3 |", "| 3A.1 reactive |")
        .replace("than 2G.3", "than 3A.1 reactive")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "runs")
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    summarize(args.root, args.out)
