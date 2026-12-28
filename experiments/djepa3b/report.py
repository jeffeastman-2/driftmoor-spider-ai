"""Audit forecast choices, matched colony outcomes and live hunter performance."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from experiments.djepa3a.report import delta, fmt, paired, rate, write

from .run import DRAWS, HERE, SEEDS, branch, choose, utility

ARMS = {"A": "3A.1 reactive", "B1": "Individual", "B2": "Colony"}


def audit(readout, case):
    readings = readout["readings"]
    assert set(readings) == set(case["ids"])
    scores = {}
    for cid, values in readings.items():
        v = {int(t): m for t, m in values.items()}
        assert set(v) == {10, 25, 100}
        for k in ("food", "kills"):
            assert 0 <= v[10][k] <= v[25][k] <= v[100][k]
        assert all(0 <= m["hp"] <= 1 and 0 <= m["hunger"] <= 1 for m in values.values())
        scores[cid] = utility(v)
    assert scores[case["actor"]] == readout["B1"]
    assert mean(scores.values()) == readout["B2"]


def collect(root):
    digest = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    assert (
        digest
        == (root / "protocol.sha256").read_text()
        == (HERE / "PROTOCOL.sha256").read_text().split()[0]
    )
    old = json.loads((HERE.parent / "djepa3a1/results/audit.json").read_text())["cases"]
    previous = {(x["group"], x["seed"]): x["arms"]["A"] for x in old}
    cases = []
    for s in SEEDS:
        for g in "ABC":
            folder = root / f"{g}-{s}"
            c = json.loads((folder / "plan.json").read_text())
            assert (g, s) == (c["group"], c["seed"])
            if c["actor"]:
                assert 1 <= c["turn"] <= 300 and len(c["pairs"]) == len(DRAWS)
                assert c["choices"] == {a: choose(c["pairs"], a) for a in ("B1", "B2")}
                for p in c["pairs"]:
                    for v in p.values():
                        audit(v, c)
                blob = (folder / "decision.bin").read_bytes()
                for name in ("original", "alternative"):
                    r, rows = branch(
                        blob, None, None if name == "original" else c[name]
                    )
                    cid = c["actor"]
                    c["target"] = next(
                        k for k, v in r.world.tokens[cid].items() if v == c["track"]
                    )
                    rec = next(x for x in rows if x["actor"] == cid)
                    c[name + "_ft"] = rec["result"].get("distance_ft", 0)
            else:
                assert not any(c["choices"].values())
            c["live"] = {}
            for name in ["original"] + (
                ["alternative"] if any(c["choices"].values()) else []
            ):
                v = json.loads((folder / (name + ".json")).read_text())
                if c["actor"]:
                    audit(v["actual"], c)
                m = v["counts"]
                assert (
                    0
                    <= m["alive"]
                    <= m["juvenile_survivors_100"]
                    <= m["eligible"]
                    <= m["born"]
                )
                if name == "original":
                    assert all(previous[g, s][k] == val for k, val in m.items())
                c["live"][name] = v
            c["arms"] = {
                a: c["live"]["alternative" if c["choices"].get(a) else "original"][
                    "counts"
                ]
                for a in ARMS
            }
            cases.append(c)
    return dict(protocol=digest, cases=cases)


def report(root, out):
    data = collect(root)
    cases = data["cases"]
    out.mkdir(exist_ok=True, parents=True)
    (out / "audit.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    trials = []
    forecasts = []
    for c in cases:
        for arm in ARMS:
            selected = "alternative" if c["choices"].get(arm) else "original"
            live = c["live"][selected]
            m = live["counts"]
            x = live["actual"]["readings"][c["actor"]] if c["actor"] else None
            trials.append(
                dict(
                    seed=c["seed"],
                    layout=c["group"],
                    arm=arm,
                    turn=c["turn"],
                    actor=c["actor"],
                    target=c.get("target"),
                    choice=selected,
                    feet=c.get(selected + "_ft"),
                    food25=x["25"]["food"] if x else None,
                    kills100=x["100"]["kills"] if x else None,
                    focal100=x["100"]["alive"] if x else None,
                    **m,
                    rate_pct=rate(m),
                    delta_pp=delta(c, arm),
                )
            )
        for arm in ("B1", "B2"):
            if not c["actor"]:
                continue
            ds = [p["alternative"][arm] - p["original"][arm] for p in c["pairs"]]
            forecasts.append(
                dict(
                    seed=c["seed"],
                    layout=c["group"],
                    arm=arm,
                    alternative=c["choices"][arm],
                    advantage=mean(ds),
                    opposed=min(ds) < -1e-9 and max(ds) > 1e-9,
                    **{f"draw_{i}": v for i, v in enumerate(ds)},
                )
            )
    write(out / "trials.csv", trials)
    write(out / "forecasts.csv", forecasts)

    def label(c):
        return f"{c['group']}-{c['seed']}"

    def names(cs):
        return ", ".join(map(label, cs)) or "none"

    offers = [c for c in cases if c["actor"]]
    lines = [
        "# dJEPA-3B · Hunting pilot",
        "",
        f"{len(cases)} matched caverns, {len(offers)} decisions and {6 * len(offers)} forecasts. Every reactive continuation matched the archived 3A.1 counts. The live arms share a continuation whenever they select the same action.",
        "",
        "## Survival to age 200",
        "",
        "Colony versus reactive is primary. Paired changes average eligible layout differences per seed and then average seeds. Pooled survival weights hatchlings born by turn 800. Missing rates are excluded only from rate comparisons.",
        "",
        "| Controller | Alternatives | Paired change (pp) | Higher / tied / lower | Pooled survival | Caverns with hatches | Final adults |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a, name in ARMS.items():
        ms = [c["arms"][a] for c in cases]
        ds = [delta(c, a) for c in cases if delta(c, a) is not None]
        n = sum(m["eligible"] for m in ms)
        alive = sum(m["alive"] for m in ms)
        scores = paired(cases, a)
        lines.append(
            f"| {name} | {sum(c['choices'].get(a, False) for c in offers)}/{len(offers)} | {fmt(mean(scores.values()) if scores else None)} | {sum(x > 0 for x in ds)} / {ds.count(0)} / {sum(x < 0 for x in ds)} | {alive}/{n} ({100 * alive / n:.2f}%) | {sum(m['born'] > 0 for m in ms)}/{len(ms)} | {sum(m['adults'] for m in ms)} |"
        )
    lines += [
        "",
        "## Actual hunter outcomes",
        "",
        "Food is the mean number of meal units consumed by the focal hunter through 25 turns. Kills and living hunters are totals through 100 turns. Opposing draws means the action ranking changed across the three simulated futures.",
        "",
        "| Controller | Mean food | Kills | Hunters alive | Opposing draws |",
        "|---|---:|---:|---:|---:|",
    ]
    for a, name in ARMS.items():
        rows = [r for r in trials if r["arm"] == a and r["actor"]]
        mixed = (
            sum(x["opposed"] for x in forecasts if x["arm"] == a) if a != "A" else "—"
        )
        lines.append(
            f"| {name} | {mean(r['food25'] for r in rows):.3f} | {sum(r['kills100'] for r in rows)} | {sum(r['focal100'] for r in rows)}/{len(rows)} | {mixed} |"
        )
    lines += [
        "",
        "## Paired differences from 3A.1 (percentage points)",
        "",
        "Layout summaries are exploratory. Five previously used seeds cannot establish a reliable effect.",
        "",
        "| Subset | Individual | Colony |",
        "|---|---:|---:|",
    ]
    for k in [*"ABC", *SEEDS]:
        sub = [c for c in cases if k in (c["group"], c["seed"])]
        vals = [paired(sub, a) for a in ("B1", "B2")]
        lines.append(
            f"| {k} | "
            + " | ".join(fmt(mean(v.values()) if v else None) for v in vals)
            + " |"
        )
    lines += ["", f"No opportunity — {names(c for c in cases if not c['actor'])}."]
    for a, name in ARMS.items():
        lines.append(
            f"\n{name} without a hatch — {names(c for c in cases if not c['arms'][a]['born'])}."
        )
        if a != "A":
            lines.append(
                f"\n{name} without a paired rate — {names(c for c in cases if delta(c, a) is None)}."
            )
    lines += [
        "",
        "[Frozen protocol](../PROTOCOL.md) · [Trials](trials.csv) · [Forecast differences](forecasts.csv) · [Per-spider audit](audit.json)",
    ]
    lines += [
        "",
        "## By layout",
        "",
        "Pooled survivors / eligible births. Hatchlings through turn 800 count toward survival. Final adult and birth totals include every cavern.",
        "",
        "| Layout | Controller | Age 200 | Pooled rate | Total born | Final adults |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for g in "ABC":
        for arm, name in ARMS.items():
            rows = [r for r in trials if r["layout"] == g and r["arm"] == arm]

            def total(key):
                return sum(r[key] for r in rows)

            n = total("eligible")
            pct = f"{100 * total('alive') / n:.2f}%" if n else "—"
            lines.append(
                f"| {g} | {name} | {total('alive')}/{n} | {pct} | {total('born')} | {total('adults')} |"
            )
    lines += [
        "",
        "## Live outcomes by cavern",
        "",
        "Each cell shows age-200 survivors / eligible births. A dash means no eligible births. These cases contribute to total counts but have no paired rate.",
        "",
        "| Cavern | Reactive | Individual | Colony |",
        "|---|---:|---:|---:|",
    ]
    for c in cases:
        cells = []
        for arm in ARMS:
            m = c["arms"][arm]
            cells.append(f"{m['alive']}/{m['eligible']}" if m["eligible"] else "—")
        lines.append(f"| {label(c)} | " + " | ".join(cells) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "runs")
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    report(args.root, args.out)
