"""Audit the six forecasts and report the fixed seed-weighted comparisons."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from .run import DRAWS, HERE, SEEDS, decisions, score


def rate(m):
    return 100 * m["alive"] / m["eligible"] if m["eligible"] else None


def delta(case, arm):
    a, b = (rate(case["arms"][k]) for k in ("A", arm))
    return b - a if a is not None and b is not None else None


def paired(cases, arm):
    values = {}
    for c in cases:
        d = delta(c, arm)
        if d is not None:
            values.setdefault(c["seed"], []).append(d)
    return {s: mean(ds) for s, ds in values.items()}


def fmt(x):
    return "—" if x is None else f"{x:+.2f}"


def write(path, data):
    if not data:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def validate(c):
    if c["actor"]:
        assert 10 <= c["turn"] - c["hatch"] <= 39 and c["turn"] <= 900
        assert len(c["pairs"]) == len(DRAWS)
        assert decisions(c["pairs"]) == c["choices"]
        cohort = c["pairs"][0]["stay"]["readings"].keys()
        for p in c["pairs"]:
            for action in p.values():
                assert action["readings"].keys() == cohort
                scores = {}
                for k, v in action["readings"].items():
                    readings = {int(t): m for t, m in v.items()}
                    assert set(readings) == {10, 25, 100}
                    assert all(0 <= m["hunger"] <= 1 for m in v.values())
                    assert (
                        0
                        <= readings[10]["food"]
                        <= readings[25]["food"]
                        <= readings[100]["food"]
                    )
                    scores[k] = score(readings)
                assert action["B1"] == scores[c["actor"]]
                assert action["B2"] == mean(scores.values())
    else:
        assert not c["pairs"] and not any(c["choices"].values())
    for arm, m in c["arms"].items():
        assert 0 <= m["alive"] <= m["eligible"] <= m["born"]
        if not c["choices"].get(arm):
            assert m == c["arms"]["A"]
    if len(set(c["choices"].values())) == 1:
        assert c["arms"]["B1"] == c["arms"]["B2"]


def report(root, out):
    digest = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    assert (
        digest
        == (root / "protocol.sha256").read_text()
        == (HERE / "PROTOCOL.sha256").read_text().split()[0]
    )
    cases = []
    trials = []
    forecasts = []
    for seed in SEEDS:
        for group in "ABC":
            c = json.loads((root / f"{group}-{seed}/result.json").read_text())
            assert (c["group"], c["seed"]) == (group, seed)
            validate(c)
            for arm_data in c["arms"].values():
                arm_data.setdefault("deferred", [])
            cases.append(c)
            fields = dict(
                seed=seed,
                layout=group,
                hatch=c["hatch"],
                turn=c["turn"],
                actor=c["actor"],
            )
            for arm, m in c["arms"].items():
                trials.append(
                    dict(
                        **fields,
                        arm=arm,
                        depart=c["choices"].get(arm, False),
                        **m,
                        survival_pct=rate(m),
                        delta_pp=delta(c, arm),
                    )
                )
            for draw, p in enumerate(c["pairs"]):
                for action, v in p.items():
                    obs = v["readings"]
                    for t in ("10", "25", "100"):
                        focal = obs[c["actor"]][t]
                        forecasts.append(
                            dict(
                                **fields,
                                draw=draw,
                                action=action,
                                horizon=t,
                                juveniles=len(obs),
                                **{f"focal_{k}": val for k, val in focal.items()},
                                **{
                                    f"mean_{k}": mean(x[t][k] for x in obs.values())
                                    for k in focal
                                },
                                individual_score=v["B1"],
                                colony_score=v["B2"],
                            )
                        )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "trials.csv", trials)
    write(out / "forecasts.csv", forecasts)
    (out / "audit.json").write_text(
        json.dumps(dict(protocol=digest, cases=cases), separators=(",", ":")) + "\n"
    )
    offers = [c for c in cases if c["actor"]]

    def names(items):
        return ", ".join(f"{c['group']}-{c['seed']}" for c in items) or "none"

    lines = [
        "# dJEPA-3A · Sparse dispersal pilot",
        "",
        f"{len(cases)} caverns, {len(offers)} offers, {len(offers) * 6} forecasts. Each cavern ran for 1,000 turns. Three matched draws per action were shared across both scores. Identical live actions share the same continuation.",
        "",
        f"No hatch — {names(c for c in cases if c['hatch'] is None)}.",
        f"Hatched without an offer — {names(c for c in cases if c['hatch'] and not c['actor'])}.",
        "",
        "## Survival to age 200",
        "",
        "The primary result is the B2 paired change. Each seed gets equal weight after averaging its eligible layout differences. Pooled counts weight individual hatchlings. A zero denominator has no survival rate. Focal counts include tracked individuals with a full follow-up. Final adult counts include every cavern.",
        "",
        "| Arm | Departures | Paired change (pp) | Higher / tied / lower caverns | Pooled survivors | Focal survivors | Final adults |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a, label in [("A", "2G.3"), ("B1", "B1 individual"), ("B2", "B2 colony")]:
        scores = paired(cases, a)
        ds = [delta(c, a) for c in cases if delta(c, a) is not None]
        ms = [c["arms"][a] for c in cases]
        alive = sum(m["alive"] for m in ms)
        n = sum(m["eligible"] for m in ms)
        focal = [m["focal"] for m in ms if m["focal"] is not None]
        lines.append(
            f"| {label} | {sum(c['choices'].get(a, False) for c in offers)}/{len(offers)} | {fmt(mean(scores.values()) if scores else None)} | {sum(d > 0 for d in ds)} / {ds.count(0)} / {sum(d < 0 for d in ds)} | {alive}/{n} ({100 * alive / n:.2f}%) | {sum(focal)}/{len(focal)} | {sum(m['adults'] for m in ms)} |"
        )
    lines += [
        "",
        "## Decisions and actual changes by seed",
        "",
        "Positive values mean higher whole-cavern survival than 2G.3, in percentage points. Stay keeps the existing proposal, which can itself move. Layouts A, B and C use random replacement, seven sites and fourteen sites respectively.",
        "",
        "| Seed | Layout | Turn | B1 | B2 | B1 change | B2 change |",
        "|---:|---|---:|---|---|---:|---:|",
    ]
    for c in cases:

        def act(a):
            return ("Depart" if c["choices"][a] else "Stay") if c["actor"] else "—"

        lines.append(
            f"| {c['seed']} | {c['group']} | {c['turn'] or '—'} | {act('B1')} | {act('B2')} | {fmt(delta(c, 'B1'))} | {fmt(delta(c, 'B2'))} |"
        )
    lines += [
        "",
        "## Paired differences (percentage points)",
        "",
        "| Subset | B1 | B2 |",
        "|---|---:|---:|",
    ]
    for key in [*SEEDS, *"ABC"]:
        group = [c for c in cases if key in (c["seed"], c["group"])]
        cols = [paired(group, a) for a in ("B1", "B2")]
        lines.append(
            f"| {key} | "
            + " | ".join(fmt(mean(v.values()) if v else None) for v in cols)
            + " |"
        )
    lines += [
        "",
        "Five seed clusters support a feasibility check only. The colony forecast covers juveniles alive at the intervention. Actual survival includes later broods born through turn 800.",
        "",
        "[Protocol](../PROTOCOL.md) · [Trial counts](trials.csv) · [Forecast readings](forecasts.csv) · [Per-spider audit](audit.json)",
    ]
    diagnostic = []
    for c in offers:
        for a in ("B1", "B2"):
            gains = [p["depart"][a] - p["stay"][a] for p in c["pairs"]]
            diagnostic.append(
                dict(
                    seed=c["seed"],
                    layout=c["group"],
                    arm=a,
                    depart=c["choices"][a],
                    expected_gain=mean(gains),
                    positive_draws=sum(x > 1e-9 for x in gains),
                    negative_draws=sum(x < -1e-9 for x in gains),
                    **{f"draw_{i}": v for i, v in enumerate(gains)},
                )
            )
    write(out / "choices.csv", diagnostic)
    lines += [
        "",
        "## Forecast agreement",
        "",
        "The score advantage is departure minus the baseline command. Opposing draws means at least one positive and one negative advantage for that oracle. These diagnostics describe forecast variability only.",
        "",
        "| Oracle | Positive on all draws | Opposing draws | Negative on all draws |",
        "|---|---:|---:|---:|",
    ]
    for a in ("B1", "B2"):
        subset = [r for r in diagnostic if r["arm"] == a]
        lines.append(
            f"| {a} | {sum(r['positive_draws'] == 3 for r in subset)} | {sum(r['positive_draws'] > 0 and r['negative_draws'] > 0 for r in subset)} | {sum(r['negative_draws'] == 3 for r in subset)} |"
        )
    lines += ["", "[Individual draw scores](choices.csv)"]
    delayed = [c for c in cases if any(m.get("deferred") for m in c["arms"].values())]
    if delayed:
        lines += [
            "",
            "## Blocked-site sensitivity",
            "",
            "The original sampler stopped when no valid factory position was found. In the rerun, exhausted placements waited until the next turn. Scoring and eligibility stayed fixed. The following counts refer to shared live continuations.",
            "",
        ]
        for c in delayed:
            for key in ("A", "B1", "B2"):
                m = c["arms"][key]
                if m.get("deferred"):
                    lines.append(
                        f"- {c['group']}-{c['seed']} {key} had {len(m['deferred'])} deferred placement(s), first at turn {m['deferred'][0][0]}."
                    )
        subset = [c for c in cases if c not in delayed]
        lines += [
            "",
            f"Excluding {names(delayed)}, the seed-weighted changes are {fmt(mean(paired(subset, 'B1').values()))} pp for B1 and {fmt(mean(paired(subset, 'B2').values()))} pp for B2.",
        ]
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "runs")
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    report(args.root, args.out)
