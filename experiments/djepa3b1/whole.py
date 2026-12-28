"""Summarize matched full-cavern counts for controllers passing the hunt gate."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .caverns import jobs, passed
from .report import write
from .run import HERE, SEEDS


def ratio(row):
    return 100 * row["alive"] / row["eligible"] if row["eligible"] else None


def compare(rows, a, b):
    changes = {}
    pairs = []
    for c in rows:
        x, y = ratio(c["arms"][a]), ratio(c["arms"][b])
        if x is None or y is None:
            continue
        changes.setdefault(c["seed"], []).append(x - y)
        pairs.append(x - y)
    return dict(
        paired_pp=mean(mean(v) for v in changes.values()) if pairs else None,
        seeds=len(changes),
        higher=sum(d > 0 for d in pairs),
        equal=pairs.count(0),
        lower=sum(d < 0 for d in pairs),
        missing=len(rows) - len(pairs),
    )


def summarize(root, out):
    advance = passed(out)
    assert advance and not jobs(root, out)
    lines = [
        "# dJEPA-3B.1 · Whole-cavern follow-up",
        "",
        "Only the hunt-level winner advances. Each cavern receives one decision. Both actions resume the same pre-action state using live rolls, then all spiders follow the reactive controller through turn 1,000. Rows sharing an action reuse its trajectory. Counts include the history before the decision. Survival covers births through turn 800. Total births include later broods.",
        "",
    ]
    trials = []
    summaries = []
    for obj, best in advance.items():
        rules = list(dict.fromkeys(["original", "longer", best, "oracle"]))
        rows = []
        for s in SEEDS:
            for g in "ABC":
                folder = root / f"{g}-{s}"
                meta = json.loads((folder / "case.json").read_text())
                if not meta["turn"]:
                    continue
                picks = json.loads((folder / "choices.json").read_text())[obj]
                arms = {}
                for rule in rules:
                    a = picks[rule]
                    m = json.loads((folder / f"live{a}.json").read_text())
                    assert (
                        m["alive"]
                        <= m["juvenile_survivors_100"]
                        <= m["eligible"]
                        <= m["born"]
                    )
                    arms[rule] = m
                    trials.append(
                        dict(
                            objective=obj,
                            seed=s,
                            layout=g,
                            turn=meta["turn"],
                            rule=rule,
                            alternative=a,
                            **m,
                            rate_pct=ratio(m),
                        )
                    )
                rows.append(dict(seed=s, layout=g, arms=arms))
        lines += [
            f"## {obj.title()} oracle versus {best}",
            "",
            "The best fixed rule was chosen on the hunt test. Rates in the first table pool hatchlings. The second table averages matched percentage-point differences within each seed, then averages the seeds. No rate is assigned to a cavern without eligible births.",
            "",
            "| Layout | Rule | All births | Eligible births | Survivors at 200 | Survival | Final adults | Caverns with births |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for g in ["All", *"ABC"]:
            sub = [c for c in rows if g in ("All", c["layout"])]
            for rule in rules:

                def total(k):
                    return sum(c["arms"][rule][k] for c in sub)

                n = total("eligible")
                pct = f"{100 * total('alive') / n:.2f}%" if n else "—"
                lines.append(
                    f"| {g} | {rule} | {total('born')} | {n} | {total('alive')} | {pct} | {total('adults')} | {sum(c['arms'][rule]['born'] > 0 for c in sub)}/{len(sub)} |"
                )
        lines += [
            "",
            "| Layout | Oracle versus | Paired change (pp) | Higher / tied / lower | Unpaired |",
            "|---|---|---:|---:|---:|",
        ]
        for g in ["All", *"ABC"]:
            sub = [c for c in rows if g in ("All", c["layout"])]
            for rule in rules[:-1]:
                m = compare(sub, "oracle", rule)
                summaries.append(dict(objective=obj, layout=g, reference=rule, **m))
                change = f"{m['paired_pp']:+.2f}" if m["paired_pp"] is not None else "—"
                lines.append(
                    f"| {g} | {rule} | {change} | {m['higher']} / {m['equal']} / {m['lower']} | {m['missing']} |"
                )
        lines += [
            "",
            "This is an exploratory follow-up on the same seeds. Decisions after turn 800 cannot change which births enter the denominator. A decision after a spider's 200th turn cannot affect that spider's recorded survival.",
            "",
            "[Cavern counts](caverns.csv) · [Paired differences](paired.csv) · [Hunt-level results](results.md)",
        ]
    write(out / "caverns.csv", trials)
    write(out / "paired.csv", summaries)
    (out / "whole.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "runs")
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    summarize(a.root, a.out)
