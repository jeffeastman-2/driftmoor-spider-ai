"""Aggregate by spider-turn and by matched cavern. Blackout windows include both ends."""

import csv
import sys
from pathlib import Path
from collections import Counter, defaultdict
from itertools import groupby
from statistics import median


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def counts(folder):
    zeros = {
        (r["turn"], r["actor"]): (int(r["overlap"]), int(r["recovered"]))
        for r in read(folder / "zeros.csv")
    }
    stats = Counter()
    histories = defaultdict(list)
    episodes = []
    for r in read(folder / "audit.csv"):
        t = int(r["turn"])
        cid = r["actor"]
        key = r["turn"], cid
        overlap, blind = zeros.get(key, (0, 0))
        assert overlap == int(int(r["hits"]) > 0)
        stats["views"] += 1
        stats["blank"] += key in zeros
        stats["inside"] += overlap
        stats["causal"] += blind
        stats["multi"] += blind and int(r["hits"]) > 1
        stats["live"] += blind and "live_spider" in r["types"]
        stats["only_live"] += blind and r["types"] == "live_spider"
        stats["same_xy"] += blind and int(r["same_xy"])
        for k in ("narrow", "shifted", "both"):
            stats[k] += int(r[k])
            stats["new_" + k] += not overlap and int(r[k])
        for tag in (
            "young" if int(r["young"]) else "adult",
            "early" if t <= 200 else "late",
            "small"
            if int(r["population"]) < 20
            else "medium"
            if int(r["population"]) < 100
            else "large",
        ):
            stats[tag] += 1
            stats[tag + "_blind"] += blind
        histories[cid].append((t, blind, key in zeros))
    stats["actors"] = len(histories)
    for h in histories.values():
        assert h[-1][0] - h[0][0] + 1 == len(h)
        stats["affected"] += any(r[1] for r in h)
        for flag, seq in groupby(h, key=lambda row: row[1]):
            if flag:
                episodes.append(len(list(seq)))
        for i in range(10, len(h)):
            stats["windows"] += 1
            stats["ends_clear"] += not (h[i - 10][2] or h[i][2])
            stats["all_clear"] += not any(x[2] for x in h[i - 10 : i + 1])
    stats["episodes"] = len(episodes)
    stats["long_frames"] = sum(x for x in episodes if x >= 10)
    return stats, episodes


def summarize(root):
    data = {}
    by_seed = []
    summary = []
    paired = []
    for layout in ("A", "B", "C", "all"):
        group = [
            p.parent
            for p in sorted(root.glob("*/frames.pkl"))
            if layout == "all" or p.parent.name.startswith(layout)
        ]
        assert len(group) == (30 if layout == "all" else 10)
        agg = Counter()
        runs = []
        for folder in group:
            if layout != "all":
                stats, lengths = counts(folder)
                data[folder] = stats, lengths
                by_seed.append(
                    dict(layout=layout, seed=folder.name.split("-")[1], **stats)
                )
                paired.extend(
                    dict(layout=layout, seed=folder.name.split("-")[1], **r)
                    for r in read(folder / "sample.csv")
                )
            stats, lengths = data[folder]
            agg.update(stats)
            runs.extend(lengths)
        rates = [100 * data[p][0]["causal"] / data[p][0]["views"] for p in group]
        result = dict(
            layout=layout,
            **agg,
            rate=round(100 * agg["causal"] / agg["views"], 2),
            mean_cavern=round(sum(rates) / len(rates), 2),
            median_run=median(runs),
            p90_run=sorted(runs)[int(0.9 * len(runs))],
            longest=max(runs),
        )
        summary.append(result)
        print(
            layout,
            result["views"],
            result["causal"],
            result["rate"],
            result["mean_cavern"],
            flush=True,
        )
    save(root / "summary.csv", summary)
    save(root / "caverns.csv", by_seed)
    save(root / "paired.csv", paired)
    return summary


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
