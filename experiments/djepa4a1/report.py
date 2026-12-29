"""Summarize matched receptor footprints, including zeros."""

from collections import Counter
from statistics import median
from pathlib import Path
import csv
import sys


def summarize(folder):
    with (folder / "detail.csv").open() as f:
        pairs = list(csv.DictReader(f))
    with (folder / "cost.csv").open() as f:
        times = list(csv.DictReader(f))
    visible = [r for r in pairs if r["status"] == "visible"]
    with (folder / "visible.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(visible[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(visible)
    print(Counter(r["status"] for r in pairs))
    with (folder / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "design",
                "median_cpu_ms",
                "layout",
                "species",
                "distance_ft",
                "visible",
                "detected",
                "median_pixels",
                "at_least_four_pixels",
            ]
        )
        for name in ("original", "ray4", "area4", "ray2", "area2", "ray1"):
            ms = round(median(float(r[name]) for r in times), 2)
            for group in ("all", "A", "B", "C"):
                for species in ("rat", "cricket"):
                    for lo, hi in [(0, 10), (10, 20), (20, 30)]:
                        counts = [
                            int(r[name])
                            for r in visible
                            if (group == "all" or group == r["layout"])
                            and r["species"] == species
                            and lo <= float(r["distance"]) < hi
                        ]
                        w.writerow(
                            [
                                name,
                                ms,
                                group,
                                species,
                                f"{lo}-{hi}",
                                len(counts),
                                sum(x > 0 for x in counts),
                                median(counts) if counts else "",
                                sum(x >= 4 for x in counts),
                            ]
                        )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
