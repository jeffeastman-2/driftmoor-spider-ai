"""Score the vibration test: python experiments/djepa5a/score_tremor.py FOLDER, one CSV per set of rooms."""
import csv
import sys
from pathlib import Path

import numpy as np

ARMS = dict(v3=["v3"], coach=["coach"], feeling=["feeling"], touch=["touch-1"],
            **{k: [f"{k}-{i}" for i in (1, 2, 3)] for k in ("feel", "mute", "color")})
rows = {p.stem: list(csv.DictReader(p.open())) for p in sorted(Path(sys.argv[1]).glob("*.csv"))}
value = dict(prey=lambda r: float(r["food_rat"]) + float(r["food_cricket"]),
             food=lambda r: float(r["food"]), alive=lambda r: float(r["alive"]))
rng = np.random.default_rng(0)


def by(arms, k, places):
    return np.array([np.mean([value[k](r) for r in rows[p] if r["arm"] in arms]) for p in places])


for name, places in (("all", list(rows)), ("small", [p for p in rows if p[0] == "g"]),
                     ("large", [p for p in rows if p[0] == "w"])):
    print(f"\n{name}: {len(places)} sets of rooms")
    for a, arms in ARMS.items():
        print(" ", a.ljust(8), *(f"{k} {by(arms, k, places).mean():.2f}" for k in value),
              "| each brain", *(f"{by([x], 'prey', places).mean():.2f}" for x in arms))
    pick = rng.integers(0, len(places), (10000, len(places)))
    for k in value:
        for a, b in (("feel", "mute"), ("feel", "color"), ("mute", "color"), ("feel", "v3")):
            d = by(ARMS[a], k, places) - by(ARMS[b], k, places)
            lo, hi = np.percentile(d[pick].mean(1), (2.5, 97.5))
            print(f"  {k} {a} - {b}: {d.mean():+.2f} ({lo:+.2f} to {hi:+.2f}), up in {(d > 0).sum()}/{len(d)}")
