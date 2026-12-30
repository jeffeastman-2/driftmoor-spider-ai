"""Score the hunting lizard test: python experiments/djepa5a/score_monitor.py FOLDER, holding <condition>/<room>.csv."""
import csv
import sys
from pathlib import Path

import numpy as np

ARMS = dict(v3=["v3"], coach=["coach"],
            **{k: [f"{k}-{i}" for i in (1, 2, 3)] for k in ("monitor", "plain", "snake")})


def prey(r):
    return float(r["food_rat"]) + float(r["food_cricket"])


VALUE = {
    "hunted": lambda r: prey(r) + float(r["food_snake"]) + float(r["food_monitor"]), "prey": prey,
    "alive": lambda r: float(r["alive"]), "lizards": lambda r: float(r["monitors_killed"]),
    "lizard bites": lambda r: float(r["monitor_bites"]), "snakes": lambda r: float(r["snakes_killed"]),
    "snake bites": lambda r: float(r["snake_bites"]),
}
root, rng = Path(sys.argv[1]), np.random.default_rng(0)
for how in ("lizard", "none"):
    rows = {p.stem: list(csv.DictReader(p.open())) for p in sorted((root / how).glob("*.csv"))}
    if not rows:
        continue
    have = {r["arm"] for v in rows.values() for r in v}
    print(f"\n{how}: {len(rows)} sets of rooms, {sum(map(len, rows.values()))} episodes")
    table = {(a, k): np.array([np.mean([f(r) for r in v if r["arm"] in arms]) for v in rows.values()])
             for a, arms in ARMS.items() if arms[0] in have for k, f in VALUE.items()}
    for part, start in (("all", "gw"), ("small", "g"), ("large", "w")):
        on = [i for i, p in enumerate(rows) if p[0] in start]
        for a, arms in ARMS.items():
            if arms[0] in have:
                print(f"  {part:5} {a:6}", *(f"{k} {table[a, k][on].mean():.2f}" for k in VALUE))
    for a in ("monitor", "plain", "snake"):
        for k in ("hunted", "alive"):
            print(f"  each {a} brain, {k}:", *(f"{np.mean([VALUE[k](r) for v in rows.values() for r in v if r['arm'] == x]):.2f}" for x in ARMS[a]))
    for a, b in (("monitor", "plain"), ("monitor", "snake"), ("plain", "snake"), ("monitor", "v3"), ("monitor", "coach")):
        for k in VALUE if (b, "prey") in table else ():
            d = table[a, k] - table[b, k]
            lo, hi = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), (2.5, 97.5))
            print(f"  {k} {a} - {b}: {d.mean():+.2f} ({lo:+.2f} to {hi:+.2f}), up in {(d > 0).sum()}/{len(d)}")
