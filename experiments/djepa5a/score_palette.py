"""Score the varied-color test: python experiments/djepa5a/score_palette.py FOLDER, holding <colors>/<room>.csv.

Add the arm to judge and the ones to compare it with: `varied plain feel` (default) or `again feel`.
"""
import csv
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

NAMES = sys.argv[2:] or ["varied", "plain", "feel"]
ARMS = dict(v3=["v3"], **{k: [f"{k}-{i}" for i in (1, 2, 3)] for k in NAMES})
root, rng = Path(sys.argv[1]), np.random.default_rng(0)


def prey(r):
    return float(r["food_rat"]) + float(r["food_cricket"])


table = {}
for how in ("normal", "new-prey", "new-all"):
    rows = {p.stem: list(csv.DictReader(p.open())) for p in sorted((root / how).glob("*.csv"))}
    print(f"\n{how}: {len(rows)} sets of rooms, {sum(map(len, rows.values()))} episodes")
    for a, arms in ARMS.items():
        if how != "normal" and a == "v3":
            continue
        table[how, a] = np.array([np.mean([prey(r) for r in rows[p] if r["arm"] in arms]) for p in rows])
        each = [np.mean([prey(r) for v in rows.values() for r in v if r["arm"] == x]) for x in arms]
        alive = np.mean([float(r["alive"]) for v in rows.values() for r in v if r["arm"] in arms])
        small = [i for i, p in enumerate(rows) if p[0] == "g"]
        large = [i for i, p in enumerate(rows) if p[0] == "w"]
        t = table[how, a]
        print(f"  {a:7} {t.mean():.2f}  small {t[small].mean():.2f} large {t[large].mean():.2f} "
              f"alive {alive:.2f}  each brain", *(f"{x:.2f}" for x in each))
    for a, b in combinations(NAMES, 2):
        d = table[how, a] - table[how, b]
        lo, hi = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), (2.5, 97.5))
        print(f"  {a} - {b}: {d.mean():+.2f} ({lo:+.2f} to {hi:+.2f})")
for how in ("new-prey", "new-all"):
    kept = table[how, NAMES[0]].mean() / table["normal", NAMES[0]].mean()
    new, old = table[how, NAMES[0]], table["normal", NAMES[0]]
    pick = rng.integers(0, len(new), (10000, len(new)))
    lo, hi = np.percentile(new[pick].mean(1) / old[pick].mean(1), (2.5, 97.5))
    print(f"{NAMES[0]} keeps {kept:.0%} ({lo:.0%} to {hi:.0%}) with {how}")
