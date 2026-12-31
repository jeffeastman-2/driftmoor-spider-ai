"""Score the smell test. See PROTOCOL_SCENT.md. Run from the repo root.

python -m experiments.djepa5a.score_scent
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HOME = Path(__file__).parent / "results/scent"
KEYS = ("alive", "food", "hunted", "shade_bites", "shades_killed", "snake_bites", "monitor_bites", "bites_spider",
        "empty_bites", "turns", "hunger")
RUNS = range(1, 7)


def table(folder):
    """Mean of every score by arm and room set: {arm: [room set, score]}."""
    rows, sets = defaultdict(lambda: defaultdict(list)), sorted(folder.glob("*.csv"))
    for path in sets:
        for r in csv.DictReader(path.open()):
            r["hunted"] = sum(float(r["food_" + k]) for k in ("rat", "cricket", "snake", "monitor"))
            rows[r["arm"]][path].append([float(r.get(k) or 0) for k in KEYS])
    assert {len(v) for a in rows.values() for v in a.values()} == {30} and len(sets) == 24
    return {a: np.array([np.mean(v[p], 0) for p in sets]) for a, v in rows.items()}, len(sets)


def main():
    rng, seen = np.random.default_rng(0), {}
    for name in ("normal", "new"):
        m, sets = table(HOME / name)
        runs = {k: np.stack([m[f"{k}-{n}"] for n in RUNS]) for k in ("start", "control", "smell", "mute")}
        seen[name] = runs
        print(f"\n== {name} colors: {sets} room sets")
        print("".ljust(10), *(k.rjust(13) for k in KEYS))
        for a, x in (*((k, r.mean(0)) for k, r in runs.items()), ("v3", m["v3"])):
            print(a.ljust(10), *(f"{v:13.3f}" for v in x.mean(0)))
        for a, b in (("smell", "control"), ("smell", "mute"), ("smell", "start"), ("control", "start"), ("smell", "v3")):
            d = runs[a] - (runs[b] if b in runs else m[b])
            draws = np.array([d[rng.integers(0, 6, 6)][:, rng.integers(0, sets, sets)].mean((0, 1))
                              for _ in range(10000)])
            low, high = np.percentile(draws, (2.5, 97.5), axis=0)
            print(f"{a} - {b}:", *(f"{k} {d.mean((0, 1))[i]:+.3f} ({low[i]:+.3f}, {high[i]:+.3f})"
                                   for i, k in enumerate(KEYS[:8])))
            for i in (0, 1):
                wide = np.percentile(draws[:, i], (0.625, 99.375))
                print(f"   {KEYS[i]}: 98.75% ({wide[0]:+.3f}, {wide[1]:+.3f}); run by run:",
                      *(f"{v:+.3f}" for v in d[..., i].mean(1)))


if __name__ == "__main__":
    main()
