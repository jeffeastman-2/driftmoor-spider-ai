"""What does the spider do when the shadowbeast is close? Development rooms only.

python -m experiments.djepa5a.near_shade v3 control-1=CHECKPOINT control-2=CHECKPOINT ...

Numbered arms are pooled. "near" is a turn within 15 ft of it, not recently hurt by it. "hurt" is
one of the two turns after it hurt the spider, while it is within 30 ft.
"""

import os
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

ROOMS = ("g31", "g32", "g33", "w31", "w32", "w33")
FIRST_SEED = 99101


def episode(job):
    name, path, level, layout, seed, home = job
    folder = Path(tempfile.mkdtemp(dir=home))
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import step

    from .live import ACTOR, VisualPolicy, install
    from .places import run_in

    r = run_in(folder / "live", layout, seed, level, True, snakes=True, monitor=True, shade=True)
    w, g, n, last = r.world, r.gloom, Counter(runs=1), -99
    if path:
        install(r, VisualPolicy(r, ACTOR, path))
    for t in range(200):
        if ACTOR not in w.active:
            break
        there, before = w.positions[g.now][:2], len(g.bites)
        gap = dist(w.positions[ACTOR][:2], there)
        if w.config.characters[g.now].character.current_hp <= 0:
            gap = 999
        for q in step(r):
            if q["actor"] != ACTOR:
                continue
            q = q["result"]
            key = "hurt" if t - last <= 2 and gap <= 30 else "near" if gap <= 15 else None
            if not key:
                continue
            n[key] += 1
            n[f"{key}_{q['action']}"] += 1
            victim = w._target(ACTOR, q["target"]) if q.get("target") else ""
            n[key + "_at_it"] += q["action"] == "attack" and victim.startswith("shade")
            change = dist(w.positions[ACTOR][:2], there) - gap
            n[key + "_away"] += q["action"] == "move" and change > 3
            n[key + "_toward"] += q["action"] == "move" and change < -3
        hits = sum(b[1] == ACTOR for b in g.bites[before:])
        n["hits"] += hits
        if hits:
            n["visits"] += t - last > 10
            last = t
    n["alive"] = ACTOR in w.active
    return name.split("-")[0], n


def main():
    arms = [x.partition("=")[::2] for x in sys.argv[1:]]
    total = {}
    with tempfile.TemporaryDirectory() as home, ProcessPoolExecutor(24) as pool:
        jobs = [(a, p, level, layout, seed, home) for a, p in arms for level in ROOMS for layout in "ABC"
                for seed in range(FIRST_SEED, FIRST_SEED + (3 if p else 10))]
        for arm, n in pool.map(episode, jobs):
            total.setdefault(arm, Counter()).update(n)
    for arm, n in total.items():
        print(f"{arm}: {n['runs']} runs, alive {n['alive'] / n['runs']:.2f}, visits a run "
              f"{n['visits'] / n['runs']:.2f}, hits a visit {n['hits'] / max(1, n['visits']):.2f}")
        for key in ("near", "hurt"):
            print(f"  {key} ({n[key]} turns):", *(f"{k[5:]} {v / n[key]:.2f}" for k, v in sorted(n.items())
                                                  if k.startswith(key + "_")))


if __name__ == "__main__":
    main()
