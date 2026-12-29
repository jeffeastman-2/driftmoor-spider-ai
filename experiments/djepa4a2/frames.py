"""Freeze real 3A.1 swarms without altering the simulation."""

import os
import pickle
import sys
from pathlib import Path


def collect(root):
    os.environ["DRIFTMOOR_WORLD_DB"] = str(root / "world.sqlite3")
    from experiments.djepa3a0.state import start, step
    from experiments.djepa3a.run import allow_deferred
    from spider_sim.retina import capture

    r = start(root / "live", "B", 85104)
    allow_deferred(r)
    w = r.world
    w.allow_prey_overlap = True
    sizes = [2, 16, 64, 128, 256]
    for t in range(1, 501):
        step(r)
        actors = sorted(set(w.spiders).intersection(w.active))
        if len(actors) >= sizes[0]:
            print(t, len(actors), flush=True)
            with (root / f"frame-{t:03}.pkl").open("wb") as f:
                pickle.dump((actors, capture(w, r.visible_positions())), f)
            sizes.pop(0)
            if not sizes:
                break
        if t % 50 == 0:
            print("turn", t, len(actors), flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
