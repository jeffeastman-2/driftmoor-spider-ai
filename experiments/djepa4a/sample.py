"""Generate trusted temporary frames for the passive resolution audit."""

import os
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def collect(job, *, full_frame=False):
    root, layout, seed = job
    folder = root / f"{layout}-{seed}"
    folder.mkdir()
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import start, step
    from experiments.djepa3a.run import allow_deferred
    from spider_sim.retina import capture

    r = start(folder / "live", layout, seed)
    allow_deferred(r)
    w = r.world
    w.allow_prey_overlap = True
    rng = random.Random(seed)
    frames = []
    for turn in range(1, 351):
        step(r)
        if turn % 5:
            continue
        spiders = sorted(set(w.spiders).intersection(w.active))
        if not spiders:
            break
        actors = rng.sample(spiders, min(len(spiders), 2))
        prey = sorted(set(w.prey_roots).intersection(w.active))
        frame = capture(w, r.visible_positions())
        frames.append((turn, actors, prey, frame if full_frame else frame[0]))
    with (folder / "poses.pkl").open("wb") as f:
        pickle.dump(frames, f)
    print(folder, len(frames), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with ProcessPoolExecutor(12) as pool:
        list(
            pool.map(
                collect, [(root, g, s) for s in range(84101, 84111) for g in "ABC"]
            )
        )
