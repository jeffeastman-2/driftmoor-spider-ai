"""Run the same paired ecology as 4A.3, auditing every live torso separation."""

import os
import sys
import pickle
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import hypot


def check(w, actors):
    pairs = 0
    for i, cid in enumerate(actors):
        x, y = w.positions[cid][:2]
        for k in actors[:i]:
            u, v = w.positions[k][:2]
            d = hypot(x - u, y - v)
            if d + 1e-8 < w.torsos.radii[k] + w.torsos.radii[cid]:
                raise AssertionError((w.elapsed_seconds, cid, k, d))
            pairs += d < (w.bodies[k].width + w.bodies[cid].width) / 2
    return pairs


def collect(job):
    root, layout, seed = job
    folder = root / f"{layout}-{seed}"
    folder.mkdir()
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import start, step
    from experiments.djepa3a.run import allow_deferred
    from spider_sim.retina import capture
    from spider_sim.torso import Torsos

    r = start(folder / "live", layout, seed)
    allow_deferred(r)
    w = r.world
    w.allow_prey_overlap = True
    w.torsos = Torsos(w)
    leg_pairs = 0
    with (folder / "partial").open("wb") as f:
        for t in range(1, 401):
            step(r)
            actors = sorted(set(w.spiders) & w.active)
            leg_pairs += check(w, actors)
            pickle.dump(
                (
                    t,
                    actors,
                    set(w.juveniles),
                    set(w.active),
                    capture(w, r.visible_positions()),
                ),
                f,
                protocol=5,
            )
            if t % 100 == 0:
                print(folder.name, t, len(actors), flush=True)
    (folder / "physics.json").write_text(
        json.dumps(dict(leg_pairs=leg_pairs, **w.torsos.stats))
    )
    (folder / "partial").rename(folder / "frames.pkl")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with ProcessPoolExecutor(15) as pool:
        jobs = [
            pool.submit(collect, (root, g, s))
            for s in (
                85104,
                85110,
                85108,
                85101,
                85109,
                85105,
                85102,
                85103,
                85106,
                85107,
            )
            for g in "ABC"
        ]
        from concurrent.futures import as_completed

        for task in as_completed(jobs):
            task.result()
