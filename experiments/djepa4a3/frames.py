"""Record post-turn poses for all spiders under unchanged 3A.1 behavior."""

from concurrent.futures import ProcessPoolExecutor
import os
import pickle
from pathlib import Path
import sys


def collect(job):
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
    with (folder / "partial").open("wb") as f:
        for t in range(1, 401):
            step(r)
            actors = sorted(set(w.spiders) & w.active)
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
    (folder / "partial").rename(folder / "frames.pkl")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with ProcessPoolExecutor(15) as pool:
        list(
            pool.map(
                collect,
                [
                    (root, g, s)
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
                ],
            )
        )
