"""Control: render 4A.3 archived trajectories with only the new visual geometry."""

import sys
import pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiments.djepa4a3.verify import check
from spider_sim.torso import radius, visual_pose


def control(job):
    path, root = job
    folder = root / path.parent.name
    folder.mkdir()
    with path.open("rb") as source, (folder / "frames.pkl").open("wb") as out:
        for _ in range(400):
            t, actors, young, active, (poses, webs) = pickle.load(source)
            converted = {
                k: visual_pose(p, radius(p.body))
                if k.startswith("freight_spider")
                else p
                for k, p in poses.items()
            }
            pickle.dump((t, actors, young, active, (converted, webs)), out, protocol=5)
    check(folder)


if __name__ == "__main__":
    old, root = map(Path, sys.argv[1:])
    root.mkdir()
    paths = sorted(old.glob("*/frames.pkl"))
    assert len(paths) == 30
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(control, [(p, root) for p in paths]))
