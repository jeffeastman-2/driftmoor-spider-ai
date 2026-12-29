"""Process CPU cost on full, matched, unpruned frames. Trusted local inputs only."""

import csv
import sys
import pickle
import random
from pathlib import Path
from time import process_time
from concurrent.futures import ProcessPoolExecutor
from spider_sim.retina_grids import render_grid
from spider_sim.runtime import game_root
from models.geometry_loader import load_geometry


def geometry():
    return load_geometry(
        game_root()
        / "scenario/places/obelisk_reach/echoing_caverns/level-2/GEOMETRY.md"
    )


def benchmark(path):
    layout, seed = path.parent.name.split("-")
    g = geometry()
    with path.open("rb") as stream:
        frames = pickle.load(stream)
    turn, actors, _, frame = frames[(int(seed) - 85101) * 7 + 3]
    actor = actors[0]
    order = [
        ("original", 0, False),
        ("ray4", 4, False),
        ("ray2", 2, False),
        ("ray1", 1, False),
        ("area4", 4, True),
        ("area2", 2, True),
    ]
    random.Random(path.parent.name).shuffle(order)
    render_grid(g, frame, actor, 0)
    row = dict(
        layout=layout,
        seed=seed,
        turn=turn,
        actor=actor,
        bodies=len(frame[0]),
        webs=len(frame[1]),
    )
    for label, step, area in order:
        start = process_time()
        render_grid(g, frame, actor, step, area=area, native=False)
        row[label] = round((process_time() - start) * 1000, 3)
    return row


def run(root, worker, filename):
    paths = sorted(root.glob("*/poses.pkl"))
    assert len(paths) == 30, len(paths)
    with ProcessPoolExecutor(10) as pool, (root / filename).open("w") as out:
        writer = None
        for result in pool.map(worker, paths):
            for row in result if isinstance(result, list) else [result]:
                if writer is None:
                    writer = csv.DictWriter(
                        out, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
            out.flush()


if __name__ == "__main__":
    run(Path(sys.argv[1]), benchmark, "cost.csv")
