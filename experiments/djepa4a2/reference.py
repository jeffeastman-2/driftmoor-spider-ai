"""Build independent scalar references on trusted frames and profile one view."""

import cProfile
import pickle
import sys
from pathlib import Path
from time import process_time
from concurrent.futures import ProcessPoolExecutor
from experiments.djepa4a1.bench import geometry
from spider_sim.retina_grids import render_grid


def reference(job):
    path, index = job
    actors, frame = pickle.loads(path.read_bytes())
    g = geometry()
    start = process_time()
    result = render_grid(g, frame, actors[index], 2, native=False)
    return process_time() - start, result


def main(root):
    with ProcessPoolExecutor(12) as pool:
        for path in sorted(root.glob("frame-*.pkl")):
            target = path.with_suffix(".ref")
            if target.exists():
                continue
            actors, frame = pickle.loads(path.read_bytes())
            if len(actors) == 2:
                cProfile.runctx(
                    "reference((path,0))", globals(), locals(), str(root / "profile")
                )
            results = list(pool.map(reference, [(path, i) for i in range(len(actors))]))
            target.write_bytes(pickle.dumps(results))
            print(path.name, len(actors), sum(t for t, _ in results), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
