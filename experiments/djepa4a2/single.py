"""Matched wall times for one nonzero view per benchmark frame."""

import csv
import pickle
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from experiments.djepa4a1.bench import geometry
from spider_sim.retina_grids import render_grid


def main(root):
    g = geometry()
    with (root / "single.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["frame", "actor", "python_ms", "native_ms", "speedup"])
        for path in sorted(root.glob("frame-*.pkl")):
            actors, frame = pickle.loads(path.read_bytes())
            refs = pickle.loads(path.with_suffix(".ref").read_bytes())
            i = next(
                i
                for i, (_, r) in enumerate(refs)
                if any(any(row) for row in r["forward"]["depth"])
            )
            elapsed = []
            for native in [False, True]:
                times = []
                for _ in range(4):
                    start = perf_counter()
                    view = render_grid(g, frame, actors[i], 2, native=native)
                    times.append((perf_counter() - start) * 1000)
                    assert view == refs[i][1]
                elapsed.append(median(times[1:]))
            writer.writerow(
                [
                    path.stem,
                    actors[i],
                    *map(lambda n: round(n, 3), elapsed),
                    round(elapsed[0] / elapsed[1], 1),
                ]
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
