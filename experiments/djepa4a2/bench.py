"""Exact comparisons and randomized native timing sweeps on trusted local fixtures."""

from array import array
import csv
import os
import pickle
import random
import sys
from pathlib import Path
from time import perf_counter
from statistics import median
from experiments.djepa4a1.bench import geometry
from spider_sim.retina_batch import render_batch


def flatten(refs, name):
    return (
        v
        for ref in refs
        for side in ("forward", "rear")
        for row in ref[side][name]
        for v in row
    )


def benchmark(path):
    g = geometry()
    actors, frame = pickle.loads(path.read_bytes())
    timings, refs = zip(*pickle.loads(path.with_suffix(".ref").read_bytes()))
    assert len(actors) == len(refs)
    depth = array("d", flatten(refs, "depth")).tobytes()
    silk = bytes(flatten(refs, "silk"))
    gravity = tuple(v["gravity"] for v in refs)
    zero = sum(
        not any(d for s in ("forward", "rear") for row in r[s]["depth"] for d in row)
        for r in refs
    )
    n = min(len(actors), os.cpu_count() or 1)
    counts = sorted({min(n, w) for w in [1, 2, 4, 8, 12, 16, 20, 24, n]})
    samples = {(w, packed): [] for w in counts for packed in (True, False)}
    rng = random.Random(85104)
    for trial in range(6):
        order = list(samples)
        rng.shuffle(order)
        for w, packed in order:
            start = perf_counter()
            out = render_batch(g, frame, actors, workers=w, packed=packed)
            elapsed = 1000 * (perf_counter() - start)
            if trial:
                samples[w, packed].append(elapsed)
            else:
                if packed:
                    assert (
                        bytes(out.depth) == depth
                        and bytes(out.silk) == silk
                        and out.gravity == gravity
                    ), (path, w)
                else:
                    assert tuple(out) == refs, (path, w)
            del out
    for w in counts:
        yield dict(
            frame=path.stem,
            actors=len(actors),
            zero=zero,
            workers=w,
            scalar_cpu_ms=round(sum(timings) * 1000, 3),
            view_ms=round(median(samples[w, False]), 3),
            packed_ms=round(median(samples[w, True]), 3),
        )


def main(root):
    with (root / "timings.csv").open("w") as f:
        writer = None
        for path in sorted(root.glob("frame-*.pkl")):
            for row in benchmark(path):
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                print(*row.values(), flush=True)
            f.flush()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
