"""Render each actual view. Remove only containing boxes to verify causation."""

from concurrent.futures import ProcessPoolExecutor
import csv
import pickle
from pathlib import Path
import sys
from time import sleep
from .inspect_frames import geometry, containers, origin, render_batch

ZERO = bytes(4500 * 8)


def check(folder):
    g = geometry()
    with (
        (folder / "frames.pkl").open("rb") as f,
        (folder / "zeros.csv").open("w") as out,
    ):
        writer = csv.writer(out)
        writer.writerow(["turn", "actor", "overlap", "recovered"])
        for t in range(1, 401):
            turn, actors, _, _, frame = pickle.load(f)
            poses, webs = frame
            raw = bytes(render_batch(g, frame, actors, workers=1, packed=True).depth)
            for i, key in enumerate(actors):
                if raw[36000 * i : 36000 * (i + 1)] != ZERO:
                    continue
                hits, _ = containers(poses, key, origin(poses[key]))
                recovered = False
                if hits:
                    # If a single real ray is clear, removal is sufficient.
                    from .witness import positive_ray

                    opened = {k: v for k, v in poses.items() if k not in hits}
                    if positive_ray(g, opened, key):
                        recovered = True
                    else:
                        recovered = (
                            bytes(
                                render_batch(
                                    g, (opened, webs), [key], workers=1, packed=True
                                ).depth
                            )
                            != ZERO
                        )
                writer.writerow([turn, key, int(bool(hits)), int(recovered)])
    print(folder.name, flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with ProcessPoolExecutor(12) as pool:
        tasks = {}
        for _ in range(360):
            for p in root.glob("*/frames.pkl"):
                if p not in tasks:
                    tasks[p] = pool.submit(check, p.parent)
            if len(tasks) == 30:
                break
            sleep(2)
        for job in tasks.values():
            job.result()
        assert len(tasks) == 30
