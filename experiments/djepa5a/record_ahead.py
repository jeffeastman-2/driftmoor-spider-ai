"""Record play for the world model: what the memory held, what was done, and what came of it.

python -m experiments.djepa5a.record_ahead OUT BRAIN.pt --caverns 3840 --first-seed N

The brain plays as usual, except that a quarter of its choices are drawn from what it finds likely, so
the record also shows what follows less usual ones. One small file per cavern, without the raw views.
"""

import argparse
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SPREAD = (-4, -2, 0, 2, 4)  # Columns kept around each direction, four degrees apiece.
_net = {}


def beside(ring, column):
    """What the eyes show around each direction. ring: [n, columns, size]; column: [n]."""
    n = ring.shape[1]
    return np.stack([ring[np.arange(len(ring)), (column + d) % n] for d in SPREAD], 1)


def cavern(job):
    import torch

    from .brain import Brain
    from .earn import play

    out, path, place, layout, seed, turns, warm, often, shade = job
    x = play((out, path, place, layout, seed, turns, warm, "normal", shade), often)
    shutil.rmtree(out / f"{place}-{layout}-{seed}")
    if path not in _net:
        saved = torch.load(path, weights_only=True)
        _net[path] = Brain(**saved["config"]).eval()
        _net[path].load_state_dict(saved["state"])
    net, fused = _net[path], []
    hook = net.fuse.register_forward_hook(lambda m, i, o: fused.append(o))
    ring = torch.from_numpy(x["ring"]).float()[None]
    with torch.no_grad():
        state = net.think(ring, torch.from_numpy(x["inner"])[None])[0]["state"][0].numpy()
    hook.remove()
    pick = x["pick"]
    np.savez(out / f"{place}-{layout}-{seed}.npz", state=state.astype(np.float16),
             fused=fused[0].numpy().astype(np.float16), pick=pick.astype(np.int16),
             travel=beside(x["ring"], pick[:, 2]), aim=beside(x["ring"], pick[:, 3]),
             reward=x["reward"].astype(np.float32), died=x["died"])
    return len(pick), x["food"], x["died"]


def main():
    from .record import WIDE

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("brain", type=Path)
    p.add_argument("--caverns", type=int, default=3840)
    p.add_argument("--turns", type=int, default=200)
    p.add_argument("--first-seed", type=int, required=True)
    p.add_argument("--warm", type=float, default=1.0)
    p.add_argument("--often", type=float, default=0.25)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    out, places = a.out.resolve(), WIDE["train"]
    out.mkdir(parents=True)
    jobs = [(out, a.brain.resolve(), places[i % len(places)], "ABC"[(i + i // len(places)) % 3], a.first_seed + i,
             a.turns, a.warm, a.often, i % 2 == 0) for i in range(a.caverns)]
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = np.array(list(pool.map(cavern, jobs)), float)
    print(dict(caverns=len(rows), turns=int(rows[:, 0].sum()), food=round(rows[:, 1].mean(), 3),
               alive=round(1 - rows[:, 2].mean(), 3), seconds=round(time.time() - start)), flush=True)


if __name__ == "__main__":
    main()
