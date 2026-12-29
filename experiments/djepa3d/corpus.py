"""Construct training and evaluation partitions from private decision snapshots."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from experiments.djepa3b1.run import anchor, capture_hunt, sample, simulate

HERE = Path(__file__).resolve().parent
TRAIN = range(73101, 73121)
TEST = range(74101, 74121)


def protocol():
    h = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    if h != (HERE / "PROTOCOL.sha256").read_text().split()[0]:
        raise ValueError("Protocol changed")
    return h


def save(p, d):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, separators=(",", ":")))
    tmp.replace(p)


def collect_train(folder, s, g):
    from experiments.djepa3a.run import allow_deferred
    from experiments.djepa3a0.state import start, step
    from experiments.djepa3b.run import branch

    r = start(folder / "live", g, s)
    allow_deferred(r)
    r.world.allow_prey_overlap = True
    while r.round < 9:
        step(r)
    for i in range(8):
        saved = {}
        before = capture_hunt(r, saved)
        for _ in range(40):
            rows = step(r, None if saved else before)
            if saved.get("turn") == r.round:
                blob = saved.pop("blob")
                replay, copy = branch(blob, None, None)
                assert rows == copy and replay.world.positions == r.world.positions
                (folder / f"{i}.bin").write_bytes(blob)
                save(folder / f"{i}.json", dict(seed=s, group=g, **saved))
    (folder / "sampled").touch()


def job(root, s, g):
    from_test = s in TEST
    folder = root / f"{g}-{s}"
    folder.mkdir(exist_ok=True)
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import torch

    torch.set_num_threads(1)
    if not (folder / "sampled").exists():
        if from_test:
            c = sample(folder, s, g, target=anchor(s - 11000, g))
            save(folder / "decision.json", c)
            (folder / "sampled").touch()
        else:
            collect_train(folder, s, g)
    n = 0
    for name in ["decision"] if from_test else list(map(str, range(8))):
        path = folder / f"{name}.json"
        if not path.exists():
            continue
        c = json.loads(path.read_text())
        if not c["turn"]:
            continue
        blob = (folder / f"{name}.bin").read_bytes()
        n += 1
        for draw in range(25 if from_test else 4):
            p = folder / f"{name}-{draw}.json"
            if not p.exists():
                save(p, [simulate(blob, c, draw, a, terminal=True) for a in (0, 1)])
    (folder / "done").touch()
    return folder.name, n


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "runs")
    p.add_argument("--workers", type=int, default=25)
    p.add_argument("--split", choices=["train", "test", "both"], default="both")
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    check = root / "protocol.sha256"
    if check.exists() and check.read_text() != protocol():
        raise ValueError("Different protocol")
    check.write_text(protocol())
    train = [(s, g) for s in TRAIN for g in "ABC"]
    test = sorted(
        ((s, g) for s in TEST for g in "ABC"), key=lambda t: -anchor(t[0] - 11000, t[1])
    )
    work = {"test": test, "train": train, "both": test[:12] + train + test[12:]}[
        args.split
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(job, root, s, g)
            for s, g in work
            if not (root / f"{g}-{s}/done").exists()
        ]
        for f in as_completed(jobs):
            print(f.result(), flush=True)
