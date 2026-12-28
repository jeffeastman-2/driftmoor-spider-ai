"""Collect randomized action outcomes on independent seeds, then fit a ridge advantage model."""

import json
import os
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiments.djepa2a.run import trial
from experiments.djepa2g1.factories import instrument
from .policy import Explore, FEATURES, HERE


def job(args):
    g, s, out = args

    def factory(group, seed):
        nonlocal agent
        agent = Explore(group, seed)
        return agent

    agent = None
    with instrument(g, out, s):
        trial(g, s, 340, out, factory, 100)
    (out / f"{g}-{s}/samples.json").write_text(json.dumps(agent.samples))
    return g, s, len(agent.samples)


def fit(out):
    import numpy as np

    train = []
    valid = []
    for i in range(24):
        s = 40601 + i
        rows = json.loads((out / f"{'ABC'[i % 3]}-{s}/samples.json").read_text())
        (train if i < 18 else valid).extend(rows)
    x = np.array([r[0] for r in train])
    a = np.array([r[1] for r in train])
    y = np.array([r[2] for r in train])
    # Randomized +/- half treatment indicator. Interaction coefficients estimate the action difference.
    z = np.column_stack([x, x * (a[:, None] - 0.5)])
    w = np.linalg.solve(z.T @ z + 8 * np.eye(z.shape[1]), z.T @ y)[len(FEATURES) :]
    stats = {}
    for name, data in [("train", train), ("validation", valid)]:
        vote = [float(np.dot(r[0], w)) > 0 for r in data]
        stats[name] = dict(
            n=len(data), positive=sum(vote), explore=sum(r[1] for r in data)
        )
        for value in (0, 1):
            for action in (0, 1):
                sample = [
                    r[2:] for v, r in zip(vote, data) if v == value and r[1] == action
                ]
                stats[name][f"vote{value}_action{action}"] = (
                    [len(sample), *np.mean(sample, axis=0).tolist()] if sample else [0]
                )
    model = dict(
        features=FEATURES,
        weights=w.tolist(),
        training_seeds=list(range(40601, 40619)),
        validation_seeds=list(range(40619, 40625)),
        diagnostics=stats,
    )
    (out / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", type=Path, default=HERE / "runs-train")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    os.environ["DRIFTMOOR_WORLD_DB"] = str(out / "world.sqlite3")
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(
            job, [("ABC"[i % 3], 40601 + i, out) for i in range(24)]
        ):
            print(result, flush=True)
    fit(out)
