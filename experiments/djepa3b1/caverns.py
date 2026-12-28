"""Only after the hunt gate passes, continue the matched forks to turn 1000."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .run import HERE, SEEDS, branch, protocol


def play(folder, action):
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a.run import finish
    from experiments.djepa3a0.state import step, torch

    torch.set_num_threads(1)
    c = json.loads((folder / "case.json").read_text())
    r, rows = branch(
        (folder / "decision.bin").read_bytes(),
        None,
        c["alternative"] if action else None,
    )
    assert r.round == c["turn"] and r.world.allow_prey_overlap
    while r.round < 1000:
        step(r)
        if r.round % 100 == 0:
            (folder / f"turn{action}").write_text(str(r.round))
    m = finish(r, None, None)
    m.pop("focal")
    assert m["eligible"] == r.world.treatment.metrics()["age0_alive"]
    assert 0 <= m["alive"] <= m["eligible"] <= m["born"]
    (folder / f"live{action}.json").write_text(json.dumps(m))
    return folder.name, action


def passed(results):
    gate = json.loads((results / "gate.json").read_text())
    assert gate["protocol"] == protocol()
    return {k: v["best"] for k, v in gate["results"].items() if v["passed"]}


def jobs(root, results):
    advance = passed(results)
    if not advance:
        raise ValueError("No oracle passed")
    assert (root / "protocol.sha256").read_text() == protocol()
    work = []
    for seed in SEEDS:
        for group in "ABC":
            folder = root / f"{group}-{seed}"
            c = json.loads((folder / "case.json").read_text())
            if not c["turn"]:
                continue
            picks = json.loads((folder / "choices.json").read_text())
            actions = {0}
            for obj, control in advance.items():
                actions.update(
                    [picks[obj][rule] for rule in ("oracle", control, "longer")]
                )
            for a in sorted(actions):
                if not (folder / f"live{a}.json").exists():
                    work.append(((1000 - c["turn"]) * (50 + len(c["ids"])), folder, a))
    return sorted(work, reverse=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "runs")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = [
            pool.submit(play, folder, a)
            for _, folder, a in jobs(args.root.resolve(), args.results)
        ]
        for f in as_completed(tasks):
            print(f.result(), flush=True)
