"""One paired dispersal intervention per cavern, under the frozen 3A protocol."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SEEDS = range(53001, 53006)
DRAWS = range(3)


def score(readings):
    return 100 * readings[100]["alive"] + sum(
        k * (1 - readings[t]["hunger"]) for k, t in ((2, 10), (3, 25), (5, 100))
    )


def decisions(pairs):
    return {
        arm: mean(p["depart"][arm] - p["stay"][arm] for p in pairs) > 1e-9
        for arm in ("B1", "B2")
    }


def forecast(blob, actor, ids, draw, action):
    from experiments.djepa3a0.state import fork, step

    r, rows = fork(blob, draw=draw, alternative=action)
    w = r.world
    food = dict.fromkeys(ids, 0.0)
    reads = {k: {} for k in ids}
    for t in range(1, 101):
        if t == 1:
            rows = rows[next(i for i, x in enumerate(rows) if x["actor"] == actor) :]
        else:
            rows = step(r)
        for row in rows:
            cid = row["actor"]
            if cid in food:
                food[cid] += row["result"].get("consumed", 0.0)
        if t in (10, 25, 100):
            for k in ids:
                alive = k in w.active
                reads[k][t] = dict(
                    alive=alive, hunger=w.hunger[k] if alive else 1.0, food=food[k]
                )
    return dict(
        B1=score(reads[actor]),
        B2=mean(score(v) for v in reads.values()),
        readings=reads,
    )


def finish(r, actor, hatch):
    from experiments.djepa3a0.state import step

    w = r.world
    focal = None
    while r.round < 1000:
        step(r)
        if actor and r.round == hatch + 200:
            focal = actor in w.active
    m = w.treatment.metrics()
    eligible = sum(b <= 4800 for b in w.treatment.births.values())
    assert m["age0_alive"] == eligible and m["reproductive_selected"] == 0
    extra = {}
    if getattr(w, "allow_prey_overlap", False):
        extra = dict(
            rats=sum(k.startswith("cave_rat_") for k in w.replaced_prey),
            crickets=sum(k.startswith("cave_cricket_") for k in w.replaced_prey),
            juvenile_survivors_100=m["age100_alive"],
        )
    return dict(
        **extra,
        eligible=eligible,
        alive=m["age200_alive"],
        focal=focal,
        adults=len((w.active & set(w.spiders)) - set(w.juveniles)),
        born=len(w.treatment.births),
        deferred=getattr(w.sources, "delays", []),
    )


def allow_deferred(r):
    if r.world.sources:
        from .sources import Deferred

        r.world.sources.__class__ = Deferred


def trial(root, group, seed, allow_prey_overlap=False):
    from experiments.djepa2g4.policy import offer, scene
    from experiments.djepa3a0.state import (
        first_hatch,
        fork,
        freeze,
        restore,
        start,
        step,
    )

    folder = root / f"{group}-{seed}"
    folder.mkdir()
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    r = start(folder / "live", group, seed)
    allow_deferred(r)
    if allow_prey_overlap:
        r.world.allow_prey_overlap = True
    path = folder / "hatch.bin"
    hatch = first_hatch(r, path)
    saved = {}
    case = dict(group=group, seed=seed, hatch=hatch, actor=None, turn=None, pairs=[])
    if hatch:
        r, _ = restore(path.read_bytes())
        brood = set(
            next(
                e["children"]
                for e in r.world.lifecycle_events
                if e["event"] == "egg_sac_hatched"
            )
        )

        def before(*args):
            cid, obs, cmd, young, _, _ = args
            if saved or not young or cid not in brood:
                return
            tokens = {
                v for k, v in r.world.tokens[cid].items() if k in brood and k != cid
            }
            option = offer(obs, scene(obs, tokens), cmd)
            if option:
                saved.update(
                    blob=freeze(r, args),
                    ids=sorted(set(r.world.juveniles) & r.world.active),
                )
                case.update(
                    actor=cid, turn=r.round + 1, stay=dict(cmd), depart=option[1]
                )

        while r.round < min(hatch + 39, 900) and not saved:
            records = step(r, before if r.round + 1 >= hatch + 10 else None)
    actor = case["actor"]
    if actor:
        blob = saved["blob"]
        replay, rows = fork(blob, draw=None)
        assert rows == records and replay.world.positions == r.world.positions
        for draw in DRAWS:
            case["pairs"].append(
                {
                    k: forecast(blob, actor, saved["ids"], draw, action)
                    for k, action in (("stay", None), ("depart", case["depart"]))
                }
            )
        choices = decisions(case["pairs"])
    else:
        choices = dict(B1=False, B2=False)
    case["choices"] = choices
    (folder / "decision.json").write_text(json.dumps(case))
    print(group, seed, "decision complete", flush=True)
    baseline = finish(r, actor, hatch)
    if allow_prey_overlap:
        (folder / "baseline.json").write_text(json.dumps(baseline))
    if any(choices.values()):
        changed, _ = fork(blob, draw=None, alternative=case["depart"])
        outcome = finish(changed, actor, hatch)
    case["arms"] = {
        "A": baseline,
        **{arm: outcome if move else baseline for arm, move in choices.items()},
    }
    (folder / "result.json").write_text(json.dumps(case, indent=2))
    return group, seed


def main(*, output=HERE / "runs", allow_prey_overlap=False):
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=output)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    root = args.out.resolve()
    digest = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    if digest != (HERE / "PROTOCOL.sha256").read_text().split()[0]:
        raise ValueError("Protocol changed")
    root.mkdir(parents=True)
    (root / "protocol.sha256").write_text(digest)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(trial, root, g, s, allow_prey_overlap)
            for s in SEEDS
            for g in "ABC"
        ]
        for f in as_completed(jobs):
            print("done", f.result(), flush=True)


if __name__ == "__main__":
    main()
