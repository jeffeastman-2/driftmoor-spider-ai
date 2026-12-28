"""One hunting intervention per cavern under the frozen 3B protocol."""

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from experiments.djepa3a.run import DRAWS, SEEDS, allow_deferred, finish

HERE = Path(__file__).resolve().parent


def offer(obs, cmd, track):
    if obs.get("incoming_damage") or cmd["action"] not in ("attack", "wait", "move"):
        return None
    target = next(
        (
            c
            for c in obs["contacts"]
            if c["track"] == track
            and c["modality"] == "vision"
            and not c.get("conspecific")
        ),
        None,
    )
    if target is None:
        return None
    x, y = target["relative_position_ft"][:2]
    distance = math.hypot(x, y)
    if cmd["action"] != "attack" and distance <= 5:
        return dict(action="attack", target=track)
    heading = math.degrees(math.atan2(y, x))
    limit = obs["self"]["speed_ft"]
    length = min(10.0, limit, max(1.0, distance - 3.0))
    if (
        cmd["action"] == "move"
        and abs((cmd["heading_deg"] - heading + 180) % 360 - 180) <= 5
        and abs(min(limit, cmd["distance_ft"]) - length) <= 0.5
    ):
        return None
    return dict(
        action="move",
        heading_deg=heading,
        distance_ft=length,
        keep_facing=True,
        face_track=track,
    )


def utility(readings):
    end = readings[100]
    return (
        100 * end["alive"]
        + sum(
            weight * (1 - readings[t]["hunger"])
            for t, weight in [(10, 2), (25, 3), (100, 5)]
        )
        + 5 * end["hp"]
    )


def choose(pairs, key):
    return mean(p["alternative"][key] - p["original"][key] for p in pairs) > 1e-9


def branch(blob, draw, alt):
    from experiments.djepa3a0.state import resample, restore, resume_action

    r, d = restore(blob)
    cid, obs, cmd, young, remaining, records = d
    if draw is not None:
        resample(r, draw, cid)
    if alt is not None:
        cmd = dict(alt)
        policy = r.policies[cid]
        policy.hunter.task.previous = cmd
        policy.hunter.locomotion.last_move = cmd if cmd["action"] == "move" else None
        policy.last_plan["executed_command"] = dict(cmd)
    rows = resume_action(
        r.world, r.policies, r.round, cid, obs, cmd, young, remaining, records
    )
    r.round += 1
    return r, rows


def rollout(blob, draw, alt, actor, ids):
    from experiments.djepa3a0.state import step

    r, rows = branch(blob, draw, alt)
    w = r.world
    food = dict.fromkeys(ids, 0.0)
    kills = dict.fromkeys(ids, 0)
    readings = {cid: {} for cid in ids}
    for t in range(1, 101):
        if t == 1:
            rows = rows[next(i for i, x in enumerate(rows) if x["actor"] == actor) :]
        else:
            rows = step(r)
        for row in rows:
            cid = row["actor"]
            if cid in food:
                result = row["result"]
                food[cid] += result.get("consumed", 0.0)
                kills[cid] += int(
                    bool(result.get("target_defeated"))
                    and row["command"]["action"] == "attack"
                )
        if t in (10, 25, 100):
            for cid in ids:
                alive = cid in w.active
                readings[cid][t] = dict(
                    alive=alive,
                    food=food[cid],
                    kills=kills[cid],
                    hunger=w.hunger[cid] if alive else 1.0,
                    hp=w.config.characters[cid].character.current_hp / w.max_hp[cid]
                    if alive
                    else 0.0,
                )
    return r, dict(
        B1=utility(readings[actor]),
        B2=mean(utility(v) for v in readings.values()),
        readings=readings,
    )


def plan(folder, group, seed):
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import freeze, start, step

    r = start(folder / "live", group, seed)
    w = r.world
    allow_deferred(r)
    w.allow_prey_overlap = True
    case = dict(group=group, seed=seed, actor=None, turn=None, pairs=[])
    saved = []

    def before(*args):
        cid, obs, cmd, young, _, _ = args
        if saved or cid not in w.spiders:
            return
        policy = r.policies[cid]
        if policy.goal != "hunt":
            return
        track = policy.hunter.task.track
        alt = offer(obs, cmd, track)
        if alt is None:
            return
        saved.append(freeze(r, args))
        case.update(
            actor=cid,
            turn=r.round + 1,
            juvenile=bool(young),
            ids=sorted(w.active & set(w.spiders)),
            original=dict(cmd),
            alternative=alt,
            track=track,
        )

    while r.round < 300 and not saved:
        rows = step(r, before)
    if saved:
        blob = saved[0]
        replay, copy = branch(blob, None, None)
        assert rows == copy and replay.world.positions == w.positions
        (folder / "decision.bin").write_bytes(blob)
        for draw in DRAWS:
            case["pairs"].append(
                {
                    action: rollout(blob, draw, alt, case["actor"], case["ids"])[1]
                    for action, alt in (
                        ("original", None),
                        ("alternative", case["alternative"]),
                    )
                }
            )
        case["choices"] = {key: choose(case["pairs"], key) for key in ("B1", "B2")}
    else:
        case["choices"] = dict(B1=False, B2=False)
        (folder / "decision.bin").write_bytes(freeze(r))
    (folder / "plan.json").write_text(json.dumps(case))
    return any(case["choices"].values())


def live(folder, change):
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import restore, torch

    torch.set_num_threads(1)
    c = json.loads((folder / "plan.json").read_text())
    blob = (folder / "decision.bin").read_bytes()
    if c["actor"]:
        r, actual = rollout(
            blob, None, c["alternative"] if change else None, c["actor"], c["ids"]
        )
    else:
        r, _ = restore(blob)
        actual = None
    counts = finish(r, None, None)
    counts.pop("focal")
    if not change:
        old = json.loads((HERE.parent / "djepa3a1/results/audit.json").read_text())[
            "cases"
        ]
        ref = next(
            x for x in old if (x["group"], x["seed"]) == (c["group"], c["seed"])
        )["arms"]["A"]
        assert all(ref[k] == v for k, v in counts.items()), (folder, ref, counts)
    (folder / ("alternative.json" if change else "original.json")).write_text(
        json.dumps(dict(counts=counts, actual=actual))
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "runs")
    p.add_argument("--workers", type=int, default=15)
    args = p.parse_args()
    root = args.out.resolve()
    digest = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    if digest != (HERE / "PROTOCOL.sha256").read_text().split()[0]:
        raise ValueError("Protocol changed")
    root.mkdir(parents=True)
    (root / "protocol.sha256").write_text(digest)
    with ProcessPoolExecutor(args.workers) as pool:
        plans = {}
        jobs = {}
        for s in SEEDS:
            for g in "ABC":
                folder = root / f"{g}-{s}"
                folder.mkdir()
                plans[pool.submit(plan, folder, g, s)] = folder
        for f in as_completed(plans):
            folder = plans[f]
            changed = f.result()
            print(folder.name, "planned", changed, flush=True)
            for move in range(1 + changed):
                jobs[pool.submit(live, folder, bool(move))] = (folder.name, move)
        for f in as_completed(jobs):
            f.result()
            print(jobs[f], "finished", flush=True)


if __name__ == "__main__":
    main()
