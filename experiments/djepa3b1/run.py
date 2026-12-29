"""Sample first, choose on 20 paired draws and evaluate on five untouched pairs."""

import argparse
import hashlib
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from experiments.djepa3b.run import branch, offer

HERE = Path(__file__).resolve().parent
SEEDS = range(63101, 63121)
OBJECTIVES = ("individual", "colony")
FIXED = ("original", "alternative", "longer", "bite")
RULES = (*FIXED, "placebo", "oracle")


def anchor(seed, g):
    i = seed - SEEDS.start
    return (25 + 9 * i, 340 + 11 * i, 680 + 14 * i)[(i + "ABC".index(g)) % 3]


def length(cmd, speed):
    return min(speed, cmd["distance_ft"]) if cmd["action"] == "move" else 0.0


def fixed(c):
    a, b = c["original"], c["alternative"]
    return dict(
        original=0,
        alternative=1,
        longer=int(length(b, c["speed"]) > length(a, c["speed"])),
        bite=int(b["action"] == "attack" and a["action"] != "attack"),
    )


def choose(c, pairs):
    assert len(pairs) == 20
    rng = random.Random(3100000 + 10 * c["seed"] + "ABC".index(c["group"]))
    signs = [-1 if rng.random() < 0.5 else 1 for _ in pairs]
    ans = {}
    for key in OBJECTIVES:
        ds = [p[1][key] - p[0][key] for p in pairs]
        ans[key] = dict(
            **fixed(c),
            oracle=int(mean(ds) > 1e-9),
            placebo=int(mean(s * d for s, d in zip(signs, ds, strict=True)) > 1e-9),
        )
    return ans


def capture_hunt(r, saved):
    from experiments.djepa3a0.state import freeze

    w = r.world

    def before(*args):
        cid, obs, cmd, young, _, _ = args
        t = r.round + 1
        if (
            saved.get("turn") == t
            or cid not in w.spiders
            or r.policies[cid].goal != "hunt"
        ):
            return
        if not 0.1 <= obs["self"]["hunger"] <= 0.9 or any(
            x["range_ft"] <= 6 for x in obs.get("food_in_view", [])
        ):
            return
        track = r.policies[cid].hunter.task.track
        alt = offer(obs, cmd, track)
        if alt is None:
            return
        prey = next((k for k, v in w.tokens[cid].items() if v == track), None)
        if not prey or not prey.startswith(("cave_rat_", "cave_cricket_")):
            return
        contact = next(
            x
            for x in obs["contacts"]
            if x["track"] == track and x["modality"] == "vision"
        )
        dist = math.hypot(*contact["relative_position_ft"][:2])
        if not 2 <= dist <= 20:
            return
        ids = sorted(w.active & set(w.spiders))
        saved.update(
            turn=t,
            actor=cid,
            prey=prey,
            distance=dist,
            speed=obs["self"]["speed_ft"],
            hunger=obs["self"]["hunger"],
            original=dict(cmd),
            alternative=alt,
            ids=ids,
            young=sorted(set(ids) & set(w.juveniles)),
            blob=freeze(r, args),
        )

    return before


def sample(folder, seed, g, target=None):
    from experiments.djepa3a.run import allow_deferred
    from experiments.djepa3a0.state import start, step

    r = start(folder / "live", g, seed)
    w = r.world
    w.allow_prey_overlap = True
    allow_deferred(r)
    if target is None:
        target = anchor(seed, g)
    saved = {}

    before = capture_hunt(r, saved)

    while r.round < 990:
        t = r.round + 1
        search = t >= 10 and (
            t >= target or (saved.get("turn", 0) - 1) // 50 != (t - 1) // 50
        )
        rows = step(r, before if search else None)
        if saved.get("turn") == t:
            replay, copy = branch(saved["blob"], None, None)
            assert rows == copy and replay.world.positions == w.positions
            if t >= target:
                break
        if t % 50 == 0:
            (folder / "progress").write_text(str(t))
        if not w.active.intersection(w.spiders) and not any(
            not sac["hatched"] for sac in w.egg_sacs.values()
        ):
            break
    c = dict(seed=seed, group=g, anchor=target, turn=None)
    if saved:
        (folder / "decision.bin").write_bytes(saved.pop("blob"))
        c.update(saved)
    return c


def simulate(blob, c, draw, action, *, terminal=False):
    from experiments.djepa3a0.state import step

    r, rows = branch(blob, draw, c["alternative"] if action else None)
    w = r.world
    ids = c["ids"]
    food = dict.fromkeys(ids, 0.0)
    hungry = dict.fromkeys(ids, 0.0)
    young = set(c["young"])
    actor = c["actor"]
    for i in range(10):
        if not i:
            rows = rows[next(j for j, x in enumerate(rows) if x["actor"] == actor) :]
        else:
            rows = step(r)
        for x in rows:
            k = x["actor"]
            if k in food:
                food[k] += x["result"].get("consumed", 0.0)
        for k in ids:
            hungry[k] += w.hunger[k] if k in w.active else 1.0
    values = {
        k: 0.5 * (food[k] * (4 if k in young else 1) + 1 - hungry[k] / 10) for k in ids
    }
    return dict(
        individual=values[actor],
        colony=mean(values.values()),
        food=food[actor],
        hunger=hungry[actor] / 10,
        alive=int(actor in w.active),
        mean_food=mean(food.values()),
        mean_hunger=mean(hungry.values()) / 10,
        survival=mean(int(k in w.active) for k in ids),
        **({"end": w.hunger[actor] if actor in w.active else 1.0} if terminal else {}),
    )


def job(root, s, g):
    folder = root / f"{g}-{s}"
    folder.mkdir(exist_ok=True)
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import torch

    torch.set_num_threads(1)
    meta = folder / "case.json"
    if meta.exists():
        c = json.loads(meta.read_text())
    else:
        c = sample(folder, s, g)
        meta.write_text(json.dumps(c))
    if not c["turn"]:
        return folder.name, None
    blob = (folder / "decision.bin").read_bytes()
    pairs = []
    for d in range(25):
        path = folder / f"draw{d}.json"
        if d == 20:
            (folder / "choices.json").write_text(json.dumps(choose(c, pairs)))
        if path.exists():
            p = json.loads(path.read_text())
        else:
            p = [simulate(blob, c, d, a) for a in (0, 1)]
            path.write_text(json.dumps(p))
        pairs.append(p)
    return folder.name, c["turn"]


def protocol():
    digest = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    if digest != (HERE / "PROTOCOL.sha256").read_text().split()[0]:
        raise ValueError("Protocol changed")
    return digest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "runs")
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    check = root / "protocol.sha256"
    if check.exists() and check.read_text() != protocol():
        raise ValueError("Incompatible runs")
    check.write_text(protocol())
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(job, root, s, g)
            for s, g in sorted(
                ((s, g) for s in SEEDS for g in "ABC"), key=lambda p: -anchor(*p)
            )
        ]
        for f in as_completed(jobs):
            print(f.result(), flush=True)
