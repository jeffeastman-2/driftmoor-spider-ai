"""Offline paired optical interventions. Only load trusted locally collected frames."""

import csv
import pickle
import random
import sys
import math
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments.djepa4a1.bench import geometry
from spider_sim.retina import add, subtract
from spider_sim.retina_batch import render_batch

SPIDER = "freight_spider"


def origin(p):
    return add(p.anchor, p.orientation.rotate((0, 0, p.body.height / 2)))


def moved(p):
    return replace(
        p,
        anchor=add(
            p.anchor,
            p.orientation.rotate((p.body.depth * 0.35, 0, p.body.height * 0.25)),
        ),
    )


def reduced(p):
    return replace(
        p, body=replace(p.body, width=0.6 * p.body.width, depth=0.6 * p.body.depth)
    )


def containers(poses, actor, eye):
    hits = []
    narrow = []
    for key, p in poses.items():
        if key == actor:
            continue
        b = p.body
        if math.dist(p.anchor, eye) > b.depth + b.width + b.height:
            continue
        x, y, z = p.orientation.inverse(subtract(eye, p.anchor))
        if abs(x) <= b.depth / 2 and abs(y) <= b.width / 2 and 0 <= z <= b.height:
            hits.append(key)
            if not key.startswith(SPIDER) or (
                abs(x) <= 0.6 * b.depth / 2 and abs(y) <= 0.6 * b.width / 2
            ):
                narrow.append(key)
    return hits, narrow


def quality(g, frame, actor):
    depths = render_batch(g, frame, [actor], packed=True, workers=1).depth
    # 0 = fully blacked out, 1 = positive but cramped, 2 = >=10% beyond 1 ft.
    return int(max(depths) > 0) + int(sum(x > 1 for x in depths) >= 450)


def cause(k, active):
    if k.startswith(SPIDER):
        return "live_spider" if k in active else "inactive_spider"
    if k.startswith(("cave_rat", "cave_cricket")):
        return "prey" if k in active else "inactive_prey"
    return "other"


def analyze(folder):
    g = geometry()
    layout, seed = folder.name.split("-")
    rng = random.Random(int(seed))
    with (
        (folder / "frames.pkl").open("rb") as f,
        (folder / "audit.csv").open("w") as out,
        (folder / "sample.csv").open("w") as sample,
    ):
        writer = csv.writer(out)
        writer.writerow(
            "turn actor young population hits types narrow shifted both same_xy".split()
        )
        obs = csv.writer(sample)
        obs.writerow("turn actor hits original narrow shifted both ignore".split())
        for turn in range(1, 401):
            t, actors, young, active, frame = pickle.load(f)
            assert t == turn
            poses, webs = frame
            groups = [[], []]
            for actor in actors:
                p = poses[actor]
                hits, narrow = containers(poses, actor, origin(p))
                shifted, both = containers(poses, actor, origin(moved(p)))
                types = sorted(set(cause(k, active) for k in hits))
                same = any(p.anchor[:2] == poses[k].anchor[:2] for k in hits)
                writer.writerow(
                    [
                        t,
                        actor,
                        int(actor in young),
                        len(actors),
                        len(hits),
                        "+".join(types),
                        int(bool(narrow)),
                        int(bool(shifted)),
                        int(bool(both)),
                        int(same),
                    ]
                )
                groups[bool(hits)].append((actor, hits))
            if t % 10 == 0:
                slim = {
                    k: reduced(p) if k.startswith(SPIDER) else p
                    for k, p in poses.items()
                }
                for group in groups:
                    if not group:
                        continue
                    actor, hits = rng.choice(group)
                    q = moved(poses[actor])
                    variants = [
                        poses,
                        slim,
                        {**poses, actor: q},
                        {**slim, actor: q},
                        {k: v for k, v in poses.items() if k not in hits},
                    ]
                    results = [quality(g, (v, webs), actor) for v in variants]
                    if hits:
                        assert results[0] == 0
                    obs.writerow([t, actor, len(hits), *results])
    print(folder.name, flush=True)


if __name__ == "__main__":
    from time import sleep

    root = Path(sys.argv[1])
    with ProcessPoolExecutor(10) as pool:
        jobs = {}
        for _ in range(360):
            for p in root.glob("*/frames.pkl"):
                if p not in jobs:
                    jobs[p] = pool.submit(analyze, p.parent)
            if len(jobs) == 30:
                break
            sleep(2)
        for task in jobs.values():
            task.result()
        assert len(jobs) == 30
