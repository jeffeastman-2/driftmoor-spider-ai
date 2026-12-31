"""How much could looking ahead gain? A spider with a perfect world model.

python -m experiments.djepa5a.foresee OUT BRAIN.pt --turns-ahead 10 [--level g31] [--first-seed N]

Before each decision it lists a few choices its brain finds likely. The real simulator then plays each one
forward, several times with different dice, with the unchanged brain driving after the first choice. The spider
takes the choice with the best average result. No learned model can foresee better than this, so the gain
here is about the most that this kind of looking ahead can give.

With `--share` below 1 only some moments are tried this way, and --sure inf keeps the brain's own choice throughout.
That records choices side by side, from the same moment, for `learn_compare.py`.

Each imagined future runs in a forked copy of the process, so it cannot touch the real cavern.
"""

import argparse
import csv
import gc
import os
import random
import shutil
import struct
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .earn import DEATH, GAMMA, HURT, PARTS
from .record_ahead import beside


def options(scores, dice, many, warm):
    """The brain's own choice first, then different ones drawn from what it finds likely."""
    chance = {}
    for k, v in scores.items():
        p = (v.double() / warm).softmax(-1).numpy()
        chance[k] = p / p.sum()
    out, seen = [{k: int(v.argmax()) for k, v in scores.items()}], set()

    def key(x):  # Only the parts that the action uses, and directions about 12 degrees apart.
        if x["act"] == 1:
            return 1, x["step"], x["travel"] // 3
        return (x["act"], x["aim"] // 3) if x["act"] >= 2 else x["act"]

    seen.add(key(out[0]))
    for _ in range(10 * many):
        if len(out) == many:
            break
        x = {k: int(dice.choice(len(p), p=p)) for k, p in chance.items()}
        if key(x) not in seen:
            seen.add(key(x))
            out.append(x)
    return out


def episode(job):
    out, path, name, level, layout, seed, turns, ahead, many, draws, warm, paint, sure, share = job
    folder = out / f"{name}-{level}-{layout}-{seed}"
    folder.mkdir()
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    import torch

    from experiments.djepa3a0.state import step

    from .live import ACTOR, VisualPolicy, install
    from .palette import repaint
    from .places import run_in

    torch.set_num_threads(1)
    r = run_in(folder / "live", layout, seed, level, True, snakes=True, monitor=True, shade=True)
    w = r.world
    repaint(w, paint)
    body, full = w.config.characters[ACTOR].character, w.max_hp[ACTOR]
    dice = np.random.default_rng((seed, 12))
    dream = {}  # Filled only in a forked copy: where to report, and what has happened so far.
    n, kept = Counter(), []  # Every decision, for checking a learned model's forecasts later.

    class Seer(VisualPolicy):
        def decide(self, scores):
            first = super().decide(scores)
            if dream or not ahead or (share < 1 and dice.random() >= share):
                return first
            choices = options(scores, dice, many, warm)
            if len(choices) == 1:
                return first
            # The imagined turns overwrite both, but only in their own copies.
            fused, ring = now["fused"].numpy()[0], now["ring"].numpy()[0, 0]
            streams = [x for x in gc.get_objects() if issubclass(type(x), random.Random)]
            worth = np.zeros((len(choices), draws))
            for j in range(draws):
                for i, choice in enumerate(choices):
                    get, put = os.pipe()
                    child = os.fork()
                    if not child:
                        os.close(get)
                        dream.update(put=put, left=ahead, total=0.0, scale=1.0, health=body.current_hp / full)
                        for m, x in enumerate(streams):  # The same new dice for every choice.
                            x.seed(f"dream {seed} {r.round} {j} {m}")
                        w.seed = hash((seed, r.round, j)) % 2**31
                        return choice
                    os.close(put)
                    data = os.read(get, 8)
                    os.close(get)
                    os.waitpid(child, 0)
                    if len(data) != 8:
                        raise RuntimeError("An imagined future failed")
                    worth[i, j] = struct.unpack("d", data)[0]
            pick = np.array([[c[k] for k in PARTS] for c in choices])
            ring = np.broadcast_to(ring, (len(pick), *ring.shape))
            kept.append((r.round, self.hidden.numpy()[0, 0], pick, worth, fused,
                         *(beside(ring, pick[:, i]).astype(np.float16) for i in (2, 3))))
            gain = worth - worth[0]
            mean = gain.mean(1)
            # Leave the brain's choice only for a gain that stands out from the dice.
            ok = (mean > sure * gain.std(1, ddof=1) / draws**0.5 + 1e-9) if np.isfinite(sure) else mean > np.inf
            best = int(np.where(ok, mean, 0).argmax())
            n["changed"] += best != 0
            n["hoped"] += mean[best]
            return choices[best]

    player, now = Seer(r, ACTOR, path), {}
    player.net.fuse.register_forward_hook(lambda m, i, o: now.update(fused=o))
    see = player.net.see_ring

    def see_ring(*x):
        now["ring"] = see(*x)
        return now["ring"]

    player.net.see_ring = see_ring
    install(r, player)
    try:
        while dream or n["turns"] < turns:  # A copy goes on to its own end, even past the last turn.
            if ACTOR not in w.active:
                break
            n["turns"] += not dream
            ate = 0.0
            for q in step(r):
                if q["actor"] == ACTOR and q["result"].get("consumed"):
                    ate += q["result"]["consumed"]
            died, health = ACTOR not in w.active, max(0, body.current_hp) / full
            if dream:
                dream["total"] += dream["scale"] * (ate - HURT * max(0, dream["health"] - health) - DEATH * died)
                dream["scale"] *= GAMMA
                dream["left"] -= 1
                dream["health"] = health
                if died or not dream["left"]:
                    os.write(dream["put"], struct.pack("d", dream["total"]))
                    os._exit(0)
            n["food"] += ate
    except BaseException:
        if dream:
            import traceback

            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        raise
    if kept:
        turn, memory, choice, worth, fused, travel, aim = zip(*kept)
        many = [len(x) for x in choice]
        np.savez_compressed(out / f"{folder.name}.npz", turn=turn, memory=np.array(memory), many=many,
                            choice=np.concatenate(choice), worth=np.concatenate(worth), fused=np.array(fused),
                            travel=np.concatenate(travel), aim=np.concatenate(aim))
    shutil.rmtree(folder)  # Its world is used up, and large.
    for beast in r.beasts:
        for _, victim, damage in beast.bites:
            n[f"{beast.kind}_bites"] += victim == ACTOR
    return dict(arm=name, level=level, layout=layout, seed=seed, alive=int(ACTOR in w.active),
                hunger=round(w.hunger[ACTOR], 3),
                **{k: round(float(n[k]), 3) for k in ("turns", "food", "changed", "hoped", "snake_bites",
                                                      "monitor_bites", "shade_bites")})


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("brains", nargs="+", type=Path)
    p.add_argument("--turns", type=int, default=200)
    p.add_argument("--turns-ahead", type=int, nargs="+", default=[0, 10])
    p.add_argument("--choices", type=int, default=6)
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--warm", type=float, default=1.0)
    p.add_argument("--sure", type=float, default=1.0)
    p.add_argument("--share", type=float, default=1.0, help="Share of moments to try choices at")
    p.add_argument("--level", nargs="+", default=["g31"])
    p.add_argument("--first-seed", type=int, required=True)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--paint", default="normal")
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True)
    jobs = [(out, b.resolve(), f"{b.stem}-{h}", place, g, s, a.turns, h, a.choices, a.draws, a.warm, a.paint, a.sure, a.share)
            for s in range(a.first_seed, a.first_seed + a.seeds) for place in a.level for g in "ABC"
            for b in a.brains for h in a.turns_ahead]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool, (out / "trials.csv").open("w", newline="") as f:
        for row in pool.map(episode, jobs):
            if not rows:
                c = csv.DictWriter(f, list(row), lineterminator="\n")
                c.writeheader()
            rows.append(row)
            c.writerow(row)
            f.flush()
    for h in a.turns_ahead:
        mine = [r for r in rows if r["arm"].endswith(f"-{h}")]
        print(h, {k: round(float(np.mean([r[k] for r in mine])), 3) for k in rows[0]
                  if k not in ("arm", "level", "layout", "seed")}, flush=True)


if __name__ == "__main__":
    main()
