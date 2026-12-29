"""Practice with a coach (DAgger).

python -m experiments.djepa5a.practise CORPUS START.pt OUT [--rounds 6]

The visual brain drives a founding female. At each of its decisions the
original v3 policy says what it would have done from there. Those moments join
the training data and the brain is retrained. v3 takes some of the turns in the
first two rounds, so the pupil also sees what hunting looks like.
"""

import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FIRST_SEED = 88000
COACH = (0.5, 0.25)  # Chance that v3's action is used, by round. Zero afterwards.


def lesson(job):
    out, path, layout, seed, turns, coach = job
    folder = out / f"{layout}-{seed}"
    folder.mkdir()
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import step

    from .live import ACTOR, VisualPolicy, install
    from .record import Recorder, save, world_run

    r = world_run(folder / "live", layout, seed)
    rng = random.Random(seed)
    rec = Recorder(r)

    class Pupil(VisualPolicy):
        def choose(self, obs):
            advice = teacher.choose(obs)
            self.goal = teacher.goal
            rec(ACTOR, obs, advice)
            mine = super().choose(obs)
            taken = advice if rng.random() < coach else mine
            # Keep v3's dead reckoning tied to what the body really did.
            teacher.hunter.task.previous = taken
            return taken

    teacher = r.policies[ACTOR]
    install(r, Pupil(r, ACTOR, path))
    food = 0.0
    for _ in range(turns):
        if ACTOR not in r.world.active:
            break
        rows = [q for q in step(r) if q["actor"] == ACTOR]
        rec.finish(rows)
        food += sum(q["result"].get("consumed") or 0 for q in rows)
    save(folder, rec.rows)
    return food, len(rec.rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("corpus", type=Path)
    p.add_argument("start", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--caverns", type=int, default=90)
    p.add_argument("--turns", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True)

    import torch

    from .brain import Brain
    from .learn import DEVICE, batch, load, update, windows

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    saved = torch.load(a.start, weights_only=True)
    net = Brain(**saved["config"]).to(DEVICE)
    net.load_state_dict(saved["state"])
    frame = saved["frame"]
    length, size = (1, 512) if frame else (32, 16)  # Half of each batch.
    base, base_lives = load(a.corpus / "train")
    path, log, done = a.start.resolve(), [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for n in range(a.rounds):
            folder = out / f"round{n + 1}"
            folder.mkdir()
            coach = COACH[n] if n < len(COACH) else 0.0
            seeds = range(FIRST_SEED + 100 * n, FIRST_SEED + 100 * n + a.caverns // 3)
            rows = list(pool.map(lesson, [
                (folder, path, g, s, a.turns, coach) for s in seeds for g in "ABC"]))
            done.append(folder)
            mine, my_lives = load(*done)
            opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-2)
            for step in range(a.steps):
                opt.param_groups[0]["lr"] = 5e-4 * (1 - 0.9 * step / a.steps)
                b1 = batch(base, windows(rng, base_lives, length, size))
                b2 = batch(mine, windows(rng, my_lives, length, size))
                value = update(net, opt, {k: torch.cat((b1[k], b2[k])) for k in b1})
            path = out / f"round{n + 1}.pt"
            torch.save(dict(config=net.config, frame=frame, state=net.state_dict()), path)
            food, turns = np.array(rows).T
            log.append(dict(round=n + 1, coach=coach, food=round(food.mean(), 3),
                            ate=round(float((food > 0).mean()), 3),
                            turns=round(turns.mean(), 1), loss=round(value.item(), 3)))
            print(log[-1], flush=True)
            (out / "log.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
