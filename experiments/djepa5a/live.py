"""Let a trained brain drive one adult in the 4A.4 cavern and count what it eats.

python -m experiments.djepa5a.live OUT v3 NAME=CHECKPOINT ... [--turns 200] [--seeds 10] [--level 4]

The visual spider is the founding female. Every other spider stays v3. The same
seeds and layouts are used for every arm. NAME=coach runs v3 on only the creatures its retina
can see, and NAME=feeling-coach adds the ones whose steps it can feel. NAME=BRAIN.pt+AHEAD.pt@0.05
looks ahead with a world model, and leaves the brain's choice for a gain above 0.05 meals.
"""

import argparse
import csv
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FIRST_SEED = 87301  # Development caverns, separate from every recorded one.
ACTOR = "freight_spider_female"
MEALS = ("monitor", "snake", "rat", "cricket", "lizard", "shadowbeast")  # What the food came from.


def meal(victim):
    """Snake comes first because "rattlesnake" also contains "rat"."""
    return next((k for k in MEALS if k in victim), "other")


class VisualPolicy:
    """Acts on a rendered view and internal senses. Contacts in `obs` go unread."""

    neural = True
    goal = "visual"

    def __init__(self, run, actor, path):
        import torch

        from .brain import Brain

        saved = torch.load(path, weights_only=True)
        self.net = Brain(**saved["config"])
        self.net.load_state_dict(saved["state"])
        self.net.eval()
        self.frame = saved["frame"]
        self.run, self.actor = run, actor
        self.hidden = self.pose = None

    def decide(self, scores):
        """Always the best-scoring choice. `earn.py` samples instead."""
        return {k: int(v.argmax()) for k, v in scores.items()}

    def choose(self, obs):
        import torch

        from .aim import View, command
        from .appearance import colors
        from .brain import ACTIONS, STEPS, center
        from .record import inner
        from .tremor import tremor

        w = self.run.world
        view = View(w, self.run.visible_positions(), self.actor)
        senses = [*inner(w, view, obs, self.pose), *tremor(self.run).feel(self.actor)[0]]
        if self.net.nose == "on":
            from .scent import air

            senses += [*air(self.run).smell(self.actor)]
        elif self.net.nose:
            from .scent import SIZE

            senses += [0.0] * SIZE
        paint = None
        if self.net.color:
            paint = torch.tensor(colors(w, view), dtype=torch.float32)[None, None] / 255
        self.pose = (w.positions[self.actor], w.orientations[self.actor].heading)

        def tensor(x):
            return torch.tensor(np.asarray(x, np.float32))[None, None]

        with torch.no_grad():
            # Match the recorded 16-bit depths exactly.
            depth = np.round(view.depth / view.limit * 65535) / 65535
            out, hidden = self.net(tensor(depth), tensor(view.silk), tensor(senses), self.hidden, paint)
        self.hidden = None if self.frame else hidden
        pick = self.decide({k: out[k][0, 0] for k in ("act", "step", "travel", "aim")})
        kind = ACTIONS[pick["act"]]
        act = {"action": kind}
        if kind == "move":
            act["azimuth"] = float(center(torch.tensor(pick["travel"])))
            act["distance_ft"] = STEPS[pick["step"]]
        elif kind != "wait":
            act["azimuth"] = float(center(torch.tensor(pick["aim"])))
            # The ring has no elevation, so use the nearest thing in that column.
            act["elevation"] = low(view, act["azimuth"])
        self.act = act
        return command(w, view, act)


def low(view, azimuth):
    """Elevation of the nearest thing standing on the floor, near an azimuth.

    Bare floor has to be left out. A bite tips the body forward, and then the floor is
    nearer than the prey, so the next bites all went into the ground. The spider can tell
    floor from its own eye height and its sense of which way is down.
    """
    from .aim import rays

    r = rays()
    eye = view.frame[0][view.actor].body.height / 2
    height = eye - view.depth * (r @ np.asarray(view.gravity))
    az = np.degrees(np.arctan2(-r[:, 1], r[:, 0]))
    column = np.abs((az - azimuth + 180) % 360 - 180) <= 4
    up = column & (height > 0.1)
    best = np.where(up if up.any() else column, view.depth, np.inf).argmin()
    return float(np.degrees(np.arcsin(r[best, 2])))


def install(run, policy):
    """Hand one spider to a visual policy."""
    w, silk = run.world, run.world.silk_teacher
    assert policy.actor in w.spiders
    run.policies[policy.actor] = policy
    # The authored web rule reads creature positions, so it skips this spider.
    w.silk_teacher = lambda world, cid, *a: (
        None if cid == policy.actor else silk(world, cid, *a))


def trial(job):
    out, name, path, layout, seed, turns, level, moving, paint, snakes, monitor, shade = job
    folder = out / f"{name}-{layout}-{seed}"
    folder.mkdir()
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import step

    from .palette import repaint
    from .places import run_in

    r = run_in(folder / "live", layout, seed, level, moving, snakes=snakes, monitor=monitor, shade=shade)
    w = r.world
    repaint(w, paint)
    if path in ("coach", "feeling-coach"):
        from .practise import SeeingCoach

        install(r, SeeingCoach(r, ACTOR, feel=path == "feeling-coach"))
    elif "+" in path:
        from .ahead import LookingPolicy

        brain, _, rest = path.partition("+")
        model, _, margin = rest.partition("@")
        install(r, LookingPolicy(r, ACTOR, brain, model, float(margin), seed))
    elif path:
        install(r, VisualPolicy(r, ACTOR, path))
    n = Counter()
    for _ in range(turns):
        if ACTOR not in w.active:
            break
        n["turns"] += 1
        for q in step(r):
            if q["actor"] != ACTOR:
                continue
            q, wanted = q["result"], getattr(r.policies[ACTOR], "act", None)
            n[q["action"]] += 1
            n["empty_bites"] += bool(wanted) and wanted["action"] == "attack" != q["action"]
            hit = bool(q.get("hit"))
            victim = w._target(ACTOR, q["target"]) if q.get("target") else None
            n["bites_prey"] += hit and victim not in w.spiders
            n["bites_spider"] += hit and victim in w.spiders
            n["kills"] += bool(q.get("target_defeated"))
            n["snakes_killed"] += bool(q.get("target_defeated")) and "snake" in victim
            n["shades_killed"] += bool(q.get("target_defeated")) and victim.startswith("shade")
            n["monitors_killed"] += bool(q.get("target_defeated")) and "monitor" in victim
            n["food"] += q.get("consumed") or 0
            if q.get("consumed"):
                n[f"food_{meal(victim)}"] += q["consumed"]
    for beast in r.beasts:
        for _, victim, damage in beast.bites:
            n[f"{beast.kind}_bites"] += victim == ACTOR
            n[f"{beast.kind}_damage"] += damage * (victim == ACTOR)
    n["changed"] = getattr(r.policies.get(ACTOR), "changed", 0)
    return dict(arm=name, layout=layout, seed=seed, alive=int(ACTOR in w.active),
                hunger=round(w.hunger[ACTOR], 3),
                **{k: round(n[k], 3) for k in ("turns", "move", "attack", "empty_bites",
                   "bites_prey", "bites_spider", "kills", "wrap", "feed", "food", "changed",
                   "snakes_killed", "snake_bites", "snake_damage",
                   "monitors_killed", "monitor_bites", "monitor_damage",
                   *(("shades_killed", "shade_bites", "shade_damage") if shade else ()),
                   *(f"food_{k}" for k in (*MEALS, "other")))})


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("arms", nargs="+")
    p.add_argument("--turns", type=int, default=200)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--level", default="2", help="Which set of rooms, see places.py")
    p.add_argument("--moving", action="store_true", help="Leave out lizards and goblin")
    p.add_argument("--snakes", action="store_true", help="Add rattlesnakes")
    p.add_argument("--monitor", action="store_true", help="Add a hunting lizard")
    p.add_argument("--shade", action="store_true", help="Add a hunting shadowbeast")
    p.add_argument("--paint", default="normal", help="Which colors, see palette.py")
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True)
    arms = [(x.partition("=")[0], x.partition("=")[2]) for x in a.arms]
    jobs = [(out, name, path, g, s, a.turns, a.level, a.moving, a.paint, a.snakes, a.monitor, a.shade) for name, path in arms
            for s in range(a.first_seed, a.first_seed + a.seeds) for g in "ABC"]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(trial, jobs))
    with (out / "trials.csv").open("w", newline="") as f:
        c = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        c.writeheader()
        c.writerows(rows)
    for r in rows:
        r["moving_prey"] = round(r["food_rat"] + r["food_cricket"], 3)
    for name, _ in arms:
        mine = [r for r in rows if r["arm"] == name]
        print(name, {k: round(float(np.mean([r[k] for r in mine])), 2)
                     for k in rows[0] if k not in ("arm", "layout", "seed")},
              "ate in", sum(r["food"] > 0 for r in mine), "of", len(mine))
    # Paired differences, resampling whole seeds so the three layouts stay together.
    for what in ("food", "moving_prey"):
        food = {(r["arm"], r["seed"], r["layout"]): r[what] for r in rows}
        seeds = sorted({r["seed"] for r in rows})
        rng = np.random.default_rng(0)
        for i, (one, _) in enumerate(arms):
            for two, _ in arms[i + 1:]:
                d = np.array([np.mean([food[one, s, g] - food[two, s, g] for g in "ABC"])
                              for s in seeds])
                lo, hi = np.percentile(rng.choice(d, (10000, len(d))).mean(1), (2.5, 97.5))
                print(f"{what} {one} - {two}: {d.mean():+.2f} (95% {lo:+.2f} to {hi:+.2f})")


if __name__ == "__main__":
    main()
