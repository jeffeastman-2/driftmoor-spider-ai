"""Record what each spider could sense when it decided, and what v3 then did.

python -m experiments.djepa5a.record OUT [--turns 300] [--workers 24]

Per cavern, OUT/<split>/<layout>-<seed>/ holds
  depth, silk, color, inner .npy   everything a visual brain may read
  answers.npz                      v3's action, true prey positions and outcomes,
                                   for training targets and scoring only
Rows are in decision order. `actor` and `turn` rebuild each spider's history.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import cos, dist, hypot, radians, sin
from pathlib import Path

import numpy as np

SPLITS = {
    "train": range(87001, 87009),
    "val": range(87101, 87103),
    "test": range(87201, 87204),
}
# Many sets of rooms, without lizards or goblin (`places.py`). Level 3 is kept out.
ROOMS = {
    "train": ("2", "2m", "4", "4m", *(f"g{i}" for i in range(1, 13))),
    "val": ("g21", "g22", "g23"),
    "test": ("g31", "g32", "g33"),
}
# The same with large caverns added, where prey is often out of sight.
WIDE = {
    "train": (*ROOMS["train"], *(f"w{i}" for i in range(1, 9))),
    "val": (*ROOMS["val"], "w21"),
    "test": (*ROOMS["test"], "w31"),
}
KINDS = ("wait", "move", "attack", "wrap", "feed", "other")
THINGS = ("prey", "food", "spider")  # Labels per four-degree column, answers only.
LAST = ("wait", "move", "attack", "wrap", "feed")
INNER = (
    "hunger", "health", "speed", "size", "juvenile", "male", "touching_web", "hurt",
    "gravity_forward", "gravity_left", "gravity_up", "blank",
    *(f"last_{k}" for k in LAST),
    "moved_forward", "moved_left", "turned_sin", "turned_cos",
    "bite_hit", "bite_damage", "bite_killed", "ate", "wrapped", "blocked", "first",
    "bite_too_close", "bite_too_far",  # Added later. Older brains ignore them.
)


def inner(world, view, obs, before):
    """Internal senses and feedback from the spider's own last action.

    `before` is its pose at its previous decision, or None. No contacts, tags,
    absolute position or compass heading are read.
    """
    own, last = obs["self"], obs.get("last_result") or {}
    cid = view.actor
    here, facing = world.positions[cid], world.orientations[cid].heading
    ahead = left = turn = 0.0
    if before is not None:
        (x, y, _), old = before
        dx, dy, a = here[0] - x, here[1] - y, radians(facing)
        ahead, left = dx * cos(a) + dy * sin(a), dy * cos(a) - dx * sin(a)
        turn = radians(facing - old)
    status = last.get("status")
    return [
        own["hunger"], own["hp_fraction"], own["speed_ft"] / 30,
        own["body_dimensions_ft"][0] / 4,
        float(bool(world.juveniles) and cid in world.juveniles),
        float(world.spiders[cid] == "male"), float(own["touching_web"]),
        sum(d["damage_hp"] for d in obs.get("incoming_damage", [])) / own["max_hp"],
        *view.gravity, float(view.blank),
        *(float(last.get("action") == k) for k in LAST),
        ahead / 10, left / 10, sin(turn), cos(turn),
        float(bool(last.get("hit"))), (last.get("damage") or 0) / 10,
        float(bool(last.get("target_defeated"))), (last.get("consumed") or 0) * 10,
        (last.get("wrap_turns") or 0) / 3, float(status == "blocked"),
        float(before is None),
        float(status == "outside_attack_arc"), float(status == "out_of_range_or_unarmed"),
    ]


def nearest(world, view, rows):
    """Direction, distance and ray count for the closest listed creature."""
    cid = view.actor
    found = min(rows, key=lambda c: hypot(*c["relative_position_ft"]), default=None)
    target = world._target(cid, found["track"]) if found else None
    if target is None or target not in view.frame[0]:
        return [np.nan] * 4
    az, el = view.toward(target)
    gap = dist(world.positions[cid][:2], world.positions[target][:2])
    return [az, el, gap, float(len(view.seen(target)))]


def things(world, view):
    """Which columns of the view show live prey, a meal or another live spider."""
    out = np.zeros((90, len(THINGS)), bool)
    columns = np.concatenate([
        np.tile(np.arange(90) // 2 + start, rows) for rows, start in ((30, 0), (20, 45))])
    for cid in view.frame[0]:
        if world.food.get(cid, {}).get("remaining", 0) > 0:
            kind = 1
        elif cid in world.active:
            kind = 2 if cid in world.spiders else 0
        else:
            continue
        out[columns[view.seen(cid)], kind] = True
    return out


class Recorder:
    def __init__(self, run):
        self.run, self.poses, self.rows = run, {}, []
        self.pending = {}

    def __call__(self, cid, obs, cmd, *_):
        from .aim import View, describe
        from .appearance import colors
        from .tremor import tremor

        w = self.run.world
        if cid not in w.spiders:
            return
        view = View(w, self.run.visible_positions(), cid)
        shaking, felt = tremor(self.run).feel(cid)
        act = describe(w, view, cmd) or {"action": "other"}
        prey = sorted((c for c in obs["contacts"]
                       if c["modality"] == "vision" and not c.get("conspecific")),
                      key=lambda c: hypot(*c["relative_position_ft"]))
        row = dict(
            depth=np.round(view.depth / view.limit * 65535).astype(np.uint16),
            silk=np.packbits(view.silk), color=colors(w, view),
            inner=[*inner(w, view, obs, self.poses.get(cid)), *shaking],
            actor=cid, turn=self.run.round, kind=KINDS.index(act["action"]),
            aim=[act.get("azimuth", np.nan), act.get("elevation", np.nan),
                 act.get("distance_ft", np.nan)],
            goal=self.run.policies[cid].goal,
            prey=nearest(w, view, prey),
            felt=any(w._target(cid, c["track"]) in felt for c in prey[:1]),
            things=things(w, view),
            food=nearest(w, view, obs.get("food_in_view", [])),
        )
        self.poses[cid] = (w.positions[cid], w.orientations[cid].heading)
        self.pending[cid] = row
        self.rows.append(row)

    def finish(self, records):
        for r in records:
            row = self.pending.pop(r["actor"], None)
            if row is not None:
                q = r["result"]
                row["result"] = [float(bool(q.get("hit"))), q.get("damage") or 0,
                                 q.get("consumed") or 0, q.get("distance_ft") or 0]
        assert not self.pending


def world_run(folder, layout, seed):
    """The 4A.4 ecology: unchanged v3 spiders with solid torsos."""
    from experiments.djepa3a.run import allow_deferred
    from experiments.djepa3a0.state import start
    from spider_sim.torso import Torsos

    r = start(folder, layout, seed)
    allow_deferred(r)
    r.world.allow_prey_overlap = True
    r.world.torsos = Torsos(r.world)
    return r


def save(folder, rows):
    for key in ("depth", "silk", "color"):
        np.save(folder / f"{key}.npy", np.stack([x[key] for x in rows]))
    np.save(folder / "inner.npy", np.array([x["inner"] for x in rows], np.float32))
    np.savez(
        folder / "answers.npz",
        **{k: np.array([x[k] for x in rows])
           for k in ("actor", "turn", "kind", "aim", "goal", "prey", "food", "things", "result", "felt")},
    )


def cavern(root, split, layout, seed, turns, place=None, paint="normal", snakes=False, monitor=False):
    folder = root / split / f"{place or 2}-{layout}-{seed}"
    folder.mkdir(parents=True)
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import step

    from .palette import repaint
    from .places import run_in

    if place:
        r = run_in(folder / "live", layout, seed, place, moving=True, snakes=snakes, monitor=monitor)
    else:
        r = world_run(folder / "live", layout, seed)
    repaint(r.world, paint)
    rec = Recorder(r)
    for _ in range(turns):
        rec.finish(step(r, rec))
    save(folder, rec.rows)
    return folder.name, len(rec.rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--turns", type=int, default=300)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--rooms", action="store_true", help="Many sets of rooms, no lizards")
    p.add_argument("--snakes", action="store_true", help="With --rooms: add rattlesnakes")
    p.add_argument("--monitor", action="store_true", help="With --rooms: add a hunting lizard")
    p.add_argument("--paint", default="normal", help="With --rooms: colors, see palette.py")
    p.add_argument("--wide", action="store_true", help="With --rooms: large caverns as well")
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        if a.rooms:
            todo = [(k, "ABC"[(i + j) % 3], 89000 + 100 * i + j, a.turns, place, a.paint, a.snakes, a.monitor)
                    for k, places in (WIDE if a.wide else ROOMS).items()
                    for i, place in enumerate(places) for j in range(2)]
        else:
            todo = [(k, g, s, a.turns) for k, seeds in SPLITS.items() for s in seeds for g in "ABC"]
        jobs = [pool.submit(cavern, out, *job) for job in todo]
        total = 0
        for job in as_completed(jobs):
            name, n = job.result()
            total += n
    print(len(jobs), "caverns,", total, "decisions")


if __name__ == "__main__":
    main()
