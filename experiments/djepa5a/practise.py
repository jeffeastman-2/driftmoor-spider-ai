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
from math import atan2, cos, degrees, hypot, radians, sin
from pathlib import Path

import numpy as np

from .aim import View

FIRST_SEED = 88000
REACH_FT = 5.0  # The spider's bite in Driftmoor, measured from the mouth.
COACH = (0.5, 0.25)  # Chance that v3's action is used, by round. Zero afterwards.


def follow(teacher, obs, taken):
    """Tell v3 what the body really did, so its advice starts from here.

    v3 remembers a private roaming heading, a detour and its last command. Left
    alone it keeps advising "back to my old heading", which no pupil could learn.
    """
    if taken is None:
        return
    teacher.hunter.task.previous = taken
    motor = teacher.hunter.locomotion
    motor.last_move = taken if taken["action"] == "move" else None
    motor.roam_heading = obs["self"]["heading_deg"]
    motor.detour_steps = 0


def clear(view, azimuth):
    """Feet of open floor in a direction, from the retina's own level rays."""
    from .aim import rays

    r = rays()
    az = np.degrees(np.arctan2(-r[:, 1], r[:, 0]))
    level = np.abs(r @ np.asarray(view.gravity)) < 0.06
    column = np.abs((az - azimuth + 180) % 360 - 180) <= 4
    return float(view.depth[level & column].min()) if (level & column).any() else 0.0


def in_view(run, actor, obs, feel=False):
    """v3's observation, cut down to creatures and meals with a ray on them.

    v3 is told about prey far beyond the retina. Advice to chase something the
    pupil cannot see is noise to the pupil. Other spiders are left out as well,
    because mating is not part of the first milestone. With `feel`, walking prey that
    shakes the ground is added, with its place rounded to 10 ft and 22.5 degrees.
    """
    view = View(run.world, run.visible_positions(), actor)

    def seen(c):
        cid = run.world._target(actor, c["track"])
        return len(view.seen(cid)) > 0

    contacts = [c for c in obs["contacts"]
                if c["modality"] == "vision" and not c.get("conspecific") and seen(c)]
    if feel:
        from .tremor import tremor

        w, known = run.world, {c["track"] for c in contacts}
        x, y = w.positions[actor][:2]
        # Sight comes first: a seen animal or meal beats a distant footstep. And only an
        # open way is worth following, because footsteps come through rock.
        busy = contacts or any(seen(c) for c in obs.get("food_in_view", []))
        for cid in () if busy else sorted(tremor(run).feel(actor)[1]):
            track = w.tokens[actor][cid]
            if cid in w.spiders or track in known:
                continue
            # v3 hardly acts on a vibration cue, so state it as a small animal standing
            # at the rounded place. It then walks over to look, and sight takes over.
            dx, dy = w.positions[cid][0] - x, w.positions[cid][1] - y
            gap = max(10, round(hypot(dx, dy) / 10) * 10)
            way = radians(round(degrees(atan2(dy, dx)) / 22.5) * 22.5)
            if clear(view, w.orientations[actor].heading - degrees(way)) < 8:
                continue
            contacts.append(dict(
                track=track, modality="vision", range_ft=gap,
                bearing_deg=degrees(way) % 360, elevation_angle_deg=0.0,
                relative_position_ft=[gap * cos(way), gap * sin(way), 0.0],
                body_dimensions_ft=[0.5, 1.0, 0.5]))
    return dict(
        obs,
        contacts=contacts,
        food_in_view=[c for c in obs.get("food_in_view", []) if seen(c)],
    )


def make_room(world, actor, advice):
    """Turn a bite that cannot land into a step that lets the next one land.

    v3 bites at anything within 6 ft. Prey under the body is behind the mouth, and prey
    just out of reach is missed as well. v3 keeps biting either way, which taught the
    first pupils to stand on a rat and snap at nothing.
    """
    if advice["action"] != "attack":
        return advice
    from models.body_geometry import Orientation

    cid = world._target(actor, advice["target"])
    (x, y, _), (u, v, _) = world.positions[actor], world.positions[cid]
    gap, mouth = hypot(u - x, v - y), world.sockets[actor]["bite"]
    toward = degrees(atan2(v - y, u - x))
    body = world.bodies[cid]
    # Aim as the engine will, then ask its own geometry whether the bite can land.
    pitch = degrees(atan2(mouth.origin[2] - body.height / 2, max(0.01, gap)))
    turn = world.orientations.get(cid) or Orientation()
    shape = mouth.evaluate((x, y, 0.0), Orientation(heading=toward, pitch=pitch),
                           body, (u, v, 0.0), turn)
    if not shape["facing"]:
        away = toward + 180 if gap > 0.1 else world.orientations[actor].heading
        # Far enough for the mouth to clear the prey, well inside its reach.
        return {"action": "move", "heading_deg": away % 360,
                "distance_ft": max(1.0, mouth.origin[0] + 2 - gap)}
    if shape["distance_ft"] > REACH_FT:
        return {"action": "move", "heading_deg": toward % 360,
                "distance_ft": shape["distance_ft"] - REACH_FT + 1}
    return advice


class SeeingCoach:
    """v3 itself, driving on `in_view`. The practical ceiling for copying it."""

    neural = True

    def __init__(self, run, actor, feel=False):
        self.feel = feel
        self.run, self.actor, self.v3 = run, actor, run.policies[actor]

    @property
    def goal(self):
        return self.v3.goal

    def choose(self, obs):
        return self.v3.choose(in_view(self.run, self.actor, obs, self.feel))


def lesson(job):
    out, path, layout, seed, turns, coach, place, paint, snakes, monitor = job
    folder = out / f"{place or 2}-{layout}-{seed}"
    folder.mkdir()
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    from experiments.djepa3a0.state import step

    from .live import ACTOR, VisualPolicy, install
    from .palette import repaint
    from .places import run_in
    from .record import Recorder, save

    r = run_in(folder / "live", layout, seed, place or "2", moving=bool(place), snakes=snakes, monitor=monitor)
    repaint(r.world, paint)
    rng = random.Random(seed)
    rec = Recorder(r)

    class Pupil(VisualPolicy):
        taken = None

        def choose(self, obs):
            follow(teacher, obs, self.taken)
            advice = teacher.choose(in_view(r, ACTOR, obs, self.net.feel))
            if place:
                advice = make_room(r.world, ACTOR, advice)
            self.goal = teacher.goal
            rec(ACTOR, obs, advice)
            mine = super().choose(obs)
            taken = advice if rng.random() < coach else mine
            self.taken = taken
            return taken

    teacher = r.policies[ACTOR]
    install(r, Pupil(r, ACTOR, path))
    food = prey = snake = 0.0
    for _ in range(turns):
        if ACTOR not in r.world.active:
            break
        rows = [q for q in step(r) if q["actor"] == ACTOR]
        rec.finish(rows)
        for q in rows:
            ate = q["result"].get("consumed") or 0
            food += ate
            if ate and r.world._target(ACTOR, q["result"]["target"]).startswith("cave_"):
                prey += ate
            if ate and "snake" in r.world._target(ACTOR, q["result"]["target"]):
                snake += ate
    save(folder, rec.rows)
    return food, prey, snake, len(rec.rows)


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
    p.add_argument("--resume", type=Path, help="Earlier output whose lessons to keep")
    p.add_argument("--rooms", action="store_true", help="Many sets of rooms, no lizards")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--snakes", action="store_true", help="Add rattlesnakes")
    p.add_argument("--monitor", action="store_true", help="Add a hunting lizard")
    p.add_argument("--paint", default="normal", help="Colors, see palette.py")
    p.add_argument("--wide", action="store_true", help="With --rooms: large caverns as well")
    p.add_argument("--trained", action="store_true", help="The pupil already hunts alone")
    p.add_argument("--first-seed", type=int, default=90000)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True)

    import torch

    from .brain import Brain
    from .learn import DEVICE, batch, load, update, windows
    from .record import ROOMS, WIDE

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    saved = torch.load(a.start, weights_only=True)
    net = Brain(**saved["config"]).to(DEVICE)
    # Checkpoints from before the gaze layers still load. Those layers start at zero.
    missing = net.load_state_dict(saved["state"], strict=False)
    assert not missing.unexpected_keys
    assert all(k.startswith(("follow", "look")) for k in missing.missing_keys)
    torch.save(dict(saved, state=net.state_dict()), out / "round0.pt")
    frame = saved["frame"]
    length, size = (1, 512) if frame else (32, 16)  # Half of each batch.
    base, base_lives = load(a.corpus / "train", sighted=True, color=net.config["color"],
                           feel=net.feel)
    path, log, done, past = out / "round0.pt", [], [], 0
    if a.resume:  # Same pupil, more lessons, no more turns taken by the coach.
        done = sorted(x for x in a.resume.resolve().glob("round*") if x.is_dir())
        past = len(done)
    with ProcessPoolExecutor(a.workers) as pool:
        for n in range(past, past + a.rounds):
            folder = out / f"round{n + 1}"
            folder.mkdir()
            coach = COACH[n] if n < len(COACH) and not a.trained else 0.0
            if a.rooms:  # Every set of rooms in turn, with the layouts cycling as well.
                places = (WIDE if a.wide else ROOMS)["train"]
                todo = [(folder, path, "ABC"[(i + i // len(places)) % 3],
                         a.first_seed + 1000 * n + i, a.turns, coach, places[i % len(places)], a.paint, a.snakes, a.monitor)
                        for i in range(a.caverns)]
            else:
                seeds = range(FIRST_SEED + 100 * n, FIRST_SEED + 100 * n + a.caverns // 3)
                todo = [(folder, path, g, s, a.turns, coach, None, a.paint, a.snakes, a.monitor) for s in seeds for g in "ABC"]
            rows = list(pool.map(lesson, todo))
            done.append(folder)
            mine, my_lives = load(*done, color=net.config["color"])
            opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-2)
            for step in range(a.steps):
                opt.param_groups[0]["lr"] = 5e-4 * (1 - 0.9 * step / a.steps)
                b1 = batch(base, windows(rng, base_lives, length, size))
                b2 = batch(mine, windows(rng, my_lives, length, size))
                value = update(net, opt, {k: torch.cat((b1[k], b2[k])) for k in b1})
            path = out / f"round{n + 1}.pt"
            torch.save(dict(config=net.config, frame=frame, state=net.state_dict()), path)
            food, prey, snake, turns = np.array(rows).T
            log.append(dict(round=n + 1, coach=coach, food=round(food.mean(), 3),
                            ate=round(float((food > 0).mean()), 3),
                            moving_prey=round(prey.mean(), 3),
                            snake=round(snake.mean(), 3),
                            turns=round(turns.mean(), 1), loss=round(value.item(), 3)))
            print(log[-1], flush=True)
            (out / "log.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
