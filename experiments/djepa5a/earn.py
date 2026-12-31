"""Learn from its own results: food, injury and survival (PPO).

python -m experiments.djepa5a.earn START.pt OUT [--rounds 30]

The brain plays with a little chance in its choices. Choices that led to more food, less
injury and longer life than expected become more likely. No coach is involved. The eyes stay
as they are and everything behind them learns. A pull toward the starting brain keeps early
steps small.

Reward per turn: food eaten, in meals; minus HURT for losing a whole body's worth of health;
minus DEATH for dying. Turn 200 is where recording stops, not an end the brain should see
coming, so the value of living on is counted there.
"""

import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HURT, DEATH = 0.5, 1.0
GAMMA, LAMBDA, CLIP = 0.99, 0.95, 0.1
PARTS = ("act", "step", "travel", "aim")


def rewards(food, health, died):
    """Per turn, from food eaten, health before each turn and after the last, and whether it died."""
    lost = np.maximum(health[:-1] - health[1:], 0)
    r = np.asarray(food, float) - HURT * lost
    r[-1] -= DEATH * died
    return r


def advantages(reward, value, died):
    """How much better each turn went than expected. `value` has one entry more than `reward`."""
    out, run = np.zeros(len(reward)), 0.0
    value = value.copy()
    if died:
        value[-1] = 0.0
    for t in range(len(reward) - 1, -1, -1):
        run = reward[t] + GAMMA * value[t + 1] - value[t] + GAMMA * LAMBDA * run
        out[t] = run
    return out


def play(job, often=1.0):
    """One episode with sampled choices. Returns everything the learner needs.

    With `often` below 1, only that share of the choices is sampled and the rest are the brain's own.
    """
    folder, path, place, layout, seed, turns, warm, paint, shade = job
    folder = folder / f"{place}-{layout}-{seed}"
    folder.mkdir()
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    import torch

    from experiments.djepa3a0.state import step

    from .live import ACTOR, VisualPolicy, install
    from .palette import repaint
    from .places import run_in

    torch.set_num_threads(1)
    r = run_in(folder / "live", layout, seed, place, True, snakes=True, monitor=True, shade=shade)
    w = r.world
    repaint(w, paint)
    dice = np.random.default_rng((seed, 11))
    rings, senses, picks = [], [], []

    class Player(VisualPolicy):
        def decide(self, scores):
            if not warm or (often < 1 and dice.random() >= often):
                pick = super().decide(scores)
            else:
                pick = {}
                for k, v in scores.items():
                    p = (v.double() / warm).softmax(-1).numpy()
                    pick[k] = int(dice.choice(len(p), p=p / p.sum()))
            picks.append([pick[k] for k in PARTS])
            return pick

    player = Player(r, ACTOR, path)
    net = player.net

    def forward(depth, silk, inner, hidden=None, color=None):
        ring = net.see_ring(depth, silk, inner, color)
        rings.append(ring[0, 0].numpy().astype(np.float16))
        senses.append(inner[0, 0].numpy())
        return net.think(ring, inner, hidden)

    net.forward = forward
    install(r, player)
    body = w.config.characters[ACTOR].character
    food, health = [], [body.current_hp / w.max_hp[ACTOR]]
    hunted = 0.0
    for _ in range(turns):
        rows = [q["result"] for q in step(r) if q["actor"] == ACTOR]
        food.append(sum(q.get("consumed") or 0 for q in rows))
        for q in rows:
            if q.get("consumed"):
                hunted += q["consumed"] * w._target(ACTOR, q["target"]).startswith(
                    ("cave_", "rattlesnake", "monitor"))
        health.append(max(0, body.current_hp) / w.max_hp[ACTOR])
        if ACTOR not in w.active:
            break
    # It can die before its own turn comes, and then there is no choice to learn from.
    n, died = len(picks), ACTOR not in w.active
    if len(food) > n:
        food[n - 1] += sum(food[n:])
        health = [*health[:n], health[-1]]
        food = food[:n]
    return dict(ring=np.array(rings), inner=np.array(senses), pick=np.array(picks),
                reward=rewards(food, np.array(health), died), died=died,
                food=sum(food), hunted=hunted)


def log_chance(out, pick, warm):
    """Log probability of the parts of each choice that were acted on."""
    import torch.nn.functional as F

    logs = {k: F.log_softmax(out[k] / warm, -1).gather(-1, pick[..., i:i + 1]).squeeze(-1)
            for i, k in enumerate(PARTS)}
    move, reach = pick[..., 0] == 1, pick[..., 0] >= 2
    return logs["act"] + move * (logs["step"] + logs["travel"]) + reach * logs["aim"]


def drift(new, old, warm):
    """How far the new choices have moved from the old ones, for each turn (KL)."""
    import torch.nn.functional as F

    part = {}
    for k in PARTS:
        p, q = F.log_softmax(old[k] / warm, -1), F.log_softmax(new[k] / warm, -1)
        part[k] = (p.exp() * (p - q)).sum(-1)
    chance = F.softmax(old["act"] / warm, -1)
    return (part["act"] + chance[..., 1] * (part["step"] + part["travel"])
            + chance[..., 2:].sum(-1) * part["aim"])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("start", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--caverns", type=int, default=192)
    p.add_argument("--turns", type=int, default=200)
    p.add_argument("--passes", type=int, default=4)
    p.add_argument("--warm", type=float, default=0.5, help="How much chance in its choices")
    p.add_argument("--rate", type=float, default=1e-4)
    p.add_argument("--pull", type=float, default=0.02, help="Pull toward the starting brain")
    p.add_argument("--paint", default="mostly-new")
    p.add_argument("--shade", action="store_true", help="A hunting shadowbeast in every other cavern")
    p.add_argument("--level", choices=("trace", "now"), help="Add one signal, see brain.py")
    p.add_argument("--nose", choices=("on", "off"), help="Add smell, see brain.py and scent.py")
    p.add_argument("--first-seed", type=int, default=210000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    import torch
    from torch import nn

    from .brain import Brain, add_level, add_nose
    from .learn import DEVICE
    from .record import WIDE
    from .scent import SIZE as NOSE

    out = a.out.resolve()
    out.mkdir(parents=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    saved = torch.load(a.start, weights_only=True)
    if a.level:
        saved = add_level(saved, a.level)
    if a.nose:
        saved = add_nose(saved, a.nose)
    net, first = (Brain(**saved["config"]).to(DEVICE) for _ in range(2))
    for x in (net, first):
        x.load_state_dict(saved["state"])
    for x in (*first.parameters(), *net.forward_eye.parameters(), *net.rear_eye.parameters()):
        x.requires_grad_(False)
    width = saved["config"]["memory"] + 54 + NOSE * bool(a.nose or saved["config"].get("nose"))
    torch.manual_seed(a.seed)  # Every version gets the same critic to start with.
    judge = nn.Sequential(nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 1)).to(DEVICE)
    opt = torch.optim.Adam([x for x in net.parameters() if x.requires_grad], a.rate)
    judge_opt = torch.optim.Adam(judge.parameters(), 1e-3)
    path, places, log = out / "round0.pt", WIDE["train"], []
    torch.save(saved, path)
    with ProcessPoolExecutor(a.workers) as pool:
        for n in range(a.rounds):
            folder = out / f"play{n + 1}"
            folder.mkdir()
            jobs = [(folder, path, places[i % len(places)], "ABC"[(i + i // len(places)) % 3],
                     a.first_seed + 1000 * n + i, a.turns, a.warm, a.paint,
                     a.shade and i % 2 == 0) for i in range(a.caverns)]
            lives = list(pool.map(play, jobs))
            long = max(len(x["pick"]) for x in lives)

            def stack(key, kind):
                z = np.zeros((len(lives), long, *lives[0][key].shape[1:]), kind)
                for row, x in zip(z, lives):
                    row[:len(x[key])] = x[key]
                return torch.from_numpy(z)

            ring, inner = stack("ring", np.float16), stack("inner", np.float32)
            pick = stack("pick", np.int64)
            mask = torch.zeros(len(lives), long, dtype=torch.bool)
            for row, x in zip(mask, lives):
                row[:len(x["pick"])] = True

            def think(brain, index):
                here = inner[index].to(DEVICE)
                return brain.think(ring[index].to(DEVICE).float(), here)[0], here

            def value(result, here):
                return judge(torch.cat((result["state"].detach(), here), -1)).squeeze(-1)

            groups = torch.arange(len(lives)).split(24)
            before, base, worth = [], [], []
            with torch.no_grad():
                for g in groups:
                    now, here = think(net, g)
                    before.append(log_chance(now, pick[g].to(DEVICE), a.warm).cpu())
                    worth.append(value(now, here).cpu())
                    start, _ = think(first, g)
                    base.append({k: start[k].cpu() for k in PARTS})
            before, worth = torch.cat(before), torch.cat(worth).double().numpy()
            base = {k: torch.cat([b[k] for b in base]) for k in PARTS}
            gain = np.zeros((len(lives), long), np.float32)
            for i, x in enumerate(lives):
                m = len(x["reward"])
                # At the cut-off the last value stands in for the turn never seen.
                v = np.append(worth[i, :m], worth[i, m - 1])
                gain[i, :m] = advantages(x["reward"], v, x["died"])
            goal = torch.from_numpy(gain + np.where(mask, worth, 0).astype(np.float32))
            gain = torch.from_numpy(gain)
            gain = (gain - gain[mask].mean()) / (gain[mask].std() + 1e-6)
            shutil.rmtree(folder)  # Its worlds are used up, and they are large.
            stats = []
            for _ in range(a.passes):
                for g in torch.from_numpy(rng.permutation(len(lives))).split(24):
                    now, here = think(net, g)
                    on = mask[g].to(DEVICE)
                    guess = value(now, here)
                    miss = (guess - goal[g].to(DEVICE))[on].square().mean()
                    judge_opt.zero_grad()
                    miss.backward()
                    judge_opt.step()
                    if n == 0:  # The judge learns first, so early advice is not noise.
                        continue
                    ratio = (log_chance(now, pick[g].to(DEVICE), a.warm) - before[g].to(DEVICE)).exp()
                    adv = gain[g].to(DEVICE)
                    step = torch.minimum(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv)[on].mean()
                    far = drift(now, {k: base[k][g].to(DEVICE) for k in PARTS}, a.warm)[on].mean()
                    loss = -step + a.pull * far
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_([x for x in net.parameters() if x.requires_grad], 0.5)
                    opt.step()
                    stats.append([far.item(), ((ratio - 1).abs() > CLIP)[on].float().mean().item()])
            path = out / f"round{n + 1}.pt"
            torch.save(dict(config=net.config, frame=False, state=net.state_dict()), path)
            m = np.mean([[x["food"], x["hunted"], not x["died"], x["reward"].sum()] for x in lives], 0)
            spread = goal[mask].var().item()
            row = dict(round=n + 1, food=m[0], hunted=m[1], alive=m[2], reward=m[3],
                       judged=1 - miss.item() / max(spread, 1e-6),
                       far=np.mean(stats, 0)[0] if stats else 0.0,
                       clipped=np.mean(stats, 0)[1] if stats else 0.0)
            log.append({k: round(float(v), 3) for k, v in row.items()})
            print(log[-1], flush=True)
            (out / "log.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
