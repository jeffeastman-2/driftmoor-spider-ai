"""Can recent attacks be read from the brain's memory, and does it use them? See PROTOCOL_MEMORY.md.

python -m experiments.djepa5a.memory_check OUT NAME=CHECKPOINT ... [--workers 24]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .record import INNER

PLACES = ("g31", "g32", "g33", "w31", "w32", "w33")
HURT, HEALTH, HUNGER = (INNER.index(k) for k in ("hurt", "health", "hunger"))
ATE = INNER.index("ate")
LAGS = 10
HALF = 6.0


def decay(target, half, jump):
    """A level that moves toward its target, or jumps up to it and then fades."""
    keep, out = 2 ** (-1 / half), np.zeros(len(target))
    level = target[0]
    for t, u in enumerate(target):
        level = keep * level + (1 - keep) * u if t else u
        out[t] = level = max(u, level) if jump else level
    return out


def levels(senses, meal):
    """The attack level, and the developer's four, from one life's senses in order."""
    clip = lambda x: np.clip(x, 0, 1)
    hunger, health = clip(senses[:, HUNGER]), clip(senses[:, HEALTH])
    bitten = (senses[:, HURT] > 0).astype(float)
    ate = clip(senses[:, ATE])
    change = lambda x: np.abs(np.diff(x, prepend=x[:1]))
    attack, keep = np.zeros(len(bitten)), 2 ** (-1 / HALF)
    for t, b in enumerate(bitten):
        attack[t] = max(b, attack[t - 1] * keep if t else 0.0)
    return dict(
        attack=attack,
        food_drive=decay(hunger * (0.75 + 0.25 * meal), 8, False),
        danger=decay(np.maximum(bitten, 1 - health), 6, True),
        sudden=decay(np.maximum.reduce((bitten, change(hunger), change(meal))), 2, True),
        comfort=decay(0.5 * health + 0.25 * (1 - hunger) + 0.25 * ate, 10, False),
    )


def play(job):
    """One episode. `mute` lists senses to blank. Returns scores and, for normal play, the memory."""
    out, name, path, place, layout, seed, mute = job
    folder = out / f"{name}-{mute or 'normal'}-{place}-{layout}-{seed}"
    folder.mkdir()
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "world.sqlite3")
    import torch

    from experiments.djepa3a0.state import step

    from .brain import Brain
    from .live import ACTOR, VisualPolicy, install
    from .places import run_in

    torch.set_num_threads(1)
    r = run_in(folder / "live", layout, seed, place, True, snakes=True, monitor=True)
    policy = VisualPolicy(r, ACTOR, path)
    net, seen, states, kept, acts, meals = policy.net, [], [], [], [], []
    torch.manual_seed(7)
    blank = Brain(**net.config).eval()
    old, other = net.forward, []
    past = [None]

    def forward(depth, silk, inner, hidden=None, color=None):
        inner = inner.clone()
        if mute:
            inner[..., HURT] = 0
        if mute == "hurt and health":
            inner[..., HEALTH] = 1
        result, hidden_now = old(depth, silk, inner, hidden, color)
        if not mute:
            seen.append((depth, silk, inner, color))
            kept.append(hidden_now)
            h = hidden_now[0] if net.level else hidden_now
            states.append(h[0, 0].numpy().copy())
            acts.append(int(result["act"][0, 0].argmax()))
            _, past[0] = blank(depth, silk, inner, past[0], color)
            other.append((past[0][0] if net.level else past[0])[0, 0].numpy().copy())
        return result, hidden_now

    net.forward = forward
    choose = policy.choose

    def watch(obs):
        meals.append(float(any(m["remaining"] > 0 for m in obs.get("food_in_view", []))))
        return choose(obs)

    policy.choose = watch
    install(r, policy)
    food = 0.0
    for _ in range(200):
        if ACTOR not in r.world.active:
            break
        for q in step(r):
            if q["actor"] == ACTOR and q["result"].get("consumed"):
                victim = r.world._target(ACTOR, q["result"]["target"])
                food += q["result"]["consumed"] * victim.startswith(("cave_", "rattlesnake", "monitor"))
    bites = sum(v == ACTOR for b in r.beasts for _, v, _ in b.bites)
    score = (name, mute, place, food, bites, float(ACTOR in r.world.active))
    if mute or not seen:
        return score, None
    senses = np.array([s[2][0, 0].numpy() for s in seen])
    # Replay each lone bite with only the feeling of it erased.
    changed = []
    hurt = np.flatnonzero(senses[:, HURT] > 0)
    with torch.no_grad():
        for t in hurt:
            if ((hurt > t) & (hurt <= t + LAGS)).any() or t + LAGS >= len(seen):
                continue
            hidden = kept[t - 1] if t else None
            row = []
            for k in range(LAGS + 1):
                depth, silk, inner, color = seen[t + k]
                if k == 0:
                    inner = inner.clone()
                    inner[..., HURT] = 0
                result, hidden = old(depth, silk, inner, hidden, color)
                row.append(int(result["act"][0, 0].argmax()) != acts[t + k])
            changed.append(row)
    return score, dict(name=name, place=place, senses=senses, memory=np.array(states),
                       random=np.array(other), meal=np.array(meals), changed=np.array(changed))


def ridge(x, y, x2):
    """Fit on x, y with the penalty picked on a held-out fifth, and predict for x2."""
    mean, sd = x.mean(0), x.std(0) + 1e-6
    x, x2 = (x - mean) / sd, (x2 - mean) / sd
    cut = len(x) * 4 // 5

    def fit(a, b, penalty):
        return np.linalg.solve(a.T @ a + penalty * len(a) * np.eye(a.shape[1]), a.T @ (b - b.mean()))

    errors = {p: np.square(x[cut:] @ fit(x[:cut], y[:cut], p) + y[:cut].mean() - y[cut:]).mean()
              for p in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)}
    return x2 @ fit(x, y, min(errors, key=errors.get)) + y.mean()


def rank(score, yes):
    """Chance that a random yes scores above a random no (0.5 is guessing)."""
    order = np.empty(len(score))
    order[score.argsort()] = np.arange(1, len(score) + 1)
    n = yes.sum()
    return (order[yes].sum() - n * (n + 1) / 2) / (n * (len(yes) - n))


def report(lives):
    rng = np.random.default_rng(0)
    names = sorted({x["name"] for x in lives})
    inputs = ("senses", "memory", "random")
    guesses = {}  # (target, input) -> per life, (truth, guess) on turns with no bite now.
    ago = {}
    for name in names:
        mine = [x for x in lives if x["name"] == name]
        for x in mine:
            x["levels"] = levels(x["senses"], x["meal"])
            bitten = x["senses"][:, HURT] > 0
            x["quiet"] = ~bitten
            last, since = -999, []
            for t, b in enumerate(bitten):
                last = t if b else last
                since.append(t - last)
            x["since"] = np.array(since)
        for place in sorted({x["place"] for x in mine}):
            train = [x for x in mine if x["place"] != place]
            test = [x for x in mine if x["place"] == place]
            keep = np.concatenate([x["quiet"] for x in train])
            for i in inputs:
                a = np.concatenate([x[i] for x in train])[keep]
                for target in train[0]["levels"]:
                    y = np.concatenate([x["levels"][target] for x in train])[keep]
                    p = ridge(a, y, np.concatenate([x[i] for x in test]))
                    at = 0
                    for x in test:
                        n = len(x["quiet"])
                        q = x["quiet"]
                        guesses.setdefault((target, i), []).append((x["levels"][target][q], p[at:at + n][q]))
                        if target == "attack":
                            ago.setdefault((name, i), []).append((x["since"][q], p[at:at + n][q]))
                        at += n

    def r2(rows):
        y, p = (np.concatenate(z) for z in zip(*rows))
        return 1 - np.square(y - p).sum() / np.square(y - y.mean()).sum()

    print(f"{len(lives)} episodes, {sum(len(x['quiet']) for x in lives)} turns, "
          f"{sum(int((~x['quiet']).sum()) for x in lives)} with a bite")
    for target in lives[0]["levels"]:
        rows = {i: guesses[target, i] for i in inputs}
        print(f"\n{target}:", *(f"{i} {r2(rows[i]):.2f}" for i in inputs))
        n = len(rows["memory"])
        draws = []
        for _ in range(1000):
            pick = rng.integers(0, n, n)
            draws.append([r2([rows[i][j] for j in pick]) for i in inputs])
        d = np.array(draws)
        for label, z in (("memory", d[:, 1]), ("memory - senses", d[:, 1] - d[:, 0]),
                         ("memory - random", d[:, 1] - d[:, 2])):
            print(f"  {label}: 95% {np.percentile(z, 2.5):+.2f} to {np.percentile(z, 97.5):+.2f}")
    print("\neach brain, attack from memory:", *(
        f"{r2([g for g, x in zip(guesses['attack', 'memory'], order(lives, names)) if x == name]):.2f}"
        for name in names))
    print("\nbitten exactly k turns ago, against never or over 30 turns ago (0.5 is guessing)")
    for k in (1, 2, 3, 4, 6, 8, 10, 15, 20):
        cells = []
        for i in inputs:
            z = []
            for name in names:
                since, p = (np.concatenate(v) for v in zip(*ago[name, i]))
                use = (since == k) | (since > 30)
                z.append(rank(p[use], since[use] == k))
            cells.append(f"{i} {np.mean(z):.2f}")
        print(f"  {k:2}:", *cells)
    changed = np.concatenate([x["changed"] for x in lives if len(x["changed"])])
    print(f"\nerased bites: {len(changed)}. Share of actions that differ, 0 to {LAGS} turns later:",
          *(f"{v:.2f}" for v in changed.mean(0)))


def order(lives, names):
    """The brain behind each held-out life, in the order `report` scores them."""
    return [n for n in names for p in sorted({x["place"] for x in lives if x["name"] == n})
            for x in lives if x["name"] == n and x["place"] == p]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("brains", nargs="+")
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True)
    brains = [x.split("=", 1) for x in a.brains]
    jobs = [(out, n, path, q, g, s, "") for n, path in brains for q in PLACES for g in "ABC"
            for s in range(98501, 98505)]
    more = [(out, n, path, q, g, s, m) for m in ("", "hurt", "hurt and health")
            for n, path in brains for q in PLACES for g in "ABC" for s in range(98601, 98611)]
    with ProcessPoolExecutor(a.workers) as pool:
        lives = [x for _, x in pool.map(play, jobs) if x]
        report(lives)
        rows = [score for score, _ in pool.map(play, more)]
    print("\nplaying with a sense silenced: food hunted, bites from snakes and lizard, alive")
    rng = np.random.default_rng(0)
    table = {}
    for m in ("", "hurt", "hurt and health"):
        # Room set by room set and brain by brain, so differences stay paired.
        table[m] = np.array([np.mean([r[3:] for r in rows if (r[0], r[1], r[2]) == (n, m, q)], 0)
                             for q in PLACES for n, _ in brains])
        print(f"  {m or 'normal':16}", *(f"{v:.2f}" for v in table[m].mean(0)))
    for m in ("hurt", "hurt and health"):
        d = (table[m] - table[""]).reshape(len(PLACES), len(brains), 3).mean(1)
        z = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        print(f"  {m} - normal:", *(f"{v:+.2f} ({lo:+.2f} to {hi:+.2f})" for v, lo, hi in zip(
            d.mean(0), *np.percentile(z, (2.5, 97.5), axis=0))))


if __name__ == "__main__":
    main()
