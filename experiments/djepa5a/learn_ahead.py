"""Train the world model in `ahead.py` on recorded play.

python -m experiments.djepa5a.learn_ahead PLAY BRAIN.pt OUT.pt [--shuffle]

--shuffle trains the control: the same model, but each choice is swapped with one from another moment.
Two sets of rooms are kept out of training and used for the reported errors.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .ahead import TURNS, Ahead, describe
from .brain import Brain
from .earn import GAMMA
from .learn import DEVICE

HELD = ("g7", "w7")  # Rooms the world model never trains on.
BEYOND = 50  # Turns past the horizon that count toward "what lies beyond".
LENGTH = 200  # Turns recorded in a cavern, unless the spider dies.
SCALE = 0.1  # Costs are divided by this.


def load(folder):
    """Every cavern end to end. `end` is the row just past each row's own cavern."""
    parts, held, end, died, n = {k: [] for k in ("state", "fused", "pick", "travel", "aim", "reward")}, [], [], [], 0
    for path in sorted(folder.glob("*.npz")):
        d = np.load(path)
        for k in parts:
            parts[k].append(d[k])
        m = len(d["pick"])
        n += m
        end.append(np.full(m, n))
        held.append(np.full(m, path.stem.split("-")[0] in HELD))
        died.append(np.full(m, bool(d["died"])))
    data = {k: torch.from_numpy(np.concatenate(v)) for k, v in parts.items()}
    return data, *(np.concatenate(x) for x in (held, end, died))


def usable(end, died):
    """Moments far enough from the 200-turn cut-off for every counted turn to be known.

    A death makes later costs known too, but keeping late moments only when they end in death would teach
    the model that late moments are deadly. So the same limit holds for caverns that end in death.
    """
    row = np.arange(len(end))
    start = np.r_[0, np.unique(end)][np.searchsorted(np.unique(end), end)]
    return row + TURNS + BEYOND <= np.where(died, start + LENGTH, end)


def targets(data, end, rows):
    """What really followed. Memory states count only while the cavern lasts. Costs are zero after death."""
    ahead = rows[:, None] + torch.arange(TURNS + BEYOND)
    live = ahead < end[rows][:, None]
    cost = torch.where(live, data["reward"][ahead.clamp(max=len(end) - 1)], 0.0) * GAMMA ** torch.arange(TURNS + BEYOND)
    later = rows[:, None] + 1 + torch.arange(TURNS)
    there = later < end[rows][:, None]
    return data["state"][later.clamp(max=len(end) - 1)].float(), there, cost[:, :TURNS] / SCALE, cost[:, TURNS:].sum(1) / SCALE


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("play", type=Path)
    p.add_argument("brain", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--rate", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    data, held, end, died = load(a.play)
    end_t = torch.from_numpy(end)
    fine = usable(end, died)
    train, val = (torch.from_numpy(np.flatnonzero(fine & x)) for x in (~held, held))
    saved = torch.load(a.brain, weights_only=True)
    net = Brain(**saved["config"])
    net.load_state_dict(saved["state"])
    gru = net.memory.to(DEVICE).requires_grad_(False)
    torch.manual_seed(a.seed)
    model = Ahead(saved["config"]["memory"], saved["config"]["size"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), a.rate, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, a.rate, a.steps, pct_start=0.05)
    spread = data["state"][train[:: max(1, len(train) // 50000)]].float().var(0).clamp(min=1e-4).to(DEVICE)
    dice = torch.Generator().manual_seed(a.seed)

    def run(rows, shuffle):
        order = rows[torch.randperm(len(rows), generator=dice)] if shuffle else rows
        code, seen = describe(data["pick"][order], data["travel"][order].float(), data["aim"][order].float())
        truth = [x.to(DEVICE) for x in targets(data, end_t, rows)]
        now = data["state"][rows].float().to(DEVICE)
        guess = model(gru, now, data["fused"][rows].float().to(DEVICE), code.to(DEVICE), seen.to(DEVICE))
        return now, guess, truth

    def check(shuffle):
        """Error for each turn ahead beside "nothing changes", and how well total worth is predicted."""
        model.eval()
        rows = val[torch.from_numpy(np.random.default_rng(5).choice(len(val), min(len(val), 20480), False))]
        err, still, n, guess, real = 0, 0, 0, [], []
        with torch.no_grad():
            for g in rows.split(1024):
                now, (state, cost, after), (true, there, c, b) = run(g, shuffle)
                err = err + (((state - true) ** 2 / spread).mean(-1) * there).sum(0)
                still = still + (((now[:, None] - true) ** 2 / spread).mean(-1) * there).sum(0)
                n = n + there.sum(0)
                guess.append((cost.sum(1) + after).cpu())
                real.append((c.sum(1) + b).cpu())
        model.train()
        guess, real = torch.cat(guess), torch.cat(real)
        at = [0, 4, 9, 24]
        return dict(error=[round(float(x), 4) for x in (err / n)[at]], unchanged=[round(float(x), 4) for x in (still / n)[at]],
                    worth=round(float(np.corrcoef(guess, real)[0, 1]), 4))

    log, start = [], time.time()
    for i in range(a.steps):
        rows = train[torch.randint(len(train), (a.batch,), generator=dice)]
        _, (state, cost, after), (true, there, c, b) = run(rows, a.shuffle)
        dream = (((state - true) ** 2 / spread).mean(-1) * there).sum() / there.sum()
        loss = dream + 0.2 * ((cost - c) ** 2).mean() + 0.02 * ((after - b) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
        if (i + 1) % 1000 == 0 or i + 1 == a.steps:
            # The control is also asked about true choices, since that is how it would be used.
            log.append(dict(step=i + 1, seconds=round(time.time() - start), **check(False),
                            swapped=check(True)["error"]))
            print(log[-1], flush=True)
    model.cpu()
    torch.save(dict(config=dict(memory=saved["config"]["memory"], size=saved["config"]["size"]), scale=SCALE,
                    state=model.state_dict()), a.out)
    a.out.with_suffix(".json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
