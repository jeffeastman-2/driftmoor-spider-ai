"""Teach the world model what choices are worth from choices tried side by side in the simulator.

python -m experiments.djepa5a.learn_compare TRIED AHEAD.pt BRAIN.pt OUT.pt

It starts from the trained world model and learns only the differences between choices at the same moment.
Rooms g7 and w7 are kept out and used for the report. One cavern in eight of the rest decides when to stop
and which margin to use.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .ahead import Ahead, describe
from .brain import Brain
from .learn import DEVICE
from .learn_ahead import HELD

MARGINS = (0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)


def load(folder):
    """One row per choice. `moment` ties choices tried at the same moment, and `cavern` ties moments."""
    rows, moment, cavern, place, n = {k: [] for k in ("state", "fused", "pick", "travel", "aim", "worth")}, [], [], [], 0
    for c, path in enumerate(sorted(folder.glob("*.npz"))):
        d = np.load(path)
        many = d["many"]
        for k, v in dict(state=np.repeat(d["memory"], many, 0), fused=np.repeat(d["fused"], many, 0), pick=d["choice"],
                         travel=d["travel"], aim=d["aim"], worth=d["worth"].mean(1)).items():
            rows[k].append(v.astype(np.int64 if k == "pick" else np.float32))
        moment.append(n + np.repeat(np.arange(len(many)), many))
        cavern.append(np.full(many.sum(), c))
        place.append(np.full(many.sum(), path.stem.split("-")[-3]))
        n += len(many)
    return {k: torch.from_numpy(np.concatenate(v)) for k, v in rows.items()}, *(np.concatenate(x) for x in (moment, cavern, place))


def center(x, moment):
    """Each value less the average over its own moment."""
    _, at = np.unique(moment, return_inverse=True)
    at = torch.from_numpy(at).to(x.device)
    total = torch.zeros(int(at.max()) + 1, device=x.device)
    return x - (total.index_add(0, at, x) / total.index_add(0, at, torch.ones_like(x)))[at]


def gains(guess, worth, moment, margin):
    """What following the guess gains over the brain's own choice, which comes first, at each moment."""
    first = np.flatnonzero(np.r_[True, moment[1:] != moment[:-1]])
    out, left = np.zeros(len(first)), np.zeros(len(first), bool)
    for i, (a, b) in enumerate(zip(first, np.r_[first[1:], len(moment)])):
        j = a + guess[a:b].argmax()
        if guess[j] - guess[a] > margin:
            out[i], left[i] = worth[j] - worth[a], True
    return out, left, first


def interval(top, bottom, group, draws=10000):
    """95% range of sum(top) / sum(bottom), resampling whole caverns."""
    ids, at = np.unique(group, return_inverse=True)
    a, b = np.bincount(at, top), np.bincount(at, bottom)
    pick = np.random.default_rng(0).integers(0, len(ids), (draws, len(ids)))
    return [round(float(x), 5) for x in np.percentile(a[pick].sum(1) / np.maximum(b[pick].sum(1), 1e-9), (2.5, 97.5))]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("tried", type=Path)
    p.add_argument("ahead", type=Path)
    p.add_argument("brain", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--passes", type=int, default=12)
    p.add_argument("--rate", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    data, moment, cavern, place = load(a.tried)
    test = np.isin(place, HELD)
    val = ~test & (cavern % 8 == 0)
    train = ~test & ~val
    saved, brain = torch.load(a.ahead, weights_only=True), torch.load(a.brain, weights_only=True)
    net = Brain(**brain["config"])
    net.load_state_dict(brain["state"])
    gru = net.memory.to(DEVICE).requires_grad_(False)
    torch.manual_seed(a.seed)
    model = Ahead(**saved["config"]).to(DEVICE)
    model.load_state_dict(saved["state"])
    model.after.requires_grad_(False)  # Tried futures end at the last turn, so nothing beyond it is learned.
    unit = float(center(data["worth"][train], moment[train]).std())

    def guess(rows):
        code, seen = describe(data["pick"][rows], data["travel"][rows], data["aim"][rows])
        x = [v.to(DEVICE) for v in (data["state"][rows], data["fused"][rows], code, seen)]
        return model(gru, *x)[1].sum(1) * saved["scale"]

    def everywhere(mask):
        model.eval()
        with torch.no_grad():
            out = torch.cat([guess(torch.from_numpy(g)).cpu() for g in np.array_split(np.flatnonzero(mask), max(1, mask.sum() // 4096))])
        model.train()
        return out

    def score(mask):
        g, y = center(everywhere(mask), moment[mask]), center(data["worth"][mask], moment[mask])
        return g.numpy(), y.numpy()

    def report(mask, margin):
        g, y = score(mask)
        gain, left, first = gains(g, y, moment[mask], margin)
        where = cavern[mask]
        return dict(match=round(float(np.corrcoef(g, y)[0, 1]), 4), slope=round(float((g * y).sum() / (g * g).sum()), 4),
                    slope_range=interval(g * y, g * g, where), margin=margin, gain=round(float(gain.mean()), 5),
                    gain_range=interval(gain, np.ones(len(gain)), where[first]), left=round(float(left.mean()), 4), moments=len(gain))

    before = report(test, 0.05)
    opt = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad], a.rate, weight_decay=0.05)
    spots, dice = np.unique(moment[train]), np.random.default_rng(a.seed)
    starts, stops = np.searchsorted(moment, spots), np.searchsorted(moment, spots, "right")
    best, keep, log = np.inf, None, []
    for n in range(a.passes):
        for g in np.array_split(dice.permutation(len(spots)), max(1, len(spots) // 128)):
            rows = np.concatenate([np.arange(starts[i], stops[i]) for i in g])
            y = center(data["worth"][rows].to(DEVICE), moment[rows])
            loss = ((center(guess(torch.from_numpy(rows)), moment[rows]) - y) / unit).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        g, y = score(val)
        miss = float(((g - y) ** 2).mean() / (y**2).mean())
        log.append(dict(done=n + 1, train=round(loss.item(), 4), miss=round(miss, 4), match=round(float(np.corrcoef(g, y)[0, 1]), 4)))
        print(log[-1], flush=True)
        if miss < best:
            best, keep = miss, copy.deepcopy(model.state_dict())
    model.load_state_dict(keep)
    g, y = score(val)
    margin = max(MARGINS, key=lambda m: gains(g, y, moment[val], m)[0].mean())
    result = dict(before=before, chosen=report(val, margin), held_out=report(test, margin), log=log)
    print({k: result[k] for k in ("before", "chosen", "held_out")}, flush=True)
    a.out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    # Predictions past the last turn were not learned here, so they are switched off.
    for x in (model.after[-1].weight, model.after[-1].bias):
        torch.nn.init.zeros_(x)
    torch.save(dict(config=saved["config"], scale=saved["scale"], state={k: v.cpu() for k, v in model.state_dict().items()}), a.out)


if __name__ == "__main__":
    main()
