"""Train and score one arm on recorded decisions.

python -m experiments.djepa5a.learn CORPUS OUT ARM [--steps 1200]

history  retina, internal senses and memory
frame    the same, with memory cleared before every decision
blind    history with the retina blanked
color, depth, dark   the same size of network: with color, without it, and blind
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .brain import ACTIONS, STEPS, Brain, center, column
from .record import INNER, THINGS

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
WEIGHTS = torch.tensor([1.0, 0.5, 2.0, 2.0, 1.0])  # Bites are about 1% of decisions.
PAINTED = {k: dict(paint=True, color=k == "color", senses=len(INNER))
           for k in ("color", "depth", "dark")}
# Every sense so far, learned together from the start.
PAINTED["all"] = dict(PAINTED["color"], touch=True, feel=True)
TURN = 3.0  # Most moves go straight on, so a real turn counts for more.


def load(*folders, sighted=False, color=True, feel=False):
    """Concatenate caverns. Return arrays plus one index array per spider's life.

    `sighted` drops the direction target when v3 was chasing prey no ray touched.
    With `feel`, prey whose steps could be felt keeps its target.
    """
    # Leaving paint out for brains that ignore it halves the memory.
    parts, lives, start = [], [], 0
    for path in sorted(p.parent for f in folders for p in f.glob("*/answers.npz")):
        a = np.load(path / "answers.npz")
        silk = np.unpackbits(np.load(path / "silk.npy"), axis=1, count=4500)
        parts.append(dict(
            depth=np.load(path / "depth.npy"), silk=silk,
            **({"color": np.load(path / "color.npy")} if color and (path / "color.npy").exists() else {}),
            inner=np.load(path / "inner.npy"), kind=a["kind"], aim=a["aim"],
            prey=a["prey"], things=a["things"], hunt=a["goal"] == "hunt",
            cavern=np.full(len(a["kind"]), len(parts)),
            felt=a["felt"] if "felt" in a else np.zeros(len(a["kind"]), bool),
        ))
        for cid in np.unique(a["actor"]):
            index = np.flatnonzero(a["actor"] == cid)
            assert (np.diff(a["turn"][index]) == 1).all()
            lives.append(index + start)
        start += len(a["kind"])
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if sighted:
        chase = data["hunt"] & (data["kind"] == 1) & (data["prey"][:, 3] == 0)
        if feel:
            chase &= ~data["felt"]
        data["aim"][chase, 0] = np.nan
    return data, lives


def batch(data, index):
    """index: [batch, time], with -1 for padding."""
    i = np.maximum(index, 0)
    get = lambda k, t=np.float32: torch.from_numpy(data[k][i].astype(t)).to(DEVICE)
    out = dict(depth=get("depth") / 65535, silk=get("silk"), inner=get("inner"),
               kind=get("kind", np.int64), aim=get("aim"), prey=get("prey"),
               things=get("things"))
    if "color" in data:
        out["color"] = get("color") / 255
    out["mask"] = torch.from_numpy(index >= 0).to(DEVICE)
    return out


def loss(out, b):
    m = b["mask"]
    kind, aim, prey = b["kind"], b["aim"], b["prey"]
    known = m & (kind < len(ACTIONS))
    total = F.cross_entropy(out["act"][known], kind[known], weight=WEIGHTS.to(DEVICE))
    seen = (prey[..., 3] > 0).float()
    total = total + F.binary_cross_entropy_with_logits(out["prey"][m], seen[m])
    # Naming what is in view teaches the eyes directly. Few columns hold anything.
    total = total + 4 * F.binary_cross_entropy_with_logits(
        out["things"][m], b["things"][m], pos_weight=torch.tensor(4.0, device=DEVICE))
    move = m & (kind == 1)
    size = (aim[..., 2:3].nan_to_num() - torch.tensor(STEPS, device=DEVICE)).abs().argmin(-1)
    total = total + 0.5 * F.cross_entropy(out["step"][move], size[move], reduction="sum") / m.sum()
    for name, on, way in (
        ("travel", move & aim[..., 0].isfinite(), aim[..., 0]),
        ("aim", m & (kind >= 2) & (kind < 5), aim[..., 0]),
        ("prey_way", m & (prey[..., 2] <= 30), prey[..., 0]),
    ):
        # Average over the whole batch, so a rare action has a small but steady pull.
        ce = F.cross_entropy(out[name][on], column(way[on].nan_to_num()), reduction="none")
        if name == "travel":
            ce = ce * torch.where(way[on].abs() > 30, TURN, 1.0)
        total = total + (1.0 if name == "travel" else 0.5) * ce.sum() / m.sum()
    return total


@torch.no_grad()
def predict(net, data, lives, frame, group=12):
    """Run every life from birth, carrying memory exactly as a live spider would."""
    net.eval()
    n = len(data["kind"])
    out = dict(act=np.zeros((n, len(ACTIONS)), np.float32), prey=np.zeros(n, np.float32),
               things=np.zeros((n, 90, len(THINGS)), np.float32),
               **{k: np.zeros(n, np.float32) for k in ("travel", "aim", "prey_way")})
    total = count = 0.0
    lives = sorted(lives, key=len)
    for g in range(0, len(lives), group):
        chunk = lives[g:g + group]
        width = max(map(len, chunk))
        index = np.full((len(chunk), width), -1)
        for row, life in zip(index, chunk):
            row[:len(life)] = life
        hidden = None
        for t in range(0, width, 50):
            part = index[:, t:t + 50]
            if frame:
                part = part.reshape(-1, 1)
                hidden = None
            b = batch(data, part)
            p, hidden = net(b["depth"], b["silk"], b["inner"], hidden, b.get("color"))
            k = part >= 0
            if k.any() and (b["kind"][b["mask"]] < 5).any():
                total += float(loss(p, b)) * k.sum()
                count += k.sum()
            for name in out:
                v = p[name].argmax(-1) if name in ("travel", "aim", "prey_way") else p[name]
                v = center(v) if name in ("travel", "aim", "prey_way") else v
                out[name][part[k]] = v.float().cpu().numpy()[k]
    return total / count, out


def windows(rng, lives, length, size):
    """Random stretches of life. Weighting by sqrt(turns) keeps crowds from dominating."""
    odds = np.sqrt([len(x) for x in lives])
    index = np.full((size, length), -1)
    for row, k in zip(index, rng.choice(len(lives), size, p=odds / odds.sum())):
        life = lives[k]
        # Often start at birth so an empty memory is familiar.
        t = 0 if rng.random() < 0.2 else rng.integers(max(1, len(life) - length + 1))
        row[:len(life[t:t + length])] = life[t:t + length]
    return index


def update(net, opt, b):
    net.train()
    value = loss(net(b["depth"], b["silk"], b["inner"], color=b.get("color"))[0], b)
    opt.zero_grad()
    value.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return value


def off(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def auc(score, label):
    rank = np.argsort(np.argsort(score)) + 1
    p = label.sum()
    return float((rank[label].sum() - p * (p + 1) / 2) / (p * (~label).sum()))


def share(hit, on):
    """Fraction of selected rows that hit, with the count. None when there are none."""
    return [round(float(hit[on].mean()), 4) if on.any() else None, int(on.sum())]


def score(data, out):
    """Each direction score sits beside "ahead", the score for always pointing forward."""
    kind, aim, prey = data["kind"], data["aim"][:, 0], data["prey"]
    gap, rays, chosen = prey[:, 2], prey[:, 3], out["act"].argmax(1)
    known = kind < 5
    s = dict(
        prey_in_view_auc=auc(out["prey"], rays > 0),
        column_auc={k: auc(out["things"][..., i].ravel(), data["things"][..., i].ravel())
                    for i, k in enumerate(THINGS)},
        recall={a: share(chosen == i, kind == i) for i, a in enumerate(ACTIONS) if i},
        precision={a: share(kind == i, known & (chosen == i))
                   for i, a in enumerate(ACTIONS) if i},
    )

    def pointing(name, guess, truth, on, limit):
        s[name] = share(off(guess, truth) <= limit, on)
        s[name + "_ahead"] = share(off(0, truth) <= limit, on)

    for lo, hi in ((0, 10), (10, 20), (20, 30)):
        near = (gap >= lo) & (gap < hi)
        for label, k in (("seen", near & (rays > 0)), ("hidden", near & (rays == 0))):
            pointing(f"prey_way_{lo}_{hi}_{label}", out["prey_way"], prey[:, 0], k, 15)
    pointing("bite_aim", out["aim"], aim, kind == 2, 15)
    hunt = data["hunt"] & (kind == 1)
    for label, k in (("seen", rays > 0), ("beyond_30ft", gap > 30), ("no_prey", np.isnan(gap))):
        pointing(f"hunt_travel_{label}", out["travel"], aim, hunt & k, 30)
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=("history", "frame", "blind", *PAINTED))
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    train, lives = load(a.corpus / "train")
    val, val_lives = load(a.corpus / "val")
    frame = a.arm == "frame"
    net = Brain(see=a.arm not in ("blind", "dark"), **PAINTED.get(a.arm, {})).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps)
    length, size = (1, 1024) if frame else (32, 32)
    best, path = np.inf, a.out / f"{a.arm}-{a.seed}.pt"
    for step in range(1, a.steps + 1):
        value = update(net, opt, batch(train, windows(rng, lives, length, size)))
        plan.step()
        if step % (a.steps // 6) == 0:
            v, _ = predict(net, val, val_lives, frame)
            print(a.arm, step, round(value.item(), 3), "val", round(v, 3), flush=True)
            if v < best:
                best = v
                torch.save(dict(config=net.config, frame=frame, state=net.state_dict()), path)
    net.load_state_dict(torch.load(path, weights_only=True)["state"])
    test, test_lives = load(a.corpus / "test")
    _, out = predict(net, test, test_lives, frame)
    result = dict(arm=a.arm, seed=a.seed, steps=a.steps, val_loss=best, test=score(test, out))
    (a.out / f"{a.arm}-{a.seed}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
