"""Private-observation ten-turn model. No simulator dependencies at inference."""

import argparse
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F

from .corpus import HERE, TEST, protocol, save


def vector(row, conditioned):
    return [row["state"] + (a if conditioned else []) for a in row["actions"]]


def raw_targets(row):
    scale = 4 if row["juvenile"] else 1
    return torch.tensor(
        [
            [
                [
                    float(food > 0),
                    scale * food,
                    hunger,
                    end if end is not None else -1.0,
                ]
                for food, hunger, end in pair
            ]
            for pair in row["targets"]
        ]
    )


def net(width):
    return nn.Sequential(
        nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 4)
    )


def decode(logits):
    # Food is nonnegative and may exceed one adult-equivalent portion.
    return torch.cat(
        (
            logits[..., 0:1].sigmoid(),
            F.softplus(logits[..., 1:2]),
            logits[..., 2:].sigmoid(),
        ),
        dim=-1,
    )


def loss(logits, y):
    out = decode(logits)
    p = F.binary_cross_entropy_with_logits(logits[..., 0], y[..., 0])
    base = (out[..., 1:3] - y[..., 1:3]).square().mean((0, 1)).sum()
    valid = y[..., 3] >= 0
    end = ((out[..., 3] - y[..., 3]).square() * valid).sum() / valid.sum().clamp(min=1)
    diff = (out[..., 1:3] - y[..., 1:3]).diff(dim=1).square().mean((0, 1)).sum()
    return p + base + end + diff


def scale(x, mu, sd):
    return ((x - mu) / sd).clamp(-5, 5)


def fit(rows, conditioned):
    if any(r["seed"] in TEST for r in rows):
        raise ValueError("Test seed in training set")
    x = torch.tensor([vector(r, conditioned) for r in rows], dtype=torch.float32)
    mu = x.mean((0, 1))
    sd = x.std((0, 1), unbiased=False)
    sd[sd < 1e-6] = 1.0
    x = scale(x, mu, sd)
    y = torch.stack([raw_targets(r).mean(0) for r in rows])
    members = []
    for seed in range(310, 315):
        torch.manual_seed(seed)
        m = net(x.shape[-1])
        opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.01)
        for _ in range(100):
            for i in torch.randperm(len(x)).split(64):
                opt.zero_grad()
                error = loss(m(x[i]), y[i])
                error.backward()
                opt.step()
        members.append(m.state_dict())
    return dict(mu=mu, sd=sd, members=members, conditioned=conditioned)


@torch.no_grad()
def predict(model, rows):
    x = torch.tensor(
        [vector(r, model["conditioned"]) for r in rows], dtype=torch.float32
    )
    x = scale(x, model["mu"], model["sd"])
    pred = []
    for params in model["members"]:
        m = net(x.shape[-1])
        m.load_state_dict(params)
        pred.append(decode(m.eval()(x)))
    samples = torch.stack(pred).double()
    utility = 0.5 * (samples[..., 1] + 1 - samples[..., 2])
    diffs = utility[:, :, 1] - utility[:, :, 0]
    return [
        dict(
            predictions=est.tolist(),
            spread=std.tolist(),
            delta=float(d.mean()),
            delta_sd=float(d.std()),
            choice=int(d.mean() > 1e-9),
        )
        for est, std, d in zip(samples.mean(0), samples.std(0), diffs.T, strict=True)
    ]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train():
    torch.set_num_threads(1)
    rows = json.loads((HERE / "train.json").read_text())
    print(
        "hunts",
        len(rows),
        "action outcomes",
        2 * sum(len(r["targets"]) for r in rows),
        flush=True,
    )
    models = {k: fit(rows, k == "conditioned") for k in ("conditioned", "agnostic")}
    torch.save(
        dict(protocol=protocol(), train=digest(HERE / "train.json"), models=models),
        HERE / "model.pt",
    )


def freeze():
    torch.set_num_threads(1)
    model = torch.load(HERE / "model.pt", map_location="cpu", weights_only=True)
    assert model["protocol"] == protocol() and model["train"] == digest(
        HERE / "train.json"
    )
    rows = json.loads((HERE / "test.json").read_text())
    assert all("targets" not in r and r["seed"] in TEST for r in rows)
    models = {k: predict(m, rows) for k, m in model["models"].items()}
    assert all(p["delta"] == 0 for p in models["agnostic"])
    save(
        HERE / "predictions.json",
        dict(
            model=digest(HERE / "model.pt"), test=digest(HERE / "test.json"), **models
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["train", "freeze"])
    args = parser.parse_args()
    (train if args.task == "train" else freeze)()
