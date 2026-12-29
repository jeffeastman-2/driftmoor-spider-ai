"""Export compact training records or outcome-free private test inputs."""

import argparse
import csv
import json
from pathlib import Path

from .corpus import HERE, TEST, TRAIN, protocol, save


def inputs(features, juvenile):
    # 3C appended two geometry features per candidate to current perception.
    obs = features["senses"]
    state = (
        obs[:-4] + features["lifecycle"] + features["pursuit"] + [int(bool(juvenile))]
    )
    actions = [
        features["actions"][6 * i : 6 * i + 6] + obs[-4:][2 * i : 2 * i + 2]
        for i in (0, 1)
    ]
    assert len(state) == 202 and all(len(a) == 8 for a in actions)
    return dict(state=state, actions=actions, juvenile=bool(juvenile))


def target(v):
    return [
        float(v["food"]),
        float(v["hunger"]),
        float(v["end"]) if "end" in v else None,
    ]


def archive():
    source = HERE.parent / "djepa3b1/results"
    with (source / "hunts.csv").open() as f:
        hunts = {(int(x["seed"]), x["layout"]): x for x in csv.DictReader(f)}
    with (source / "draws.csv").open() as f:
        draws = {
            (int(x["seed"]), x["layout"], int(x["draw"]), int(x["action"])): target(x)
            for x in csv.DictReader(f)
        }
    for row in json.loads((HERE.parent / "djepa3c/features.json").read_text()):
        s, g = row["seed"], row["layout"]
        c = hunts[s, g]
        yield dict(
            seed=s,
            layout=g,
            turn=int(c["turn"]),
            **inputs(row, c["juvenile"] == "True"),
            targets=[[draws[s, g, d, a] for a in (0, 1)] for d in range(25)],
        )


def features_at(folder, name, c):
    from experiments.djepa3a0.state import restore
    from experiments.djepa3b.run import offer
    from experiments.djepa3c.extract import encode

    r, d = restore((folder / f"{name}.bin").read_bytes())
    cid, obs, cmd, young, _, _ = d
    p = r.policies[cid]
    track = p.hunter.task.track
    alt = offer(obs, cmd, track)
    assert (r.round + 1, cid, cmd, alt) == (
        c["turn"],
        c["actor"],
        c["original"],
        c["alternative"],
    )
    assert bool(young) == (cid in c["young"])
    actions, senses = encode(obs, track, [cmd, alt])
    return inputs(
        dict(
            actions=actions,
            senses=senses,
            lifecycle=p.hidden.flatten().tolist(),
            pursuit=p.hunter.hidden.flatten().tolist(),
        ),
        young,
    )


def export(root, split):
    assert (root / "protocol.sha256").read_text() == protocol()
    train = split == "train"
    rows = list(archive()) if train else []
    for s in TRAIN if train else TEST:
        for g in "ABC":
            folder = root / f"{g}-{s}"
            assert (folder / ("done" if train else "sampled")).exists(), folder
            for name in list(map(str, range(8))) if train else ["decision"]:
                meta = folder / f"{name}.json"
                if not meta.exists():
                    continue
                c = json.loads(meta.read_text())
                if not c["turn"]:
                    continue
                assert (s, g) == (c["seed"], c["group"])
                item = dict(
                    seed=s, layout=g, turn=c["turn"], **features_at(folder, name, c)
                )
                if train:
                    item["targets"] = [
                        [
                            target(v)
                            for v in json.loads(
                                (folder / f"{name}-{d}.json").read_text()
                            )
                        ]
                        for d in range(4)
                    ]
                else:
                    item["commands"] = {
                        k: c[k] for k in ("original", "alternative", "speed")
                    }
                rows.append(item)
    assert all((x["seed"] in TEST) != train for x in rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument("--root", type=Path, default=HERE / "runs")
    args = parser.parse_args()
    rows = export(args.root, args.split)
    save(HERE / (args.split + ".json"), rows)
    print(args.split, len(rows))
