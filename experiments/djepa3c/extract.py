"""Export private, pre-execution feature blocks from trusted 3B.1 forks."""

import json
import math
from pathlib import Path

from experiments.djepa3a0.state import restore
from experiments.djepa3b.run import offer
from experiments.djepa3b1.run import SEEDS, length
from spider_sim.lifecycle_model import FEATURE_NAMES, features

HERE = Path(__file__).resolve().parent


def encode(obs, track, commands):
    own = obs["self"]
    angle = math.radians(own["heading_deg"])
    q = next(
        c for c in obs["contacts"] if c["modality"] == "vision" and c["track"] == track
    )
    x, y, z = q["relative_position_ft"]
    sensory = [
        v
        for n, v in zip(
            FEATURE_NAMES, features(dict(obs, last_result=None)), strict=True
        )
        if not n.startswith("last_")
    ]
    sensory.extend(
        [
            math.hypot(x, y),
            z,
            *q["body_dimensions_ft"],
            math.sin(math.atan2(y, x) - angle),
            math.cos(math.atan2(y, x) - angle),
        ]
    )
    proposals = []
    for cmd in commands:
        moving = cmd["action"] == "move"
        a = math.radians(cmd.get("heading_deg", own["heading_deg"]))
        d = length(cmd, own["speed_ft"])
        proposals.extend(
            [float(cmd["action"] == k) for k in ("attack", "move", "wait")]
            + [d, math.sin(a - angle) * moving, math.cos(a - angle) * moving]
        )
        sensory.extend(
            [
                math.hypot(x - d * math.cos(a), y - d * math.sin(a)),
                math.cos(a - math.atan2(y, x)) * moving,
            ]
        )
    return proposals, sensory


def extract(root):
    rows = []
    for seed in SEEDS:
        for g in "ABC":
            folder = root / f"{g}-{seed}"
            r, d = restore((folder / "decision.bin").read_bytes())
            cid, obs, cmd, *_ = d
            p = r.policies[cid]
            track = p.hunter.task.track
            alt = offer(obs, cmd, track)
            meta = json.loads((folder / "case.json").read_text())
            assert (cid, r.round + 1, cmd, alt) == (
                meta["actor"],
                meta["turn"],
                meta["original"],
                meta["alternative"],
            )
            actions, senses = encode(obs, track, [cmd, alt])
            rows.append(
                dict(
                    seed=seed,
                    layout=g,
                    actions=actions,
                    senses=senses,
                    lifecycle=p.hidden.flatten().tolist(),
                    pursuit=p.hunter.hidden.flatten().tolist(),
                )
            )
    return rows


if __name__ == "__main__":
    rows = extract(HERE.parent / "djepa3b1/runs")
    (HERE / "features.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    print(
        len(rows),
        {k: len(rows[0][k]) for k in ("actions", "senses", "lifecycle", "pursuit")},
    )
