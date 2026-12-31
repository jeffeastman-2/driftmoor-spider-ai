"""Score the hurt-trace test. See PROTOCOL_TRACE.md. Run from the repo root.

python -m experiments.djepa5a.score_trace
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HOME = Path(__file__).parent / "results/trace"
KEYS = ("alive", "hunted", "food", "bites", "bites_100", "snake_bites", "monitor_bites", "bites_spider",
        "empty_bites", "turns", "hunger")
RUNS, KINDS = range(1, 7), ("none", "now", "trace")


def table(folder):
    """Mean of every score by arm and room set: {arm: [room set, score]}."""
    rows, sets = defaultdict(lambda: defaultdict(list)), sorted(folder.glob("*.csv"))
    for path in sets:
        for r in csv.DictReader(path.open()):
            r["hunted"] = sum(float(r["food_" + k]) for k in ("rat", "cricket", "snake", "monitor"))
            r["bites"] = float(r["snake_bites"]) + float(r["monitor_bites"])
            r["bites_100"] = 100 * r["bites"] / float(r["turns"])
            rows[r["arm"]][path].append([float(r[k]) for k in KEYS])
    assert len({len(v) for a in rows.values() for v in a.values()}) == 1
    return {a: np.array([np.mean(v[p], 0) for p in sets]) for a, v in rows.items()}, len(sets)


def main():
    rng = np.random.default_rng(0)
    for name in ("danger", "calm"):
        m, sets = table(HOME / name)
        runs = {k: np.stack([m[f"{k}-{n}"] for n in RUNS]) for k in KINDS}  # [run, room set, score]
        print(f"\n== {name}: {sets} room sets")
        print("".ljust(8), *(k.rjust(8) for k in KEYS))
        for a, x in (("start", np.mean([m[f"start-{i}"] for i in (1, 2, 3)], 0)), ("v3", m["v3"]),
                     *((k, runs[k].mean(0)) for k in KINDS)):
            print(a.ljust(8), *(f"{v:8.3f}" for v in x.mean(0)))
        for a, b in (("trace", "none"), ("trace", "now"), ("now", "none")):
            d = runs[a] - runs[b]
            draws = np.array([d[rng.integers(0, 6, 6)][:, rng.integers(0, sets, sets)].mean((0, 1))
                              for _ in range(10000)])
            low, high = np.percentile(draws, (2.5, 97.5), axis=0)
            print(f"{a} - {b}:", *(f"{k} {d.mean((0, 1))[i]:+.3f} ({low[i]:+.3f}, {high[i]:+.3f})"
                                   for i, k in enumerate(KEYS[:5])))
            print("   survival, run by run:", *(f"{v:+.3f}" for v in d[..., 0].mean(1)))
    print("\nlearned signal: size, and the size of a typical memory-to-action weight for scale")
    for k in ("now", "trace"):
        for n in RUNS:
            if not (HOME / f"{k}-{n}.pt").exists():  # Not kept in the repo, see the README.
                continue
            s = torch.load(HOME / f"{k}-{n}.pt", weights_only=True)["state"]
            tell = s["tell.weight"][:, 0].cpu()
            print(f"  {k}-{n}: {tell.norm():.2f}, pushes action scores by",
                  *(f"{v:+.2f}" for v in s["act.weight"].cpu() @ tell))


if __name__ == "__main__":
    main()
