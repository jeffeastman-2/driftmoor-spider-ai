"""Time one-step interventions followed by frozen 2G.3 behavior."""

import argparse
import json
from pathlib import Path
from time import perf_counter as timer

from experiments.djepa2g4.policy import offer, scene

from .state import first_hatch, fork, freeze, restore, start, step

HERE = Path(__file__).resolve().parent


def capture(r):
    brood = next(
        set(e["children"])
        for e in r.world.lifecycle_events
        if e["event"] == "egg_sac_hatched"
    )
    saved = {}

    def before(*decision):
        cid, obs, cmd, young, _, _ = decision
        if saved or not young or cid not in brood:
            return
        tracks = {v for k, v in r.world.tokens[cid].items() if k in brood and k != cid}
        option = offer(obs, scene(obs, tracks), cmd)
        if not option:
            return
        t = timer()
        blob = freeze(r, decision)
        saved.update(blob=blob, seconds=timer() - t, alternative=option[1], actor=cid)

    for _ in range(20):
        rows = step(r, before)
        if saved:
            return saved, rows
    raise RuntimeError("No eligible departure within 20 rounds of first hatch")


def forecast(saved, h, draw, change):
    t = timer()
    branch, rows = fork(
        saved["blob"], draw=draw, alternative=saved["alternative"] if change else None
    )
    for _ in range(h - 1):
        rows = step(branch)
    return timer() - t, branch, rows


def bench(out, g, seed, repeats):
    folder = out / f"{g}-{seed}"
    folder.mkdir(parents=True)
    live = start(folder / "live", g, seed)
    path = folder / "hatch.bin"
    hatch = first_hatch(live, path)
    result = dict(group=g, seed=seed, hatch=hatch, timings=[])
    if hatch is None:
        return result
    t = timer()
    r, _ = restore(path.read_bytes())
    result.update(
        restore=timer() - t, size=path.stat().st_size, juveniles=len(r.world.juveniles)
    )
    saved, rows = capture(r)
    result.update(capture=saved["seconds"], turn=r.round, actor=saved["actor"])
    replay, copy = fork(saved["blob"], draw=None)
    assert rows == copy
    assert r.world.positions == replay.world.positions
    for draw in range(repeats):
        for h in (10, 25, 100):
            times = {}
            for change in (bool(draw % 2), not bool(draw % 2)):
                seconds, branch, _ = forecast(saved, h, draw, change)
                assert branch.round == r.round + h - 1
                times["depart" if change else "continue"] = seconds
            result["timings"].append(dict(horizon=h, draw=draw, **times))
            print(g, h, draw, times, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=691)
    p.add_argument("--out", type=Path, default=HERE / "runs")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("At least one paired draw is required")
    for g in "ABC":
        data = bench(args.out, g, args.seed, args.repeats)
        (args.out / f"{g}-{args.seed}/timing.json").write_text(
            json.dumps(data, indent=2)
        )
