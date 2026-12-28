"""Replay trusted local hatch snapshots against fresh uninterrupted 2G.3 runs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .benchmark import HERE, capture
from .state import fork, restore, start, step, torch


def check(a, b):
    assert a.round == b.round
    x, y = a.world, b.world
    for field in (
        "positions",
        "active",
        "orientations",
        "elapsed_seconds",
        "hunger",
        "food",
        "juveniles",
        "egg_sacs",
        "lifecycle_events",
        "tokens",
        "last_results",
        "contact_ids",
        "web_signals",
        "incoming_damage",
        "mate_cooldown",
    ):
        assert getattr(x, field) == getattr(y, field), (a.round, field)
    for k in x.config.items:
        assert x.config.items[k].state == y.config.items[k].state, (a.round, k)
    for k in x.active:
        assert (
            x.config.characters[k].character.current_hp
            == y.config.characters[k].character.current_hp
        )
    for first, second in [(x, y), (x.treatment, y.treatment)]:
        for name in ("random", "spawn_random", "rng", "sex_rng"):
            if hasattr(first, name):
                assert (
                    getattr(first, name).getstate() == getattr(second, name).getstate()
                )
    assert x.messengers.metrics() == y.messengers.metrics()
    if x.sources:
        assert x.sources.events == y.sources.events
    for k, p in a.policies.items():
        q = b.policies[k]
        if hasattr(p, "random"):
            assert p.random.getstate() == q.random.getstate()
        if k in x.spiders and k in x.active:
            assert (
                p.hunter.locomotion.random.getstate()
                == q.hunter.locomotion.random.getstate()
            )
            for m, n in [(p, q), (p.hunter, q.hunter)]:
                if isinstance(m.hidden, torch.Tensor):
                    assert torch.equal(m.hidden, n.hidden), (a.round, k)
                else:
                    assert m.hidden is n.hidden is None


def verify(folder, g, seed, limit=1000):
    if not __debug__:
        raise RuntimeError("Replay verification requires assertions enabled")
    with TemporaryDirectory() as tmp:
        live = start(Path(tmp) / "live", g, seed)
        data = (folder / "hatch.bin").read_bytes()
        restored, _ = restore(data)
        assert restored.seed == seed
        pop = []

        def advance():
            rows = step(live)
            pop.append(len(live.world.active.intersection(live.world.spiders)))
            return rows

        while live.round < restored.round:
            advance()
            if any(
                e["event"] == "egg_sac_hatched" for e in live.world.lifecycle_events
            ):
                break
        check(live, restored)
        hatch = live.round
        probe, _ = restore(data)
        saved, expected = capture(probe)
        branch, rows = fork(saved["blob"], draw=None)
        assert rows == expected
        check(probe, branch)
        decision = branch.round
        while live.round < limit:
            original = advance()
            assert original == step(restored), (g, live.round, "checkpoint")
            check(live, restored)
            if decision <= live.round < decision + 100:
                assert original == (rows if live.round == decision else step(branch)), (
                    g,
                    live.round,
                    "fork",
                )
                check(live, branch)
            if live.round % 100 == 0:
                print(g, live.round, flush=True)
        ref = HERE.parent / f"djepa2g3/runs/growth/{g}/{g}-{seed}/summary.json"
        if ref.exists():
            assert pop == json.loads(ref.read_text())["population"][:limit]
        return dict(
            layout=g,
            seed=seed,
            hatch=hatch,
            through=limit,
            restored_rounds=limit - hatch,
            decision=decision,
            fork_rounds=min(100, limit - decision + 1),
            archived_population=ref.exists(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=list("ABC"))
    p.add_argument("--seed", type=int, default=691)
    p.add_argument("--out", type=Path, default=HERE / "runs")
    args = p.parse_args()
    folder = args.out / f"{args.group}-{args.seed}"
    case = json.loads((folder / "timing.json").read_text())
    if case["hatch"] is None:
        print("No hatch in this run, no checkpoint to verify.")
        raise SystemExit(0)
    result = verify(folder, args.group, args.seed)
    (folder / "verification.json").write_text(json.dumps(result, indent=2))
