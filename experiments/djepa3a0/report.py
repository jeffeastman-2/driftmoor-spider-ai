"""Summarize measured wall time, with the paired action as the unit of cost."""

import argparse
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def report(root, seed, out):
    runs = []
    for g in "ABC":
        folder = root / f"{g}-{seed}"
        timing = json.loads((folder / "timing.json").read_text())
        if timing["hatch"] is None:
            runs.append(dict(timing=timing))
            continue
        check = json.loads((folder / "verification.json").read_text())
        if (check["layout"], check["seed"], check["hatch"], check["decision"]) != (
            g,
            seed,
            timing["hatch"],
            timing["turn"],
        ):
            raise ValueError("Replay and benchmark cases differ")
        runs.append(dict(timing=timing, verification=check))
    out.mkdir(exist_ok=True, parents=True)
    (out / "measurements.json").write_text(json.dumps(runs, indent=2) + "\n")
    lines = [
        "# dJEPA-3A.0 · Replay and forecast cost",
        "",
        f"Seed {seed}. Each disk restore was compared with a fresh uninterrupted 2G.3 run in a separate invocation. The forecast starts with the remainder of the decision turn.",
        "",
        "| Layout | Hatch | Decision | Disk replay turns | Fork replay turns | Snapshot KiB | Read + restore ms | Capture ms | Archived population matched |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    samples = []
    for case in runs:
        t = case["timing"]
        g = t["group"]
        if t["hatch"] is None:
            lines.append(f"| {g} | No hatch | — | — | — | — | — | — | — |")
            continue
        v = case["verification"]
        lines.append(
            f"| {g} | {t['hatch']} | {t['turn']} | {v['restored_rounds']} | {v['fork_rounds']} | {t['size'] / 1024:.1f} | {1000 * t['restore']:.2f} | {1000 * t['capture']:.2f} | {'Yes' if v['archived_population'] else 'Unavailable'} |"
        )
        samples.extend(dict(layout=g, **s) for s in t["timings"])
    lines += [
        "",
        "## Measured wall time in seconds",
        "",
        "One pair evaluates the proposed action and one outward step with the same draw. Each branch includes restoring the in-memory decision and reseeding. Capturing that decision is a separate one-time cost. The last three columns show median pair times by layout.",
        "",
        "| Horizon | Pairs | Median branch | Median pair | Pair range | A | B | C |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for h in (10, 25, 100):
        rows = [s for s in samples if s["horizon"] == h]
        if not rows:
            continue
        branches = [r[k] for r in rows for k in ("continue", "depart")]
        pairs = [r["continue"] + r["depart"] for r in rows]
        layouts = []
        for g in "ABC":
            costs = [n for n, r in zip(pairs, rows, strict=True) if r["layout"] == g]
            layouts.append(f"{median(costs):.3f}" if costs else "—")
        lines.append(
            f"| {h} | {len(rows)} | {median(branches):.3f} | {median(pairs):.3f} | {min(pairs):.3f}–{max(pairs):.3f} | "
            + " | ".join(layouts)
            + " |"
        )
    lines += [
        "",
        "A single first-brood decision per layout limits generalization. Each timing is a separate rollout. In a planner, readings at 10 and 25 can come from the same 100-turn trajectory. Costs depend on population and machine load. These timings measure feasibility only.",
        "",
        "[Raw timings and replay counts](measurements.json)",
    ]
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "runs")
    p.add_argument("--seed", type=int, default=691)
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    report(args.root, args.seed, args.out)
