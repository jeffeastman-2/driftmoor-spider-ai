"""Compare post-turn images and ecological censuses on paired trusted archives."""

from concurrent.futures import ProcessPoolExecutor
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
from experiments.djepa4a3.inspect_frames import containers, origin
from experiments.djepa4a3.report import read, save


def measure(folder, mode):
    layout, seed = folder.name.split("-")
    zero = {
        (int(r["turn"]), r["actor"]): int(r["recovered"])
        for r in read(folder / "zeros.csv")
    }
    counts = Counter()
    last_zero = {}
    born = {}
    matured = set()
    founders = {"freight_spider", "freight_spider_female"}
    with (folder / "frames.pkl").open("rb") as f:
        for t in range(1, 401):
            turn, actors, young, active, (poses, webs) = pickle.load(f)
            assert t == turn
            for actor in actors:
                age = t - born.setdefault(actor, 0 if actor in founders else t)
                counts["views"] += 1
                if actor not in founders and age == 200:
                    counts["alive200"] += 1
                    counts["mature200"] += actor not in young
                if actor not in founders and actor not in young:
                    matured.add(actor)
                if (t, actor) in zero:
                    last_zero[actor] = t
                    if zero[t, actor]:
                        hits, _ = containers(poses, actor, origin(poses[actor]))
                        if not hits:
                            raise AssertionError("Expected enclosing box")
                        counts["live_spider"] += any(
                            k.startswith("freight_spider") and k in active for k in hits
                        )
                        counts["prey"] += any(
                            k.startswith(("cave_rat", "cave_cricket")) for k in hits
                        )
                        counts["inactive_spider"] += any(
                            k.startswith("freight_spider") and k not in active
                            for k in hits
                        )
                if t - max(1, born[actor]) >= 10:
                    counts["windows"] += 1
                    counts["clear"] += last_zero.get(actor, -1) < t - 10
    physics = (
        json.loads((folder / "physics.json").read_text()) if mode == "4A.4" else {}
    )
    return dict(
        layout=layout,
        seed=seed,
        mode=mode,
        views=counts["views"],
        blank=len(zero),
        overlap=sum(zero.values()),
        live_spider=counts["live_spider"],
        prey=counts["prey"],
        inactive_spider=counts["inactive_spider"],
        windows=counts["windows"],
        clear=counts["clear"],
        born=len(set(born) - founders),
        eligible=sum(0 < t <= 200 for t in born.values()),
        alive200=counts["alive200"],
        mature200=counts["mature200"],
        matured=len(matured),
        living=len(actors),
        adult=len(set(actors) - young),
        juvenile=len(set(actors) & young),
        leg_pairs=physics.get("leg_pairs", 0),
        contacts=physics.get("contacts", 0),
        limited_growth=physics.get("limited_growth", 0),
    )


def summarize(old, root):
    jobs = []
    for folder in sorted(old.glob("*/frames.pkl")):
        name = folder.parent.name
        for path, mode in [(old, "4A.3"), (root / "optics", "optics"), (root, "4A.4")]:
            jobs.append((path / name, mode))
    with ProcessPoolExecutor(10) as pool:
        rows = list(pool.map(measure, *zip(*jobs)))
    assert len(rows) == 90
    save(root / "caverns.csv", rows)
    result = []
    for layout in ["A", "B", "C", "all"]:
        for mode in ["4A.3", "optics", "4A.4"]:
            runs = [
                r for r in rows if r["mode"] == mode and layout in ("all", r["layout"])
            ]
            totals = {k: sum(r[k] for r in runs) for k in list(rows[0])[3:]}

            def pct(k, n):
                return round(100 * totals[k] / totals[n], 3)

            summary = dict(
                layout=layout,
                mode=mode,
                blind_pct=pct("overlap", "views"),
                mean_cavern_pct=round(
                    100 * sum(r["overlap"] / r["views"] for r in runs) / len(runs), 3
                ),
                clear_pct=pct("clear", "windows"),
                survive_pct=pct("alive200", "eligible"),
                **totals,
            )
            result.append(summary)
    save(root / "summary.csv", result)
    return result


if __name__ == "__main__":
    summarize(*map(Path, sys.argv[1:]))
