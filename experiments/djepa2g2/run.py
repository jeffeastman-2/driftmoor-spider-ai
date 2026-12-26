"""Compare unmasked and developmentally masked juvenile goals in isolated simulation workers."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from experiments.djepa2a.run import MODEL, MOTOR, digest, trial
from .development import Cohort, Development

from experiments.djepa2g1.factories import instrument

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARCH = HERE.parent / "djepa2f" / "results"
manifest = json.loads((ARCH / "manifest.json").read_text())


def job(group, seed, out, arm):
    with instrument(group, out, seed):
        return trial(
            group, seed, 1000, out, Development if arm == "masked" else Cohort, 100
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=list("ABC"), default=list("ABC"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, default=HERE / "runs")
    args = parser.parse_args()
    engine = Path(os.environ.get("DRIFTMOOR_ROOT", REPO.parent / "Driftmoor")).resolve()
    os.environ["DRIFTMOOR_ROOT"] = str(engine)
    revision = subprocess.check_output(
        ["git", "-C", engine, "rev-parse", "HEAD"], text=True
    ).strip()
    if (digest(MODEL), digest(MOTOR), revision) != tuple(
        manifest[k] for k in ("model", "pursuit", "engine")
    ):
        parser.error("Engine or checkpoint differs from the 2F reference")
    output = args.out.resolve()
    for group in args.groups:
        for arm in ("masked", "control"):
            (output / arm / group).mkdir(parents=True, exist_ok=False)
    os.environ["DRIFTMOOR_WORLD_DB"] = str(output / "world.sqlite3")
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(job, g, s, output / arm / g, arm)
            for s in [773, 659, 709, 691, 673, 743, 631, 647, 727, 761]
            for arm in ("masked", "control")
            for g in args.groups
        ]
        for future in as_completed(jobs):
            row = future.result()
            print(row["group"], row["seed"], row["living"], flush=True)


if __name__ == "__main__":
    main()
