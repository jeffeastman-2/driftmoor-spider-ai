"""Compare 2G.3 with learned dispersal in isolated simulation workers."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from experiments.djepa2a.run import MODEL, MOTOR, digest, trial
from .policy import Competition, Learned

from experiments.djepa2g1.factories import instrument

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARCH = HERE.parent / "djepa2f" / "results"
manifest = json.loads((ARCH / "manifest.json").read_text())


def job(group, seed, out, arm):
    with instrument(group, out, seed):
        return trial(
            group, seed, 1000, out, Learned if arm == "learned" else Competition, 100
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
        for arm in ("learned", "control"):
            (output / arm / group).mkdir(parents=True, exist_ok=False)
    os.environ["DRIFTMOOR_WORLD_DB"] = str(output / "world.sqlite3")
    model = json.loads((HERE / "model.json").read_text())
    assert not set(manifest["seeds"]).intersection(
        model["training_seeds"] + model["validation_seeds"]
    )
    (output / "manifest.json").write_text(
        json.dumps(
            dict(
                engine=revision,
                policy=digest(HERE / "model.json"),
                seeds=manifest["seeds"],
                model=digest(MODEL),
                motor=digest(MOTOR),
            ),
            indent=2,
        )
    )
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(job, g, s, output / arm / g, arm)
            for s in [761, 773, 659, 709, 691, 673, 743, 631, 647, 727]
            for arm in ("learned", "control")
            for g in args.groups
        ]
        for future in as_completed(jobs):
            row = future.result()
            print(row["group"], row["seed"], row["living"], flush=True)


if __name__ == "__main__":
    main()
