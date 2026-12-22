"""Matched RL-1 silk controls. Run with python -m experiments.djepa2a.run."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from experiments.djepa2a.teacher import SilkTeacher

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL = REPO / "models/rl1/gru.pt"
MOTOR = REPO / "models/original-v4/spider.pt"
SEEDS = (631,647,659,673,691,709,727,743,761,773)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trial(group, seed, turns, folder):
    from experiments.rl1.cavern import LearnedLiveRun, cache_static_geometry, ecology_round, torch
    from engine.webs import live_webs
    torch.set_num_threads(1)
    out = folder / f"{group}-{seed}"
    run = LearnedLiveRun(out, MODEL, MOTOR, seed, turns)
    w = run.world
    cache_static_geometry(w.geometry)
    w.physical_silk = group != "A"
    w.silk_teacher = SilkTeacher() if group == "C" else None
    connected = group not in ("A", "B", "C")
    if connected:
        from experiments.djepa2b.strategies import ConnectedTeacher
        w.silk_teacher = ConnectedTeacher(group)
    assert sorted(w.hunger.values()) == [.8, .8]
    stats = Counter()
    first = None
    population = []
    builds = []
    for t in range(turns):
        run.set_hunger_rate(t)
        assert w.zone_webs and w.hunger_per_round == .01
        before = set(w.spiders) & w.active
        records = ecology_round(w, run.policies, t)
        if connected:
            stats["steps"] += sum(bool(r["command"].get("silk_route")) for r in records)
        for event in w.lifecycle_events:
            stats[event["event"]] += 1
            if event["event"] == "egg_sac_laid" and first is None:
                first = t + 1
        stats["deaths"] += len(before - w.active)
        population.append(len(w.active & set(w.spiders)))
        for r in records:
            result = r["result"]
            stats["damage"] += result.get("silk_damage", 0)
            stats["destroyed"] += result.get("silk_destroyed", 0)
            if r["actor"] not in before:
                continue
            stats["actions"] += 1
            stats[result["status"]] += 1
            obs = r["observation"]
            stats["touch"] += int(obs["self"]["touching_web"])
            visible = {c["track"] for c in obs["contacts"] if c["modality"] != "web"}
            vibrations = {c["track"] for c in obs["contacts"] if c["modality"] == "web"}
            stats["web_only"] += len(vibrations - visible)
            if r["command"]["action"] == "spin_web":
                builds.append([t+1, r["actor"], r["command"]["direction"], result["status"]])
        if (t+1) % 100 == 0:
            (out / "progress").write_text(str(t+1))
    living = population[-1]
    assert living == 2 + 2*stats["egg_sac_hatched"] - stats["deaths"]
    assert w.elapsed_seconds == turns * 6
    live = len(live_webs(w.config.items))
    row = dict(group=group, seed=seed, turns=turns, established=int(living>2), living=living,
               first_egg=first, eggs=stats["egg_sac_laid"], hatches=stats["egg_sac_hatched"],
               deaths=stats["deaths"], starvation=stats["starvation_death"], feeds=stats["fed"],
               actions=stats["actions"], touching=stats["touch"], web_only=stats["web_only"],
               built=stats["spun"], repairs=stats["reinforced"], rejected=stats["spin_rejected"],
               destroyed=stats["destroyed"], damage=round(stats["damage"], 5), live_sheets=live)
    if connected:
        metrics = w.silk_teacher.stats
        assert stats["steps"] == metrics["moves"]
        row.update(starts=metrics["starts"], completed=metrics["finished"], moves=metrics["moves"],
                   long_starts=metrics["long_starts"])
    (out / "summary.json").write_text(json.dumps(dict(row, population=population, spins=builds)))
    return row


def main(groups="ABC", default_out=HERE/"runs"):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", type=Path, default=default_out)
    args = p.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    engine = Path(os.environ.get("DRIFTMOOR_ROOT", REPO.parent/"Driftmoor")).resolve()
    os.environ["DRIFTMOOR_ROOT"] = str(engine)
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder/"world.sqlite3")
    for path in MODEL, MOTOR:
        expected = {line.split()[1]: line.split()[0] for line in
                    (path.parent/"SHA256SUMS").read_text().splitlines()}
        if digest(path) != expected[path.name]:
            raise ValueError(f"Checksum mismatch for {path}")
    manifest = dict(engine=subprocess.check_output(["git","-C",engine,"rev-parse","HEAD"], text=True).strip(),
                    groups=list(groups), seeds=SEEDS, turns=1000, model=digest(MODEL), pursuit=digest(MOTOR))
    (folder/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(trial, group, seed, 1000, folder) for seed in SEEDS for group in groups]
        for job in as_completed(jobs):
            row = job.result()
            rows.append(row)
            print(row["group"], row["seed"], row["living"], row["built"], flush=True)
    with (folder/"trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["group"],r["seed"])))


if __name__ == "__main__":
    main()
