"""Trusted, local 2G.3 headless checkpoints and isolated action branches."""

import hashlib
import io
import pickle
import random
import types
from pathlib import Path

from experiments.djepa2a.run import MODEL, MOTOR, SilkTeacher
from experiments.djepa2g1.factories import Sources, replace_with_sources
from experiments.djepa2g3.dispersal import Growth
from experiments.rl1.cavern import (
    LearnedLiveRun,
    cache_static_geometry,
    ecology_round,
    torch,
)
from spider_sim.ecology import EcologyEncounter, resume_action
from spider_sim.messengers import MessengerSchedule


def start(folder, group, seed):
    if group not in ("A", "B", "C"):
        raise ValueError("Expected layout A, B or C")
    torch.set_num_threads(1)
    run = LearnedLiveRun(folder, MODEL, MOTOR, seed, 1000)
    w = run.world
    # Keep references held by policies to the exact encounter the runner built.
    w.__class__ = Cavern
    w.sources = Sources(group) if group != "A" else None
    w.treatment = Growth(group, seed)
    w.physical_silk = True
    w.silk_teacher = SilkTeacher()
    w.messengers = MessengerSchedule(w, run.policies, 100)
    cache_static_geometry(w.geometry)
    run.publish([])
    return run


class Cavern(EcologyEncounter):
    def act(self, actor, command):
        result = super().act(actor, command)
        if result["status"] == "spun":
            # Driftmoor gives new sheets a uuid4. Preserve insertion order and
            # make their identity replayable without consuming gameplay RNG.
            items = self.config.items
            key = next(reversed(items))
            assert key.startswith("silk_")
            item = items.pop(key)
            item.id = f"silk_{self.elapsed_seconds}_{actor}"
            assert item.id not in items
            items[item.id] = item
        return result

    def replace_dead_prey(self):
        return replace_with_sources(
            self, EcologyEncounter.replace_dead_prey, self.sources
        )


def step(r, before_action=None):
    r.set_hunger_rate(r.round)
    rows = ecology_round(r.world, r.policies, r.round, before_action=before_action)
    r.round += 1
    return rows


class Snapshot(pickle.Pickler):
    """Exclude runtime-only closures. Unknown closures must fail serialization."""

    def persistent_id(self, obj):
        if isinstance(obj, types.FunctionType) and obj.__qualname__.startswith(
            (
                "make_call_llm.<locals>.",
                "LearnedLiveRun.apply_profile.<locals>.",
                "LearnedLifecyclePolicy.__init__.<locals>.",
                "cache_static_geometry.<locals>.",
            )
        ):
            return "runtime"


class Restore(pickle.Unpickler):
    def persistent_load(self, key):
        if key != "runtime":
            raise pickle.UnpicklingError(key)
        return None


def freeze(run, decision=None):
    buf = io.BytesIO()
    Snapshot(buf, protocol=5).dump((run, decision))
    body = buf.getvalue()
    return b"3A0-1" + hashlib.sha256(body).digest() + body


def restore(data):
    """Only load trusted local snapshots. The digest detects accidental damage."""
    if data[:5] != b"3A0-1" or data[5:37] != hashlib.sha256(data[37:]).digest():
        raise ValueError("Unsupported or damaged 3A.0 checkpoint")
    r, decision = Restore(io.BytesIO(data[37:])).load()
    geometry = r.world.geometry
    for p in geometry.zones.values():
        vars(p).pop("contains", None)
    for key in ("zone_at", "floor_z_at", "can_see"):
        vars(geometry).pop(key, None)
    cache_static_geometry(geometry)
    r.apply_profile()
    return r, decision


def first_hatch(run, path, limit=1000):
    if run.round:
        raise ValueError("Expected turn zero")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    while run.round < limit:
        step(run)
        if any(e["event"] == "egg_sac_hatched" for e in run.world.lifecycle_events):
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(freeze(run))
            tmp.replace(path)
            return run.round
    return None


def resample(r, draw, actor):
    """Use the same draw index for paired actions, independent of the live streams."""
    w = r.world
    key = f"3A.0/{r.seed}/{r.round}/{actor}/{draw}"

    def derive(label):
        return int.from_bytes(hashlib.sha256(f"{key}/{label}".encode()).digest(), "big")

    # Newborn controllers are seeded from world.seed.
    w.seed = derive("births")
    for label, obj in [
        ("world", w),
        ("treatment", w.treatment),
        *sorted(r.policies.items()),
    ]:
        if hasattr(obj, "hunter"):
            obj.hunter.locomotion.random.seed(derive(f"{label}/locomotion"))
        for name, value in vars(obj).items():
            if isinstance(value, random.Random):
                value.seed(derive(f"{label}/{name}"))


def fork(data, *, draw, alternative=None):
    """Return branch after the current round. draw=None is a replay, never a forecast."""
    r, decision = restore(data)
    cid, obs, cmd, young, remaining, records = decision
    if draw is not None:
        resample(r, draw, cid)
    if alternative is not None:
        cmd = dict(alternative)
    rows = resume_action(
        r.world, r.policies, r.round, cid, obs, cmd, young, remaining, records
    )
    r.round += 1
    return r, rows
