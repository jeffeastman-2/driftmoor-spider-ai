"""2G.1 replacement experiment. Only the replacement call sees the site provider."""

import json
import math
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from experiments.djepa2c.ecology import species

SITES = {
    "rat": [
        (26, 93, "Freight Guardroom"),
        (105, 64, "Beast Pens"),
        (65, 146, "Receiving Floor"),
        (26, 135, "Factor's Office"),
        (96, 102, "Cold Larder"),
        (62, 35, "Gate of Two Peoples"),
    ],
    "cricket": [
        (93, 134, "Fungal Stores"),
        (110, 96, "Cold Larder"),
        (38, 62, "Cistern"),
        (60, 80, "Receiving Floor"),
        (61, 167, "Broken Lift"),
        (34, 108, "Freight Guardroom"),
        (92, 55, "Beast Pens"),
        (111, 145, "Fungal Stores"),
    ],
}


def sites(group):
    if group not in ("B", "C"):
        raise ValueError("Expected factory group B or C")
    return {k: v[: len(v) // 2] if group == "B" else v for k, v in SITES.items()}


class Sources:
    def __init__(self, group):
        self.layout = sites(group) if group != "A" else {}
        self.events = []

    def birthplace(self, w, root):
        from models.space_time import Position

        kind = species(root)
        b = w.bodies[root]
        rng = w.spawn_random
        options = self.layout[kind]
        indices = list(range(len(options)))
        rng.shuffle(indices)
        for rank, i in enumerate(indices):
            x, y, zone = options[i]
            poly = w.geometry.zones[zone]
            for _ in range(100):
                r = 4 * math.sqrt(rng.random())
                a = rng.random() * math.tau
                px, py = x + r * math.cos(a), y + r * math.sin(a)
                points = [
                    Position(px + dx, py + dy)
                    for dx in (-b.width / 2, 0, b.width / 2)
                    for dy in (-b.depth / 2, 0, b.depth / 2)
                ]
                if not all(poly.contains(p) for p in points):
                    continue
                if any(
                    any(o.contains(p) for p in points)
                    for o in w.geometry.impassable
                    if not all(
                        o.contains(z.centroid()) for z in w.geometry.zones.values()
                    )
                ):
                    continue
                if not getattr(w, "allow_prey_overlap", False) and any(
                    math.dist((px, py), w.positions[c][:2])
                    < max(2, b.width, w.bodies[c].width)
                    for c in w.active
                ):
                    continue
                self.events.append((kind, i, rank, px, py))
                return px, py, zone
        raise RuntimeError("All sites blocked for " + kind)


def replace_with_sources(world, replace, sources):
    """Restrict the existing route hook to births. Ordinary prey turns stay unchanged."""
    if world.prey_routes is not None:
        raise ValueError("Factory placement cannot be combined with foraging routes")
    world.prey_routes = sources
    try:
        return replace(world)
    finally:
        world.prey_routes = None


@contextmanager
def instrument(group, out, seed):
    from spider_sim.ecology import EcologyEncounter

    from experiments.rl1 import cavern

    sources = Sources(group)
    replace = EcologyEncounter.replace_dead_prey
    original = cavern.ecology_round
    stats = Counter()
    born = {}
    layouts = {g: sum(sites(g).values(), []) for g in "BC"}

    def replenish(w):
        return replace_with_sources(w, replace, sources if group != "A" else None)

    def observe(w, policies, t):
        rec = original(w, policies, t)
        for e in w.last_births:
            dead = e["replaces"]
            k = species(dead)
            stats[k + "_life"] += t + 1 - born.get(dead, 0)
            stats[k + "_replaced"] += 1
            born[e["actor"]] = t + 1

        def sample(pos, key):
            stats[key] += 1
            for g, layout in layouts.items():
                d = min(math.dist(pos[:2], s[:2]) for s in layout)
                stats[g + key + "_distance"] += d
                stats[g + key + "_near"] += int(d <= 10)

        for row in rec:
            if row["result"]["status"] == "spun":
                sample(w.positions[row["actor"]], "builds")
        if (t + 1) % 10 == 0:
            for actor in sorted(w.active.intersection(w.spiders)):
                sample(w.positions[actor], "spiders")
        return rec

    with (
        patch.object(EcologyEncounter, "replace_dead_prey", replenish),
        patch.object(cavern, "ecology_round", observe),
    ):
        yield
    (out / f"{seed}.json").write_text(
        json.dumps(dict(stats=stats, events=sources.events))
    )
