"""Observe brood positions after each round without drawing randomness."""

import math
from collections import Counter
from itertools import combinations

from experiments.djepa2g2.development import Development
from experiments.djepa2g2.stride import GrowingStride

AGES = (0, 10, 20, 40, 100, 200)


class Dispersal:
    def __init__(self, group, seed):
        super().__init__(group, seed)
        self.censuses = {}
        self.spatial = Counter()

    def finish(self, world):
        super().finish(world)
        turn = world.elapsed_seconds // 6 + 1
        for event in world.lifecycle_events:
            if event["event"] != "egg_sac_hatched":
                continue
            # Follow the same eligible broods at every age.
            if turn + self.maturity > 1000:
                continue
            origins = {cid: world.positions[cid][:2] for cid in event["children"]}
            for age in AGES:
                self.censuses.setdefault(turn + age, []).append((age, origins))
        for age, origins in self.censuses.pop(turn, []):
            self.measure(world, age, origins)

    def measure(self, world, age, origins):
        s = self.spatial
        prefix = f"age{age}_"
        living = [cid for cid in origins if cid in world.active]
        s[prefix + "alive"] += len(living)
        for cid in living:
            d = math.dist(origins[cid], world.positions[cid][:2])
            s[prefix + "displacement"] += d
            s[prefix + "beyond20"] += int(d > 20)
        for a, b in combinations(living, 2):
            d = math.dist(world.positions[a][:2], world.positions[b][:2])
            s[prefix + "pairs"] += 1
            s[prefix + "separation"] += d
            s[prefix + "close"] += int(d <= 10)

    def metrics(self):
        row = super().metrics()
        for age in AGES:
            for name in (
                "alive",
                "displacement",
                "beyond20",
                "pairs",
                "separation",
                "close",
            ):
                key = f"age{age}_{name}"
                row[key] = self.spatial[key]
        return row


class Control(Dispersal, Development):
    pass


class Growth(Dispersal, GrowingStride):
    pass
