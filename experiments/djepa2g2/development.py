"""Track fully observed cohorts independently of end-of-run counts."""

from collections import Counter
from experiments.djepa2f.run import Reactions


class Cohort(Reactions):
    mask_juveniles = False

    def __init__(self, group, seed):
        super().__init__(group, seed)
        self.cohort = Counter()
        self.births = {}

    def newborn(self, world, cid):
        super().newborn(world, cid)
        self.births[cid] = world.juveniles[cid]["born"]

    def grow(self, world):
        super().grow(world)
        # Growth runs after starvation and before the next brood hatches.
        for cid, state in world.juveniles.items():
            if world.elapsed_seconds + 6 - state["born"] == 6 * self.maturity:
                self.cohort["alive_immature_200"] += 1
        for e in world.lifecycle_events:
            if e["event"] not in ("matured", "juvenile_death"):
                continue
            age = (world.elapsed_seconds + 6 - self.births[e["actor"]]) // 6
            if e["event"] == "matured" and age == self.maturity:
                self.cohort["mature_at_200"] += 1
            if (
                e["event"] == "juvenile_death"
                and age <= self.maturity
                and self.births[e["actor"]] <= 6 * (1000 - self.maturity)
            ):
                self.cohort["died_by_200"] += 1

    def metrics(self):
        result = super().metrics()
        for key in (
            "alive_immature_200",
            "mature_at_200",
            "died_by_200",
            "juvenile_choices",
            "reproductive_top",
            "reproductive_selected",
        ):
            result[key] = self.cohort[key]
        result["alive_200"] = result["mature_at_200"] + result["alive_immature_200"]
        return result


class Development(Cohort):
    mask_juveniles = True
