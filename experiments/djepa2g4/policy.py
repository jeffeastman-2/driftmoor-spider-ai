"""One private, learned choice between the motor proposal and a clear outward step."""

from pathlib import Path
from collections import Counter
import json
import math
import random
from experiments.djepa2g3.dispersal import Growth

HERE = Path(__file__).parent
WINDOW = 8
RANGE = 12
RATION = 0.10
FEATURES = [
    "bias",
    "siblings",
    "shortfall",
    "pressure",
    "hunger",
    "speed",
    "space",
    "alignment",
    "food_visible",
    "hunger_pressure",
    "density_pressure",
    "last_feed",
]


def scene(obs, sibling_tracks):
    seen = [
        c
        for c in obs["contacts"]
        if c["modality"] == "vision"
        and c["track"] in sibling_tracks
        and c["range_ft"] <= RANGE
    ]
    food = sum(
        m["remaining"] for m in obs.get("food_in_view", []) if m["range_ft"] <= RANGE
    )
    shortfall = max(0.0, 1 - food / (RATION * (1 + len(seen))))
    pressure = shortfall * min(1, len(seen) / 5)
    return seen, food, shortfall, pressure


def offer(obs, local, cmd):
    seen, food, shortfall, pressure = local
    if len(seen) < 2 or shortfall <= 0 or cmd["action"] not in ("move", "wait"):
        return
    if obs.get("incoming_damage") or any(
        m["range_ft"] <= 6 for m in obs.get("food_in_view", [])
    ):
        return
    own = obs["self"]
    vectors = [c["relative_position_ft"][:2] for c in seen]

    # Score eight locally sensed directions by the predicted gain in nearest-sibling clearance.
    def direction(i):
        angle = (own["heading_deg"] + 45 * i) % 360
        r = math.radians(angle)
        d = min(5.0, own["speed_ft"], own["local_clearance_ft"][i] - 0.2)
        if d < 1:
            return (-math.inf, angle, d)
        distances = [
            math.hypot(x - d * math.cos(r), y - d * math.sin(r)) - math.hypot(x, y)
            for x, y in vectors
        ]
        return min(distances) * 0.5 + sum(distances) / len(distances), angle, d

    gain, heading, d = max(map(direction, range(8)))
    if gain <= 0:
        return
    alignment = (
        math.cos(math.radians(cmd.get("heading_deg", heading) - heading))
        if cmd["action"] == "move"
        else 0.0
    )
    if alignment > 0.97 and cmd.get("distance_ft", 0) >= d - 0.25:
        return
    hunger = own["hunger"]
    n = min(1, len(seen) / 10)
    x = [
        1.0,
        n,
        shortfall,
        pressure,
        hunger,
        own["speed_ft"] / 30,
        gain / 7.5,
        alignment,
        float(food > 0),
        hunger * pressure,
        n * pressure,
        float((obs.get("last_result") or {}).get("status") == "fed"),
    ]
    return x, dict(
        action="move",
        heading_deg=heading,
        distance_ft=d,
        keep_facing=True,
        face_travel=True,
        turn_reason="disperse",
    )


class Competition(Growth):
    mode = "control"

    def __init__(self, group, seed):
        super().__init__(group, seed)
        self.exploration_rng = random.Random(4981000 + seed)
        self.siblings = {}
        self.pending = {}
        self.samples = []
        self.impact = Counter()
        if self.mode == "learned":
            model = json.loads((HERE / "model.json").read_text())
            assert model["features"] == FEATURES
            self.weights = model["weights"]

    def finish(self, w):
        super().finish(w)
        for e in w.lifecycle_events:
            if e["event"] == "egg_sac_hatched":
                for cid in e["children"]:
                    self.siblings[cid] = [
                        other for other in e["children"] if other != cid
                    ]
        for cid in list(self.pending):
            if cid not in w.active:
                self.close(cid, True)
            elif cid not in w.juveniles:
                self.close(cid, False)

    def close(self, cid, dead):
        p = self.pending.pop(cid)
        if self.mode == "train":
            reward = p["food"] - 0.04 * p["pressure"] / WINDOW - 0.25 * dead
            self.samples.append(
                [
                    p["x"],
                    p["action"],
                    reward,
                    p["food"],
                    p["pressure"] / WINDOW,
                    int(dead),
                ]
            )

    def consider_dispersal(self, w, cid, obs, cmd, turn):
        # Only intersect own visual tracks with same-sac recognition. No unseen locations.
        tokens = w.tokens[cid]
        tracks = {tokens[k] for k in self.siblings[cid] if k in tokens}
        local = scene(obs, tracks)
        self.impact["observations"] += 1
        self.impact["pressure_sum"] += local[3]
        self.impact["scarce"] += int(len(local[0]) >= 2 and local[2] > 0)
        if cid in self.pending:
            p = self.pending[cid]
            p["pressure"] += local[3]
            if turn - p["turn"] < WINDOW:
                return cmd
            self.close(cid, False)
        if turn - self.births[cid] // 6 > self.maturity - WINDOW:
            return cmd
        option = offer(obs, local, cmd)
        if not option:
            return cmd
        x, alternative = option
        self.impact["opportunities"] += 1
        choose = False
        if self.mode == "train":
            choose = self.exploration_rng.random() < 0.5
        if self.mode == "learned":
            advantage = sum(a * b for a, b in zip(x, self.weights, strict=True))
            choose = advantage > 0
            if choose:
                alternative["predicted_advantage"] = advantage
        self.pending[cid] = dict(
            turn=turn, x=x, action=int(choose), food=0.0, pressure=0.0
        )
        if choose:
            self.impact["departures"] += 1
            return alternative
        return cmd

    def record(self, w, actor, result):
        super().record(w, actor, result)
        if actor in w.juveniles:
            food = result.get("consumed", 0.0)
            self.impact["juvenile_food"] += food
            if actor in self.pending:
                self.pending[actor]["food"] += food

    def metrics(self):
        r = super().metrics()
        for k in (
            "observations",
            "pressure_sum",
            "scarce",
            "opportunities",
            "departures",
            "juvenile_food",
        ):
            r[k] = self.impact[k]
        return r


class Explore(Competition):
    mode = "train"


class Learned(Competition):
    mode = "learned"
