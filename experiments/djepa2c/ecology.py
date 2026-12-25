"""Opt-in ecology treatments for the physical-silk simulator only."""
from collections import Counter
import math
import random

DELAY = 20
# Capture per entry, escape per subsequent struggle, HP lost per struggle.
RULES = {"cricket": (.80, .20, .5), "rat": (.45, .40, 1.)}
GROUPS = tuple(f"{letter}-{builder}" for letter in "ABCD" for builder in ("off", "on"))


def species(actor):
    if actor.startswith("cave_cricket_"):
        return "cricket"
    if actor.startswith("cave_rat_"):
        return "rat"
    if actor.startswith("freight_shadowbeast"):
        return "shadowbeast"
    return "other"


class Treatment:
    def __init__(self, group, seed):
        if group not in GROUPS:
            raise ValueError(group)
        self.delay = DELAY if group[0] in "BD" else 0
        self.trapping = group[0] in "CD"
        self.building = group.endswith("-on")
        self.rng = random.Random(seed+21000000)
        self.due = {}
        self.held = {}
        self.inside = {}
        self.stats = Counter()
        self.caught_food = set()

    def ready(self, actor, seconds):
        if not self.delay:
            return True
        deadline = self.due.setdefault(actor, seconds+6*self.delay)
        if seconds < deadline:
            return False
        del self.due[actor]
        return True

    def holding(self, w, actor):
        key = self.held.get(actor)
        if key is None:
            return False
        if float(w.config.items[key].state["web_hp"]) <= 0:
            self.held.pop(actor)
            self.stats["released_break"] += 1
            return False
        return True

    def struggle(self, w, actor, result):
        from engine.webs import damage_web
        _, escape, wear = RULES[species(actor)]
        item = w.config.items[self.held[actor]]
        loss = damage_web(item, wear)
        broken = float(item.state["web_hp"]) == 0
        freed = broken or self.rng.random() < escape
        if freed:
            self.held.pop(actor)
            self.stats["released_break" if broken else "escaped"] += 1
        self.stats["struggles"] += 1
        result.update(status="escaped" if freed else "struggling", silk_damage=loss,
                      silk_destroyed=int(broken), admitted=True)

    def crossing(self, w, actor, origin, destination, result):
        """Clip only the legal movement segment. Resolve in entry order, never by UUID."""
        from engine.sensory import floor_relative_position
        from engine.webs import _bounds, _segment_interval, live_webs
        from models.space_time import Position
        if math.dist(origin[:2], destination[:2]) < 1e-8:
            return destination
        p, q = [floor_relative_position(w.geometry, pos, w.heights[actor])
                for pos in (origin, destination)]
        segments = []
        webs = live_webs(w.config.items) if actor in w.prey_roots else {}
        for key, item in webs.items():
            interval = _segment_interval((p.x,p.y,p.z), (q.x,q.y,q.z), _bounds(item))
            if interval:
                segments.append((*interval, key))
        stop = 1.
        entries = [(lo, 0, (hi, key)) for lo, hi, key in segments]
        if hasattr(self, "opportunities"):
            entries.extend((t, 1, (spider, point))
                           for t, spider, point in self.opportunities(w, actor, destination))
        for lo, reaction, data in sorted(entries, key=lambda e:e[:2]):
            if reaction:
                spider, point = data
                if self.bite(w, spider, actor, point, result):
                    return point
                continue
            hi, key = data
            if lo == 0 and key in self.inside.get(actor, ()):
                continue
            kind = species(actor)
            self.stats[kind+"_entries"] += 1
            if self.rng.random() < RULES[kind][0]:
                # Stop just inside so contact is robust to boundary roundoff.
                stop = lo + (hi-lo)*.01
                x, y = p.x+(q.x-p.x)*stop, p.y+(q.y-p.y)*stop
                destination = (x, y, w.geometry.zone_at(Position(x,y)) or origin[2])
                self.held[actor] = key
                self.stats[kind+"_catches"] += 1
                self.stats["new_catches" if key.startswith("silk_") else "authored_catches"] += 1
                result["entangled"] = True
                break
        self.inside[actor] = {key for lo, hi, key in segments if lo <= stop <= hi}
        return destination

    def record(self, w, actor, result):
        if result.get("target_defeated"):
            target = w._target(actor, result["target"])
            if target in w.prey_roots:
                if self.holding(w, target):
                    self.stats["held_kills"] += 1
                    if actor in w.spiders:
                        self.stats["spider_held_kills"] += 1
                        self.caught_food.add(target)
                self.held.pop(target, None)
                self.inside.pop(target, None)
        if actor in w.spiders and result["status"] == "fed":
            target = w._target(actor, result["target"])
            self.stats[species(target)+"_food"] += result["consumed"]
            if target in self.caught_food:
                self.stats["held_food"] += result["consumed"]

    def finish(self, world):
        self.stats["births"] += len(world.last_births)
        self.stats["prey_rounds"] += sum(cid in world.prey_roots for cid in world.active)
        for actor in list(self.held):
            self.holding(world, actor)

    def metrics(self):
        keys = ("births prey_rounds cricket_entries rat_entries cricket_catches rat_catches "
                "authored_catches new_catches struggles escaped released_break held_kills "
                "spider_held_kills held_food cricket_food rat_food shadowbeast_food other_food")
        result = {key:round(self.stats[key],6) for key in keys.split()}
        catches = result["cricket_catches"]+result["rat_catches"]
        assert catches == result["authored_catches"]+result["new_catches"]
        assert catches == len(self.held)+sum(result[k] for k in ("held_kills","released_break","escaped"))
        return dict(result, held_final=len(self.held))
