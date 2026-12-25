"""Clip reaction candidates to a legal movement segment in the ecology."""
import math
from engine.loadout import wielded_weapons
from spider_sim.withdrawal_rules import WithdrawalRules


class Reach(WithdrawalRules):
    def __init__(self, world):
        self.world = world

    def __getattr__(self, name):
        return getattr(self.world, name)


def exits(world, mover, destination, spent):
    start = world.positions[mover]
    length = math.dist(start[:2], destination[:2])
    if length < 1e-8:
        return []
    check = Reach(world)
    body = world.bodies[mover]
    radius = math.hypot(body.width, body.depth, body.height)
    events = []
    for spider in world.active.intersection(world.spiders).difference(spent):
        # Conservative broad phase before the quarter-foot socket/box sweep.
        origin = world.positions[spider]
        reach = max((weapon.reach+.5 for weapon in wielded_weapons(world.config.characters[spider])
                     if not weapon.is_ranged), default=0)
        margin = radius + reach + math.hypot(*world.sockets[spider]["bite"].origin)
        if any(abs(origin[i]-start[i]) > abs(destination[i]-start[i])+margin for i in (0,1)):
            continue
        point = check._first_reach_exit(spider, mover, destination)
        if point:
            events.append((math.dist(start[:2], point[:2])/length, spider, point))
    return sorted(events)
