"""Open-loop route templates, executed one ordinary action at a time."""
from collections import Counter, defaultdict, deque
import math

NAMES = ("perimeter", "tripwire", "interception")
DIRECTIONS = {(1, 0): "east", (0, 1): "north", (-1, 0): "west", (0, -1): "south"}


def shift(point, axis, length):
    return tuple(x + length*d for x, d in zip(point, axis))


def perimeter(center):
    # Keep the center square clear for the feeding/nesting site.
    return [(center[0]+5*x, center[1]+5*y) for x,y in
            [(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)]]


def straight(origin, axis, count):
    return [shift(origin, axis, 2.5+5*i) for i in range(count)]


def steps(centers):
    """The spider spins from the midpoint of the edge facing the previous tile."""
    for i, center in enumerate(centers):
        a, b = centers[max(0, i-1)], centers[max(1, i)]
        axis = tuple(round((y-x)/5) for x,y in zip(a,b))
        yield shift(center, axis, -2.5), DIRECTIONS[axis]


def clear_prefix(geometry, centers):
    from models.space_time import Position
    for i, (x,y) in enumerate(centers):
        zone = geometry.zone_at(Position(x,y))
        if not zone or any(geometry.zone_at(Position(x+dx, y+dy)) != zone
                           for dx in (-2.49999, 2.49999) for dy in (-2.49999, 2.49999)):
            return i
    return len(centers)


class ConnectedTeacher:
    def __init__(self, strategy):
        if strategy not in NAMES:
            raise ValueError(strategy)
        self.strategy = strategy
        self.plans = {}
        self.last = {}
        self.tracks = defaultdict(dict)
        self.traffic = defaultdict(deque)
        self.stats = Counter()

    def observe_traffic(self, actor, origin, obs, turn):
        # Combine own position with local vision. No access to concealed tracks.
        tracks = {}
        samples = self.traffic[actor]
        while samples and samples[0][0] < turn-40:
            samples.popleft()
        for c in obs["contacts"]:
            if c["modality"] != "vision" or c.get("conspecific") or c["body_dimensions_ft"][0] > 1:
                continue
            pos = tuple(a+b for a,b in zip(origin,c["relative_position_ft"]))
            old = self.tracks[actor].get(c["track"])
            tracks[c["track"]] = pos
            if old and math.dist(old, pos) >= .5:
                dx, dy = (a-b for a,b in zip(pos,old))
                # Lay across the dominant direction of travel.
                cross = (0,1) if abs(dx) >= abs(dy) else (1,0)
                mid = tuple(round((a+b)/10)*5 for a,b in zip(pos,old))
                samples.append((turn, mid, cross))
        self.tracks[actor] = tracks

    def route(self, geometry, actor, origin):
        if self.strategy == "tripwire":
            choices = [straight(origin, axis, 14) for axis in DIRECTIONS]
        elif self.strategy == "perimeter":
            ring = perimeter(origin)
            choices = [ring[i:]+ring[:i] for i in range(8)]
        else:
            counts = Counter((mid, axis) for _,mid,axis in self.traffic[actor]
                             if math.dist(mid, origin) <= 15)
            for (mid, axis), hits in counts.most_common():
                if hits < 2:
                    break
                line = [shift(mid, axis, 5*i) for i in range(-2,3)]
                for start, end in ((0,5),(0,4),(1,5),(1,4)):
                    segment = line[start:end]
                    if clear_prefix(geometry, segment) == len(segment):
                        if math.dist(segment[-1], origin) < math.dist(segment[0], origin):
                            segment.reverse()
                        return segment
            return []
        best = max(choices, key=lambda points: clear_prefix(geometry, points))
        length = clear_prefix(geometry, best)
        if self.strategy == "perimeter" and length < 8:
            return []
        return best[:length] if length >= 2 else []

    def __call__(self, world, actor, obs, turn):
        origin = world.positions[actor][:2]
        if self.strategy == "interception":
            self.observe_traffic(actor, origin, obs, turn)
        own = obs["self"]
        prior = obs.get("last_result") or {}
        route = self.plans.get(actor)
        if (own["hp_fraction"] < .5 or own["hunger"] > .6 or obs.get("incoming_damage")
                or any(c.get("courtship_signal") for c in obs["contacts"])):
            self.plans.pop(actor, None)
            return None
        if route is None:
            if (prior.get("status") != "fed" or own["hunger"] > .15
                    or turn-self.last.get(actor, -100) < 100):
                return None
            centers = self.route(world.geometry, actor, origin)
            if not centers:
                return None
            route = deque(steps(centers))
            self.plans[actor] = route
            self.last[actor] = turn
            self.stats["starts"] += 1
            if len(centers) >= 13:
                self.stats["long_starts"] += 1
        elif prior.get("status") == "spin_rejected":
            self.plans.pop(actor)
            return None
        point, direction = route[0]
        distance = math.dist(point, origin)
        if distance > 1e-6:
            if prior.get("action") == "move":
                # The previous approach stopped short of the intended edge.
                self.plans.pop(actor)
                return None
            self.stats["moves"] += 1
            return dict(action="move", heading_deg=math.degrees(math.atan2(
                point[1]-origin[1], point[0]-origin[0])), distance_ft=distance, silk_route=True)
        from experiments.djepa2a.teacher import placement_options
        if direction not in placement_options(world, actor):
            self.plans.pop(actor)
            return None
        route.popleft()
        if not route:
            self.plans.pop(actor)
            self.stats["finished"] += 1
        return dict(action="spin_web", direction=direction)
