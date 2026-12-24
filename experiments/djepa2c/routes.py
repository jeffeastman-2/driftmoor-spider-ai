"""Optional viewer-only habitat. Keep prey predictability out of the scarcity contrast."""
import math


class ForagingRoutes:
    """Return to natal sites and visit fixed feeding patches while calm."""
    def __init__(self, world):
        from engine.geometry import _check_impassable
        from models.space_time import Position
        self.patches = {}
        self.returning = set()
        for root, home in world.prey_homes.items():
            for radius in (20, 15, 10, 5):
                for dx, dy in ((1,0), (0,1), (-1,0), (0,-1)):
                    point = (home[0]+radius*dx, home[1]+radius*dy, home[2])
                    if world.geometry.zone_at(Position(*point[:2])) != home[2]:
                        continue
                    allowed, _, _ = _check_impassable(root, home, point,
                                                       world.geometry.impassable, world.geometry.zones)
                    if allowed:
                        self.patches[root] = point
                        break
                if root in self.patches:
                    break

    def birthplace(self, w, root):
        from spider_sim.lifecycle import nearby_position
        home = w.prey_homes[root]
        if all(math.dist(home[:2], w.positions[c][:2]) >= 2 for c in w.active):
            return home
        return nearby_position(w, home, w.bodies[root]) or w.random_floor_position(w.bodies[root])

    def choose(self, w, actor, command):
        root = w.prey_roots.get(actor)
        # Only redirect the baseline's five-foot wandering. Flight still wins.
        if (root not in self.patches or command.get("action") != "move"
                or command.get("distance_ft") != 5):
            return command
        if (w.last_results.get(actor) or {}).get("status") == "blocked":
            return command
        point = w.positions[actor][:2]
        home, patch = w.prey_homes[root][:2], self.patches[root][:2]
        if math.dist(point, patch) < .5:
            self.returning.add(actor)
        elif math.dist(point, home) < .5:
            self.returning.discard(actor)
        dest = home if actor in self.returning else patch
        heading = math.degrees(math.atan2(dest[1]-point[1], dest[0]-point[0]))
        return dict(action="move", heading_deg=heading, distance_ft=min(5,math.dist(point,dest)),
                    foraging_route=True)
