"""A conservative, sensory-only demonstration rule for the frozen RL-1 actor."""
import copy
import math
from types import SimpleNamespace


def placement_options(world, actor):
    """Probe the engine on private copies. Expose only legal directions and repair flags."""
    from engine.webs import DIRECTIONS, spin_web
    options = {}
    for direction in DIRECTIONS:
        items = {}
        for key, item in world.config.items.items():
            if "web_bounds" in item.state:
                items[key] = copy.copy(item)
                items[key].state = item.state.copy()
        before = len(items)
        condition = SimpleNamespace(extensions={"hunger": world.hunger[actor]})
        try:
            spin_web(actor, world.config.characters[actor].character, world.positions[actor],
                     direction, world.geometry, items, condition, height=world.heights[actor])
        except ValueError:
            continue
        options[direction] = "repair" if len(items) == before else "build"
    return options


class SilkTeacher:
    def __init__(self):
        self.last = {}

    def __call__(self, world, actor, obs, turn):
        # One opportunity after eating. Never displace a turn of urgent feeding or courtship.
        own = obs["self"]
        if ((obs.get("last_result") or {}).get("status") != "fed"
                or own["hunger"] > .15 or own["hp_fraction"] < .5
                or obs.get("incoming_damage") or turn - self.last.get(actor, -100) < 100
                or any(c.get("courtship_signal") for c in obs["contacts"])):
            return None
        options = placement_options(world, actor)
        if not options:
            return None
        # Prefer a repair, otherwise extend toward the last visible meal, or straight ahead.
        angle = own["heading_deg"]
        meal = min(obs["food_in_view"], key=lambda m: m["range_ft"], default=None)
        if meal:
            x, y = meal["relative_position_ft"][:2]
            if x or y:
                angle = math.degrees(math.atan2(y, x))
        headings = {"east": 0, "north": 90, "west": 180, "south": 270}
        direction = min(options, key=lambda d: (options[d] != "repair",
                                              abs((headings[d] - angle + 180) % 360 - 180)))
        self.last[actor] = turn
        return {"action": "spin_web", "direction": direction}
