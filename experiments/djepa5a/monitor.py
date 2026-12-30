"""A free-roaming lizard that hunts: the cave monitor.

It is a new species with its own sheet in Driftmoor. The chained giant lizards are not
involved. One is alive at a time, and a dead one is replaced only after a long while.

Each turn it chooses from what it can see within 30 ft, how hungry and how hurt it is,
and whether its last bite landed. It is never told what kind of animal it sees, only the
size of its body:

  rest     full, so it lies still until it is hungry again
  roam     hungry and nothing in sight, so it walks on, turning where it is blocked
  hunt     hungry with prey in sight, so it creeps up and then rushes. It takes anything
           small, half-grown spiders too, and a grown spider only when very hungry
  eat      beside a kill, a mouthful a turn until it is full or the food is gone
  defend   bitten, so it bites back, or runs when badly hurt

What this file adds to the game's rules, for these runs only: hunger for an animal that is
not a spider, eating without silk, slow healing when not hungry, and dead spiders as food
for the monitor. Other spiders still get nothing from a dead spider. Rats, crickets and
snakes it kills become ordinary food, which spiders can take too.
"""

import copy
import random
from math import atan2, degrees, dist, hypot, prod

from .snakes import newborn, resident, spot

PREFIX = "monitor_"
SHEET = "scenario/creatures/miscellaneous/cave_monitor/"
BACK_AFTER = 40  # Turns before a dead monitor is replaced.
SIGHT_FT = 30
SMALL, GROWN = 12.0, 40.0  # Body volumes: easy prey up to one, a grown spider up to the other.
START, PER_TURN = 0.5, 0.01  # Hunger, from 0 to 1.
FULL, HUNGRY, STARVING = 0.15, 0.4, 0.85
MOUTHFUL = 0.1
HURT = 0.4  # Below this share of its health it runs.
HEAL_EVERY = 5  # Turns per hit point, when not hungry.


class Monitor:
    """Decides from `obs` and its own body. Hunger and meals are filled in by `Lair`."""

    def __init__(self, seed):
        self.random = random.Random(seed)
        self.hunger, self.resting = START, False
        self.meal = None  # (east, north) to its kill, or None.
        self.heading = self.random.uniform(0, 360)
        self.health, self.angry = 1.0, 0
        self.goal = "roam"

    def choose(self, obs):
        own, last = obs["self"], obs.get("last_result") or {}
        # An animal it can see is a direction, a distance and a size, nothing more.
        seen = sorted(((hypot(*c["relative_position_ft"][:2]), prod(c["body_dimensions_ft"]), c)
                       for c in obs["contacts"]
                       if c["modality"] == "vision" and c["range_ft"] <= SIGHT_FT),
                      key=lambda t: t[0])
        bitten = own["hp_fraction"] < self.health - 1e-9
        self.health = own["hp_fraction"]
        self.angry = 3 if bitten else max(0, self.angry - 1)
        self.resting = self.hunger < (HUNGRY if self.resting else FULL)
        threats = [t for t in seen if t[1] > SMALL]
        stuck = last.get("action") == "move" and last.get("distance_ft", 0) < 3
        if threats and self.health < HURT and (self.angry or threats[0][0] < 15):
            away = self.toward(threats[0][2]) + 180
            return self.go("flee", away + stuck * self.random.choice((-80, 80)), 30)
        if self.angry and threats and threats[0][0] < 12:
            return self.strike("defend", threats[0], last)
        if self.meal and not self.resting:
            gap = hypot(*self.meal)
            if gap <= 6:
                self.goal = "eat"
                return {"action": "wait"}
            return self.go("eat", degrees(atan2(self.meal[1], self.meal[0])), min(20, gap - 4))
        if self.resting:
            self.goal = "rest"
            return {"action": "wait"}
        prey = [t for t in seen if t[1] <= SMALL] if self.hunger >= HUNGRY else []
        if not prey and self.hunger >= STARVING and self.health >= 0.7:
            prey = [t for t in seen if t[1] <= GROWN]
        if prey:
            return self.strike("hunt", prey[0], last)
        if stuck:  # Turn back from the wall, not along it.
            self.heading += 180 + self.random.uniform(-80, 80)
        self.heading += self.random.uniform(-15, 15)
        return self.go("roam", self.heading, 15)

    @staticmethod
    def toward(contact):
        return degrees(atan2(*contact["relative_position_ft"][1::-1]))

    def go(self, goal, heading, feet):
        self.goal = goal
        return {"action": "move", "heading_deg": heading % 360, "distance_ft": feet}

    def strike(self, goal, target, last):
        gap, _, contact = target
        if last.get("status") == "outside_attack_arc" or gap < 1:  # It is under its own chin.
            return self.go(goal, self.toward(contact) + 180, 4)
        if gap <= 6:
            self.goal = goal
            return {"action": "attack", "target": contact["track"]}
        # A slow stalk from far off, then a rush.
        return self.go(goal, self.toward(contact), min(10 if gap > 20 else 25, gap - 4))


def add(config, seed):
    """Put the monitor in a scene before the world is built, away from everyone."""
    from models.space_time import Position

    g, cid = config.scene_geometry, PREFIX + "1"
    x, y, _ = spot(g, random.Random(f"monitor {seed}"),
                   [(p.x, p.y) for p in g.starting_positions.values()], 40)
    config.characters[cid] = resident(cid, "Cave Monitor", SHEET)
    g.starting_positions[cid] = Position(x, y)


class Lair:
    """The monitor's body: hunger, meals, healing, and its slow replacement."""

    kind = "monitor"

    def __init__(self, run):
        w = self.world = run.world
        self.policies = run.policies
        self.random = random.Random(f"lair {w.seed}")
        self.now = PREFIX + "1"
        self.died = None
        self.template = copy.deepcopy(w.config.characters[self.now])
        self.carrion = {}  # Dead spiders, which only the monitor eats: food left.
        self.kill = None
        self.bites, self.eaten = [], 0.0  # Bites are (turn, victim, damage), for scoring only.
        self.killed = []
        self.goals = []
        self.policies[self.now] = Monitor(f"{w.seed} {self.now}")
        self.act, w.act = w.act, self.act_and_eat
        self.births, w.replace_dead_prey = w.replace_dead_prey, self.replace

    def left(self, cid):
        """Food left on a dead animal. A spider may have eaten or be eating it."""
        if cid in self.carrion:
            return self.carrion[cid]
        return self.world.food.get(cid, {}).get("remaining", 0)

    def act_and_eat(self, actor, command):
        w = self.world
        result = self.act(actor, command)
        if actor != self.now:
            return result
        me = self.policies[actor]
        self.goals.append(me.goal)
        if result.get("hit"):
            victim = w._target(actor, result["target"])
            self.bites.append((w.elapsed_seconds // 6, victim, result["damage"]))
            if result.get("target_defeated"):
                self.killed.append(victim)
                self.kill = victim
                if victim in w.spiders:
                    b = w.bodies[victim]
                    self.carrion[victim] = min(3.0, max(0.2, b.width * b.depth * b.height / 10))
        elif me.goal == "eat" and command["action"] == "wait" and self.kill:
            bite = min(MOUTHFUL, self.left(self.kill), me.hunger)
            if self.kill in self.carrion:
                self.carrion[self.kill] -= bite
            else:
                w.food[self.kill]["remaining"] -= bite
            me.hunger -= bite
            self.eaten += bite
            result["status"] = "ate"
        return result

    def replace(self):
        """Runs once at the end of every turn."""
        w = self.world
        births = self.births()
        turn, body = w.elapsed_seconds // 6, w.config.characters[self.now].character
        if body.current_hp > 0:
            me = self.policies[self.now]
            me.hunger = min(1.0, me.hunger + PER_TURN)
            if me.hunger < HUNGRY and turn % HEAL_EVERY == 0:
                body.current_hp = min(w.max_hp[self.now], body.current_hp + 1)
            if self.kill and (self.left(self.kill) < 1e-9 or me.hunger < 0.02):
                self.kill = None
            here = w.positions[self.now]
            there = w.positions[self.kill] if self.kill else None
            if there and dist(here[:2], there[:2]) > SIGHT_FT:
                self.kill = there = None  # It lost its kill.
            me.meal = (there[0] - here[0], there[1] - here[1]) if there else None
        elif self.died is None:
            self.died = turn
        elif turn - self.died >= BACK_AFTER:
            spiders = [w.positions[c] for c in w.spiders if c in w.active]
            old, self.now = self.now, f"{PREFIX}{int(self.now[len(PREFIX):]) + 1}"
            newborn(w, self.template, old, self.now, spot(w.geometry, self.random, spiders, 40))
            self.policies[self.now] = Monitor(f"{w.seed} {self.now}")
            self.died = self.kill = None
        return births
