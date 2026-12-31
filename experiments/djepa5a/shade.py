"""A shadowbeast that hunts: the first animal here that is more danger than dinner.

Body, hit points, armor, claw and resistances come from its own sheet in Driftmoor. So does the
behavior, as far as these caverns allow. One is alive at a time. The courier that crosses the
cavern is the same species and stays as it was: it walks, never fights, and leaves a meal.

  prowl    it walks from room to room, unseen
  stalk    it has seen something its own size or smaller, no smaller than a hatched spider.
           It picks the smallest of those within 30 ft, otherwise the nearest within 60 ft
  strike   it claws, or sweeps everything within 10 ft when that attack is ready
  vanish   after a few strikes, a kill, a bad wound, or when outnumbered, it runs
  lurk     then it lies still and mends, before it prowls again

It has no hunger and eats nothing. The hunting lizard is fair game too.

What this file adds to the game's rules, for these runs only:

  sweep     a DC 12 Dexterity save or 2d6 damage and 10 ft less speed for a turn, ready again on
            a 5 or 6. The engine has weapon hits only.
  shadow    its feet are silent, so vibration does not give it away, and its color sinks into the
            rock until it strikes. Its shape and distance can still be seen.
  dissolve  it leaves no body and no food.
"""

import copy
import random
from math import atan2, degrees, hypot, prod

from .snakes import newborn, resident, spot

PREFIX = "shade_"
SHEET = "scenario/creatures/monsters/shadowbeast/"
BACK_AFTER = 40  # Turns before a dead one is replaced.
SIGHT_FT, NEAR_FT = 60, 30
SMALLEST, LARGEST = 3.0, 40.0  # Body volumes it will attack. A grown spider is 32.
STRIKES = 3  # Attacks before it slips away.
LURK, LURK_FED = 30, 50  # Turns it stays away, longer after a kill.
HURT = 0.5
OUTNUMBERED = 3  # This many large animals within 15 ft.
HEAL_EVERY = 3
SWEEP_FT = 10
VEIL = 0.85  # How far its color sinks into the rock.
SHOWN = 2  # Turns it stays visible after a strike.


class Shade:
    """Decides from `obs` and its own body."""

    def __init__(self, seed):
        self.random = random.Random(seed)
        self.heading = self.random.uniform(0, 360)
        self.goal, self.health = "prowl", 1.0
        self.strikes = self.away = 0
        self.ready = True  # The sweep.

    def leave(self, turns):
        self.away, self.strikes = turns, 0

    def choose(self, obs):
        own, last = obs["self"], obs.get("last_result") or {}
        mine = prod(own["body_dimensions_ft"])
        seen = sorted(((hypot(*c["relative_position_ft"][:2]), prod(c["body_dimensions_ft"]), c)
                       for c in obs["contacts"]
                       if c["modality"] == "vision" and c["range_ft"] <= SIGHT_FT
                       and c["body_dimensions_ft"] != own["body_dimensions_ft"]),  # Its own kind.
                      key=lambda t: t[0])
        self.health = own["hp_fraction"]
        if not self.ready:
            self.ready = self.random.randint(1, 6) >= 5
        stuck = last.get("action") == "move" and last.get("distance_ft", 0) < 3
        large = [t for t in seen if t[1] >= SMALLEST]
        if last.get("target_defeated"):
            self.leave(LURK_FED)
        elif not self.away and (self.strikes >= STRIKES or self.health < HURT
                                or sum(t[0] <= 15 for t in large) >= OUTNUMBERED):
            self.leave(LURK)
        if self.away:
            self.away -= self.health >= HURT  # Badly hurt, it waits until it has mended.
            if large and large[0][0] < NEAR_FT:
                away = self.toward(large[0][2]) + 180
                return self.go("vanish", away + stuck * self.random.choice((-80, 80)), 45)
            self.goal = "lurk"
            return {"action": "wait"}
        prey = [t for t in large if t[1] <= max(LARGEST, mine)]
        close = [t for t in prey if t[0] <= NEAR_FT]
        if prey:
            gap, _, contact = min(close, key=lambda t: (t[1], t[0])) if close else prey[0]
            if self.ready and gap <= SWEEP_FT - 1:
                self.goal, self.ready = "sweep", False
                self.strikes += 1
                return {"action": "wait"}
            if last.get("status") == "outside_attack_arc" or gap < 1:
                return self.go("strike", self.toward(contact) + 180, 4)
            if gap <= 6:
                self.goal = "strike"
                self.strikes += 1
                return {"action": "attack", "target": contact["track"]}
            return self.go("stalk", self.toward(contact), min(20 if gap > 25 else 40, gap - 4))
        self.strikes = 0
        if stuck:
            self.heading += 180 + self.random.uniform(-80, 80)
        self.heading += self.random.uniform(-15, 15)
        return self.go("prowl", self.heading, 20)

    @staticmethod
    def toward(contact):
        return degrees(atan2(*contact["relative_position_ft"][1::-1]))

    def go(self, goal, heading, feet):
        self.goal = goal
        return {"action": "move", "heading_deg": heading % 360, "distance_ft": feet}


def add(config, seed):
    """Put it in a scene before the world is built, away from everyone."""
    from models.space_time import Position

    g, cid = config.scene_geometry, PREFIX + "1"
    x, y, _ = spot(g, random.Random(f"shade {seed}"),
                   [(p.x, p.y) for p in g.starting_positions.values()], 40)
    config.characters[cid] = resident(cid, "Shadowbeast", SHEET)
    g.starting_positions[cid] = Position(x, y)


class Gloom:
    """The shadowbeast's body: its sweep, its shadow, mending, and what happens when it dies."""

    kind = "shade"

    def __init__(self, run):
        w = self.world = run.world
        self.policies = run.policies
        self.random = random.Random(f"gloom {w.seed}")
        self.now, self.died = PREFIX + "1", None
        self.template = copy.deepcopy(w.config.characters[self.now])
        self.bites, self.killed, self.goals = [], [], []  # For scoring only.
        self.sweeps = 0
        self.slowed = {}  # Victim: (usual speed, turn it wears off).
        self.shown = -SHOWN
        self.policies[self.now] = Shade(f"{w.seed} {self.now}")
        w.silent, w.veiled = {self.now}, {self.now: VEIL}  # Read by tremor.py and appearance.py.
        self.act, w.act = w.act, self.act_and_sweep
        self.births, w.replace_dead_prey = w.replace_dead_prey, self.replace

    @property
    def turn(self):
        return self.world.elapsed_seconds // 6

    def act_and_sweep(self, actor, command):
        w = self.world
        result = self.act(actor, command)
        if actor == self.now:
            me = self.policies[actor]
            self.goals.append(me.goal)
            if command["action"] == "attack" or me.goal == "sweep":
                self.shown = self.turn
                w.veiled.pop(actor, None)
            if result.get("hit"):
                self.count(w._target(actor, result["target"]), result["damage"])
            elif me.goal == "sweep" and command["action"] == "wait":
                self.sweep(result)
        if result.get("target_defeated") and w._target(actor, result["target"]) == self.now:
            w.food[self.now] = dict(wrap_turns=0, remaining=0.0)
            w.retired_carcasses.add(self.now)  # It dissolves.
        return result

    def count(self, victim, damage):
        w = self.world
        self.bites.append((self.turn, victim, damage))
        if w.config.characters[victim].character.current_hp <= 0:
            self.killed.append(victim)

    def sweep(self, result):
        from spider_sim.feeding import food_value

        w = self.world
        self.sweeps += 1
        result["status"] = "swept"
        near = [c["track"] for c in w.observation_for(self.now)["contacts"]
                if c["modality"] == "vision" and hypot(*c["relative_position_ft"][:2]) <= SWEEP_FT]
        for victim in sorted(w._target(self.now, t) for t in near):
            body = w.config.characters[victim].character
            if self.random.randint(1, 20) + (body.dexterity - 10) // 2 >= 12:
                continue
            harm = min(body.current_hp, self.random.randint(1, 6) + self.random.randint(1, 6))
            if victim in w.spiders:
                w.incoming_damage.setdefault(victim, []).append(
                    dict(damage_hp=harm, attacker=w.tokens[victim][self.now]))
            body.current_hp -= harm
            usual = self.slowed.get(victim, (body.speed,))[0]
            self.slowed[victim] = usual, self.turn + 1
            feet = int("".join(ch for ch in usual.split("ft")[0] if ch.isdigit()) or 30)
            body.speed = f"{max(5, feet - 10)} ft"
            if body.current_hp <= 0:
                w.active.discard(victim)
                result["target_defeated"], result["target"] = True, w.tokens[self.now][victim]
                if victim not in w.spiders and victim not in w.food:
                    w.food[victim] = dict(wrap_turns=0, remaining=food_value(victim, w.bodies[victim]))
            self.count(victim, harm)
        w.last_results[self.now] = dict(result)

    def replace(self):
        """Runs once at the end of every turn."""
        w = self.world
        births = self.births()
        for victim, (usual, until) in list(self.slowed.items()):
            if self.turn >= until:
                w.config.characters[victim].character.speed = usual
                del self.slowed[victim]
        body = w.config.characters[self.now].character
        if body.current_hp > 0:
            if self.turn - self.shown >= SHOWN:
                w.veiled[self.now] = VEIL
            if self.policies[self.now].goal == "lurk" and self.turn % HEAL_EVERY == 0:
                body.current_hp = min(w.max_hp[self.now], body.current_hp + 1)
        elif self.died is None:
            self.died = self.turn
        elif self.turn - self.died >= BACK_AFTER:
            spiders = [w.positions[c] for c in w.spiders if c in w.active]
            old, self.now = self.now, f"{PREFIX}{int(self.now[len(PREFIX):]) + 1}"
            newborn(w, self.template, old, self.now, spot(w.geometry, self.random, spiders, 40))
            self.policies[self.now] = Shade(f"{w.seed} {self.now}")
            w.silent, w.veiled = {self.now}, {self.now: VEIL}
            self.died = None
        return births
