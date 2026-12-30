"""Rattlesnakes in the generated and authored rooms, as small prey that bites back.

Body, hit points, armor, bite and venom come from the animal's own sheet in Driftmoor.
Three are alive at a time. A dead one is replaced a few turns later, somewhere no spider
is near. What this file adds to the game's rules, for these runs only:

  temper   it lies coiled and slithers a little now and then. It rattles at anything
           bigger than itself within 5 ft, which takes its turn, and bites if that
           animal is still there on its next turn. It never hunts.
  venom    the engine resolves the weapon hit only, so the sheet's poison is applied
           here: a DC 10 Constitution save, 2d4 damage or half.

Spiders have no hearing here, so the rattle itself gives them nothing.
"""

import copy
import random
from math import dist, prod

ALIVE = 3
BACK_AFTER = 5  # Turns before a dead snake is replaced.
CROWDED_FT = 6  # Middle to middle, about 5 ft from its mouth. v3 uses the same figure.
PREFIX = "rattlesnake_"
SHEET = "scenario/creatures/miscellaneous/rattlesnake/"


def resident(cid, name, sheet):
    """One animal, built in the same steps as the game's own scene loader."""
    from engine import md_loader as game

    cfg = dict(type="creature", name=name, faction="neutral",
               creature_file=sheet + "CREATURE.md", identity_file=sheet + "IDENTITY.md",
               soul_file=sheet + "SOUL.md")
    stats = game._actor_record(game.ROOT / cfg["identity_file"], "identity")["stats"]
    game._merge_identity_defaults(cfg, stats)
    session = game._build_creature(cid, cfg, {})
    game._apply_equipment(session, stats, cfg, {}, {}, {}, {})
    assert session.weapons, f"{name} has no bite"
    return session


def newborn(world, template, parent, cid, place):
    """Another animal like `parent`, alive at `place`. The caller gives it a policy."""
    from models.body_geometry import Orientation

    w, session = world, copy.deepcopy(template)
    session.character.id = cid
    w.config.characters[cid] = session
    w.positions[cid] = place
    w.heights[cid] = 0.0
    w.bodies[cid], w.sockets[cid] = w.bodies[parent], w.sockets[parent]
    w.orientations[cid] = Orientation()
    w.max_hp[cid] = w.max_hp[parent]
    w.active.add(cid)
    w.contact_ids[cid] = f"contact_{len(w.contact_ids) + 1}"
    w.tokens = {a: {c: t for c, t in w.contact_ids.items() if c != a} for a in w.positions}


def spot(g, rng, avoid, apart):
    """Open floor away from the given places, a random room first so small rooms count too."""
    from .places import clear

    names = sorted(g.zones)
    for tries in range(4000):
        zone = g.zones[rng.choice(names)]
        xs, ys = zip(*[v[:2] for v in zone.vertices])
        x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
        here = clear(g, x, y, 1)
        # Crowded maps may have no spot that far away, so ask for less after a while.
        if here and all(dist((x, y), p[:2]) >= apart * (1 - tries / 4000) for p in avoid):
            return x, y, here
    raise RuntimeError("No open floor for a snake")


def add(config, seed):
    """Put the first snakes in a scene before the world is built."""
    from models.space_time import Position

    g, rng = config.scene_geometry, random.Random(f"snakes {seed}")
    taken = [(p.x, p.y) for p in g.starting_positions.values()]
    for n in range(1, ALIVE + 1):
        cid = f"{PREFIX}{n}"
        x, y, _ = spot(g, rng, taken, 12)
        taken.append((x, y))
        config.characters[cid] = resident(cid, "Rattlesnake", SHEET)
        g.starting_positions[cid] = Position(x, y)


class Coiled:
    """Lies still, warns, then bites. Reads only what the snake itself senses."""

    def __init__(self, seed):
        self.random = random.Random(seed)
        self.warned = set()

    def choose(self, obs):
        own = prod(obs["self"]["body_dimensions_ft"])
        near = sorted((c for c in obs["contacts"]
                       if c["modality"] == "vision" and c["range_ft"] <= 10
                       and prod(c["body_dimensions_ft"]) > own * 1.5),
                      key=lambda c: c["range_ft"])
        crowding = [c for c in near if c["range_ft"] <= CROWDED_FT]
        warned, self.warned = self.warned, {c["track"] for c in crowding}
        for c in crowding:
            if c["track"] in warned:
                return {"action": "attack", "target": c["track"]}
        if not near and self.random.random() < 0.2:
            return {"action": "move", "heading_deg": self.random.randrange(360), "distance_ft": 5}
        return {"action": "wait"}


class Den:
    """Applies the venom and replaces dead snakes."""

    kind = "snake"

    def __init__(self, run):
        w = self.world = run.world
        self.policies = run.policies
        self.random = random.Random(f"den {w.seed}")
        self.died, self.done = {}, set()
        self.bites = []  # (turn, victim, damage with venom), for scoring only.
        self.template = copy.deepcopy(w.config.characters[PREFIX + "1"])
        for cid in self.snakes():
            self.policies[cid] = Coiled(f"{w.seed} {cid}")
        self.act, w.act = w.act, self.act_with_venom
        self.births, w.replace_dead_prey = w.replace_dead_prey, self.replace

    def snakes(self):
        return [c for c in self.world.config.characters if c.startswith(PREFIX)]

    def act_with_venom(self, actor, command):
        w = self.world
        if not actor.startswith(PREFIX) or command["action"] != "attack":
            return self.act(actor, command)
        result = self.act(actor, command)
        if not result.get("hit"):
            return result
        victim = w._target(actor, result["target"])
        body = w.config.characters[victim].character
        poison = self.random.randint(1, 4) + self.random.randint(1, 4)
        if self.random.randint(1, 20) + (body.constitution - 10) // 2 >= 10:
            poison //= 2
        poison = min(poison, body.current_hp)
        body.current_hp -= poison
        result["damage"] += poison
        if poison and w.incoming_damage.get(victim):  # What the victim feels.
            w.incoming_damage[victim][-1]["damage_hp"] += poison
        if body.current_hp <= 0:
            w.active.discard(victim)
            result["target_defeated"] = True
        self.bites.append((w.elapsed_seconds // 6, victim, result["damage"]))
        return result

    def replace(self):
        w = self.world
        births = self.births()
        turn = w.elapsed_seconds // 6
        for cid in self.snakes():
            if cid in self.done or w.config.characters[cid].character.current_hp > 0:
                continue
            if turn - self.died.setdefault(cid, turn) >= BACK_AFTER:
                self.done.add(cid)
                self.newborn(cid)
        return births

    def newborn(self, parent):
        w = self.world
        cid = f"{PREFIX}{1 + max(int(c[len(PREFIX):]) for c in self.snakes())}"
        spiders = [w.positions[c] for c in w.spiders if c in w.active]
        newborn(w, self.template, parent, cid, spot(w.geometry, self.random, spiders, 30))
        self.policies[cid] = Coiled(f"{w.seed} {cid}")
