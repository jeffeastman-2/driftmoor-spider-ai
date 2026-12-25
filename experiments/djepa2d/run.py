"""Matched brood-size experiment on the C-on messenger ecology."""
import random
from pathlib import Path

from experiments.djepa2a.run import main
from experiments.djepa2c.ecology import Treatment

BROODS = dict(A=2, B=8, C=16, D=32)


class Population(Treatment):
    juvenile_hunger = .9
    juvenile_rate = .02
    maturity = 100

    def __init__(self, group, seed):
        super().__init__("C-on", seed)
        self.brood = BROODS[group]
        self.incubation = 2 if group == "A" else 50
        self.sex_rng = random.Random(seed + 22000000)

    def nursery(self, world, sac):
        from models.body_geometry import Body
        from spider_sim.lifecycle import nearby_position
        body = Body(1, 1, .5, "spiderling")
        places = []
        for _ in range(self.brood):
            place = nearby_position(world, sac["position"], body, places)
            if place is None:
                return []
            places.append(place)
        return [(self.sex_rng.choice(("male", "female")), p) for p in places]

    def newborn(self, world, cid):
        world.juveniles[cid] = dict(born=world.elapsed_seconds+6, food=0.)
        world.hunger[cid] = self.juvenile_hunger
        world.max_hp[cid] = world.config.characters[cid].character.current_hp = 6
        self.resize(world, cid, 1)

    @staticmethod
    def resize(world, cid, width):
        from models.body_geometry import Body, body_sockets
        body = Body(width, width, width/2, "spiderling")
        world.bodies[cid] = body
        world.sockets[cid] = body_sockets(body)

    def grow(self, world):
        source = next(iter(world.spiders))
        for cid, state in list(world.juveniles.items()):
            if cid not in world.active:
                del world.juveniles[cid]
                world.lifecycle_events.append(dict(event="juvenile_death", actor=cid))
                continue
            age = (world.elapsed_seconds+6-state["born"])//6
            meals = state["food"]
            if age >= self.maturity and meals >= .5:
                del world.juveniles[cid]
                world.bodies[cid] = world.bodies[source]
                world.sockets[cid] = world.sockets[source]
                hp = world.config.characters[cid].character
                world.max_hp[cid] = world.max_hp[source]
                hp.current_hp = round(hp.current_hp * world.max_hp[cid]/6)
                world.lifecycle_events.append(dict(event="matured", actor=cid))
            else:
                width = 1 + int(meals >= .15) + int(meals >= .35)
                if world.bodies[cid].width != width:
                    self.resize(world, cid, width)

    def report(self, world, stats):
        adults = (world.active & world.spiders.keys()) - world.juveniles.keys()
        pending = sum(not s["hatched"] for s in world.egg_sacs.values())
        return dict(born=stats["born"], juvenile_deaths=stats["juvenile_death"],
                    juvenile_starved=stats["juvenile_starved"], juveniles=len(world.juveniles),
                    matured=stats["matured"], eligible=stats["eligible"], adults=len(adults),
                    pairs=min(sum(world.spiders[c] == sex for c in adults) for sex in ("male","female")),
                    pending=pending, extinct=int(not adults and not world.juveniles and not pending),
                    consumed=round(stats["consumed"], 6))


if __name__ == "__main__":
    main("ABCD", Path(__file__).parent/"runs", Population,
         dict(broods=BROODS, messenger_rounds=100, founder_hunger=.5, ecology="C-on",
              juvenile_hunger=.9, incubation=50, maturity=100, juvenile_hp=6,
              juvenile_food_scale=.25, juvenile_hunger_rate=.02))
