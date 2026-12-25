"""dJEPA-2E with automatic spider reactions on a melee reach exit."""
from pathlib import Path
from experiments.djepa2a.run import main
from experiments.djepa2e.run import Reserve
from experiments.djepa2c.ecology import species


class Reactions(Reserve):
    def __init__(self, group, seed):
        super().__init__("C", seed)
        self.spent = set()

    def finish(self, world):
        self.spent.clear()
        super().finish(world)

    def opportunities(self, world, mover, destination):
        from spider_sim.opportunities import exits
        return exits(world, mover, destination, self.spent)

    def bite(self, w, spider, mover, point, result):
        from spider_sim.feeding import food_value
        # The resolver checks vision, weapon, facing and reach at the crossing.
        w.positions[mover] = point
        status, combat, _ = w._stationary_attack(spider, mover)
        if not combat["attempted"]:
            return False
        self.spent.add(spider)
        kind = species(mover)
        killed = w.config.characters[mover].character.current_hp <= 0
        event = dict(event="opportunity_attack", actor=spider, mover=mover,
                     position=list(point), status=status, damage=combat["damage"], killed=killed)
        w.lifecycle_events.append(event)
        result.setdefault("reactions", []).append(event)
        self.stats[kind+"_attempts"] += 1
        self.stats[kind+"_hits"] += int(combat["hit"])
        self.stats[kind+"_kills"] += int(killed)
        self.stats["juvenile_attempts"] += int(spider in w.juveniles)
        if killed:
            self.inside.pop(mover, None)
            w.food[mover] = dict(wrap_turns=0, remaining=food_value(mover, w.bodies[mover]))
        return killed

    def metrics(self):
        metrics = super().metrics()
        for kind in ("rat", "cricket", "shadowbeast"):
            for key in ("attempts", "hits", "kills"):
                name = kind+"_"+key
                metrics[name] = self.stats[name]
        return dict(metrics, juvenile_attempts=self.stats["juvenile_attempts"])


if __name__ == "__main__":
    main(("2F",), Path(__file__).parent/"runs", Reactions,
         dict(baseline="2E", messenger_rounds=100, founder_hunger=.5,
              ecology="C-on", brood=16, incubation=50, juvenile_hp=6,
              juvenile_hunger=Reserve.juvenile_hunger, juvenile_rate=Reserve.juvenile_rate,
              maturity=Reserve.maturity, reactions_per_spider=1))
