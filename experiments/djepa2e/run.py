"""Paired 2D-C controls and 2E juvenile reserve trials."""
from pathlib import Path

from experiments.djepa2a.run import main
from experiments.djepa2d.run import Population


class Reserve(Population):
    juvenile_hunger = .4
    juvenile_rate = .01
    maturity = 200


GROUPS = {"2D-C": Population, "2E": Reserve}


def treatment(group, seed):
    return GROUPS[group]("C", seed)


if __name__ == "__main__":
    profiles = {name: dict(juvenile_hunger=cls.juvenile_hunger,
                           juvenile_rate=cls.juvenile_rate, maturity=cls.maturity)
                for name, cls in GROUPS.items()}
    main(tuple(GROUPS), Path(__file__).parent/"runs", treatment,
         dict(profiles=profiles, messenger_rounds=100, founder_hunger=.5,
              ecology="C-on", brood=16, incubation=50, juvenile_hp=6,
              juvenile_food_scale=.25, maturity_food=.5))
