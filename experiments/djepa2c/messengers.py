"""Immediate rat and cricket replacement with periodic couriers instead of resident predators."""
from pathlib import Path
from spider_sim.messengers import FOUNDER_HUNGER
from experiments.djepa2a.run import main
from experiments.djepa2c.ecology import RULES, Treatment

if __name__ == "__main__":
    main(("A-off","A-on","C-off","C-on"), Path(__file__).parent/"runs-messengers",
         Treatment, dict(founder_hunger=FOUNDER_HUNGER, messenger_rounds=100, delay_rounds=0, rules=RULES,
                         builder="2A single sheet", delayed=[], trapping=["C"]))
