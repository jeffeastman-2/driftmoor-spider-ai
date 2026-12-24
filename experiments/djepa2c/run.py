"""Matched prey replenishment × entanglement × construction trials."""
from pathlib import Path
from experiments.djepa2a.run import main
from experiments.djepa2c.ecology import DELAY, GROUPS, RULES, Treatment

if __name__ == "__main__":
    main(GROUPS, Path(__file__).resolve().parent/"runs", Treatment,
         dict(delay_rounds=DELAY, rules=RULES, builder="2A single sheet",
              delayed=["B","D"], trapping=["C","D"]))
