"""Compare three scripted connected web strategies with the 2A controls."""
from experiments.djepa2a.run import main
from experiments.djepa2b.strategies import NAMES
from pathlib import Path

if __name__ == "__main__":
    main(NAMES, Path(__file__).resolve().parent / "runs")
