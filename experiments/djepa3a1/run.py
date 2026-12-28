"""Rerun the frozen 3A pilot with geometry-only prey replacement."""

from pathlib import Path
from experiments.djepa3a.run import main

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    main(output=HERE / "runs", allow_prey_overlap=True)
