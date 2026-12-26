"""Watch the growth-speed benchmark with the 2G.2 developmental mask."""
import sys

from experiments.djepa2g1.view import main

if __name__ == "__main__":
    # Keep the movement treatment when the launcher restarts in the project venv.
    sys.argv.append("--growth-speed")
    main(developmental=True)
