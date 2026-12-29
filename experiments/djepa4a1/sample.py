"""Fresh paired 3A.1 frames including transparent web bounds."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
from experiments.djepa4a.sample import collect

if __name__ == "__main__":
    root = Path(sys.argv[1])
    with ProcessPoolExecutor(12) as pool:
        list(
            pool.map(
                partial(collect, full_frame=True),
                [(root, g, s) for s in range(85101, 85111) for g in "ABC"],
            )
        )
