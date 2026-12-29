"""Additional synthetic nonoverlapping population for scaling checks only."""

import pickle
import random
import sys
from pathlib import Path
from experiments.djepa4a1.bench import geometry
from spider_sim.retina import Pose, Orientation, Position


def spread(root):
    g = geometry()
    actors, (poses, _) = pickle.loads((root / "frame-001.pkl").read_bytes())
    _, (_, webs) = pickle.loads((root / "frame-385.pkl").read_bytes())
    base = poses[actors[0]]
    rng = random.Random(85104)
    points = []
    for x in range(8, 123, 5):
        for y in range(26, 178, 5):
            point = Position(x, y)
            if g.zone_at(point) and not any(
                poly.contains(point)
                and not all(poly.contains(z.centroid()) for z in g.zones.values())
                for poly in g.impassable
            ):
                points.append((x, y, g.floor_z_at(point)))
    swarm = {
        f"observer_{i}": Pose(
            anchor,
            base.body,
            Orientation(heading=rng.randrange(360), pitch=rng.randrange(-15, 16)),
            base.limit,
        )
        for i, anchor in enumerate(rng.sample(points, 256))
    }
    (root / "frame-spread.pkl").write_bytes(pickle.dumps((list(swarm), (swarm, webs))))


if __name__ == "__main__":
    spread(Path(sys.argv[1]))
