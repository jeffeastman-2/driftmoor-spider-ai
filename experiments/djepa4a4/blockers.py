"""Count combinations of objects enclosing eyes in 4A.4 blackouts."""

from collections import Counter, defaultdict
from pathlib import Path
import pickle
import sys
from experiments.djepa4a3.inspect_frames import origin, containers
from experiments.djepa4a3.report import read, save


def summarize(root):
    totals = Counter()
    for path in sorted(root.glob("*/frames.pkl")):
        affected = defaultdict(list)
        for row in read(path.parent / "zeros.csv"):
            if int(row["recovered"]):
                affected[int(row["turn"])].append(row["actor"])
        with path.open("rb") as stream:
            for _ in range(400):
                turn, _, _, active, (poses, _) = pickle.load(stream)
                for cid in affected[turn]:
                    hits, _ = containers(poses, cid, origin(poses[cid]))

                    def name(k):
                        kind = next(
                            (
                                s
                                for s in (
                                    "spider",
                                    "shadowbeast",
                                    "goblin",
                                    "cricket",
                                    "rat",
                                    "lizard",
                                )
                                if s in k
                            ),
                            k,
                        )
                        return ("active_" if k in active else "inactive_") + kind

                    causes = "+".join(sorted(set(map(name, hits))))
                    totals[path.parent.name[0], causes] += 1
    save(
        root / "blockers.csv",
        [dict(layout=k, blockers=b, views=n) for (k, b), n in sorted(totals.items())],
    )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
