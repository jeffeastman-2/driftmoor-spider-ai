"""Live RL-1 silk simulation with Driftmoor's native spectator."""
import argparse
import os
import tempfile
from pathlib import Path

from experiments.djepa2a.run import MODEL, MOTOR, HERE
from experiments.djepa2a.teacher import SilkTeacher


def main():
    from experiments.djepa2b.strategies import ConnectedTeacher, NAMES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("C", *NAMES), default="C")
    parser.add_argument("--seed", type=int, default=691)
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--interval", type=float, default=1.)
    args = parser.parse_args()
    base = HERE / "runs-ui"
    base.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=base))
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "viewer.sqlite3")
    from experiments.rl1.cavern import LearnedLiveRun, torch
    from experiments.watch_level2 import create_app
    from aiohttp import web

    class SilkRun(LearnedLiveRun):
        def make_policies(self, world):
            policies = super().make_policies(world)
            world.physical_silk = True
            if args.strategy == "C":
                world.silk_teacher = SilkTeacher()
                self.mode = "dJEPA-2A · C · RL-1 + scripted silk"
            else:
                world.silk_teacher = ConnectedTeacher(args.strategy)
                self.mode = f"dJEPA-2B · RL-1 + {args.strategy}"
            self.controller_signature["silk"] = args.strategy
            return policies

    torch.set_num_threads(1)
    run = SilkRun(folder / "live", MODEL, MOTOR, args.seed, 1000)
    print(folder, flush=True)
    web.run_app(create_app(run, args.interval), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
