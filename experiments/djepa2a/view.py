"""Live RL-1 silk simulation with Driftmoor's native spectator."""
import argparse
import os
import tempfile
from pathlib import Path

from experiments.djepa2a.run import MODEL, MOTOR, HERE
from experiments.djepa2a.teacher import SilkTeacher


def main(*, configure_spectator=None):
    from experiments.djepa2c.ecology import GROUPS, Treatment
    from experiments.djepa2b.strategies import ConnectedTeacher, NAMES
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strategy", choices=("C", *NAMES))
    mode.add_argument("--population", choices=list("ABCDEF"), help="2D groups A-D, E reserves, F opportunity attacks")
    mode.add_argument("--ecology", choices=GROUPS)
    mode.add_argument("--messengers", type=int, metavar="ROUNDS",
                      help="Alternate Gate and Lift crossings at this interval (default 100)")
    parser.add_argument("--routes", action="store_true", help="Optional predictable prey routes outside the benchmark")
    parser.add_argument("--seed", type=int, default=691)
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--interval", type=float, default=2.)
    args = parser.parse_args()
    if not .1 <= args.interval <= 60:
        parser.error("Choose an interval from 0.1 to 60 seconds")
    if args.messengers is not None and args.messengers < 1:
        parser.error("The messenger interval must be positive")
    if args.routes and args.strategy:
        parser.error("--routes requires an ecology or messenger profile")
    if not args.strategy and not args.ecology:
        args.ecology = "C-on"
        args.messengers = args.messengers or 100
    base = HERE / "runs-ui"
    base.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=base))
    os.environ["DRIFTMOOR_WORLD_DB"] = str(folder / "viewer.sqlite3")
    from experiments.rl1.cavern import LearnedLiveRun, torch
    from experiments.watch_level2 import create_app
    from aiohttp import web

    class SilkRun(LearnedLiveRun):
        display_interval = args.interval

        def make_policies(self, world):
            policies = super().make_policies(world)
            world.physical_silk = True
            if args.ecology:
                world.treatment = Treatment(args.ecology, world.seed)
                world.silk_teacher = SilkTeacher() if world.treatment.building else None
                self.mode = f"dJEPA-2C · {args.ecology} · RL-1"
                if args.messengers:
                    from spider_sim.messengers import MessengerSchedule
                    world.messengers = MessengerSchedule(world, policies, args.messengers)
                    self.mode = f"RL-1 · messenger every {args.messengers} rounds"
                    self.controller_signature["messenger_rounds"] = args.messengers
                if args.population:
                    from experiments.djepa2d.run import Population
                    if args.population == "F":
                        from experiments.djepa2f.run import Reactions
                        world.treatment = Reactions("2F", world.seed)
                        self.mode = "dJEPA-2F · RL-1"
                    elif args.population == "E":
                        from experiments.djepa2e.run import Reserve
                        world.treatment = Reserve("C", world.seed)
                        self.mode = "dJEPA-2E · RL-1"
                    else:
                        world.treatment = Population(args.population, world.seed)
                        self.mode = f"dJEPA-2D · {args.population} · RL-1"
                    self.controller_signature["population"] = args.population
                if args.routes:
                    from experiments.djepa2c.routes import ForagingRoutes
                    world.prey_routes = ForagingRoutes(world)
                    self.mode += " · recurring routes"
                self.controller_signature["routes"] = args.routes
            elif args.strategy == "C":
                world.silk_teacher = SilkTeacher()
                self.mode = "dJEPA-2A · C · RL-1 + scripted silk"
            else:
                world.silk_teacher = ConnectedTeacher(args.strategy)
                self.mode = f"dJEPA-2B · RL-1 + {args.strategy}"
            self.controller_signature["silk"] = args.ecology or args.strategy
            if configure_spectator:
                configure_spectator(self, world)
            return policies

        def status(self):
            state = super().status()
            t = self.world.treatment
            if t:
                prey = sum(a in self.world.prey_roots for a in self.world.active)
                catches = t.stats["authored_catches"] + t.stats["new_catches"]
                state["message"] += f" · prey {prey}/4 · held {len(t.held)} · catches {catches}"
            if args.population:
                state["message"] += f" · {args.interval:g}s/turn · brood {t.brood} · incubation {t.incubation} · juveniles {len(self.world.juveniles)}"
            if args.population == "F":
                counts = [sum(t.stats[k+"_"+metric] for k in ("rat","cricket","shadowbeast"))
                          for metric in ("attempts","hits","kills")]
                state["message"] += " · reactions {} · hits {} · kills {}".format(*counts)
            if hasattr(t,"impact"):
                state["message"] += f" · dispersal steps {t.impact['departures']}/{t.impact['opportunities']}"
            schedule = self.world.messengers
            if schedule:
                where = (f"{schedule.origin} → {schedule.destination}" if schedule.actor
                         else f"next courier at round {schedule.next_round}")
                state["message"] += f" · {where} · delivered {schedule.delivered} · lost {schedule.lost}"
            return state

    torch.set_num_threads(1)
    run = SilkRun(folder / "live", MODEL, MOTOR, args.seed, 1000)
    print(folder, flush=True)
    web.run_app(create_app(run, args.interval), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
