"""Open the 2F spectator with an optional factory layout."""

import argparse
import os
import sys
from importlib.util import find_spec
from pathlib import Path

from .factories import Sources, replace_with_sources


def main(
    *, developmental=False, dispersal=False, overlap=False, retina=False, torsos=False
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=list("ABC"))
    parser.add_argument("--seed", type=int, default=727)
    parser.add_argument(
        "--port",
        type=int,
        default=8106
        if torsos
        else 8104
        if retina
        else 8098
        if overlap
        else 8097
        if dispersal
        else 8094
        if developmental
        else 8091,
    )
    parser.add_argument("--interval", type=float, default=1.0)
    if developmental:
        parser.add_argument(
            "--growth-speed",
            action="store_true",
            help="Scale movement from 5 to 30 ft with age (outside the 2G.2 benchmark)",
        )
    args = parser.parse_args()
    if dispersal or overlap:
        args.growth_speed = True
    missing = [name for name in ("aiohttp", "torch") if find_spec(name) is None]
    if missing:
        # Homebrew Python may be the shell default outside an activated venv.
        if sys.prefix == sys.base_prefix:
            for env in (
                Path(__file__).resolve().parents[2] / ".venv",
                Path.home() / "Documents/ChatGPT/Driftmoor Spider AI/.venv",
            ):
                python = env / "bin/python"
                if (
                    (env / "pyvenv.cfg").is_file()
                    and python.is_file()
                    and str(python) != sys.executable
                ):
                    print(f"Using spider environment {python}", flush=True)
                    os.execv(
                        str(python),
                        [
                            str(python),
                            "-m",
                            "experiments.djepa4a4.view"
                            if torsos
                            else "experiments.djepa4a.view"
                            if retina
                            else "experiments.djepa3a1.view"
                            if overlap
                            else "experiments.djepa2g4.view"
                            if dispersal
                            else "experiments.djepa2g2.view"
                            if developmental
                            else "experiments.djepa2g1.view",
                            *sys.argv[1:],
                        ],
                    )
        parser.error(
            f"Missing {', '.join(missing)} in {sys.executable}. Activate the spider environment and install requirements.txt."
        )

    from spider_sim.ecology import EcologyEncounter
    from experiments.djepa2a import view

    if args.group != "A":
        original = EcologyEncounter.replace_dead_prey

        def replenish(world):
            if not hasattr(world, "factory_sources"):
                world.factory_sources = Sources(args.group)
            return replace_with_sources(world, original, world.factory_sources)

        EcologyEncounter.replace_dead_prey = replenish
    sys.argv = [
        sys.argv[0],
        "--population",
        "F",
        "--seed",
        str(args.seed),
        "--port",
        str(args.port),
        "--interval",
        str(args.interval),
    ]
    version = ("2G.3" if args.growth_speed else "2G.2") if developmental else "2G.1"
    if dispersal:
        version = "2G.4"
    if overlap:
        version = "3A.1"
    print("4A.4" if torsos else "4A" if retina else version, "layout", args.group)
    from .overlay import decorate, label

    def configure(run, world):
        run.mode = label(args.group)
        run.controller_signature["factory_layout"] = args.group
        run.decorate_map = lambda page: decorate(page, args.group)
        if developmental:
            from experiments.djepa2g2.spectator import configure_growth

            configure_growth(run, world, args.group, args.growth_speed)
            if overlap:
                world.allow_prey_overlap = True
                run.controller_signature["allow_prey_overlap"] = True
                run.mode = run.mode.replace("2G.3", "3A.1") + " · prey overlap allowed"
            if retina:
                from experiments.djepa4a.spectator import configure_retina

                configure_retina(run, world)
                if torsos:
                    from spider_sim.torso import Torsos

                    world.torsos = Torsos(world)
                    run.mode = run.mode.replace("4A ·", "4A.4 · solid torsos ·")
                    run.controller_signature["solid_torsos"] = True
            if dispersal:
                from experiments.djepa2g4.policy import Learned, HERE
                from experiments.djepa2a.run import digest

                world.treatment = Learned(args.group, world.seed)
                run.controller_signature["dispersal_sha256"] = digest(
                    HERE / "model.json"
                )
                run.mode = run.mode.replace("2G.3", "2G.4") + " · learned dispersal"

    view.main(configure_spectator=configure)


if __name__ == "__main__":
    main()
