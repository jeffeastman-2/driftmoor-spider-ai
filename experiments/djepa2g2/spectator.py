"""Observer-only developmental history. No extra controller inputs."""

import json
from pathlib import Path
from .development import Development

SCRIPT = Path(__file__).with_name("growth.js").read_text()


def configure_growth(run, world, group, growth_speed=False):
    world.treatment = Development(group, world.seed)
    run.mode = run.mode.replace("2G.1", "2G.2")
    if growth_speed:
        from .stride import GrowingStride

        world.treatment = GrowingStride(group, world.seed)
        run.mode = run.mode.replace("2G.2", "2G.3") + " · age cap 5–30 ft"
        run.controller_signature["growth_speed"] = True
    run.controller_signature["development_mask"] = True
    decorate = run.decorate_map
    timeline = {}

    def render(page):
        for cid, state in world.juveniles.items():
            rec = timeline.setdefault(cid, dict(born=state["born"] // 6, food=[]))
            if growth_speed:
                from .stride import speed

                rates = rec.setdefault("speed", [])
                rate = speed(run.round - rec["born"])
                if not rates or rates[-1][1] != rate:
                    rates.append([run.round, rate])
            amount = state["food"]
            if not rec["food"] or rec["food"][-1][1] != amount:
                rec["food"].append([run.round, amount])
        for e in world.lifecycle_events:
            if e["event"] == "matured":
                timeline[e["actor"]]["mature"] = run.round
        for cid, rec in timeline.items():
            if cid not in world.active:
                rec.setdefault("death", run.round)
        data = json.dumps(timeline, separators=(",", ":")).replace("<", "\\u003c")
        sacs = {
            key: [
                sac["laid_at"] // 6,
                timeline[sac["children"][0]]["born"] if sac["hatched"] else None,
            ]
            for key, sac in world.egg_sacs.items()
        }
        page = decorate(page)
        hook = "function show(i){const t=TURNS[i];"
        if hook not in page:
            raise RuntimeError("Missing history slider hook")
        return page.replace(
            hook,
            SCRIPT.replace("__HISTORY__", data).replace(
                "__SAC_TIMES__", json.dumps(sacs)
            )
            + "\n"
            + hook,
            1,
        ).replace(
            "rd.textContent='Turn '+t;", "rd.textContent='Turn '+t;updateGrowth(t);", 1
        )

    run.decorate_map = render
