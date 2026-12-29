"""Keep historical poses, casting rays on demand for one viewer."""

from pathlib import Path
from aiohttp import web
from spider_sim.retina import capture, _render
from spider_sim.retina_batch import _batch

SCRIPT = Path(__file__).with_name("eyes.js").read_text()


def spectator_view(geometry, frame, actor, names, sexes, *, resolution="full"):
    """Decorate a private copy for the HTTP viewer only."""
    hits = []
    if resolution == "full":
        data = _batch(geometry, frame, [actor], observer_hits=hits)[0]
    elif resolution == "original":
        data = _render(geometry, frame, actor, observer_hits=hits)
    else:
        raise web.HTTPBadRequest(text="Unknown retinal resolution")
    data["occluded"] = not any(
        any(row) for side in ("forward", "rear") for row in data[side]["depth"]
    )

    def category(key):
        if key in sexes:
            return sexes[key]
        if key not in frame[0]:
            return "empty" if key == "No hit within range" else "terrain"
        for kind in ("shadowbeast", "cricket", "rat", "goblin", "lizard"):
            if kind in key:
                return kind
        return "other"

    data["objects"] = {
        key: dict(name=names.get(key, key), kind=category(key)) for key in set(hits)
    }
    pixels = iter(hits)
    for side in ("forward", "rear"):
        data[side]["hits"] = [
            [next(pixels) for _ in row] for row in data[side]["depth"]
        ]
    return data


def configure_retina(run, world):
    run.mode = run.mode.replace("3A.1", "4A · passive vision")
    decorate = run.decorate_map
    from experiments.watch_level2 import screen_names

    frames = {}
    names = {}
    sexes = {}

    def page(html):
        names.update(screen_names(world))
        sexes.update(world.spiders)
        frames[run.round] = (
            capture(world, run.visible_positions()),
            set(world.active).intersection(world.spiders),
        )
        html = decorate(html)
        hook = "function show(i){const t=TURNS[i];"
        if hook not in html or "updateGrowth(t);" not in html:
            raise RuntimeError("Missing 4A map hooks")
        return html.replace(
            hook, SCRIPT.replace("__EPISODE__", str(run.episode)) + "\n" + hook, 1
        ).replace("updateGrowth(t);", "updateGrowth(t);eyes.show(t);", 1)

    def response(request):
        q = request.query
        turn = q.get("turn", "")
        if (
            q.get("episode") != str(run.episode)
            or not turn.isdecimal()
            or len(turn) > 6
            or int(turn) not in frames
        ):
            raise web.HTTPNotFound()
        frame, alive = frames[int(turn)]
        actor = q.get("actor")
        if actor not in alive:
            raise web.HTTPNotFound()
        return web.json_response(
            spectator_view(
                world.geometry,
                frame,
                actor,
                names,
                sexes,
                resolution=q.get("resolution", "full"),
            ),
            headers={"Cache-Control": "no-store"},
        )

    run.decorate_map = page
    run.retina_response = response
