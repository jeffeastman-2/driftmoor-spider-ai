"""Run the 4A.4 ecology in another level's rooms. Rules, bodies and residents are unchanged.

Level 2 is the training map. Other levels have authored rooms but no residents, so
this file supplies fixed starting places, prey factories and the courier's two stops.
"""

from unittest.mock import patch

from .record import world_run

# As on Level 2, layout B uses the first half of each list and C uses all of it.
LEVELS = {
    4: dict(
        starts={
            "freight_spider": (84, 84),
            "freight_master_goblin": (60, 88),
            "cave_rat_1": (37, 94),
            "cave_rat_2": (66, 40),
            "cave_cricket_1": (86, 75),
            "cave_cricket_2": (33, 76),
            "pen_lizard_1": (18, 36),
            "pen_lizard_2": (30, 36),
            "pen_lizard_3": (32, 45),
        },
        factories={
            "rat": [
                (82, 92, "Court Kitchens"),
                (37, 94, "Royal Guard Barracks"),
                (25, 40, "Royal Treasury"),
                (52, 111, "Royal Guard Checkpoint"),
                (66, 40, "Throne of Seven Chains"),
                (60, 72, "Hall of Unchosen Queens"),
            ],
            "cricket": [
                (60, 126, "Stairs from City"),
                (54, 50, "Throne of Seven Chains"),
                (86, 75, "Court Kitchens"),
                (33, 76, "Royal Guard Barracks"),
                (18, 45, "Royal Treasury"),
                (56, 98, "Hall of Unchosen Queens"),
                (33, 57, "Treasury Antechamber"),
                (70, 111, "Royal Guard Checkpoint"),
            ],
        },
        courier=("throne_of_seven_chains", "stairs_from_city_entrance"),
    ),
}


def rooms(level):
    """The authored rooms, with starting places for the Level 2 residents."""
    from spider_sim.runtime import game_root

    root = game_root()
    from models.geometry_loader import load_geometry
    from models.space_time import Position

    g = load_geometry(
        root / f"scenario/places/obelisk_reach/echoing_caverns/level-{level}/GEOMETRY.md"
    )
    plan = LEVELS[level]
    # The runner finds the courier's stops by their Level 2 names.
    for name, here in zip(
        ("gate_of_two_peoples_entrance", "broken_lift_shaft"), plan["courier"]
    ):
        g.landmarks[name] = g.landmarks[here]
    starts = {k: Position(*p) for k, p in plan["starts"].items()}
    starts["freight_shadowbeast"] = g.landmarks[plan["courier"][0]]
    g.starting_positions = starts
    return g


def run_in(folder, layout, seed, level=2):
    if level == 2:
        return world_run(folder, layout, seed)
    from spider_sim import ecology

    load = ecology.configure_from_md

    def moved(path):
        config = load(path)
        config.scene_geometry = rooms(level)
        config.items.clear()  # Level 2's props and authored webs stay on Level 2.
        return config

    with patch.object(ecology, "configure_from_md", moved):
        r = world_run(folder, layout, seed)
    w, g = r.world, r.world.geometry
    stops = {k: (x, y, g.zone_at(g.landmarks[here]))
             for (k, (x, y, _)), here in zip(w.messengers.stops.items(), LEVELS[level]["courier"])}
    w.messengers.stops = stops
    w.positions[w.messengers.actor] = stops[w.messengers.origin]
    if w.sources:
        w.sources.layout = {k: v[: len(v) // 2] if layout == "B" else v
                            for k, v in LEVELS[level]["factories"].items()}
    return r
