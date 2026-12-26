import math
from collections import Counter

import pytest

from experiments.test_lifecycle import world_and_policies

from .factories import Sources, sites, species


@pytest.mark.parametrize("group", list("BC"))
def test_layout(group):
    w, _ = world_and_policies()
    provider = Sources(group)
    for k, n in [("rat", 3), ("cricket", 4)]:
        root = next(a for a in w.prey_roots if species(a) == k)
        opts = provider.layout[k]
        assert len(opts) == n * (2 if group == "C" else 1)
        assert opts[:n] == sites("B")[k]
        counts = Counter()
        saved = w.spawn_random.getstate()
        for _ in range(320):
            x, y, z = provider.birthplace(w, root)
            kind, i, rank, _, _ = provider.events[-1]
            counts[i] += 1
            assert kind == k and z == opts[i][2]
            assert math.dist((x, y), opts[i][:2]) <= 4
            assert all(
                math.dist((x, y), w.positions[a][:2])
                >= max(2, w.bodies[a].width, w.bodies[root].width)
                for a in w.active
            )
        assert len(counts) == len(opts)
        sample = provider.events[-320:]
        w.spawn_random.setstate(saved)
        for _ in range(320):
            provider.birthplace(w, root)
        assert provider.events[-320:] == sample


def test_all_blocked():
    w, _ = world_and_policies()
    p = Sources("B")
    root = next(a for a in w.prey_roots if species(a) == "rat")
    p.layout["rat"] = [(23, 63, "Cistern")]
    with pytest.raises(RuntimeError, match="blocked"):
        p.birthplace(w, root)


@pytest.mark.parametrize("group", ["B", "C"])
def test_replacement_preserves_species_and_restores_routes(group):
    from .factories import replace_with_sources

    w, _ = world_and_policies()
    w.replenish_prey = True
    sources = Sources(group)
    active_before = set(w.active)
    for actor in w.prey_roots:
        w.config.characters[actor].character.current_hp = 0
    births = replace_with_sources(w, type(w).replace_dead_prey, sources)
    assert len(births) == len(sources.events) == 4
    assert w.prey_routes is None
    assert len(w.active) == len(active_before)
    for birth, event in zip(births, sources.events):
        assert species(birth["actor"]) == species(birth["replaces"]) == event[0]
        assert w.positions[birth["actor"]][:2] == event[-2:]
    assert not replace_with_sources(w, type(w).replace_dead_prey, sources)
