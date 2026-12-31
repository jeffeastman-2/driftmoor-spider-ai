"""What each retinal ray's surface looks like: red, green and blue, with light texture.

Each species has its own color, authored beside its bounding box in Driftmoor's
IDENTITY.md (Jeff's decision, 2026-12-29). Rock walls and floors have colors of their
own here, since maps hold none. Individuals differ slightly, and far surfaces are a
little noisier. The brain receives only the color on each ray, never a name or number,
but with distinct colors that is close to being told the species of what it sees.

A fresh carcass looks exactly like the live animal. Only silk changes it: each turn
of wrapping covers more of it in white.
"""

import re
from zlib import crc32

import numpy as np

from .aim import rays

PLAIN = (0.62, 0.55, 0.50)  # For any creature with no authored color yet.
WALL, FLOOR = np.array((0.50, 0.53, 0.56)), np.array((0.34, 0.34, 0.33))
SILK = np.array((0.78, 0.77, 0.72))


def speckle(cells, salt):
    """Repeatable uniform values for integer cells, one per row."""
    h = np.full(len(cells), salt, np.uint64)
    with np.errstate(over="ignore"):
        for c in cells.T:
            h = (h ^ (c.astype(np.int64).astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)))
            h = h * np.uint64(0xBF58476D1CE4E5B9)
            h ^= h >> np.uint64(29)
    return (h >> np.uint64(11)).astype(float) / 2**53


def patches(points, size, salt):
    return speckle(np.floor(points / size), salt)[:, None]


def authored(identity):
    """The species color from an IDENTITY.md bounding-box section, or None."""
    found = re.search(r"^- \*\*color:\*\*\s*#([0-9a-fA-F]{6})\s*$", identity or "", re.MULTILINE)
    return tuple(int(found[1][i:i + 2], 16) / 255 for i in (0, 2, 4)) if found else None


def coat(world, cid):
    """One animal's color, a slight variation on its species, fixed for its life."""
    tone = authored(world.config.characters[cid].identity) or PLAIN
    tone = getattr(world, "palette", {}).get(tone, tone)  # See palette.py.
    rng = np.random.default_rng(crc32(f"{world.seed}:{cid}".encode()))
    return np.array(tone) + rng.normal(0, 0.015, 3), 0.03, 0.25


def colors(world, view):
    """[4500, 3] bytes. Reads hit identities to paint surfaces, and returns only paint."""
    poses = view.frame[0]
    me = poses[view.actor]
    turn = np.array([me.orientation.rotate(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])
    eye = np.array(me.anchor) + turn[2] * me.body.height / 2
    points = eye + (rays() @ turn) * view.depth[:, None]
    out = np.zeros((len(points), 3))
    salt = crc32(str(world.geometry.name).encode())
    for hit in set(view.hits):
        on = view.hits == hit
        p = points[on]
        if hit in poses:
            tone, strength, size = coat(world, hit)
            o = poses[hit].orientation
            axes = np.array([o.rotate(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])
            own = (p - np.array(poses[hit].anchor)) @ axes.T
            veil = getattr(world, "veiled", {}).get(hit, 0)  # See shade.py.
            if veil:
                rock = getattr(world, "palette", {}).get("Wall", WALL)
                tone = (1 - veil) * tone + veil * np.array(rock)
            paint = tone + strength * (2 * patches(own, size, crc32(hit.encode())) - 1)
            wrapped = min(1.0, world.food.get(hit, {}).get("wrap_turns", 0) / 3) * 0.85
            out[on] = (1 - wrapped) * paint + wrapped * SILK
        elif hit in ("Wall", "Floor", "Ceiling"):
            s = salt + ("Wall", "Floor", "Ceiling").index(hit)
            rock = FLOOR if hit == "Floor" else WALL
            rock = getattr(world, "palette", {}).get("Floor" if hit == "Floor" else "Wall", rock)
            paint = rock + 0.05 * (2 * patches(p, 3, s + 7) - 1)
            out[on] = paint + 0.04 * (2 * patches(p, 0.5, s + 13) - 1)
    light = np.random.default_rng(world.seed + 7)
    out *= light.uniform(0.9, 1.1)
    # Its own generator, so looking never changes the game's dice.
    eye_noise = np.random.default_rng((world.seed, world.elapsed_seconds, crc32(view.actor.encode())))
    out += eye_noise.normal(0, 1, out.shape) * (0.01 + 0.03 * view.depth[:, None] / view.limit)
    return np.round(out.clip(0, 1) * 255).astype(np.uint8)
