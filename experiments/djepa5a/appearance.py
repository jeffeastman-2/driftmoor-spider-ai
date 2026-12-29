"""What each retinal ray's surface looks like: red, green and blue, with texture.

The game data holds no usable colors. Only the giant spider is described ("chitinous
black armor flecked with grey"), so the other ranges below are authored here.

Appearance must not be a name tag. Species ranges overlap each other and the rock.
Every animal gets its own coat, rock varies from place to place, each episode has its
own light, and far surfaces are noisier. A fresh carcass looks exactly like the live
animal. Only silk changes it: each turn of wrapping covers more of it in white.
"""

from zlib import crc32

import numpy as np

from .aim import rays

# Two ends of each coat, then pattern strength and pattern size in feet.
COATS = {
    "cave_rat": ((0.42, 0.36, 0.30), (0.24, 0.19, 0.15), 0.05, 0.15),
    "cave_cricket": ((0.46, 0.34, 0.20), (0.24, 0.16, 0.10), 0.09, 0.35),
    "freight_spider": ((0.05, 0.05, 0.05), (0.18, 0.17, 0.16), 0.10, 0.25),
    "freight_shadowbeast": ((0.06, 0.05, 0.08), (0.20, 0.17, 0.22), 0.04, 0.50),
    "pen_lizard": ((0.36, 0.38, 0.24), (0.22, 0.22, 0.14), 0.08, 0.50),
    "freight_master": ((0.40, 0.42, 0.25), (0.25, 0.20, 0.14), 0.08, 0.80),
}
OTHER = ((0.45, 0.40, 0.35), (0.20, 0.17, 0.14), 0.06, 0.50)
ROCK = np.array(((0.42, 0.40, 0.38), (0.34, 0.27, 0.20)))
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


def coat(world, cid):
    """One animal's own color, fixed for its life."""
    a, b, strength, size = next((v for k, v in COATS.items() if cid.startswith(k)), OTHER)
    rng = np.random.default_rng(crc32(f"{world.seed}:{cid}".encode()))
    t = rng.random()
    tone = (1 - t) * np.array(a) + t * np.array(b) + rng.normal(0, 0.03, 3)
    return tone, strength * rng.uniform(0.6, 1.4), size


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
            paint = tone + strength * (2 * patches(own, size, crc32(hit.encode())) - 1)
            wrapped = min(1.0, world.food.get(hit, {}).get("wrap_turns", 0) / 3) * 0.85
            out[on] = (1 - wrapped) * paint + wrapped * SILK
        elif hit in ("Wall", "Floor", "Ceiling"):
            s = salt + ("Wall", "Floor", "Ceiling").index(hit)
            mix = patches(p, 12, s)
            paint = mix * ROCK[0] + (1 - mix) * ROCK[1]
            paint = paint + 0.10 * (2 * patches(p, 3, s + 7) - 1)
            paint = paint + 0.08 * (2 * patches(p, 0.5, s + 13) - 1)
            out[on] = paint * (0.85 if hit == "Floor" else 1.0)
    light = np.random.default_rng(world.seed + 7)
    out *= light.uniform(0.8, 1.2) * light.uniform(0.95, 1.05, 3)
    # Its own generator, so looking never changes the game's dice.
    eye_noise = np.random.default_rng((world.seed, world.elapsed_seconds, crc32(view.actor.encode())))
    out += eye_noise.normal(0, 1, out.shape) * (0.02 + 0.06 * view.depth[:, None] / view.limit)
    return np.round(out.clip(0, 1) * 255).astype(np.uint8)
