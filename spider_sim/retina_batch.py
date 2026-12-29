"""Optional native 2-degree renderer. Build locally with python -m spider_sim.retina_batch."""

import ctypes as ct
import hashlib
import math
import os
import platform
import subprocess
import sys
import tempfile
from array import array
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from .retina import gravity
from .retina_grids import grid, render_grid

SOURCE = Path(__file__).with_name("retina_native.cpp")


def library_path():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    return SOURCE.parent / "__pycache__" / f"retina-{platform.machine()}-{digest}.so"


def build():
    dest = library_path()
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        lib = Path(temp) / dest.name
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-fPIC",
                "-pthread",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                str(SOURCE),
                "-o",
                str(lib),
            ],
            check=True,
        )
        lib.replace(dest)
    _library.cache_clear()
    return dest


D = ct.c_double
Int = ct.c_int
P = ct.POINTER(D)


@lru_cache
def _library():
    if not SOURCE.exists() or not library_path().exists():
        return None
    lib = ct.CDLL(str(library_path()))
    lib.trace.argtypes = [
        P,
        Int,
        P,
        Int,
        P,
        Int,
        P,
        ct.POINTER(Int),
        Int,
        Int,
        Int,
        P,
        ct.POINTER(ct.c_ubyte),
        ct.POINTER(Int),
    ]
    lib.trace.restype = Int
    return lib


@lru_cache
def _directions():
    values = []
    for az, el in grid(2):
        for y in el:
            for x in az:
                a, h = math.radians(x), math.radians(y)
                values.extend(
                    (math.cos(h) * math.cos(a), -math.cos(h) * math.sin(a), math.sin(h))
                )
    assert len(values) == 4500 * 3
    return (D * len(values))(*values)


def _scene(g):
    if g.zone_z_explicit:
        return None
    data = []
    for name, poly in g.zones.items():
        zs = {v[2] for v in poly.vertices if len(v) > 2}
        if len(zs) > 1 or not name:
            return None
        floor = next(iter(zs), g.zone_floor_z.get(name, 0.0))
        data.extend(
            (0, floor, g.zone_ceiling_z.get(name, floor + 8), len(poly.vertices))
        )
        for v in poly.vertices:
            data.extend(v[:2])
    for poly in g.impassable:
        enclosing = all(poly.contains(zone.centroid()) for zone in g.zones.values())
        data.extend((2 if enclosing else 1, 0, 0, len(poly.vertices)))
        for v in poly.vertices:
            data.extend(v[:2])
    return (D * len(data))(*data)


def _bodies(poses):
    values = array("d")
    for p in poses.values():
        b = p.body
        r = p.orientation
        values.extend((*p.anchor, b.depth, b.width, b.height, p.limit))
        for angle in (r.roll, r.pitch, r.heading):
            a = math.radians(angle)
            values.extend((math.cos(a), math.sin(a)))
        for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            values.extend(r.rotate(axis))
    if len(values) != 22 * len(poses):
        raise ValueError("Invalid pose dimensions")
    return (D * len(values)).from_buffer(values)


@dataclass
class PackedViews:
    """Contiguous row-major buffers. Each actor has 2700 forward then 1800 rear samples."""

    depth: ct.Array
    silk: ct.Array
    gravity: tuple


def render_batch(g, frame, actors, *, workers=None, native=True, packed=False):
    """Return ordinary 2° views in input order. Snapshot before calling."""
    return _batch(g, frame, actors, workers=workers, native=native, packed=packed)


def _batch(
    g, frame, actors, *, workers=None, native=True, packed=False, observer_hits=None
):
    actors = tuple(actors)
    if not actors:
        return PackedViews((D * 0)(), (ct.c_ubyte * 0)(), ()) if packed else []
    if workers is None:
        workers = min(os.cpu_count() or 1, len(actors))
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be positive")
    lib = _library() if native else None
    scene = _scene(g) if lib else None
    if scene is None:
        if packed:
            raise RuntimeError("Packed views require a native build and flat zones")
        if observer_hits is not None:
            from .retina import _render

            return [
                _render(g, frame, key, fields=grid(2), observer_hits=observer_hits)
                for key in actors
            ]
        return [render_grid(g, frame, key, 2, native=False) for key in actors]
    poses, webs = frame
    index = {key: i for i, key in enumerate(poses)}
    ids = (Int * len(actors))(*(index[k] for k in actors))
    bounds = [v for pair in webs for corner in pair for v in corner]
    if len(bounds) != 6 * len(webs):
        raise ValueError("Invalid web dimensions")
    n = len(actors) * 4500
    depth = (D * n)()
    silk = (ct.c_ubyte * n)()
    labels = (Int * n)() if observer_hits is not None else None
    if lib.trace(
        scene,
        len(g.zones) + len(g.impassable),
        _bodies(poses),
        len(poses),
        (D * len(bounds))(*bounds),
        len(webs),
        _directions(),
        ids,
        len(actors),
        min(workers, len(actors), os.cpu_count() or 1),
        int(sys.version_info >= (3, 12)),
        depth,
        silk,
        labels,
    ):
        raise RuntimeError("Native retina render failed")
    if labels is not None:
        keys = list(poses)
        terrain = {-1: "Wall", -2: "Ceiling", -3: "Floor", -4: "No hit within range"}
        observer_hits.extend(keys[i] if i >= 0 else terrain[i] for i in labels)
    if packed:
        return PackedViews(
            depth, silk, tuple(gravity(poses[key].orientation) for key in actors)
        )
    views = []
    offset = 0
    for key in actors:
        p = poses[key]
        view = dict(
            gravity=gravity(p.orientation),
            limit=p.limit,
            heading=p.orientation.heading % 360,
        )
        for name, (az, el) in zip(("forward", "rear"), grid(2)):
            rows = []
            signals = []
            for _ in el:
                end = offset + len(az)
                rows.append(depth[offset:end])
                signals.append(list(map(bool, silk[offset:end])))
                offset = end
            view[name] = dict(azimuth=az, elevation=el, depth=rows, silk=signals)
        views.append(view)
    return views


if __name__ == "__main__":
    print(build())
