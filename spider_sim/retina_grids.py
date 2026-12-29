"""Body-fixed angular grids and nearest-surface area receptors."""

from .retina import _render, FORWARD, REAR
from functools import lru_cache


@lru_cache
def grid(step):
    if step == 0:
        return FORWARD, REAR
    if step not in (1, 2, 4):
        raise ValueError("Expected 1, 2 or 4 degrees")
    return tuple(
        (
            tuple(a + step / 2 for a in range(start, start + 180, step)),
            tuple(h - step / 2 for h in range(top, -top, -step)),
        )
        for start, top in ((-90, 30), (90, 20))
    )


def _pool(view, hits=None):
    """Each output is the closest of four subrays. Resolve ties in scan order."""
    labels = iter(hits) if hits is not None else None
    pooled = []
    for side in ("forward", "rear"):
        f = view[side]
        az, el = f["azimuth"], f["elevation"]
        assert len(az) % 2 == len(el) % 2 == 0
        names = [[next(labels) for _ in az] for _ in el] if labels is not None else None
        depth, silk = [], []
        for y in range(0, len(el), 2):
            depth.append([])
            silk.append([])
            for x in range(0, len(az), 2):
                d, i, j = min(
                    (f["depth"][i][j], i, j) for i in (y, y + 1) for j in (x, x + 1)
                )
                depth[-1].append(d)
                silk[-1].append(f["silk"][i][j])
                if names is not None:
                    pooled.append(names[i][j])

        def centers(values):
            return tuple((a + b) / 2 for a, b in zip(values[::2], values[1::2]))

        view[side] = dict(
            azimuth=centers(az), elevation=centers(el), depth=depth, silk=silk
        )
    if hits is not None:
        hits[:] = pooled
    return view


def render_grid(g, frame, actor, step, *, area=False, native=True):
    """No object identities. A step of zero selects the original 4A grid."""
    if native and step == 2 and not area:
        from .retina_batch import render_batch

        return render_batch(g, frame, [actor], workers=1)[0]
    if area and step not in (2, 4):
        raise ValueError("Expected 2 or 4 degree area cells")
    view = _render(g, frame, actor, fields=grid(step // 2 if area else step))
    return _pool(view) if area else view
