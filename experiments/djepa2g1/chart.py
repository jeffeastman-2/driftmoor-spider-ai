"""Render matched seed outcomes without additional dependencies."""

import math
from statistics import mean


def chart(groups):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 742" width="1060" height="742" font-family="Helvetica,Arial,sans-serif" fill="#183238">',
        '<rect width="1060" height="742" fill="#faf9f4"/>',
    ]

    def label(x, y, text, size=14, bold=400, color="#183238", align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{align}" fill="{color}">{text}</text>'
        )

    label(32, 38, "DRIFTMOOR    /    2G.1     +     LEVEL 2", 13, 700, "#52676b")
    label(32, 80, "Prey sources and spider populations", 29, 700)
    colors = dict(A="#516183", B="#00776d", C="#b44924")
    for x, g, title in zip(
        [32, 280, 597],
        groups,
        ["A   Random floor", "B   3 burrows + 4 nests", "C   6 burrows + 8 nests"],
    ):
        svg.append(f'<rect x="{x}" y="105" width="14" height="14" fill="{colors[g]}"/>')
        label(x + 22, 118, title, 16, 600)
    label(32, 163, "Seed", 15, 700)
    seeds = list(groups["A"])
    for j, s in enumerate(seeds + [None]):
        y = 194 + j * 46
        if j % 2 == 0:
            svg.append(
                f'<rect x="20" y="{y - 20}" width="1020" height="45" fill="{"#e2eae5" if s is None else "#f0f0ea"}"/>'
            )
        label(32, y + 8, s or "Mean", 15, 600)
    for x, key, title in [
        (108, "mean_last_200", "Living, last 200 turns"),
        (436, "adults", "Adults at turn 1,000"),
        (758, "lost", "Couriers lost out of 10"),
    ]:
        label(x, 163, title, 16, 700)
        scale = (
            10
            if key == "lost"
            else max(
                10,
                math.ceil(
                    max(r[key] for group in groups.values() for r in group.values())
                    / 10
                )
                * 10,
            )
        )
        for j, s in enumerate(seeds + [None]):
            for i, (g, group) in enumerate(groups.items()):
                y = 194 + j * 46 + i * 13 - 12
                v = group[s][key] if s else mean(r[key] for r in group.values())
                w = 220 * v / scale
                svg.append(
                    f'<rect x="{x}" y="{y}" width="{w:.2f}" height="9" fill="{colors[g]}"/>'
                )
                label(
                    x + w + 5,
                    y + 9,
                    f"{v:.1f}" if key == "mean_last_200" or not s else v,
                    12,
                    600,
                    colors[g],
                )
    label(
        32,
        722,
        "Each row compares three runs with the same initial seed. Bar scales are independent across columns.",
        14,
        400,
        "#52676b",
    )
    return "\n".join(svg + ["</svg>"])
