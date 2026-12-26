"""Show the paired change for every cavern on a shared scale."""

import math


def render(pairs):
    layout = ["Random floor", "7 factories", "14 factories"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="570" viewBox="0 0 1050 570" font-family="Helvetica,Arial,sans-serif" fill="#16333a">',
        '<rect width="1050" height="570" fill="#faf9f4"/>',
    ]

    def text(x, y, s, size=14, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{s}</text>'
        )

    text(32, 36, "DRIFTMOOR   /   2G.2     •     JUVENILE SURVIVAL", 13, 700)
    text(32, 75, "Change in survival through age 200", 29, 700)
    text(
        32,
        102,
        "2G.2 minus 2G.1 in percentage points. Each row starts from the same seed across all layouts.",
        16,
    )
    text(30, 147, "Seed", 15, 700)
    scale = max(10, 10 * math.ceil(max(abs(p["change_pp"] or 0) for p in pairs) / 10))
    seeds = sorted({p["seed"] for p in pairs})
    for j, s in enumerate(seeds):
        y = 204 + 34 * j
        if j % 2 == 0:
            svg.append(
                f'<rect x="20" y="{y - 16}" width="1010" height="32" fill="#ecefe9"/>'
            )
        text(30, y + 5, s, 14, 600)
    for i, g in enumerate("ABC"):
        x = 240 + i * 312
        text(x, 147, g + "   " + layout[i], 18, 700, "middle")
        for k in [-1, 0, 1]:
            text(x + 106 * k, 175, f"{k * scale:+d}" if k else "0", 12, 400, "middle")
        svg.append(f'<path d="M{x} 186v342" stroke="#8da2a0"/>')
        for row in pairs:
            if row["group"] != g:
                continue
            y = 204 + 34 * seeds.index(row["seed"])
            d = row["change_pp"]
            if d is None:
                text(x, y + 5, "n/a", 13, 400, "middle")
                continue
            w = 106 * d / scale
            color = "#00746b" if d >= 0 else "#b84627"
            svg.append(
                f'<rect x="{x + min(0, w)}" y="{y - 6}" width="{abs(w)}" height="12" rx="2" fill="{color}"/>'
            )
            text(
                x + w + (5 if d >= 0 else -5),
                y + 4,
                f"{d:+.1f}",
                12,
                600,
                "start" if d >= 0 else "end",
            )
    text(
        30,
        550,
        "Only hatchlings with a full 200-turn observation window are included. Positive values favor the developmental mask.",
        14,
    )
    return "\n".join(svg + ["</svg>"])
