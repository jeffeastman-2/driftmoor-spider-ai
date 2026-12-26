"""Compare the same two controller versions at all six censuses."""

import math


def render(pooled):
    colors = ["#526687", "#007a68"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="810" viewBox="0 0 1080 810" font-family="Helvetica,Arial,sans-serif" fill="#17363b">',
        '<rect width="1080" height="810" fill="#faf9f4"/>',
    ]

    def text(x, y, s, size=14, weight=400, align="start", color="#17363b"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{align}" fill="{color}">{s}</text>'
        )

    text(32, 35, "DRIFTMOOR    /    2G.3      •      60 CAVERN RUNS", 13, 700)
    text(32, 76, "Juvenile survival and sibling spacing", 30, 700)
    for i, title in enumerate(
        ("2G.2    Adult speed from birth", "2G.3    Growth-dependent speed")
    ):
        x = 32 + i * 313
        svg.append(f'<rect x="{x}" y="101" width="13" height="13" fill="{colors[i]}"/>')
        text(x + 21, 113, title, 15, 600)
    cols = [
        ("survival_pct", "Alive (%)"),
        ("displacement_ft", "From hatch point (ft)"),
        ("sibling_ft", "Between siblings (ft)"),
    ]
    for col, (key, title) in enumerate(cols):
        x = 142 + col * 308
        text(x, 157, title, 17, 600)
        scale = (
            100 if col == 0 else 10 * math.ceil(max((r[key] or 0) for r in pooled) / 10)
        )
        for g, name in enumerate(("Random", "7 sites", "14 sites")):
            y = 194 + g * 190
            if not col:
                text(30, y + 18, chr(65 + g), 20, 700)
                text(30, y + 40, name, 15)
                text(30, y + 146, "Age", 13, 600)
            for part in (0, 0.5, 1):
                yy = y + 120 * (1 - part)
                svg.append(f'<path d="M{x} {yy}h260" stroke="#ccd5d1"/>')
                text(x - 8, yy + 4, f"{scale * part:g}", 11, 400, "end")
            for i, arm in enumerate(("control", "growth")):
                data = [
                    r for r in pooled if r["group"] == chr(65 + g) and r["arm"] == arm
                ]
                for j, r in enumerate(data):
                    cx = x + 21 + j * 43
                    if not i:
                        text(cx, y + 146, r["age"], 12, 400, "middle")
                    if r[key] is None:
                        continue
                    h = r[key] / scale * 120
                    svg.append(
                        f'<rect x="{cx - 13 + 14 * i}" y="{y + 120 - h}" width="12" height="{h}" fill="{colors[i]}"><title>{arm}, age {r["age"]}, {r[key]:.2f}</title></rect>'
                    )
    text(
        32,
        766,
        "Ages in turns, shown at equal intervals for comparison. Distances include only survivors from broods hatched by turn 800.",
        14,
    )
    text(
        32,
        789,
        "Spacing is the mean straight-line distance across living pairs from the same egg sac. Each layout uses ten matched seeds.",
        14,
    )
    return "\n".join(svg + ["</svg>"])
