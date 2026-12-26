"""Static spectator annotations, derived from the actual replacement sites."""

from html import escape
from .factories import sites

STYLES = {
    "rat": ("R", "Rat burrow", "#ffc265"),
    "cricket": ("C", "Cricket nest", "#75edbb"),
}


def label(group):
    if group == "A":
        detail = "Random floor · no factories"
    else:
        layout = sites(group)
        detail = (
            f"{len(layout['rat'])} rat burrows + {len(layout['cricket'])} cricket nests"
        )
    return f"dJEPA-2G.1 · {group} · {detail} · RL-1"


def decorate(page, group):
    if group == "A":
        return page
    marks = [
        '<g id="prey-factories" font-family="system-ui,sans-serif" pointer-events="none">'
    ]
    for kind, points in sites(group).items():
        prefix, name, color = STYLES[kind]
        for i, (x, y, zone) in enumerate(points, 1):
            tag = f"{prefix}{i}"
            title = escape(f"{name} {tag} · {zone} ({x}, {y}) · 4 ft radius")
            shape = (
                '<path d="M-2.4 0 A2.4 2.4 0 0 1 2.4 0 V1.7 H-2.4 Z"/>'
                if kind == "rat"
                else '<path d="M0 -2.6 2.9 0 0 2.6 -2.9 0 Z"/>'
            )
            marks.append(
                f'<g data-factory="{tag}" transform="translate({x} {-y})">'
                f'<circle r="4" stroke="{color}" fill="{color}" fill-opacity=".09" stroke-width=".34" stroke-dasharray=".85 .55"/>'
                f'<g transform="translate(0 -4)" fill="{color}" stroke="#131e24" stroke-width=".35" pointer-events="visiblePainted">'
                f"<title>{title}</title>{shape}"
                f'<text text-anchor="middle" y=".55" font-size="1.85" font-weight="800" fill="#102126" stroke="none">{tag}</text></g></g>'
            )
    marks.append("</g>")
    start = page.index("<svg id='map'")
    end = page.index("</svg><script>const FRAMES", start)
    # Keep the centre clear for creatures, even when the site is occupied.
    page = page[:end] + "".join(marks) + page[end:]
    key = (
        '<div style="position:absolute;bottom:8px;left:8px;z-index:3;background:#10191fec;'
        'padding:5px 9px;border-radius:6px;font:12px system-ui;pointer-events:none">'
        '<b style="color:#ffc265">R</b> Rat burrow &nbsp; <b style="color:#75edbb">C</b> Cricket nest'
        " &nbsp; · &nbsp; 4 ft spawn radius</div>"
    )
    return page.replace("<div id='coordReadout'", key + "<div id='coordReadout'", 1)
