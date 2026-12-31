"""Draws hero-light.svg and hero-dark.svg: a real 2D RRT* run through a small city
seen from above, where the letters of ABHINAV are obstacles too.

Usage: python assets/hero.py   (needs numpy)
"""
from pathlib import Path

import numpy as np

W, H = 1200, 460
TOP, BOTTOM, SCALE, STROKE, MARGIN, DRONE = 142, 318, 0.4, 13, 19, 16
START, GOAL = np.array([62.0, 392.0]), np.array([1138.0, 70.0])
STEP, RADIUS, NODES, BATCHES = 40, 80, 1700, 30
THEMES = {
    "light": dict(bg="#e9f0f2", street="#dbe6e9", tree="#7fb0bb", roof="#b4c9d0", edge="#8fabb5", shade="#c3d2d7", ink="#12303f", path="#d9411e"),
    "dark": dict(bg="#0e2430", street="#132d3a", tree="#2f6875", roof="#29495a", edge="#48707f", shade="#081820", ink="#e6eff0", path="#ffb224"),
}
# x, y, width, height. Gaps inside a row are too narrow to fly through.
BUILDINGS = np.array([
    (168, 176, 62, 74), (160, 262, 74, 62), (172, 336, 58, 98),
    (298, 26, 70, 84), (306, 122, 56, 70), (296, 204, 72, 66),
    (864, 196, 66, 70), (872, 278, 54, 64), (862, 354, 70, 80),
    (994, 26, 60, 76), (986, 114, 74, 64), (996, 190, 58, 82),
    (40, 60, 62, 88), (440, 36, 92, 48), (640, 30, 64, 62), (440, 374, 64, 56),
    (622, 366, 104, 52), (1076, 350, 84, 80), (1116, 176, 60, 66),
], float)
# x, y, radius
SILOS = np.array([(256, 398, 17), (140, 120, 15), (768, 112, 24), (572, 350, 18), (986, 376, 20), (392, 348, 20)], float)


def arc(cx, cy, rx, ry):
    t = np.linspace(-np.pi / 2, np.pi / 2, 14)
    return [(cx + rx * np.cos(a), cy + ry * np.sin(a)) for a in t]


def letters():
    """Each letter as polylines on a unit-high box, laid out left to right."""
    h = BOTTOM - TOP
    a = (122, [[(0, h), (61, 0), (122, h)], [(24, h * .66), (98, h * .66)]])
    b = (92, [[(0, 0), *arc(44, h * .24, 40, h * .24), (0, h * .48)],
              [(0, h * .48), *arc(46, h * .74, 46, h * .26), (0, h), (0, 0)]])
    hh = (100, [[(0, 0), (0, h)], [(100, 0), (100, h)], [(0, h / 2), (100, h / 2)]])
    i = (0, [[(0, 0), (0, h)]])
    n = (106, [[(0, h), (0, 0), (106, h), (106, 0)]])
    v = (122, [[(0, 0), (61, h), (122, 0)]])
    word, gap = [a, b, hh, i, n, a, v], 58
    x = (W - sum(w for w, _ in word) - gap * (len(word) - 1)) / 2
    out = []
    for width, lines in word:
        out += [np.array(line, float) + (x, TOP) for line in lines]
        x += width + gap
    centre = np.array([W / 2, H / 2])
    return [centre + (p - centre) * SCALE for p in out]


LINES = letters()
SEG_A = np.concatenate([p[:-1] for p in LINES])
SEG_D = np.concatenate([p[1:] - p[:-1] for p in LINES])


def clearance(p, q):
    """Smallest distance from segment p-q to any letter, building or silo."""
    n = max(2, int(np.linalg.norm(q - p) / 3) + 1)
    pts = (p + np.linspace(0, 1, n)[:, None] * (q - p))[:, None]
    rel = pts - SEG_A
    t = np.clip((rel * SEG_D).sum(-1) / (SEG_D ** 2).sum(-1), 0, 1)
    letter = np.linalg.norm(rel - t[..., None] * SEG_D, axis=-1).min() - STROKE / 2
    lo, size = BUILDINGS[:, :2], BUILDINGS[:, 2:]
    box = np.linalg.norm(np.maximum(np.maximum(lo - pts, pts - lo - size), 0), axis=-1).min()
    silo = (np.linalg.norm(pts - SILOS[:, :2], axis=-1) - SILOS[:, 2]).min()
    return min(letter, box, silo)


def free(p, q):
    return clearance(p, q) > MARGIN


def rrt_star(seed):
    rng = np.random.default_rng(seed)
    pts, parent, cost = [START], [-1], [0.0]
    while len(pts) < NODES:
        s = rng.uniform((14, 14), (W - 14, H - 14))
        arr = np.array(pts)
        d = np.linalg.norm(arr - s, axis=1)
        k = int(d.argmin())
        new = arr[k] + (s - arr[k]) * min(1, STEP / max(d[k], 1e-9))
        if not free(arr[k], new):
            continue
        dist = np.linalg.norm(arr - new, axis=1)
        near = [j for j in np.flatnonzero(dist < RADIUS) if free(arr[j], new)]
        best = min(near, key=lambda j: cost[j] + dist[j])
        idx = len(pts)
        pts.append(new); parent.append(best); cost.append(cost[best] + dist[best])
        for j in near:
            gain = cost[j] - (cost[idx] + dist[j])
            if gain > 1e-9:
                parent[j] = idx
                stack = [j]
                while stack:
                    m = stack.pop()
                    cost[m] -= gain
                    stack += [c for c, p in enumerate(parent) if p == m]
    arr = np.array(pts)
    d = np.linalg.norm(arr - GOAL, axis=1)
    ends = [j for j in np.flatnonzero(d < RADIUS) if free(arr[j], GOAL)]
    k = min(ends, key=lambda j: cost[j] + d[j])
    total, path = cost[k] + d[k], [GOAL]
    while k != -1:
        path.append(arr[k]); k = parent[k]
    path = path[::-1]
    assert all(free(p, q) for p, q in zip(path, path[1:])), "path hits an obstacle"
    return arr, parent, path, total


def d_attr(line):
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in line)


def smooth(path):
    """Round the corners (Chaikin), checking the curve still clears every obstacle."""
    p = np.array(path)
    for _ in range(3):
        a, b = p[:-1], p[1:]
        p = np.concatenate([p[:1], np.stack([a * .75 + b * .25, a * .25 + b * .75], 1).reshape(-1, 2), p[-1:]])
    assert all(clearance(a, b) > DRONE for a, b in zip(p, p[1:])), "drone would touch an obstacle"
    return p


def city(c):
    """Shadows, then roofs."""
    shade = roofs = ""
    for k, (x, y, w, h) in enumerate(BUILDINGS):
        shade += f'<path d="M{x:g} {y:g}h{w:g}l9 11v{h:g}h{-w:g}l-9-11z"/>'
        roofs += f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="3"/>'
        roofs += f'<rect x="{x + 6:g}" y="{y + 6:g}" width="{w - 12:g}" height="{h - 12:g}" rx="1" stroke-width="1"/>'
        ux, uy = (x + 13, y + 13) if k % 2 else (x + w - 29, y + h - 25)
        roofs += f'<rect x="{ux:g}" y="{uy:g}" width="16" height="12" fill="{c['edge']}"/>'
    for x, y, r in SILOS:
        shade += f'<circle cx="{x + 7:g}" cy="{y + 9:g}" r="{r:g}"/>'
        roofs += f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}"/><circle cx="{x:g}" cy="{y:g}" r="{r * .45:g}" stroke-width="1"/>'
    return f'<g fill="{c["shade"]}">{shade}</g>\n<g fill="{c["roof"]}" stroke="{c["edge"]}" stroke-width="1.5">{roofs}</g>'


def svg(theme, arr, parent, path):
    c, size = THEMES[theme], NODES // BATCHES
    tree = ""
    for b in range(BATCHES):
        idx = range(max(1, b * size), (b + 1) * size)
        d = "".join(d_attr((arr[parent[i]], arr[i])) for i in idx)
        tree += f'<path d="{d}" style="animation-delay:{b * .09:.2f}s"/>\n'
    word = "".join(f'<path d="{d_attr(p)}"/>' for p in LINES)
    route = d_attr(path)
    grid = "".join(f"M{x} 0V{H}" for x in range(40, W, 40)) + "".join(f"M0 {y}H{W}" for y in range(30, H, 40))
    pads = "".join(f'<circle cx="{x:g}" cy="{y:g}" r="{r}" stroke-dasharray="5 4"/>' for (x, y), r in ((START, 20), (GOAL, 32)))
    rotors = "".join(f'<circle cx="{x}" cy="{y}" r="7"/>' for x in (-12, 12) for y in (-12, 12))
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="A drone's planned path weaving between buildings and around the name ABHINAV, seen from above">
<style>
.t path{{animation:grow .5s ease-out backwards}}
.r{{stroke-dasharray:1;animation:fly 5s 3s ease-in-out backwards}}
.u{{offset-path:path("{route}");offset-rotate:0deg;offset-distance:100%;animation:go 5s 3s ease-in-out backwards}}
@keyframes grow{{from{{opacity:0}}}}
@keyframes fly{{from{{stroke-dashoffset:1}}to{{stroke-dashoffset:0}}}}
@keyframes go{{from{{offset-distance:0%}}}}
@media (prefers-reduced-motion:reduce){{.t path,.r,.u{{animation:none}}}}
</style>
<clipPath id="c"><rect width="{W}" height="{H}" rx="14"/></clipPath>
<g clip-path="url(#c)">
<rect width="{W}" height="{H}" fill="{c['bg']}"/>
<path d="{grid}" stroke="{c['street']}" stroke-width="1.5"/>
<g class="t" fill="none" stroke="{c['tree']}" stroke-width="1.1" stroke-linecap="round">
{tree}</g>
{city(c)}
<g fill="none" stroke-width="{STROKE}" stroke-linecap="round" stroke-linejoin="round"><g stroke="{c['shade']}" transform="translate(5 7)">{word}</g><g stroke="{c['ink']}">{word}</g></g>
<g fill="{c['bg']}" stroke="{c['path']}" stroke-width="2">{pads}</g>
<g fill="none" stroke-linecap="round" stroke-linejoin="round"><path class="r" pathLength="1" d="{route}" stroke="{c['bg']}" stroke-width="10"/><path class="r" pathLength="1" d="{route}" stroke="{c['path']}" stroke-width="4.5"/></g>
<circle cx="{START[0]:g}" cy="{START[1]:g}" r="7" fill="{c['path']}"/>
<g class="u" fill="{c['bg']}" stroke="{c['path']}" stroke-width="3.5"><g transform="scale({DRONE / 21:.2f})"><path d="M-12-12 12 12M12-12-12 12"/>{rotors}<circle r="4" fill="{c['path']}"/></g></g>
</g>
</svg>
'''


if __name__ == "__main__":
    arr, parent, path, total = rrt_star(seed=8899)
    curve = smooth(path)
    for theme in THEMES:
        Path(__file__).with_name(f"hero-{theme}.svg").write_text(svg(theme, arr, parent, curve), encoding="utf-8")
    straight = np.linalg.norm(GOAL - START)
    print(f"{NODES} nodes, path {total:.0f}, straight line {straight:.0f}, ratio {total / straight:.3f}")
