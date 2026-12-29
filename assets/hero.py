"""Draws hero-light.svg and hero-dark.svg: a real 2D RRT* run with the letters of ABHINAV as obstacles.

Usage: python assets/hero.py   (needs numpy)
"""
from pathlib import Path

import numpy as np

W, H = 1200, 420
TOP, BOTTOM, SCALE, STROKE, MARGIN = 122, 298, 0.7, 18, 7
START, GOAL = np.array([48.0, 372.0]), np.array([1152.0, 48.0])
STEP, RADIUS, NODES, BATCHES = 42, 78, 1500, 30
THEMES = {
    "light": dict(bg="#e9f0f2", tree="#5b95a3", ink="#12303f", path="#d9411e"),
    "dark": dict(bg="#0e2430", tree="#3f7f8e", ink="#e6eff0", path="#ffb224"),
}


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


def free(p, q):
    """True if segment p-q keeps STROKE/2 + MARGIN away from every letter."""
    n = max(2, int(np.linalg.norm(q - p) / 3) + 1)
    pts = p + np.linspace(0, 1, n)[:, None] * (q - p)
    rel = pts[:, None] - SEG_A
    t = np.clip((rel * SEG_D).sum(-1) / (SEG_D ** 2).sum(-1), 0, 1)
    return np.linalg.norm(rel - t[..., None] * SEG_D, axis=-1).min() > STROKE / 2 + MARGIN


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
    assert all(free(p, q) for p, q in zip(path, path[1:])), "path hits a letter"
    return arr, parent, path, total


def d_attr(line):
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in line)


def svg(theme, arr, parent, path):
    c, size = THEMES[theme], NODES // BATCHES
    tree = ""
    for b in range(BATCHES):
        idx = range(max(1, b * size), (b + 1) * size)
        d = "".join(d_attr((arr[parent[i]], arr[i])) for i in idx)
        tree += f'<path d="{d}" style="animation-delay:{b * .09:.2f}s"/>\n'
    word = "".join(f'<path d="{d_attr(p)}"/>' for p in LINES)
    route = d_attr(path)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="ABHINAV, with a planned flight path curving around the letters">
<style>
.t path{{animation:grow .5s ease-out backwards}}
.r{{stroke-dasharray:1;animation:fly 2.6s 3s ease-in-out backwards}}
.u{{offset-path:path("{route}");offset-rotate:0deg;offset-distance:100%;animation:go 2.6s 3s ease-in-out backwards}}
@keyframes grow{{from{{opacity:0}}}}
@keyframes fly{{from{{stroke-dashoffset:1}}to{{stroke-dashoffset:0}}}}
@keyframes go{{from{{offset-distance:0%}}}}
@media (prefers-reduced-motion:reduce){{.t path,.r,.u{{animation:none}}}}
</style>
<rect width="{W}" height="{H}" rx="14" fill="{c['bg']}"/>
<g class="t" fill="none" stroke="{c['tree']}" stroke-width="1.3" stroke-linecap="round">
{tree}</g>
<g fill="none" stroke="{c['ink']}" stroke-width="{STROKE}" stroke-linecap="round" stroke-linejoin="round">{word}</g>
<path class="r" pathLength="1" d="{route}" fill="none" stroke="{c['path']}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="{START[0]}" cy="{START[1]}" r="9" fill="{c['path']}"/>
<g class="u" fill="{c['bg']}" stroke="{c['path']}" stroke-width="4"><path d="M-13-13 13 13M13-13-13 13"/><circle cx="-13" cy="-13" r="7"/><circle cx="13" cy="-13" r="7"/><circle cx="-13" cy="13" r="7"/><circle cx="13" cy="13" r="7"/></g>
</svg>
'''


if __name__ == "__main__":
    arr, parent, path, total = rrt_star(seed=8899)
    for theme in THEMES:
        Path(__file__).with_name(f"hero-{theme}.svg").write_text(svg(theme, arr, parent, path), encoding="utf-8")
    straight = np.linalg.norm(GOAL - START)
    print(f"{NODES} nodes, path {total:.0f}, straight line {straight:.0f}, ratio {total / straight:.3f}")
