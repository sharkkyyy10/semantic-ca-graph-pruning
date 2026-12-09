"""Export of the site's demo data: one world, all levels, a layout per level, the uniform views and the tiles.

Layout runs top-down. The top level is laid out by a small force simulation; each lower level starts every
node at its parent's position (plus a seeded offset) and runs the same simulation with an extra spring towards
the parent, so a super-node and its children occupy the same region and the site can morph between levels by
interpolating positions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from scagp.budget import Cutter
from scagp.datasets import make_world
from scagp.hierarchy import Hierarchy, build_hierarchy
from scagp.tiles import LOCATOR_PAGE
from scagp.versions import churn, world_versions

DEMO_ENTITIES = 600
DEMO_SEED = 7
ARCHIVE_NAME = "hierarchy.kgt"
VERSION_LABELS = ("seed world", "8 people moved, 5 joined", "8 more moved, 5 more joined")


def pack_circles(radii: list[float]) -> tuple[list[tuple[float, float]], float]:
    """Place circles of the given radii without overlap, as tightly as a greedy front search allows.

    Circles go in order of decreasing radius; each is put at the position tangent to two placed circles (or to
    one, on the right of the first) that lies closest to the origin without overlapping anything. Returns the
    centres (re-centred on the enclosing circle) and the enclosing radius.
    """
    order = sorted(range(len(radii)), key=lambda i: (-radii[i], i))
    placed: list[tuple[float, float, float]] = []
    pos: dict[int, tuple[float, float]] = {}
    for i in order:
        r = radii[i]
        if not placed:
            cand = [(0.0, 0.0)]
        elif len(placed) == 1:
            cand = [(placed[0][2] + r, 0.0)]
        else:
            cand = []
            for a in range(len(placed)):
                for b in range(a + 1, len(placed)):
                    cand.extend(_tangent_points(placed[a], placed[b], r))
        best: tuple[float, float] | None = None
        for x, y in sorted(cand, key=lambda c: (round(c[0] ** 2 + c[1] ** 2, 9), c)):
            if all((x - px) ** 2 + (y - py) ** 2 >= (r + pr) ** 2 - 1e-9 for px, py, pr in placed):
                best = (x, y)
                break
        if best is None:  # cannot happen for tangent candidates, but keep a safe fallback
            far = max((math.hypot(px, py) + pr for px, py, pr in placed), default=0.0)
            best = (far + r, 0.0)
        placed.append((best[0], best[1], r))
        pos[i] = best
    xs = [p[0] for p in placed]
    ys = [p[1] for p in placed]
    rs = [p[2] for p in placed]
    cx = (
        max(x + r for x, r in zip(xs, rs, strict=True)) + min(x - r for x, r in zip(xs, rs, strict=True))
    ) / 2
    cy = (
        max(y + r for y, r in zip(ys, rs, strict=True)) + min(y - r for y, r in zip(ys, rs, strict=True))
    ) / 2
    centred = [(pos[i][0] - cx, pos[i][1] - cy) for i in range(len(radii))]
    enclose = max(math.hypot(x, y) + radii[i] for i, (x, y) in enumerate(centred))
    return centred, enclose


def _tangent_points(
    a: tuple[float, float, float], b: tuple[float, float, float], r: float
) -> list[tuple[float, float]]:
    """Centres of a circle of radius ``r`` touching circles ``a`` and ``b`` from outside."""
    (ax, ay, ar), (bx, by, br) = a, b
    da, db = ar + r, br + r
    dx, dy = bx - ax, by - ay
    d = math.hypot(dx, dy)
    if d == 0 or d > da + db or d < abs(da - db):
        return []
    along = (da * da - db * db + d * d) / (2 * d)
    h = math.sqrt(max(0.0, da * da - along * along))
    mx, my = ax + along * dx / d, ay + along * dy / d
    return [(mx - h * dy / d, my + h * dx / d), (mx + h * dy / d, my - h * dx / d)]


GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))


def level_layouts(hier: Hierarchy) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Nested packing: a super-node is a circle of area proportional to its entities, its children packed
    around its centre (each packing turned by a golden-angle step per cluster id, so two-way splits do
    not all line up). Returns positions ``(k, 2)`` and radii ``(k,)`` per level, fitted to the unit square.
    """
    depth = hier.depth
    radius = [np.sqrt(lv.size.astype(np.float64)) for lv in hier.levels]
    offset: list[np.ndarray] = [np.zeros((lv.k, 2)) for lv in hier.levels]
    for level in range(1, depth):
        lv = hier.levels[level]
        for node, kids in enumerate(lv.children):
            centres, _ = pack_circles([float(radius[level - 1][c]) for c in kids])
            angle = GOLDEN_ANGLE * int(lv.cluster_ids[node])
            ca, sa = math.cos(angle), math.sin(angle)
            for c, (x, y) in zip(kids, centres, strict=True):
                offset[level - 1][c] = (x * ca - y * sa, x * sa + y * ca)
    top = hier.levels[depth - 1]
    top_centres, _ = pack_circles([float(r) for r in radius[depth - 1]])
    pos: list[np.ndarray] = [np.zeros((lv.k, 2)) for lv in hier.levels]
    pos[depth - 1] = np.asarray(top_centres, dtype=np.float64).reshape(top.k, 2)
    for level in range(depth - 2, -1, -1):
        up = hier.levels[level + 1]
        lv = hier.levels[level]
        parent = np.array([int(up.assign[int(cid)]) for cid in lv.cluster_ids], dtype=np.int64)
        pos[level] = pos[level + 1][parent] + offset[level]
    lo = np.min([np.min(p - r[:, None], axis=0) for p, r in zip(pos, radius, strict=True)], axis=0)
    hi = np.max([np.max(p + r[:, None], axis=0) for p, r in zip(pos, radius, strict=True)], axis=0)
    scale = 1.0 / float(max(hi - lo))
    shift = (1.0 - (hi - lo) * scale) / 2
    out_pos = [np.round((p - lo) * scale + shift, 5) for p in pos]
    return out_pos, [np.round(r * scale, 6) for r in radius]


GOLDEN_BUDGETS = (64, 256, 1024)


def golden(cutter: Cutter, queries: list[list[int]]) -> list[dict[str, Any]]:
    """Reference mixed cuts the site's TypeScript port must reproduce exactly."""
    hier = cutter.hier
    cases = []
    for query in queries:
        ctxs = cutter.mixed(query, GOLDEN_BUDGETS)
        for b in GOLDEN_BUDGETS:
            ctx = ctxs[b]
            cases.append(
                {
                    "query": query,
                    "budget": b,
                    "tokens": ctx.tokens,
                    "text": ctx.text,
                    "shown": [[e[0], int(hier.levels[e[0]].cluster_ids[e[1]])] for e in ctx.shown],
                    "expanded": sorted(
                        {f"{e[0]}:{int(hier.levels[e[0]].cluster_ids[e[1]])}" for e in ctx.expanded}
                    ),
                    "pages": sorted({q // LOCATOR_PAGE for q in query}),
                }
            )
    return cases


def export(
    out: Path, entities: int = DEMO_ENTITIES, seed: int = DEMO_SEED, golden_out: Path | None = None
) -> dict[str, Any]:
    world = make_world(entities, 40, seed)
    graphs = world_versions(world)
    hiers = [build_hierarchy(g) for g in graphs]
    hier = hiers[-1]
    cutter = Cutter(hier)
    layouts, radii = level_layouts(hier)
    kg = hier.kg
    type_names = sorted(set(kg.types))
    levels = []
    for li, lv in enumerate(hier.levels):
        lines = [cutter.summ.line(li, i) for i in range(lv.k)]
        dominant = []
        for i in range(lv.k):
            members = hier.members(li, i)
            counts = np.bincount([type_names.index(kg.types[m]) for m in members], minlength=len(type_names))
            dominant.append(int(np.argmax(counts)))
        edges_w: dict[tuple[int, int], int] = {}
        for (a, b, _r), c in lv.edges.items():
            key = (a, b) if a < b else (b, a)
            edges_w[key] = edges_w.get(key, 0) + c
        parent = (
            [int(hier.levels[li + 1].assign[int(cid)]) for cid in lv.cluster_ids]
            if li + 1 < hier.depth
            else [-1] * lv.k
        )
        levels.append(
            {
                "k": lv.k,
                "sigma": lv.sigma,
                "chars": sum(len(x) + 1 for x in lines),
                "ids": [int(x) for x in lv.cluster_ids],
                "size": [int(x) for x in lv.size],
                "x": [float(x) for x in layouts[li][:, 0]],
                "y": [float(y) for y in layouts[li][:, 1]],
                "r": [float(r) for r in radii[li]],
                "parent": parent,
                "type": dominant,
                "lines": lines,
                "edges": [[a, b, w] for (a, b), w in sorted(edges_w.items())],
            }
        )
    doc: dict[str, Any] = {
        "version": 1,
        "world": {"entities": kg.n, "facts": len(kg.facts), "seed": seed},
        "types": type_names,
        "levels": levels,
        "questions": [
            {"text": q.text, "query": [kg.index(e) for e in q.query]} for q in world.questions[:12]
        ],
        "names": list(kg.names),
        "archive": out.with_name(ARCHIVE_NAME).name,
        "versions": [
            {"version": i + 1, "label": lab, "entities": g.n}
            for i, (lab, g) in enumerate(zip(VERSION_LABELS, graphs, strict=False))
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    archive = out.with_name(ARCHIVE_NAME)
    churn(archive, hiers, list(VERSION_LABELS[: len(hiers)]))
    if golden_out is not None:
        queries = [q["query"] for q in doc["questions"][:4]]
        golden_out.parent.mkdir(parents=True, exist_ok=True)
        golden_out.write_text(json.dumps(golden(cutter, queries), indent=1) + "\n", encoding="utf-8")
    return doc
