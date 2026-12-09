"""Evaluation: answer-support recall at a token budget, for our cuts and every baseline.

A question's gold support is the set of facts on its relation path. A fact is supported when the context
shows its subject's entity line (which lists all of the subject's facts by name). Support recall is the share
of gold facts supported, averaged per question. Summary lines never count as support.
"""

from __future__ import annotations

import gzip
import json
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from scagp.archive import HEADER, LOCATOR_LEVEL, TRAILER, Archive, write_archive
from scagp.baselines import leiden_available, leiden_hierarchy, random_similarity_hierarchy
from scagp.budget import Context, Cutter, Element, support_recall
from scagp.datasets import World
from scagp.hierarchy import Hierarchy, build_hierarchy
from scagp.wl import stable_hash

OURS_MIXED = "ours:mixed"
OURS_UNIFORM = "ours:uniform"
OURS_IDENTITY = "ours:mixed_identity"
IDENTITY_WEIGHT = 0.8
LEIDEN = "baseline:leiden_summaries"
RANDOM_CUT = "baseline:random_cut"
RANDOM_SIM = "baseline:random_similarity"
FLAT_PPR = "baseline:flat_ppr"
METHOD_ORDER = (OURS_MIXED, OURS_IDENTITY, OURS_UNIFORM, LEIDEN, RANDOM_SIM, RANDOM_CUT, FLAT_PPR)


@dataclass
class MethodResult:
    recall: dict[int, list[float]]
    tiles: dict[int, list[int]] = field(default_factory=dict)
    bytes: dict[int, list[int]] = field(default_factory=dict)
    lines: dict[int, list[int]] = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class Evaluation:
    budgets: tuple[int, ...]
    hops: list[int]
    results: dict[str, MethodResult]
    hierarchies: dict[str, Hierarchy]
    build_seconds: dict[str, float]
    skipped: dict[str, str]
    archive_bytes: dict[str, int] = field(default_factory=dict)
    graph_json_gzip: int = 0


@dataclass(frozen=True)
class ByteModel:
    """What a range-request client downloads from one hierarchy's archive."""

    base: int
    bundles: dict[tuple[int, int], int]
    pages: list[int]
    page: int
    total: int

    def cost(self, cutter: Cutter, expanded: Sequence[Element], query: Sequence[int]) -> int:
        keys = {(e[0], int(cutter.hier.levels[e[0]].cluster_ids[e[1]])) for e in expanded}
        pages = {q // self.page for q in query}
        return self.base + sum(self.bundles[k] for k in keys) + sum(self.pages[p] for p in pages)


def byte_model(cutter: Cutter) -> ByteModel:
    """Measure a real archive: header, trailer and meta once, a bundle per expansion, a page per entity."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "h.kgt"
        write_archive(path, cutter)
        arc = Archive.open(path)
        t = arc.trailer()
        bundles = {k: e.length for k, e in arc.directory().items() if k[0] != LOCATOR_LEVEL}
        meta = arc.meta()
        return ByteModel(
            base=HEADER.size + TRAILER.size + t.meta_length,
            bundles=bundles,
            pages=[int(ref[1]) for ref in meta["loc"]],
            page=int(meta["page"]),
            total=len(arc.data),
        )


def _timed(fn: Callable[[], Hierarchy]) -> tuple[Hierarchy, float]:
    t = time.perf_counter()
    h = fn()
    return h, time.perf_counter() - t


def evaluate(world: World, budgets: Sequence[int], seed: int = 1234) -> Evaluation:
    kg = world.kg
    budgets = tuple(sorted(set(budgets)))
    hier: dict[str, Hierarchy] = {}
    build: dict[str, float] = {}
    skipped: dict[str, str] = {}
    hier["ours"], build["ours"] = _timed(lambda: build_hierarchy(kg))
    hier["identity"], build["identity"] = _timed(lambda: build_hierarchy(kg, identity_weight=IDENTITY_WEIGHT))
    sizes = [lv.k for lv in hier["ours"].levels[1:]]
    if leiden_available():
        hier["leiden"], build["leiden"] = _timed(lambda: leiden_hierarchy(kg, sizes, seed=seed))
    else:
        skipped[LEIDEN] = "igraph/leidenalg not installed"
    hier["random"], build["random"] = _timed(lambda: random_similarity_hierarchy(kg, seed=seed))
    cutters = {name: Cutter(h) for name, h in hier.items()}

    def run(cutter: Cutter, query: list[int], qid: str, method: str) -> dict[int, Context]:
        if method == OURS_UNIFORM:
            return uniform
        if method == RANDOM_CUT:
            return cutter.mixed(query, budgets, mode="random", seed=stable_hash(seed, qid) % (2**32))
        if method == FLAT_PPR:
            return cutter.flat(query, budgets)
        return cutter.mixed(query, budgets)

    plan = {
        OURS_MIXED: cutters["ours"],
        OURS_UNIFORM: cutters["ours"],
        OURS_IDENTITY: cutters["identity"],
        RANDOM_SIM: cutters["random"],
        RANDOM_CUT: cutters["ours"],
        FLAT_PPR: cutters["ours"],
    }
    if "leiden" in cutters:
        plan[LEIDEN] = cutters["leiden"]
    uniform = {b: cutters["ours"].uniform(b) for b in budgets}
    models = {name: byte_model(c) for name, c in cutters.items()}
    graph_gzip = len(gzip.compress(json.dumps(kg.to_json(), separators=(",", ":")).encode(), mtime=0))
    results = {m: MethodResult(recall={b: [] for b in budgets}) for m in METHOD_ORDER if m in plan}
    hops: list[int] = []
    for q in world.questions:
        query = list(dict.fromkeys(kg.index(e) for e in q.query))
        subjects = [kg.index(s) for s, _, _ in q.support]
        hops.append(q.hops)
        for method, res in results.items():
            t = time.perf_counter()
            ctxs = run(plan[method], query, q.qid, method)
            res.seconds += time.perf_counter() - t
            for b in budgets:
                ctx = ctxs[b]
                res.recall[b].append(support_recall(ctx, subjects))
                res.tiles.setdefault(b, []).append(len(ctx.fetched))
                if method == FLAT_PPR:
                    res.bytes.setdefault(b, []).append(graph_gzip)
                else:
                    cut = plan[method]
                    model = next(models[n] for n, c in cutters.items() if c is cut)
                    res.bytes.setdefault(b, []).append(model.cost(cut, ctx.expanded, query))
                res.lines.setdefault(b, []).append(len(ctx.shown))
    return Evaluation(
        budgets=budgets,
        hops=hops,
        results=results,
        hierarchies=hier,
        build_seconds=build,
        skipped=skipped,
        archive_bytes={name: m.total for name, m in models.items()},
        graph_json_gzip=graph_gzip,
    )


def by_hops(ev: Evaluation, method: str, budget: int) -> dict[int, float]:
    vals = np.asarray(ev.results[method].recall[budget])
    hops = np.asarray(ev.hops)
    return {int(h): round(float(vals[hops == h].mean()), 4) for h in sorted(set(ev.hops))}
