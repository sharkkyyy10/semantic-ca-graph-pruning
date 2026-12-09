"""Baseline hierarchies, built so that only the way super-nodes are formed differs from ours.

* **Leiden** (as in GraphRAG community summaries): every level runs Leiden on the weighted quotient graph of
  the level below, with the resolution chosen by bisection so that the level has as close as possible the same
  number of super-nodes as our level at the same depth. Summaries use our templates.
* **Random similarities**: our automaton with the same locality, schedule and fan-out cap, but with pair
  similarities drawn uniformly at random (seeded, symmetric). It isolates the WL signatures.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from scagp.coarsen import compact
from scagp.graph import KG
from scagp.hierarchy import Hierarchy, Level, PairSimilarity, build_hierarchy, leaf_level, make_level

LEIDEN_BISECTION_STEPS = 24


def leiden_available() -> bool:
    try:
        import igraph  # noqa: F401
        import leidenalg  # noqa: F401
    except ImportError:
        return False
    return True


def _quotient_igraph(level: Level) -> object:
    import igraph as ig

    weights: dict[tuple[int, int], int] = {}
    for (a, b, _rel), c in level.edges.items():
        key = (a, b) if a < b else (b, a)
        weights[key] = weights.get(key, 0) + c
    g = ig.Graph(n=level.k, edges=list(weights), directed=False)
    g.es["weight"] = [float(w) for w in weights.values()]
    return g


def _leiden_groups(graph: object, resolution: float, seed: int) -> np.ndarray:
    import leidenalg as la

    part = la.find_partition(
        graph,
        la.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
        seed=seed,
        n_iterations=-1,
    )
    return compact(np.asarray(part.membership, dtype=np.int64))


def leiden_hierarchy(kg: KG, target_sizes: Sequence[int], seed: int = 1234) -> Hierarchy:
    """Leiden levels matched to ``target_sizes`` (the node counts of our levels L1..Lk)."""
    if not leiden_available():
        raise RuntimeError("the Leiden baseline needs the igraph and leidenalg packages (pip install .[dev])")
    levels = [leaf_level(kg)]
    for target in target_sizes:
        prev = levels[-1]
        if prev.k <= 1 or target >= prev.k:
            continue
        graph = _quotient_igraph(prev)
        lo, hi = -9.0, 2.0  # log10 of the resolution parameter
        best: np.ndarray | None = None
        best_gap = None
        for _ in range(LEIDEN_BISECTION_STEPS):
            mid = (lo + hi) / 2
            groups = _leiden_groups(graph, 10.0**mid, seed)
            k = int(groups.max()) + 1
            if k < prev.k:
                gap = abs(k - target)
                if best_gap is None or gap < best_gap:
                    best, best_gap = groups, gap
            if k == target:
                break
            if k > target:
                hi = mid
            else:
                lo = mid
        if best is None:
            break
        levels.append(make_level(kg, prev, best, index=len(levels), sigma=None, sweeps=0))
    return Hierarchy(kg=kg, levels=levels)


def pair_uniform(seed: int) -> PairSimilarity:
    """A symmetric, seeded pseudo-random similarity in [0, 1) for every pair and level (splitmix64)."""

    def sim(v: np.ndarray, u: np.ndarray, level: int) -> np.ndarray:
        lo, hi = np.minimum(v, u).astype(np.uint64), np.maximum(v, u).astype(np.uint64)
        with np.errstate(over="ignore"):
            x = lo * np.uint64(0x9E3779B97F4A7C15) ^ hi * np.uint64(0xC2B2AE3D27D4EB4F)
            x ^= np.uint64((seed * 1_000_003 + level) & 0xFFFFFFFFFFFFFFFF)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            x ^= x >> np.uint64(31)
        out: np.ndarray = (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)
        return out

    return sim


def random_similarity_hierarchy(kg: KG, seed: int = 1234, fanout: int = 8) -> Hierarchy:
    return build_hierarchy(kg, fanout=fanout, pair_similarity=pair_uniform(seed))
