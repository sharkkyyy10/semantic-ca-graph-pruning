"""The hierarchy of coarsenings L0 (the original graph) to Lk, built by repeating the automaton.

Every level is a partition of the original entities ("leaves") into super-nodes, nested in the level below.
A super-node's signature is the normalised sum of its leaves' WL signatures, its edges are the facts between
its leaves and other super-nodes' leaves, counted per relation type, and its identity (``cluster_ids``) is the
smallest leaf index it contains, so it stays the same when unrelated parts of the graph change.
"""

from __future__ import annotations

import pickle
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from scagp.coarsen import compact, run_automaton, similar_neighbours
from scagp.graph import KG
from scagp.wl import DEFAULT_DIM, DEFAULT_H, signatures

DEFAULT_SIGMAS: tuple[float, ...] = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)
DEFAULT_FANOUT = 8
DEFAULT_MIN_REDUCTION = 0.1
EdgeKey = tuple[int, int, str]


@dataclass
class Level:
    """One coarsening. ``assign[leaf]`` is the super-node (index into this level) holding that leaf."""

    index: int
    sigma: float | None
    sweeps: int
    cluster_ids: np.ndarray
    assign: np.ndarray
    children: list[list[int]]
    size: np.ndarray
    edges: dict[EdgeKey, int]
    internal: list[dict[str, int]]

    @property
    def k(self) -> int:
        return int(self.cluster_ids.size)


@dataclass
class Hierarchy:
    kg: KG
    levels: list[Level]
    h: int = DEFAULT_H
    dim: int = DEFAULT_DIM
    radius: int = 2
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS
    _members: dict[tuple[int, int], list[int]] = field(default_factory=dict, repr=False)

    @property
    def depth(self) -> int:
        return len(self.levels)

    def members(self, level: int, node: int) -> list[int]:
        """Leaf indices inside super-node ``node`` of ``level`` (sorted)."""
        if not 0 <= level < len(self.levels):
            raise IndexError(f"level {level} out of range")
        key = (level, node)
        if key not in self._members:
            if not self._members:
                for li, lv in enumerate(self.levels):
                    groups: dict[int, list[int]] = {}
                    for leaf, g in enumerate(lv.assign.tolist()):
                        groups.setdefault(g, []).append(leaf)
                    for g, leaves in groups.items():
                        self._members[(li, g)] = leaves
            return self._members.get(key, [])
        return self._members[key]

    def parent(self, level: int, node: int) -> int:
        """The super-node at ``level + 1`` that contains ``node`` of ``level``."""
        if not 0 <= level < len(self.levels) - 1:
            raise IndexError(f"level {level} has no parent level")
        leaf = int(self.levels[level].cluster_ids[node])
        return int(self.levels[level + 1].assign[leaf])

    def ancestors(self, leaf: int) -> list[int]:
        """The node holding ``leaf`` at every level, from L0 (the leaf itself) to the top."""
        return [int(lv.assign[leaf]) for lv in self.levels]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path) -> Hierarchy:
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, Hierarchy):
            raise TypeError(f"{path} does not hold a Hierarchy")
        return obj


def _aggregate(kg: KG, assign: np.ndarray, k: int) -> tuple[dict[EdgeKey, int], list[dict[str, int]]]:
    edges: Counter[EdgeKey] = Counter()
    internal: list[Counter[str]] = [Counter() for _ in range(k)]
    for f in kg.facts:
        a, b = int(assign[f.s]), int(assign[f.o])
        if a == b:
            internal[a][f.rel] += 1
            continue
        if not kg.directed and a > b:
            a, b = b, a
        edges[(a, b, f.rel)] += 1
    return dict(sorted(edges.items())), [dict(sorted(c.items())) for c in internal]


def _quotient_adjacency(edges: dict[EdgeKey, int], k: int) -> sp.csr_matrix:
    if not edges:
        return sp.csr_matrix((k, k), dtype=np.float64)
    a = np.fromiter((e[0] for e in edges), dtype=np.int64)
    b = np.fromiter((e[1] for e in edges), dtype=np.int64)
    m = sp.csr_matrix((np.ones(2 * a.size), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(k, k))
    m.data[:] = 1.0
    return m


def _normalise(rows: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    out = rows.copy()
    np.divide(out, norm, out=out, where=norm > 0)
    return out


def leaf_level(kg: KG) -> Level:
    n = kg.n
    assign = np.arange(n, dtype=np.int64)
    edges, internal = _aggregate(kg, assign, n)
    return Level(
        index=0,
        sigma=None,
        sweeps=0,
        cluster_ids=assign.copy(),
        assign=assign,
        children=[[] for _ in range(n)],
        size=np.ones(n, dtype=np.int64),
        edges=edges,
        internal=internal,
    )


def make_level(
    kg: KG, prev: Level, groups: np.ndarray, *, index: int, sigma: float | None, sweeps: int
) -> Level:
    """The level obtained by merging the nodes of ``prev`` according to ``groups`` (compacted labels)."""
    k = int(groups.max()) + 1
    assign = groups[prev.assign]
    children: list[list[int]] = [[] for _ in range(k)]
    for child, g in enumerate(groups.tolist()):
        children[g].append(child)
    cluster_ids = np.array([int(prev.cluster_ids[c[0]]) for c in children], dtype=np.int64)
    if np.any(np.diff(cluster_ids) <= 0):
        raise AssertionError("cluster ids must be strictly increasing")
    edges, internal = _aggregate(kg, assign, k)
    return Level(
        index=index,
        sigma=sigma,
        sweeps=sweeps,
        cluster_ids=cluster_ids,
        assign=assign,
        children=children,
        size=np.bincount(assign, minlength=k).astype(np.int64),
        edges=edges,
        internal=internal,
    )


PairSimilarity = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def build_hierarchy(
    kg: KG,
    *,
    h: int = DEFAULT_H,
    dim: int = DEFAULT_DIM,
    radius: int = 2,
    sigmas: Sequence[float] = DEFAULT_SIGMAS,
    max_sweeps: int = 10,
    fanout: int = DEFAULT_FANOUT,
    min_nodes: int = 1,
    max_levels: int = 24,
    min_reduction: float = DEFAULT_MIN_REDUCTION,
    leaf_signatures: np.ndarray | None = None,
    pair_similarity: PairSimilarity | None = None,
    identity_weight: float = 0.0,
) -> Hierarchy:
    """Build L0..Lk. A level is added only when the automaton strictly reduces the node count.

    ``sigma`` walks down the schedule; once it reaches the last value it stays there for as long as each
    pass still reduces the node count (the fan-out cap means one pass can only shrink a level so far).

    A pass that removes less than ``min_reduction`` of the nodes is not kept as a level (sigma moves on), so
    the hierarchy holds no near-duplicate levels that a zooming client would have to step through.

    ``pair_similarity(v, u, level)`` replaces the signature cosine (used by the random-similarity ablation).
    """
    sig0 = signatures(kg, h, dim, identity_weight) if leaf_signatures is None else leaf_signatures
    levels = [leaf_level(kg)]
    cur_sig = sig0
    adj = kg.adjacency()
    schedule = list(sigmas)
    step = 0
    while step < len(schedule) and len(levels) < max_levels:
        sigma = schedule[step]
        prev = levels[-1]
        if prev.k <= min_nodes:
            break
        nb = similar_neighbours(adj, cur_sig, sigma, radius, pair_similarity, len(levels))
        labels, sweeps = run_automaton(prev.k, nb, max_sweeps, fanout)
        groups = compact(labels)
        k = int(groups.max()) + 1 if groups.size else 0
        if k >= prev.k or (k > 1 and k > (1.0 - min_reduction) * prev.k):
            step += 1
            continue
        if step < len(schedule) - 1:
            step += 1
        level = make_level(kg, prev, groups, index=len(levels), sigma=float(sigma), sweeps=sweeps)
        levels.append(level)
        summed = np.zeros((k, sig0.shape[1]), dtype=np.float64)
        np.add.at(summed, level.assign, sig0)
        edges = level.edges
        cur_sig = _normalise(summed)
        adj = _quotient_adjacency(edges, k)
    return Hierarchy(kg=kg, levels=levels, h=h, dim=dim, radius=radius, sigmas=tuple(sigmas))
