"""The coarsening automaton: one synchronous, local update rule applied until the labelling is stable.

Every node looks at its local neighbourhood (all nodes within ``radius`` hops; two hops by default, because
nodes that play the same role, such as two employees of one company, are rarely adjacent but share a
neighbour) and keeps those whose signature similarity is at least ``sigma``. Each similar neighbour votes for
its current cluster label with its similarity as weight. The node adopts the label with the largest vote
(ties go to the smaller label), but only when that label is smaller than its own and beats the vote for its
own cluster.

Clusters have a capacity: at most ``fanout`` members per level. When more nodes want to join a cluster than it
has room for, the strongest votes are admitted first (ties by node index). This keeps the hierarchy close to
geometric, so expanding one super-node never costs more than ``fanout`` lines of context.

All nodes update at once (synchronously). The "smaller label only" condition removes the two-cycle that
plain synchronous label propagation falls into (two nodes swapping labels forever): labels never increase,
so the automaton reaches a fixed point; we stop after ``max_sweeps`` sweeps or as soon as nothing changes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

PAIR_CHUNK = 200_000


@dataclass(frozen=True)
class Neighbourhood:
    """Directed candidate pairs ``(v, u)`` with weight ``w = sim(v, u) >= sigma``, sorted by v then u."""

    v: np.ndarray
    u: np.ndarray
    w: np.ndarray


def ball_pairs(adj: sp.csr_matrix, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """All ordered pairs ``(v, u)``, ``v != u``, within ``radius`` undirected hops."""
    if radius < 0:
        raise ValueError("radius must be >= 0")
    n = adj.shape[0]
    a = sp.csr_matrix(adj, dtype=np.float64)
    a = sp.csr_matrix(a + a.T)
    a.eliminate_zeros()
    a.data[:] = 1.0
    reach = sp.identity(n, format="csr", dtype=np.float64)
    ball = reach.copy()
    for _ in range(radius):
        reach = reach @ a
        reach.data[:] = 1.0
        ball = ball + reach
        ball.data[:] = 1.0
    coo = ball.tocoo()
    off = coo.row != coo.col
    row, col = coo.row[off].astype(np.int64), coo.col[off].astype(np.int64)
    order = np.lexsort((col, row))
    return row[order], col[order]


def similar_neighbours(
    adj: sp.csr_matrix,
    sig: np.ndarray,
    sigma: float,
    radius: int = 2,
    pair_similarity: Callable[[np.ndarray, np.ndarray, int], np.ndarray] | None = None,
    level: int = 0,
) -> Neighbourhood:
    """Pairs within ``radius`` hops whose cosine similarity is at least ``sigma``.

    ``sig`` rows must be unit length. Similarities are rounded to 9 decimals before the comparison, so a pair
    within 5e-10 below ``sigma`` counts as similar; the rounding makes the result platform independent.
    ``pair_similarity(v, u, level)``, when given, replaces the cosine.
    """
    v, u = ball_pairs(adj, radius)
    w = np.empty(v.size, dtype=np.float64)
    if pair_similarity is not None:
        w[:] = pair_similarity(v, u, level)
    for start in range(0 if pair_similarity is None else v.size, v.size, PAIR_CHUNK):
        stop = start + PAIR_CHUNK
        w[start:stop] = np.einsum("ij,ij->i", sig[v[start:stop]], sig[u[start:stop]])
    # Round so tiny platform differences in the dot product cannot flip a threshold or a tie.
    w = np.round(w, 9)
    keep = w >= sigma - 1e-12
    return Neighbourhood(v[keep], u[keep], w[keep])


def sweep(labels: np.ndarray, nb: Neighbourhood, fanout: int = 0) -> np.ndarray:
    """One synchronous update of every node's label (see the module docstring). ``fanout=0``: no cap."""
    n = labels.size
    if n and (int(labels.min()) < 0 or int(labels.max()) >= n):
        raise ValueError("labels must lie in 0..n-1")
    new = labels.copy()
    if nb.v.size == 0:
        return new
    lab = labels[nb.u]
    key = nb.v * n + lab
    uniq, inverse = np.unique(key, return_inverse=True)
    score = np.zeros(uniq.size, dtype=np.float64)
    np.add.at(score, inverse, nb.w)
    score = np.round(score, 9)
    node = uniq // n
    cand = uniq % n
    # best candidate per node: highest score, then smallest label
    order = np.lexsort((cand, -score, node))
    node_o, cand_o, score_o = node[order], cand[order], score[order]
    first = np.ones(node_o.size, dtype=bool)
    first[1:] = node_o[1:] != node_o[:-1]
    best_node, best_label, best_score = node_o[first], cand_o[first], score_o[first]
    # vote for each node's own cluster (0 when no similar neighbour shares it)
    own_score = np.zeros(n, dtype=np.float64)
    is_own = cand == labels[node]
    own_score[node[is_own]] = score[is_own]
    move = (best_label < labels[best_node]) & (best_score > own_score[best_node])
    movers, targets, scores = best_node[move], best_label[move], best_score[move]
    if fanout > 0 and movers.size:
        room = fanout - np.bincount(labels, minlength=n)
        order = np.lexsort((movers, -scores, targets))
        admitted = np.zeros(movers.size, dtype=bool)
        for i in order.tolist():
            t = int(targets[i])
            if room[t] > 0:
                room[t] -= 1
                admitted[i] = True
        movers, targets = movers[admitted], targets[admitted]
    new[movers] = targets
    return new


def run_automaton(n: int, nb: Neighbourhood, max_sweeps: int = 10, fanout: int = 0) -> tuple[np.ndarray, int]:
    """Iterate :func:`sweep` from the identity labelling. Returns the labels and the sweeps used."""
    labels = np.arange(n, dtype=np.int64)
    for i in range(max_sweeps):
        new = sweep(labels, nb, fanout)
        if np.array_equal(new, labels):
            return labels, i
        labels = new
    return labels, max_sweeps


def compact(labels: np.ndarray) -> np.ndarray:
    """Map labels to ``0..k-1`` in order of their smallest member (so cluster order is stable)."""
    first_seen: dict[int, int] = {}
    out = np.empty(labels.size, dtype=np.int64)
    for i, lab in enumerate(labels.tolist()):
        if lab not in first_seen:
            first_seen[lab] = len(first_seen)
        out[i] = first_seen[lab]
    return out
