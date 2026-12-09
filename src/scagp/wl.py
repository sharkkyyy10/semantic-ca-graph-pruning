"""Weisfeiler-Lehman neighbourhood signatures.

Colours start from the entity type and are refined ``h`` times: a node's new colour hashes its old colour
with the sorted multiset of ``(relation, direction, neighbour colour)`` over its incident facts. This is
1-WL colour refinement with edge labels, so two isomorphic graphs get the same colour multisets.

A node's signature is a hashed histogram of the colours (every iteration ``0..h``) found in its ``h``-hop
neighbourhood. Each distance shell is normalised to unit mass and weighted ``2**-d``, so the node's own
colours dominate and a large hub in the second shell cannot drown out the first. Rows are L2-normalised,
so similarity is a dot product (cosine).

Hashing uses BLAKE2b, never Python's per-process ``hash``, so colours are identical across runs and machines.

``identity_weight`` (default 0, the pure WL signature) blends in a second histogram over the *identities*
of the entities in the first and second shells. WL colours are structural, so two people anywhere in the
graph look alike; the identity part makes nodes that share actual neighbours look alike instead. The
benchmark reports both (``ours:mixed`` and ``ours:mixed_identity``).
"""

from __future__ import annotations

import hashlib

import numpy as np
import scipy.sparse as sp

from scagp.graph import KG

DEFAULT_H = 2
DEFAULT_DIM = 512


def stable_hash(*parts: object) -> int:
    """A 63-bit hash of the ``repr`` of ``parts``, identical across processes and platforms."""
    digest = hashlib.blake2b(repr(parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1


def wl_colours(kg: KG, h: int = DEFAULT_H) -> list[list[int]]:
    """Colours of every node for iterations ``0..h`` (list of ``h + 1`` lists of length ``n``)."""
    if h < 0:
        raise ValueError("h must be >= 0")
    incident = kg.incident()
    colours = [[stable_hash("type", t) for t in kg.types]]
    for _ in range(h):
        prev = colours[-1]
        nxt = []
        for v in range(kg.n):
            neigh = sorted((rel, d, prev[u]) for rel, d, u in incident[v])
            nxt.append(stable_hash(prev[v], tuple(neigh)))
        colours.append(nxt)
    return colours


def distance_shells(kg: KG, h: int) -> list[sp.csr_matrix]:
    """Binary ``D_0..D_h``: ``D_d[v, u] = 1`` iff the undirected distance from v to u is exactly d."""
    if h < 0:
        raise ValueError("h must be >= 0")
    n = kg.n
    eye = sp.identity(n, format="csr", dtype=np.float64)
    shells = [eye]
    seen = eye.copy()
    frontier = eye
    adj = kg.adjacency()
    for _ in range(h):
        reach = frontier @ adj
        reach.data[:] = 1.0
        new = reach - reach.multiply(seen)
        new.eliminate_zeros()
        new.data[:] = 1.0
        new = sp.csr_matrix(new)
        shells.append(new)
        seen = seen + new
        seen.data[:] = 1.0
        frontier = new
    return shells


def signatures(
    kg: KG, h: int = DEFAULT_H, dim: int = DEFAULT_DIM, identity_weight: float = 0.0
) -> np.ndarray:
    """``(n, dim)`` float64 matrix of L2-normalised signatures (see the module docstring)."""
    if not 0.0 <= identity_weight <= 1.0:
        raise ValueError("identity_weight must lie in [0, 1]")
    n = kg.n
    colours = wl_colours(kg, h)
    rows = np.repeat(np.arange(n), h + 1)
    cols = np.array(
        [stable_hash("bin", j, colours[j][u]) % dim for u in range(n) for j in range(h + 1)], dtype=np.int64
    )
    onehot: sp.csr_matrix = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, dim))
    sig = np.zeros((n, dim), dtype=np.float64)
    for d, shell in enumerate(distance_shells(kg, h)):
        hist = (shell @ onehot).toarray()
        mass = hist.sum(axis=1, keepdims=True)
        np.divide(hist, mass, out=hist, where=mass > 0)
        sig += (0.5**d) * hist
    norm = np.linalg.norm(sig, axis=1, keepdims=True)
    np.divide(sig, norm, out=sig, where=norm > 0)
    if identity_weight == 0.0:
        return sig
    ident = _identity_part(kg, h, dim)
    out: np.ndarray = np.sqrt(1.0 - identity_weight) * sig + np.sqrt(identity_weight) * ident
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    np.divide(out, norm, out=out, where=norm > 0)
    return out


def _identity_part(kg: KG, h: int, dim: int) -> np.ndarray:
    """Shell-normalised hashed histogram of the entity ids at distances 1..h (the node itself excluded)."""
    n = kg.n
    cols = np.array([stable_hash("id", e) % dim for e in kg.ids], dtype=np.int64)
    onehot: sp.csr_matrix = sp.csr_matrix((np.ones(n), (np.arange(n), cols)), shape=(n, dim))
    part = np.zeros((n, dim), dtype=np.float64)
    for d, shell in enumerate(distance_shells(kg, h)):
        if d == 0:
            continue
        hist = (shell @ onehot).toarray()
        mass = hist.sum(axis=1, keepdims=True)
        np.divide(hist, mass, out=hist, where=mass > 0)
        part += (0.5**d) * hist
    norm = np.linalg.norm(part, axis=1, keepdims=True)
    np.divide(part, norm, out=part, where=norm > 0)
    return part


def cosine(sig: np.ndarray, u: int, v: int) -> float:
    """Cosine similarity of two rows of a signature matrix (rows are unit length)."""
    return float(sig[u] @ sig[v])
