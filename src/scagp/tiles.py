"""Records and family bundles: what a client needs to run the mixed cut, packed for range requests.

A *canonical* element is the lowest level holding a given member set (a chain of single-child super-nodes is
one element, and a super-node holding one entity is that entity). Its key is ``(level, cluster id)``, where
the cluster id is the smallest entity index inside.

Every canonical element has a **record**:

* ``l``, ``c``, ``n``: level, cluster id and number of entities;
* ``u``: the highest level at which the same member set still exists (the element is ``(lvl, c)`` for every
  ``lvl`` in ``l..u``);
* ``line``: the element's YAML context line;
* ``e``: its edges at level ``l``: ``[neighbour cluster id, fact count, partial chain]``. The partial chain
  lists the neighbour's ancestor cluster ids at levels ``l+1, l+2, ...`` up to (not including) the first level
  where the neighbour and the element share an ancestor; above that the client already knows the answer.
  With it the client rebuilds the exact frontier graph: two frontier elements are linked by the number of
  facts between their members, read from the finer element's record.
* ``b`` (super-nodes only, added by the archive writer): ``[offset, length, sha256 prefix]`` of the element's
  **bundle**, the records of all its children. Expanding an element is one range request.

Bundles embed their children's bundle entries, so the archive is a Merkle tree: the trailer hashes the meta
block, the meta holds the top records, and every fetched bundle is checked against the hash its parent gave.

**Locator pages** give, for 64 entities at a time, each entity's ancestor cluster ids at levels ``1..top``, so
a client can walk from the top to a query entity after one small fetch.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from scagp.budget import Cutter, Element
from scagp.hierarchy import Hierarchy

TileKey = tuple[int, int]
LOCATOR_PAGE = 64


def canonical_elements(cutter: Cutter) -> list[Element]:
    """Every canonical element, ordered by (level, node)."""
    hier = cutter.hier
    seen: set[Element] = set()
    for level in range(hier.depth):
        for node in range(hier.levels[level].k):
            seen.add(cutter.canonical(level, node))
    return sorted(seen)


def upper_level(hier: Hierarchy, e: Element) -> int:
    """Highest level at which the element's member set is still a single node."""
    level, node = e
    cid = int(hier.levels[level].cluster_ids[node])
    size = int(hier.levels[level].size[node])
    up = level
    while up + 1 < hier.depth:
        nxt = hier.levels[up + 1]
        if int(nxt.size[int(nxt.assign[cid])]) != size:
            break
        up += 1
    return up


def ancestor_chain(hier: Hierarchy, level: int, node: int) -> list[int]:
    """Cluster ids of the ancestors of ``(level, node)`` at levels ``level + 1 .. top``."""
    leaf = int(hier.levels[level].cluster_ids[node])
    return [
        int(hier.levels[lv].cluster_ids[int(hier.levels[lv].assign[leaf])])
        for lv in range(level + 1, hier.depth)
    ]


def key_of(hier: Hierarchy, e: Element) -> TileKey:
    return (e[0], int(hier.levels[e[0]].cluster_ids[e[1]]))


def build_records(cutter: Cutter) -> dict[TileKey, dict[str, Any]]:
    """The record of every canonical element (without bundle entries)."""
    hier = cutter.hier
    adjacency: list[dict[int, dict[int, int]]] = []
    for lv in hier.levels:
        adj: dict[int, dict[int, int]] = defaultdict(dict)
        for (a, b, _rel), c in lv.edges.items():
            adj[a][b] = adj[a].get(b, 0) + c
            adj[b][a] = adj[b].get(a, 0) + c
        adjacency.append(adj)
    chains: dict[TileKey, list[int]] = {}

    def chain(level: int, node: int) -> list[int]:
        key = (level, node)
        if key not in chains:
            chains[key] = ancestor_chain(hier, level, node)
        return chains[key]

    records: dict[TileKey, dict[str, Any]] = {}
    for e in canonical_elements(cutter):
        level, node = e
        lv = hier.levels[level]
        own = chain(level, node)
        edges = []
        for x, w in sorted(adjacency[level].get(node, {}).items()):
            theirs = chain(level, x)
            k = 0
            while k < len(theirs) and theirs[k] != own[k]:
                k += 1
            edges.append([int(lv.cluster_ids[x]), w, theirs[:k]])
        records[key_of(hier, e)] = {
            "l": level,
            "c": int(lv.cluster_ids[node]),
            "n": int(lv.size[node]),
            "u": upper_level(hier, e),
            "line": cutter.line(e),
            "e": edges,
        }
    return records


def family(cutter: Cutter) -> dict[TileKey, list[TileKey]]:
    """For every canonical super-node, the keys of its children (canonical, in order)."""
    hier = cutter.hier
    out: dict[TileKey, list[TileKey]] = {}
    for e in canonical_elements(cutter):
        if e[0] > 0:
            out[key_of(hier, e)] = [key_of(hier, k) for k in cutter.children(e)]
    return out


def top_keys(cutter: Cutter) -> list[TileKey]:
    return [key_of(cutter.hier, e) for e in cutter.top_elements()]


def locator_pages(hier: Hierarchy) -> list[list[list[int]]]:
    """Pages of ``LOCATOR_PAGE`` entities: each entity's ancestor cluster ids at levels 1..top."""
    chains = [ancestor_chain(hier, 0, leaf) for leaf in range(hier.kg.n)]
    return [chains[i : i + LOCATOR_PAGE] for i in range(0, len(chains), LOCATOR_PAGE)]


def base_meta(cutter: Cutter) -> dict[str, Any]:
    """Archive-wide fields of the meta block (the writer adds top records, locator entries and versions)."""
    hier = cutter.hier
    return {
        "format": "kgt",
        "levels": [lv.k for lv in hier.levels],
        "entities": hier.kg.n,
        "facts": len(hier.kg.facts),
        "page": LOCATOR_PAGE,
    }


def canonical_json(doc: Any) -> bytes:
    """Deterministic compact JSON (sorted keys), so equal content gives equal bytes and equal hashes."""
    return json.dumps(doc, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")
