"""The knowledge-graph model shared by every module: typed entities and typed, directed facts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class Fact:
    """One directed, typed edge ``subject --rel--> object`` between entity indices."""

    s: int
    o: int
    rel: str


@dataclass(frozen=True)
class KG:
    """An immutable knowledge graph. Entity ``i`` has ``ids[i]``, ``names[i]`` and ``types[i]``.

    ``facts`` is sorted and free of duplicates. ``directed`` is False for plain undirected graphs (the
    networkx sanity datasets); there each fact is stored once with ``s < o``.
    """

    ids: tuple[str, ...]
    names: tuple[str, ...]
    types: tuple[str, ...]
    facts: tuple[Fact, ...]
    directed: bool = True
    _index: Mapping[str, int] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not (len(self.ids) == len(self.names) == len(self.types)):
            raise ValueError("ids, names and types must have the same length")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("entity ids must be unique")
        n = len(self.ids)
        prev: tuple[int, int, str] | None = None
        for f in self.facts:
            if not (0 <= f.s < n and 0 <= f.o < n) or f.s == f.o:
                raise ValueError(f"bad fact {f}")
            if not self.directed and f.s > f.o:
                raise ValueError(f"undirected fact {f} must have s < o")
            key = (f.s, f.o, f.rel)
            if prev is not None and key <= prev:
                raise ValueError("facts must be sorted and free of duplicates (use KG.build)")
            prev = key
        object.__setattr__(self, "_index", {e: i for i, e in enumerate(self.ids)})

    @staticmethod
    def build(
        ids: list[str],
        names: list[str],
        types: list[str],
        facts: list[tuple[int, int, str]],
        directed: bool = True,
    ) -> KG:
        """Normalise ``facts`` (drop self-loops and duplicates, sort) and build the graph."""
        clean: set[tuple[int, int, str]] = set()
        for s, o, rel in facts:
            if s == o:
                continue
            if not directed and s > o:
                s, o = o, s
            clean.add((s, o, rel))
        return KG(
            ids=tuple(ids),
            names=tuple(names),
            types=tuple(types),
            facts=tuple(Fact(s, o, r) for s, o, r in sorted(clean)),
            directed=directed,
        )

    @property
    def n(self) -> int:
        return len(self.ids)

    def index(self, entity_id: str) -> int:
        return self._index[entity_id]

    def adjacency(self) -> sp.csr_matrix:
        """Symmetric binary adjacency (relations and directions ignored), CSR, float64."""
        n = self.n
        if not self.facts:
            return sp.csr_matrix((n, n), dtype=np.float64)
        s = np.fromiter((f.s for f in self.facts), dtype=np.int64)
        o = np.fromiter((f.o for f in self.facts), dtype=np.int64)
        rows = np.concatenate([s, o])
        cols = np.concatenate([o, s])
        a = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
        a.data[:] = 1.0
        a.sum_duplicates()
        a.data[:] = 1.0
        return a

    def degrees(self) -> np.ndarray:
        """Number of distinct neighbours of every entity."""
        return np.asarray(self.adjacency().sum(axis=1)).ravel().astype(np.int64)

    def out_facts(self) -> list[list[Fact]]:
        """Facts grouped by subject (for undirected graphs: by the lower endpoint)."""
        out: list[list[Fact]] = [[] for _ in range(self.n)]
        for f in self.facts:
            out[f.s].append(f)
        return out

    def incident(self) -> list[list[tuple[str, str, int]]]:
        """Every entity's ``(relation, direction, other)`` triples; direction is ``>``, ``<`` or ``-``."""
        inc: list[list[tuple[str, str, int]]] = [[] for _ in range(self.n)]
        for f in self.facts:
            if self.directed:
                inc[f.s].append((f.rel, ">", f.o))
                inc[f.o].append((f.rel, "<", f.s))
            else:
                inc[f.s].append((f.rel, "-", f.o))
                inc[f.o].append((f.rel, "-", f.s))
        return inc

    # ------------------------------------------------------------------------------------------ io

    def to_json(self) -> dict[str, Any]:
        return {
            "directed": self.directed,
            "nodes": [
                {"id": i, "name": nm, "type": t}
                for i, nm, t in zip(self.ids, self.names, self.types, strict=True)
            ],
            "edges": [{"s": self.ids[f.s], "o": self.ids[f.o], "rel": f.rel} for f in self.facts],
        }

    @staticmethod
    def from_json(doc: dict[str, Any]) -> KG:
        nodes = doc["nodes"]
        ids = [str(x["id"]) for x in nodes]
        pos = {e: i for i, e in enumerate(ids)}
        facts = [(pos[str(e["s"])], pos[str(e["o"])], str(e["rel"])) for e in doc["edges"]]
        return KG.build(
            ids,
            [str(x.get("name", x["id"])) for x in nodes],
            [str(x.get("type", "node")) for x in nodes],
            facts,
            directed=bool(doc.get("directed", True)),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8")

    @staticmethod
    def load(path: Path) -> KG:
        return KG.from_json(json.loads(path.read_text(encoding="utf-8")))

    @staticmethod
    def from_networkx(g: nx.Graph[Any], type_attr: str = "type", rel_attr: str = "rel") -> KG:
        """Convert a networkx graph; node order is the sorted string form of the node keys."""
        keys = sorted(g.nodes, key=str)
        pos = {k: i for i, k in enumerate(keys)}
        ids = [str(k) for k in keys]
        types = [str(g.nodes[k].get(type_attr, "node")) for k in keys]
        facts = [(pos[u], pos[v], str(d.get(rel_attr, "edge"))) for u, v, d in g.edges(data=True)]
        return KG.build(ids, list(ids), types, facts, directed=g.is_directed())
