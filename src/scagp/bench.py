"""Benchmark driver that writes a Meaning Budget Benchmark (MBB) file."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from scagp import mbb
from scagp.rand import rng
from scagp.tokens import tokens

BUDGETS = (64, 128, 256, 512, 1024, 2048)
SEED = 1234


def _node_lines(graph: nx.Graph[int]) -> dict[int, str]:
    return {n: f"- {n}: [{', '.join(str(m) for m in sorted(graph[n]))}]" for n in sorted(graph)}


def _coverage(order: list[int], lines: dict[int, str], budget: int) -> float:
    used, shown = 0, 0
    for n in order:
        cost = tokens(lines[n] + "\n")
        if used + cost > budget:
            break
        used += cost
        shown += 1
    return shown / len(order)


def run(quick: bool, out: Path, command: str) -> dict[str, object]:
    """Scaffold benchmark: node coverage of two naive orderings of the karate club graph."""
    graph = nx.karate_club_graph()
    lines = _node_lines(graph)
    by_degree = sorted(graph, key=lambda n: (-graph.degree[n], n))
    shuffled = [int(x) for x in rng(SEED).permutation(sorted(graph))]
    runs = []
    for name, order in (("baseline:degree_order", by_degree), ("baseline:random_order", shuffled)):
        points = [mbb.bootstrap_point(b, [_coverage(order, lines, b)], SEED + b) for b in BUDGETS]
        runs.append({"method": name, "points": points})
    doc = mbb.document(
        task="karate_node_coverage",
        quality_metric="node_coverage",
        runs=runs,
        seed=SEED,
        command=command,
    )
    mbb.write(doc, out)
    return doc
