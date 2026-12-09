"""Benchmark driver: answer-support recall against the token budget, written as an MBB result file."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from scagp import mbb
from scagp.datasets import make_world, sanity_graphs, world_summary
from scagp.eval import METHOD_ORDER, OURS_MIXED, Evaluation, by_hops, evaluate
from scagp.hierarchy import build_hierarchy

BUDGETS = (64, 128, 256, 512, 1024, 2048)
SEED = 1234
CONFIGS: dict[str, dict[str, int]] = {
    "quick": {"entities": 300, "questions": 60, "world_seed": 7},
    "full": {"entities": 2000, "questions": 500, "world_seed": 7},
}


def _runs(ev: Evaluation) -> list[dict[str, Any]]:
    runs = []
    for method in METHOD_ORDER:
        if method not in ev.results:
            continue
        res = ev.results[method]
        points = [mbb.bootstrap_point(b, res.recall[b], SEED + i) for i, b in enumerate(ev.budgets)]
        runs.append({"method": method, "points": points})
    return runs


def _details(ev: Evaluation) -> dict[str, Any]:
    levels = {name: [lv.k for lv in h.levels] for name, h in ev.hierarchies.items()}
    per_method = {}
    for method, res in ev.results.items():
        per_method[method] = {
            "seconds": round(res.seconds, 2),
            "mean_lines": {str(b): round(float(np.mean(res.lines[b])), 1) for b in ev.budgets},
            "mean_tiles_fetched": {str(b): round(float(np.mean(res.tiles[b])), 1) for b in ev.budgets},
        }
    return {
        "levels": levels,
        "build_seconds": {k: round(v, 2) for k, v in ev.build_seconds.items()},
        "methods": per_method,
        "recall_by_hops_at_256": {m: by_hops(ev, m, 256) for m in ev.results if 256 in ev.budgets},
        "skipped": ev.skipped,
    }


def run(quick: bool, out: Path, command: str) -> dict[str, Any]:
    """Run the quick (CI) or full configuration and write the MBB file to ``out``."""
    cfg = CONFIGS["quick" if quick else "full"]
    t = time.perf_counter()
    world = make_world(cfg["entities"], cfg["questions"], cfg["world_seed"])
    ev = evaluate(world, BUDGETS, seed=SEED)
    sanity = {name: [lv.k for lv in build_hierarchy(kg).levels] for name, kg in sanity_graphs().items()}
    doc = mbb.document(
        task="synthetic_world_multihop_support",
        quality_metric="answer_support_recall",
        runs=_runs(ev),
        seed=SEED,
        command=command,
        extra={
            "config": {"mode": "quick" if quick else "full", **cfg, "budgets": list(BUDGETS)},
            "world": world_summary(world),
            "ours_method": OURS_MIXED,
            "details": _details(ev),
            "sanity_levels": sanity,
            "runtime_seconds": round(time.perf_counter() - t, 1),
        },
    )
    mbb.write(doc, out)
    return doc
