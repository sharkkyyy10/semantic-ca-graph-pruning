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


def _bytes(ev: Evaluation) -> list[dict[str, Any]]:
    """Mean bytes a client downloads per question, per budget (budget measured in tokens)."""
    out = []
    for method in METHOD_ORDER:
        if method not in ev.results:
            continue
        res = ev.results[method]
        points = [
            {
                "budget": b,
                "bytes": round(float(np.mean(res.bytes[b]))),
                "tiles": round(float(np.mean(res.tiles[b])), 1),
            }
            for b in ev.budgets
        ]
        out.append({"method": method, "points": points})
    return out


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
            "bytes_transferred": _bytes(ev),
            "reference_bytes": {
                "whole_archive": ev.archive_bytes.get("ours", 0),
                "whole_graph_json_gzip": ev.graph_json_gzip,
                "archives": ev.archive_bytes,
            },
            "runtime_seconds": round(time.perf_counter() - t, 1),
        },
    )
    mbb.write(doc, out)
    return doc


SCALE_SIZES = (1000, 4000, 16000)
SCALE_BUDGETS = (64, 256, 1024)
SCALE_QUESTIONS = 40


def scaling(out: Path, command: str, sizes: tuple[int, ...] = SCALE_SIZES) -> dict[str, Any]:
    """Bytes a tile client downloads for a mixed cut, against the whole graph, as the world grows."""
    import gzip
    import json

    from scagp.budget import Cutter
    from scagp.eval import byte_model
    from scagp.hierarchy import build_hierarchy

    rows = []
    for n in sizes:
        world = make_world(n, SCALE_QUESTIONS, CONFIGS["full"]["world_seed"])
        kg = world.kg
        cutter = Cutter(build_hierarchy(kg))
        model = byte_model(cutter)
        graph = len(gzip.compress(json.dumps(kg.to_json(), separators=(",", ":")).encode(), mtime=0))
        cost: dict[int, list[int]] = {b: [] for b in SCALE_BUDGETS}
        for q in world.questions:
            query = list(dict.fromkeys(kg.index(e) for e in q.query))
            ctxs = cutter.mixed(query, SCALE_BUDGETS)
            for b in SCALE_BUDGETS:
                cost[b].append(model.cost(cutter, ctxs[b].expanded, query))
        rows.append(
            {
                "entities": kg.n,
                "facts": len(kg.facts),
                "graph_json_gzip": graph,
                "archive": model.total,
                "mean_bytes": {str(b): round(float(np.mean(v))) for b, v in cost.items()},
                "ratio_to_graph": {str(b): round(float(np.mean(v)) / graph, 3) for b, v in cost.items()},
            }
        )
    doc = {
        "protocol": "semantic-ca-graph-pruning",
        "task": "bytes_downloaded_by_a_tile_client",
        "hierarchy": "ours (pure WL signatures), mixed cut",
        "requests_per_question": "header, trailer, meta, a locator page per query entity, one per expansion",
        "questions_per_world": SCALE_QUESTIONS,
        "budgets": list(SCALE_BUDGETS),
        "rows": rows,
        "generated_by": command,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc
