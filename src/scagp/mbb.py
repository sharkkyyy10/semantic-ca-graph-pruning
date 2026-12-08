"""Meaning Budget Benchmark (MBB) result format: points, bootstrap CIs and the file writer."""

from __future__ import annotations

import json
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scagp import __version__
from scagp.rand import rng

BOOTSTRAP_RESAMPLES = 1000


def bootstrap_point(budget: int, values: Sequence[float], seed: int) -> dict[str, Any]:
    """Mean of ``values`` with a seeded 95% percentile bootstrap interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("cannot summarise an empty sample")
    mean = float(arr.mean())
    idx = rng(seed).integers(0, arr.size, size=(BOOTSTRAP_RESAMPLES, arr.size))
    means = arr[idx].mean(axis=1)
    low, high = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    low, high = min(low, mean), max(high, mean)
    return {
        "budget": budget,
        "quality": round(mean, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "n": int(arr.size),
    }


def environment(seed: int) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": f"{sys.platform}-{platform.machine()}",
        "seed": seed,
    }


def document(
    *,
    task: str,
    quality_metric: str,
    runs: list[dict[str, Any]],
    seed: int,
    command: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "mbb_version": 1,
        "protocol": "semantic-ca-graph-pruning",
        "protocol_version": __version__,
        "task": task,
        "quality_metric": quality_metric,
        "budget_unit": "tokens",
        "runs": runs,
        "environment": environment(seed),
        "generated_by": command,
    }
    if extra:
        doc.update(extra)
    return doc


def write(doc: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")
