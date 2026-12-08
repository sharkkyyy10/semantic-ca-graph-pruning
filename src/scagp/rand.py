"""The single source of randomness. Every random draw in the package goes through :func:`rng`."""

from __future__ import annotations

import numpy as np


def rng(seed: int) -> np.random.Generator:
    """Return a fresh, independent generator for ``seed`` (PCG64, stable across platforms)."""
    return np.random.Generator(np.random.PCG64(seed))
