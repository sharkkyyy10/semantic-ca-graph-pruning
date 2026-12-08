"""The token estimator shared by every protocol of the programme and by the site."""

from __future__ import annotations

import math


def tokens(text: str) -> int:
    """Characters divided by four, rounded up (the site's ``tokens`` in TypeScript is identical)."""
    return math.ceil(len(text) / 4)
