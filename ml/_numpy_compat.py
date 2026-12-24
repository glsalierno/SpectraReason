"""Small NumPy 1.x / 2.x compatibility helpers."""

from __future__ import annotations

import numpy as np

# `np.trapezoid` was added in NumPy 2.0 as the replacement for `np.trapz`,
# which was removed in NumPy 2.0. Prefer the new name and fall back on NumPy 1.x.
trapezoid = getattr(np, "trapezoid", None) or np.trapz  # type: ignore[attr-defined]

__all__ = ["trapezoid"]
