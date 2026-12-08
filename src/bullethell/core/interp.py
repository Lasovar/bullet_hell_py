"""Render interpolation between the last two fixed ticks, vectorized and allocation-free."""

from __future__ import annotations

import numpy as np


def lerp_into(
    out: np.ndarray, prev: np.ndarray, curr: np.ndarray, alpha: float, scratch: np.ndarray
) -> None:
    """``out = prev + (curr - prev) * alpha`` using only in-place ufuncs.

    ``out`` may be a strided view (e.g. columns of an instance array); ``scratch`` is a
    preallocated array shaped like ``prev``.
    """
    np.subtract(curr, prev, out=scratch)
    scratch *= alpha
    np.add(prev, scratch, out=out)
