"""Vectorized circle tests on the gameplay plane, written into caller-provided buffers."""

from __future__ import annotations

import numpy as np


def distance_sq(
    x: np.ndarray, y: np.ndarray, px: float, py: float, out: np.ndarray, tmp: np.ndarray
) -> np.ndarray:
    """``out = (x - px)² + (y - py)²`` for every element (all arrays the same length)."""
    np.subtract(x, px, out=out)
    out *= out
    np.subtract(y, py, out=tmp)
    tmp *= tmp
    out += tmp
    return out


def within(
    d2: np.ndarray, radius: np.ndarray, extra: float, out: np.ndarray, tmp: np.ndarray
) -> np.ndarray:
    """``out = d2 < (radius + extra)²``: circles of ``radius`` touching one of radius ``extra``
    at squared distance ``d2``."""
    np.add(radius, extra, out=tmp)
    tmp *= tmp
    return np.less(d2, tmp, out=out)


def pairwise_overlap(
    ax: np.ndarray,
    ay: np.ndarray,
    ar: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    br: np.ndarray,
    out: np.ndarray,
    d2: np.ndarray,
    tmp: np.ndarray,
) -> np.ndarray:
    """``out[i, j]``: circle ``a[i]`` overlaps circle ``b[j]``. ``out``, ``d2`` and ``tmp`` are
    ``(len(a), len(b))`` buffers. For N x M with M small (shots against dozens of enemies)."""
    np.subtract(ax[:, None], bx[None, :], out=d2)
    d2 *= d2
    np.subtract(ay[:, None], by[None, :], out=tmp)
    tmp *= tmp
    d2 += tmp
    np.add(ar[:, None], br[None, :], out=tmp)
    tmp *= tmp
    return np.less(d2, tmp, out=out)
