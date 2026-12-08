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


def capsule_distance_sq(
    x: np.ndarray,
    y: np.ndarray,
    angle: np.ndarray,
    half_length: np.ndarray,
    px: float,
    py: float,
    out: np.ndarray,
    scratch: np.ndarray,
) -> np.ndarray:
    """``out`` = squared distance from (px, py) to each segment centred on (x, y), pointing along
    ``angle``, reaching ``half_length`` either way (0 gives the plain centre distance). With
    ``within`` this tests capsules (long bullets) and circles alike. ``scratch`` is ``(5, N)``."""
    dx, dy, c, s, t = scratch
    np.cos(angle, out=c)
    np.sin(angle, out=s)
    np.subtract(px, x, out=dx)
    np.subtract(py, y, out=dy)
    np.multiply(dx, c, out=t)  # position along the segment of the closest point
    np.multiply(dy, s, out=out)
    t += out
    np.negative(half_length, out=out)
    np.maximum(t, out, out=t)
    np.minimum(t, half_length, out=t)
    c *= t  # dx, dy -= t * (c, s): offset from the closest point
    dx -= c
    s *= t
    dy -= s
    np.multiply(dx, dx, out=out)
    dy *= dy
    out += dy
    return out
