"""Uniform blocks: NumPy structured arrays that mirror HLSL cbuffers byte for byte."""

from __future__ import annotations

import numpy as np


def uniform_block(*fields: tuple[str, int]) -> np.ndarray:
    """A zeroed 0-d structured float32 array mirroring an HLSL cbuffer of float4 rows.

    ``uniform_block(("screen", 4), ("micro", 16))`` → fields ``screen`` (4,) and ``micro`` (4, 4).
    Every field is a whole number of float4 rows, so the layout matches HLSL packing. Pass
    ``block.ctypes.data`` / ``block.nbytes`` to the GPU.
    """
    spec = []
    for name, floats in fields:
        if floats % 4:
            raise ValueError(f"uniform field {name!r} must be whole float4 rows")
        spec.append((name, np.float32, (floats // 4, 4) if floats > 4 else (4,)))
    return np.zeros((), dtype=np.dtype(spec))
