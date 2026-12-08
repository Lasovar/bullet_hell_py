from __future__ import annotations

import numpy as np

from bullethell.core.interp import lerp_into


def test_lerp_into_strided_view() -> None:
    prev = np.zeros((4, 2), dtype=np.float32)
    curr = np.full((4, 2), 10.0, dtype=np.float32)
    out = np.zeros((4, 8), dtype=np.float32)
    lerp_into(out[:, 0:2], prev, curr, 0.25, np.empty_like(prev))
    assert np.allclose(out[:, 0:2], 2.5)
    assert np.all(out[:, 2:] == 0.0)
