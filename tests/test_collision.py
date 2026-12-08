from __future__ import annotations

import numpy as np

from bullethell.gameplay.collision import distance_sq, pairwise_overlap, within


def test_point_tests() -> None:
    x = np.array([0.0, 3.0, 0.0, 10.0], np.float32)
    y = np.array([0.0, 4.0, 1.2, 0.0], np.float32)
    r = np.array([0.5, 0.5, 0.5, 0.5], np.float32)
    d2 = distance_sq(x, y, 0.0, 0.0, np.empty(4, np.float32), np.empty(4, np.float32))
    assert d2.tolist() == [0.0, 25.0, np.float32(1.2) ** 2, 100.0]
    hit = within(d2, r, 0.75, np.empty(4, bool), np.empty(4, np.float32))
    assert hit.tolist() == [True, False, True, False]  # 1.2 < 0.5 + 0.75


def test_pairwise_overlap() -> None:
    ax = np.array([0.0, 5.0, 9.0], np.float32)
    ay = np.zeros(3, np.float32)
    ar = np.full(3, 0.5, np.float32)
    bx = np.array([5.5, 0.0], np.float32)
    by = np.array([0.0, 0.9], np.float32)
    br = np.array([0.2, 0.5], np.float32)
    out = pairwise_overlap(
        ax, ay, ar, bx, by, br,
        np.empty((3, 2), bool), np.empty((3, 2), np.float32), np.empty((3, 2), np.float32),
    )  # fmt: skip
    assert out.tolist() == [[False, True], [True, False], [False, False]]
