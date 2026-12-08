from __future__ import annotations

import numpy as np

from bullethell.gameplay.collision import (
    capsule_distance_sq,
    distance_sq,
    pairwise_overlap,
    within,
)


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


def test_capsules_reach_along_their_heading() -> None:
    # Bullets at the origin pointing along +x (half-length 1) or +y, and one round bullet.
    x = np.zeros(4, np.float32)
    y = np.zeros(4, np.float32)
    angle = np.array([0.0, 0.0, np.pi / 2, 0.0], np.float32)
    half = np.array([1.0, 1.0, 1.0, 0.0], np.float32)
    scratch = np.empty((5, 4), np.float32)
    d2 = capsule_distance_sq(x, y, angle, half, 1.5, 0.0, np.empty(4, np.float32), scratch)
    assert np.allclose(d2, [0.25, 0.25, 2.25, 2.25])  # past the tip / beside the shaft / centre
    d2 = capsule_distance_sq(x, y, angle, half, -0.6, 0.3, np.empty(4, np.float32), scratch)
    assert np.allclose(d2, [0.09, 0.09, 0.36, 0.45])  # alongside the +x shaft: just 0.3 away
