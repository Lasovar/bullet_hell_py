from __future__ import annotations

import numpy as np

from bullethell.core.matrices import look_at, perspective
from bullethell.render.camera import Camera


def project(m: np.ndarray, p: tuple[float, float, float]) -> np.ndarray:
    clip = m @ np.array([*p, 1.0])
    return clip[:3] / clip[3]


def test_perspective_depth_range_zero_to_one() -> None:
    m = perspective(60.0, 16 / 9, 0.5, 100.0)
    assert m.dtype == np.float32
    assert np.isclose(project(m, (0, 0, -0.5))[2], 0.0, atol=1e-6)
    assert np.isclose(project(m, (0, 0, -100.0))[2], 1.0, atol=1e-5)
    # +x right, +y up survive the projection
    assert project(m, (1, 0, -5))[0] > 0 and project(m, (0, 1, -5))[1] > 0


def test_look_at_puts_target_on_negative_z() -> None:
    v = look_at(np.array([0, -3, 10.0]), np.zeros(3), np.array([0, 1.0, 0]))
    eye_in_view = v @ np.array([0, -3, 10.0, 1.0])
    target_in_view = v @ np.array([0, 0, 0, 1.0])
    assert np.allclose(eye_in_view[:3], 0, atol=1e-5)
    assert np.isclose(target_in_view[0], 0, atol=1e-5) and target_in_view[2] < 0


def test_camera_sees_plane_with_y_up_on_screen() -> None:
    m = Camera().view_proj(16 / 9)
    centre = project(m, (0, 0, 0))
    ahead = project(m, (0, 10, 0))  # further "up" the playfield
    right = project(m, (10, 0, 0))
    assert np.allclose(centre[:2], 0, atol=1e-5) and 0 < centre[2] < 1
    assert ahead[1] > centre[1] and right[0] > centre[0]
