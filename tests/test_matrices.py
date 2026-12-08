from __future__ import annotations

import numpy as np
import pytest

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


@pytest.mark.parametrize("aspect", [16 / 9, 4 / 3, 1.0, 0.6, 21 / 9])
def test_camera_fit_frames_the_playfield_between_margins(aspect: float) -> None:
    from bullethell.render.camera import Camera

    cam = Camera(fov_deg=30.0)
    cam.fit(36.0, 22.0, aspect, top=0.15, bottom=0.05, side=0.05)
    corners = np.array([[-36, -22, 0], [36, -22, 0], [36, 22, 0], [-36, 22, 0]], dtype=float)
    ndc = cam.project(corners, aspect)
    top, bottom, width = ndc[2, 1], ndc[0, 1], ndc[1, 0]
    assert top <= 0.85 + 1e-3 and bottom >= -0.95 - 1e-3 and width <= 0.95 + 1e-3
    assert top + bottom == pytest.approx(0.85 - 0.95, abs=1e-3)  # centred between the margins
    assert top == pytest.approx(0.85, abs=1e-3) or width == pytest.approx(0.95, abs=1e-3)


@pytest.mark.parametrize("aspect", [16 / 9, 16 / 10])
def test_the_playfield_view_covers_the_screen_so_bullets_leave_it_before_despawning(
    aspect: float,
) -> None:
    from bullethell.gameplay.playfield import Playfield
    from bullethell.gameplay.styles import BULLET_Z
    from bullethell.scenes.world_view import CAMERA_BOTTOM, CAMERA_SIDE, camera_top

    field = Playfield()
    cam = Camera()
    cam.fit(field.half_width, field.half_height, aspect, top=camera_top(),
            bottom=CAMERA_BOTTOM, side=CAMERA_SIDE)  # fmt: skip
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]])
    for z in (0.0, BULLET_Z):
        seen = cam.unproject(corners, aspect, z)
        x0, y0, x1, y1 = field.view
        assert np.all((seen[:, 0] >= x0) & (seen[:, 0] <= x1))
        assert np.all((seen[:, 1] >= y0) & (seen[:, 1] <= y1))
    assert field.entry_y > field.view[3]  # enemies appear from off screen
