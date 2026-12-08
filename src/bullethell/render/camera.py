"""Tilted perspective camera looking at the gameplay plane (z = 0)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from bullethell.core.matrices import look_at, perspective


@dataclass(slots=True)
class Camera:
    target: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    distance: float = 80.0
    tilt_deg: float = 25.0  # away from straight top-down, towards -y ("from below the screen")
    fov_deg: float = 30.0
    near: float = 1.0
    far: float = 400.0

    @property
    def eye(self) -> np.ndarray:
        t = math.radians(self.tilt_deg)
        return self.target + self.distance * np.array([0.0, -math.sin(t), math.cos(t)])

    def view_proj(self, aspect: float) -> np.ndarray:
        """float32 4x4, ``clip = M @ world``. Screen-up is world +y."""
        view = look_at(self.eye, self.target, np.array([0.0, 1.0, 0.0]))
        return (perspective(self.fov_deg, aspect, self.near, self.far) @ view).astype(np.float32)

    def fit(
        self,
        half_width: float,
        half_height: float,
        aspect: float,
        *,
        top: float = 0.04,
        bottom: float = 0.04,
        side: float = 0.04,
    ) -> None:
        """Frame the rectangle ``|x| <= half_width, |y| <= half_height`` of the gameplay plane as
        large as fits between the given margins (fractions of the half-screen, i.e. NDC units),
        centred in the space they leave. Sets ``distance`` and ``target`` (tilt and fov kept).

        A plane point at ``Y = y - target_y`` lands at screen height ``n = F c Y / (d + s Y)``
        (``F = 1 / tan(fov / 2)``, ``c, s`` = cos/sin of the tilt), so the point shown at height
        ``n`` is ``Y = n d / (F c - n s)``. The near (bottom) edge is the widest on screen.
        """
        t = math.radians(self.tilt_deg)
        f = 1.0 / math.tan(math.radians(self.fov_deg) / 2.0)
        fc, s = f * math.cos(t), math.sin(t)
        hi, lo, kx = 1.0 - top, -(1.0 - bottom), 1.0 - side

        def plane_y(n: float, d: float) -> float:
            return n * d / (fc - n * s)

        def bottom_width(n_bottom: float, d: float) -> float:
            return f / aspect * half_width / (d + plane_y(n_bottom, d) * s)

        # Height-bound: the field spans exactly [lo, hi].
        d = 2.0 * half_height / (hi / (fc - hi * s) - lo / (fc - lo * s))
        n_top = hi
        if bottom_width(lo, d) > kx:
            # Width-bound: move back until the bottom edge fits, centred between the margins.
            mid, room = (hi + lo) / 2.0, (hi - lo) / 2.0

            def span(d: float) -> float:  # half-height (NDC) the field covers at distance d
                a, b = 0.0, room
                for _ in range(50):
                    e = (a + b) / 2.0
                    if plane_y(mid + e, d) - plane_y(mid - e, d) < 2.0 * half_height:
                        a = e
                    else:
                        b = e
                return (a + b) / 2.0

            near, far = d, d * 2.0
            while bottom_width(mid - span(far), far) > kx:
                far *= 2.0
            for _ in range(50):
                m = (near + far) / 2.0
                near, far = (m, far) if bottom_width(mid - span(m), m) > kx else (near, m)
            d = far
            n_top = mid + span(d)
        self.distance = d
        self.target = np.array([0.0, half_height - plane_y(n_top, d), 0.0], dtype=np.float32)

    def project(self, points: np.ndarray, aspect: float) -> np.ndarray:
        """Normalized device coordinates ``(N, 2)`` (x right, y up, -1..1) of world ``(N, 3)``
        points. Cold path (layout), not per entity."""
        clip = np.c_[points, np.ones(len(points))] @ self.view_proj(aspect).T
        return clip[:, :2] / clip[:, 3:4]

    def unproject(self, ndc: np.ndarray, aspect: float, z: float = 0.0) -> np.ndarray:
        """World ``(N, 2)`` points of the plane at height ``z`` seen at NDC ``(N, 2)`` positions
        (where each pixel's view ray meets the plane). Cold path (layout)."""
        inv = np.linalg.inv(self.view_proj(aspect).astype(np.float64))
        far = np.c_[ndc, np.ones(len(ndc)), np.ones(len(ndc))] @ inv.T
        rays = far[:, :3] / far[:, 3:4] - self.eye
        t = (z - self.eye[2]) / rays[:, 2]
        return (self.eye + t[:, None] * rays)[:, :2]
