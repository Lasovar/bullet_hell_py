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
        self, half_width: float, half_height: float, aspect: float, margin: float = 0.04
    ) -> None:
        """Frame the rectangle ``|x| <= half_width, |y| <= half_height`` of the gameplay plane:
        centred on screen and as large as fits, leaving ``margin`` (a fraction of the half-screen)
        on the tighter side. Sets ``distance`` and ``target`` (tilt and fov are kept).

        For a plane point at ``Y = y - target_y`` the view depth is ``d + Y sin t`` and the
        screen height ``F Y cos t / (d + Y sin t)`` (``F = 1 / tan(fov / 2)``), so the edges that
        land at ``+-k`` have closed forms. The near (bottom) edge is the widest on screen.
        """
        t = math.radians(self.tilt_deg)
        f = 1.0 / math.tan(math.radians(self.fov_deg) / 2.0)
        fc, s, k = f * math.cos(t), math.sin(t), 1.0 - margin

        def vertical_extent(d: float) -> float:
            """Half-screen height the rectangle spans at distance ``d`` (centred)."""
            a, b, c = half_height * s * s, d * fc, -half_height * fc * f * math.cos(t)
            return (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)

        def bottom_width(d: float) -> float:
            kv = vertical_extent(d)
            y_bottom = -kv * d / (fc + kv * s)
            return f / aspect * half_width / (d + y_bottom * s)

        distance = half_height * (fc * fc - k * k * s * s) / (k * fc)  # height-bound
        if bottom_width(distance) > k:  # width-bound: grow the distance until the bottom fits
            lo, hi = distance, distance * 2.0
            while bottom_width(hi) > k:
                hi *= 2.0
            for _ in range(40):
                mid = (lo + hi) / 2.0
                lo, hi = (mid, hi) if bottom_width(mid) > k else (lo, mid)
            distance = hi
        kv = vertical_extent(distance)
        y_top = kv * distance / (fc - kv * s)
        self.distance = distance
        self.target = np.array([0.0, half_height - y_top, 0.0], dtype=np.float32)

    def project(self, points: np.ndarray, aspect: float) -> np.ndarray:
        """Normalized device coordinates ``(N, 2)`` (x right, y up, -1..1) of world ``(N, 3)``
        points. Cold path (layout), not per entity."""
        clip = np.c_[points, np.ones(len(points))] @ self.view_proj(aspect).T
        return clip[:, :2] / clip[:, 3:4]
