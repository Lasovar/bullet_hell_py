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
    fov_deg: float = 45.0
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
