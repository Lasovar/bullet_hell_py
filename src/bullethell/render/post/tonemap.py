"""HDR → display: saturation control, hue-preserving highlight shoulder, sRGB encoding."""

from __future__ import annotations

import numpy as np

from bullethell.render.post.effect import PostEffect


class TonemapEffect(PostEffect):
    shader = "tonemap.frag"

    def __init__(self, exposure: float = 1.0, saturation: float = 1.2, shoulder: float = 0.8):
        super().__init__(uniform_floats=4)
        self.exposure = exposure
        self.saturation = saturation
        self.shoulder = shoulder

    def uniforms(self, width: int, height: int, time: float) -> np.ndarray:
        u = self._uniforms
        u[0], u[1], u[2] = self.exposure, self.saturation, self.shoulder
        return u
