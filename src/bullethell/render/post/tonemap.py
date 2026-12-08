"""HDR → display: saturation control, hue-preserving highlight shoulder, sRGB encoding."""

from __future__ import annotations

import numpy as np

from bullethell.render.post.effect import PostEffect, PostPass
from bullethell.render.uniforms import uniform_block


class TonemapEffect(PostEffect):
    passes = (PostPass("tonemap", "tonemap.frag"),)

    def __init__(self, exposure: float = 1.0, saturation: float = 1.2, shoulder: float = 0.8):
        super().__init__()
        self.exposure = exposure
        self.saturation = saturation
        self.shoulder = shoulder
        self._block = uniform_block(("params", 4))  # x exposure, y saturation, z shoulder

    def uniforms(self, name: str, width: int, height: int, time: float) -> np.ndarray:
        self._block["params"][:3] = self.exposure, self.saturation, self.shoulder
        return self._block
