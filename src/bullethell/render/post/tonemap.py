"""HDR → display: saturation control, hue-preserving highlight shoulder, sRGB encoding, and a
white flash (warp) that gameplay sets through ``flash``."""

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
        self.flash = 0.0  # 0..1: white added before the shoulder (1 = all but white)
        self._block = uniform_block(("params", 4))  # x exposure, y saturation, z shoulder, w flash

    def uniforms(self, name: str, width: int, height: int, time: float) -> np.ndarray:
        self._block["params"][:] = self.exposure, self.saturation, self.shoulder, self.flash
        return self._block
