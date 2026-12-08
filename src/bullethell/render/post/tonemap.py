"""HDR → display: saturation control, hue-preserving highlight shoulder, sRGB encoding, and the
warp's white flash (``PostSignals.flash``). Game UI text is drawn into its input (``ui_layer``)."""

from __future__ import annotations

import numpy as np

from bullethell.render.post.effect import PostEffect, PostPass
from bullethell.render.uniforms import uniform_block


class TonemapEffect(PostEffect):
    passes = (PostPass("tonemap", "tonemap.frag"),)
    ui_layer = True

    def __init__(self, exposure: float = 1.0, saturation: float = 1.2, shoulder: float = 0.8):
        super().__init__()
        self.exposure = exposure
        self.saturation = saturation
        self.shoulder = shoulder
        self._block = uniform_block(("params", 4))  # x exposure, y saturation, z shoulder, w flash

    def uniforms(self, name: str, width: int, height: int, time: float) -> np.ndarray:
        flash = self.signals.flash  # 0..1: white added before the shoulder (1 = all but white)
        self._block["params"][:] = self.exposure, self.saturation, self.shoulder, flash
        return self._block
