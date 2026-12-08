"""Chromatic aberration pulses: red and blue split radially on impacts and during the warp."""

from __future__ import annotations

import numpy as np

from bullethell.render.post.effect import PostEffect, PostPass
from bullethell.render.uniforms import uniform_block


class ChromaticAberrationEffect(PostEffect):
    option = "aberration"
    passes = (PostPass("aberration", "aberration.frag"),)

    def __init__(self, *, hit: float = 0.022, warp: float = 0.02) -> None:
        super().__init__()
        self.hit, self.warp = hit, warp  # uv split at the screen edge for a full pulse / warp
        self._block = uniform_block(("params", 4))

    def strength(self) -> float:
        return self.hit * self.signals.hit + self.warp * self.signals.warp

    def idle(self) -> bool:
        return self.strength() < 1e-4

    def uniforms(self, name: str, width: int, height: int, time: float) -> np.ndarray:
        aspect = width / max(height, 1)
        self._block["params"][:] = self.strength(), 0.5, 0.5, aspect
        return self._block
