"""Bloom: light from bright things (bullets, engines, explosions) spilling into its surroundings.

A mip chain at half, quarter ... 1/32 of the scene: a soft-threshold bright pass (Karis-weighted
so small moving highlights do not flicker), 13-tap downsamples, tent-filtered upsamples blended
level by level, then added onto the HDR scene before the tonemap. The warp boosts it.
"""

from __future__ import annotations

import math

import numpy as np

from bullethell.render.post.effect import SOURCE, PostEffect, PostPass
from bullethell.render.uniforms import uniform_block

LEVELS = 5  # b1 (1/2) .. b5 (1/32)


def _passes() -> tuple[PostPass, ...]:
    down = [PostPass("b1", "bloom_prefilter.frag")]
    down += [PostPass(f"b{k}", "bloom_down.frag", (f"b{k - 1}",)) for k in range(2, LEVELS + 1)]
    up, low = [], f"b{LEVELS}"
    for k in range(LEVELS - 1, 0, -1):
        up.append(PostPass(f"u{k}", "bloom_up.frag", (low, f"b{k}")))
        low = f"u{k}"
    return (*down, *up, PostPass("composite", "bloom_composite.frag", (SOURCE, "u1")))


class BloomEffect(PostEffect):
    option = "bloom"
    ui_layer = True
    passes = _passes()

    def __init__(
        self,
        *,
        threshold: float = 0.25,
        knee: float = 0.25,
        intensity: float = 0.7,
        scatter: float = 0.7,
        warp_boost: float = 1.2,
    ) -> None:
        super().__init__()
        self.threshold, self.knee, self.intensity = threshold, knee, intensity
        self.scatter, self.warp_boost = scatter, warp_boost
        self._block = uniform_block(("params", 4))  # threshold, knee, intensity, scatter

    def pass_size(
        self, name: str, scene: tuple[int, int], output: tuple[int, int]
    ) -> tuple[int, int]:
        scale = 2 ** int(name[1:])  # b3 / u3: 1/8 of the scene
        return max(1, math.ceil(scene[0] / scale)), max(1, math.ceil(scene[1] / scale))

    def uniforms(self, name: str, width: int, height: int, time: float) -> np.ndarray:
        intensity = self.intensity * (1.0 + self.warp_boost * self.signals.warp)
        self._block["params"][:] = self.threshold, self.knee, intensity, self.scatter
        return self._block
