"""Motion blurs driven by gameplay: the warp's directional streaking and the impact zoom when
the player is hit. Both skip their pass (``idle``) when there is nothing to blur."""

from __future__ import annotations

import numpy as np

from bullethell.render.post.effect import PostEffect, PostPass
from bullethell.render.uniforms import uniform_block


class WarpBlurEffect(PostEffect):
    """Blur along the stars' motion (down the screen, fanning out from above it) by the warp
    amount; the player's ship stays sharp."""

    option = "blur"
    passes = (PostPass("warp_blur", "warp_blur.frag"),)

    def __init__(self, *, length: float = 0.09, sharp_radius: float = 0.06) -> None:
        super().__init__()
        self.length = length  # uv at full warp
        self.sharp_radius = sharp_radius  # screen heights around the player
        self._block = uniform_block(("params", 4), ("focus", 4))

    def idle(self) -> bool:
        return self.signals.warp < 0.01

    def uniforms(self, name: str, width: int, height: int, time: float) -> np.ndarray:
        s = self.signals
        amount = s.warp * s.warp  # mostly at full speed
        self._block["params"][:] = self.length * amount, width / max(height, 1), 0.5, -1.5
        self._block["focus"][:3] = (*s.focus, self.sharp_radius)
        return self._block


class HitBlurEffect(PostEffect):
    """Radial zoom blur centred on the player, scaled by the impact pulse."""

    option = "blur"
    passes = (PostPass("hit_blur", "hit_blur.frag"),)

    def __init__(self, *, strength: float = 0.05) -> None:
        super().__init__()
        self.strength = strength  # fraction of the distance to the centre at a full pulse
        self._block = uniform_block(("params", 4))

    def idle(self) -> bool:
        return self.signals.hit < 0.01

    def uniforms(self, name: str, width: int, height: int, time: float) -> np.ndarray:
        s = self.signals
        self._block["params"][:3] = self.strength * s.hit, *s.focus
        return self._block
