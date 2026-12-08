"""CRT look: curvature, scanlines, hum bar, vignette, and occasional rolling glitches."""

from __future__ import annotations

import numpy as np

from bullethell.render.post.effect import PostEffect


class CRTEffect(PostEffect):
    """Runs last in the chain (display-referred input).

    Glitches are scheduled here, on the CPU: every ``glitch_every`` seconds (random in the
    range) a band of ``glitch_height`` rolls from top to bottom over ``glitch_duration`` seconds.
    Gameplay can fire one immediately with ``trigger_glitch`` (e.g. when the player is hit).
    Visual only, so it uses its own RNG and does not touch gameplay determinism.
    """

    shader = "crt.frag"

    def __init__(
        self,
        *,
        curvature: float = 0.06,
        scanline_strength: float = 0.28,
        vignette: float = 0.25,
        hum: float = 0.035,
        scanlines: float = 270.0,
        glitch_every: tuple[float, float] = (6.0, 14.0),
        glitch_duration: float = 0.45,
        glitch_height: float = 0.07,
        seed: int | None = None,
    ) -> None:
        super().__init__(uniform_floats=12)
        self.curvature = curvature
        self.scanline_strength = scanline_strength
        self.vignette = vignette
        self.hum = hum
        self.scanlines = scanlines
        self.glitch_every = glitch_every
        self.glitch_duration = glitch_duration
        self.glitch_height = glitch_height
        self._rng = np.random.default_rng(seed)
        self._until_next = float(self._rng.uniform(*glitch_every))
        self._progress = -1.0  # < 0: no glitch running
        self._intensity = 0.0
        self._seed = 0.0

    @property
    def glitch_active(self) -> bool:
        return self._progress >= 0.0

    def trigger_glitch(self, intensity: float = 1.0) -> None:
        self._progress = 0.0
        self._intensity = intensity
        self._seed = float(self._rng.integers(0, 1000))

    def update(self, dt: float) -> None:
        if self._progress >= 0.0:
            self._progress += dt / self.glitch_duration
            if self._progress >= 1.0:
                self._progress = -1.0
        else:
            self._until_next -= dt
            if self._until_next <= 0.0:
                self.trigger_glitch(float(self._rng.uniform(0.6, 1.0)))
                self._until_next = float(self._rng.uniform(*self.glitch_every))

    def band_centre(self) -> float:
        """Band centre in uv.y (0 = top); starts above the screen and leaves below it."""
        h = self.glitch_height
        return -h + (1.0 + 2.0 * h) * max(self._progress, 0.0)

    def uniforms(self, width: int, height: int, time: float) -> np.ndarray:
        u = self._uniforms
        u[0], u[1], u[2], u[3] = width, height, time, self.scanlines
        u[4], u[5], u[6], u[7] = self.curvature, self.scanline_strength, self.vignette, self.hum
        if self.glitch_active:
            u[8], u[9], u[10], u[11] = (
                self.band_centre(),
                self.glitch_height,
                self._intensity,
                self._seed,
            )
        else:
            u[10] = 0.0
        return u
