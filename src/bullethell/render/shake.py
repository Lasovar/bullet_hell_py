"""Screen shake: the camera jolts on impacts (a camera offset, not a post pass).

Trauma model: impacts add trauma (0..1), which decays linearly; the offset is
``trauma² x max_offset x noise(t)`` with smooth value noise per axis, so small hits barely move
the view and big ones jolt it. Visual only, with its own RNG: gameplay determinism is untouched.
"""

from __future__ import annotations

import numpy as np

NOISE_STEPS = 256


class ScreenShake:
    def __init__(
        self,
        *,
        max_offset: float = 2.2,
        decay: float = 1.6,
        frequency: float = 20.0,
        seed: int = 7,
        enabled: bool = True,
    ) -> None:
        self.max_offset = max_offset  # world units at full trauma
        self.decay = decay  # trauma lost per second
        self.frequency = frequency  # noise steps per second
        self.enabled = enabled
        self.trauma = 0.0
        self.floor = 0.0  # trauma held at least this high (a rumble, e.g. the warp)
        self._noise = np.random.default_rng(seed).uniform(-1.0, 1.0, (2, NOISE_STEPS)).tolist()

    def add(self, amount: float) -> None:
        """An impact: trauma adds up (capped at 1)."""
        if self.enabled:
            self.trauma = min(1.0, self.trauma + amount)

    def kick(self, level: float) -> None:
        """A small jolt: trauma rises to at least ``level`` but never stacks, so a burst of kills
        stays a slight shake."""
        if self.enabled:
            self.trauma = max(self.trauma, level)

    def hold(self, level: float) -> None:
        """Keep the shake at least at ``level`` (set every tick; 0 releases it)."""
        self.floor = level if self.enabled else 0.0

    def tick(self, dt: float) -> None:
        self.trauma = max(0.0, self.trauma - self.decay * dt)

    def offset(self, t: float) -> tuple[float, float]:
        """Camera offset (world units) at time ``t`` (seconds)."""
        level = max(self.trauma, self.floor)
        if level <= 0.0:
            return 0.0, 0.0
        k = level * level * self.max_offset
        x = t * self.frequency
        i = int(x) % NOISE_STEPS
        j = (i + 1) % NOISE_STEPS
        f = x - int(x)
        f = f * f * (3.0 - 2.0 * f)
        nx, ny = self._noise
        return k * (nx[i] + (nx[j] - nx[i]) * f), k * (ny[i] + (ny[j] - ny[i]) * f)
