"""Screen shake: the camera jolts on impacts (a camera offset, not a post pass).

Two parts, added together:

* Trauma: impacts add trauma (0..1), which decays linearly; the offset is
  ``trauma² x max_offset x noise(t)`` with smooth value noise per axis, so small hits barely move
  the view and big ones shake it.
* Punch: a jolt of a set size. The view snaps that far in a random direction and springs back
  (a damped wobble over about 0.2 s), so even a small one is always seen, unlike trauma noise,
  which may sit near zero just then.

Visual only, with its own RNG: gameplay determinism is untouched.
"""

from __future__ import annotations

import math
import random

import numpy as np

NOISE_STEPS = 256
PUNCH_DECAY = 0.07  # seconds for a punch to fall to 1/e
PUNCH_HZ = 9.0  # springing back: wobbles per second
PUNCH_LIFE = 0.4  # seconds; after this a punch is over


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
        self._rng = random.Random(seed)
        self._punch = (0.0, 0.0, 0.0)  # offset at the start (world units), start time (s)

    def add(self, amount: float) -> None:
        """An impact: trauma adds up (capped at 1)."""
        if self.enabled:
            self.trauma = min(1.0, self.trauma + amount)

    def kick(self, level: float) -> None:
        """A small jolt: trauma rises to at least ``level`` but never stacks, so a burst of kills
        stays a slight shake."""
        if self.enabled:
            self.trauma = max(self.trauma, level)

    def punch(self, amount: float, t: float) -> None:
        """A jolt at time ``t`` (seconds): the view snaps ``amount`` world units in a random
        direction and springs back. It replaces a weaker punch still settling and never adds to
        it, so a burst of kills stays one jolt."""
        if not self.enabled or amount < self._punch_size(t):
            return
        angle = self._rng.uniform(0.0, 2.0 * math.pi)
        self._punch = (amount * math.cos(angle), amount * math.sin(angle), t)

    def _punch_size(self, t: float) -> float:
        px, py, start = self._punch
        age = t - start
        return math.hypot(px, py) * math.exp(-age / PUNCH_DECAY) if age < PUNCH_LIFE else 0.0

    def hold(self, level: float) -> None:
        """Keep the shake at least at ``level`` (set every tick; 0 releases it)."""
        self.floor = level if self.enabled else 0.0

    def tick(self, dt: float) -> None:
        self.trauma = max(0.0, self.trauma - self.decay * dt)

    def offset(self, t: float) -> tuple[float, float]:
        """Camera offset (world units) at time ``t`` (seconds); none while switched off."""
        if not self.enabled:
            return 0.0, 0.0
        dx = dy = 0.0
        level = max(self.trauma, self.floor)
        if level > 0.0:
            k = level * level * self.max_offset
            x = t * self.frequency
            i = int(x) % NOISE_STEPS
            j = (i + 1) % NOISE_STEPS
            f = x - int(x)
            f = f * f * (3.0 - 2.0 * f)
            nx, ny = self._noise
            dx, dy = k * (nx[i] + (nx[j] - nx[i]) * f), k * (ny[i] + (ny[j] - ny[i]) * f)
        px, py, start = self._punch
        age = max(t - start, 0.0)
        if (px or py) and age < PUNCH_LIFE:
            k = math.exp(-age / PUNCH_DECAY) * math.cos(2.0 * math.pi * PUNCH_HZ * age)
            dx, dy = dx + px * k, dy + py * k
        return dx, dy
