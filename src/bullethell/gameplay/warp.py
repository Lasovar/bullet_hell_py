"""The warp between levels: a fixed-length 0 -> 1 -> 0 ramp, a pure function of the tick.

While it runs the world has no bullets, the player cannot be hit or shoot and glides back to its
spawn point, and the ship's speed (the background scroll) rises up to ``BOOST`` times cruise.
The level switches on the peak tick, under a white flash. Rendering evaluates ``amount`` and
``flash`` at fractional ticks, so they are smooth at any frame rate.
"""

from __future__ import annotations

import math


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class Warp:
    DURATION = 210  # ticks (3.5 s)
    PEAK = DURATION // 2  # tick (from the start) the level switches on
    RISE, FALL = 0.45, 0.55  # progress where full warp is reached / starts to drop
    FLASH_WIDTH = 0.035  # progress; the flash is a Gaussian around the peak
    BOOST = 60.0  # speed multiplier at full warp (on top of cruise)

    def __init__(self) -> None:
        self.start: int | None = None  # tick the current warp began
        self.target = 0  # level entered at the peak
        self.target_loop = 0  # campaign loop entered at the peak

    @property
    def active(self) -> bool:
        return self.start is not None

    def begin(self, tick: int, target: int, target_loop: int) -> None:
        self.start, self.target, self.target_loop = tick, target, target_loop

    def end(self) -> None:
        self.start = None

    def progress(self, tick: float) -> float:
        """0..1 through the current warp at a (fractional) tick; 0 when none is running."""
        if self.start is None:
            return 0.0
        return min(max((tick - self.start) / self.DURATION, 0.0), 1.0)

    def amount(self, tick: float) -> float:
        """Warp strength: eases in to 1, holds briefly around the peak, eases out to 0."""
        p = self.progress(tick)
        if p <= 0.0:
            return 0.0
        return min(_smoothstep(0.0, self.RISE, p), 1.0 - _smoothstep(self.FALL, 1.0, p))

    def speed_factor(self, tick: float) -> float:
        """Ship speed relative to cruise: slow to build, then a rush (cubic in the amount)."""
        return 1.0 + self.BOOST * self.amount(tick) ** 3

    def flash(self, tick: float) -> float:
        """White flash 0..1 that peaks as the level switches."""
        if self.start is None:
            return 0.0
        d = (self.progress(tick) - 0.5) / self.FLASH_WIDTH
        return math.exp(-d * d)
