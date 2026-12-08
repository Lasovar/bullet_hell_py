"""Fixed-timestep clock: gameplay ticks at a constant rate, rendering interpolates between ticks."""

from __future__ import annotations

TICK_RATE = 60
TICK_DT = 1.0 / TICK_RATE


class FixedStepClock:
    """Turns variable real frame times into a whole number of fixed ticks per frame.

    ``advance(real_dt)`` returns how many ticks to run this frame; ``alpha`` (0..1) is how far real
    time has moved past the last tick, for render interpolation. Backlog is capped at
    ``max_ticks_per_frame`` so a long stall (window drag, breakpoint) cannot spiral.
    """

    def __init__(self, tick_rate: int = TICK_RATE, max_ticks_per_frame: int = 5) -> None:
        self.tick_rate = tick_rate
        self.dt = 1.0 / tick_rate
        self.max_ticks_per_frame = max_ticks_per_frame
        self.tick = 0  # ticks run since start; gameplay time is tick * dt, never wall-clock
        self.alpha = 0.0
        self.dropped_time = 0.0  # real seconds skipped because of the backlog cap
        self._accumulator = 0.0

    def advance(self, real_dt: float) -> int:
        self._accumulator += max(real_dt, 0.0)
        ticks = int(self._accumulator / self.dt)
        if ticks > self.max_ticks_per_frame:
            self.dropped_time += (ticks - self.max_ticks_per_frame) * self.dt
            ticks = self.max_ticks_per_frame
            self._accumulator = self.dt * ticks + (self._accumulator % self.dt)
        self._accumulator -= ticks * self.dt
        self.tick += ticks
        self.alpha = self._accumulator / self.dt
        return ticks

    @property
    def time(self) -> float:
        """Gameplay time in seconds (deterministic: derived from the tick count)."""
        return self.tick * self.dt
