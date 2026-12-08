from __future__ import annotations

import math
from dataclasses import dataclass

from bullethell.core.clock import TICK_DT
from bullethell.gameplay.emitters import TAU, Emitter, Script, wait
from bullethell.gameplay.patterns.pattern import Pattern
from bullethell.gameplay.pools import BulletStyle
from bullethell.gameplay.styles import VIOLET_ORB


@dataclass(slots=True)
class Converge(Pattern):
    """A ring bursts out and brakes to a stop, hangs for a moment, then every bullet turns on
    the player and accelerates (the pool's scheduled change with ``aim``)."""

    count: int = 14
    speed: float = 24.0
    brake: int = 24  # ticks to come to a stop
    hold: int = 16  # ticks stopped
    dash: float = 12.0  # speed when it turns on the player
    dash_accel: float = 30.0
    bursts: int = 2
    interval: int = 40
    style: BulletStyle = VIOLET_ORB

    def run(self, e: Emitter) -> Script:
        decel = -self.speed / (self.brake * TICK_DT)
        angle = float(e.rng.uniform(0.0, TAU))
        for i in range(self.bursts):
            if i:
                yield wait(self.interval)
            e.ring(
                self.count,
                self.speed,
                self.style,
                angle + i * math.pi / self.count,
                accel=decel,
                change_at=self.brake + self.hold,
                new_speed=self.dash,
                new_accel=self.dash_accel,
                aim=True,
            )
