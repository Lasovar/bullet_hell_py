from __future__ import annotations

import math
from dataclasses import dataclass

from bullethell.gameplay.emitters import Emitter, Script, wait
from bullethell.gameplay.patterns.pattern import Pattern
from bullethell.gameplay.pools import BulletStyle
from bullethell.gameplay.styles import CYAN_NEEDLE

DOWN = -math.pi / 2.0


@dataclass(slots=True)
class Wave(Pattern):
    """Streams swinging from side to side: a small fan every ``interval`` ticks, its centre
    swaying ``amplitude`` radians either side of straight down (``mirror`` adds the opposite
    swing, so the streams weave through each other)."""

    count: int = 3
    spread: float = 0.5
    speed: float = 20.0
    amplitude: float = 0.9
    period: int = 90  # ticks per swing
    volleys: int = 45
    interval: int = 4
    mirror: bool = True
    style: BulletStyle = CYAN_NEEDLE

    def run(self, e: Emitter) -> Script:
        for i in range(self.volleys):
            if i:
                yield wait(self.interval)
            sway = self.amplitude * math.sin(2.0 * math.pi * i * self.interval / self.period)
            e.fan(self.count, self.speed, self.style, DOWN + sway, self.spread)
            if self.mirror:
                e.fan(self.count, self.speed, self.style, DOWN - sway, self.spread)
