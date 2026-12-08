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
    swing, so the streams weave through each other).

    Fairness (M8 playtest): far from the emitter a stream sweeps sideways at about distance x
    amplitude x 2 pi / period, so keep that under the ship's speed (a long ``period``). Mirrored
    streams cross, closing the lanes between them, so they must be crossable: ``speed`` x
    ``interval`` / 60 (the spacing along a stream) well over a needle plus the hitbox, about 3
    units. Unmirrored, the lanes never close and the streams may be solid."""

    count: int = 3
    spread: float = 0.5
    speed: float = 15.0
    amplitude: float = 0.5
    period: int = 240  # ticks per swing
    volleys: int = 30
    interval: int = 12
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
