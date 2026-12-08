from __future__ import annotations

from dataclasses import dataclass

from bullethell.gameplay.emitters import TAU, Emitter, Script, wait
from bullethell.gameplay.patterns.pattern import Pattern, straighten
from bullethell.gameplay.pools import BulletStyle
from bullethell.gameplay.styles import PINK_ORB


@dataclass(slots=True)
class Petals(Pattern):
    """Rings whose bullets curve, alternately one way and the other, so successive rings cross
    into petals, then fly straight on after ``bend`` ticks; ``second`` (if set) colours every
    other ring."""

    count: int = 16
    speed: float = 13.0
    curve: float = 0.6  # rad/s each bullet turns
    bend: int = 45  # ticks they turn for (0: for good, so they circle on screen for long)
    rings: int = 8
    interval: int = 14
    style: BulletStyle = PINK_ORB
    second: BulletStyle | None = None

    def run(self, e: Emitter) -> Script:
        angle = float(e.rng.uniform(0.0, TAU))
        for i in range(self.rings):
            if i:
                yield wait(self.interval)
            sign = 1.0 if i % 2 == 0 else -1.0
            style = self.second if (self.second is not None and i % 2) else self.style
            e.ring(
                self.count,
                self.speed,
                style,
                angle,
                ang_vel=sign * self.curve,
                **straighten(self.bend, self.speed),
            )
            angle += TAU / self.count / 2.0
