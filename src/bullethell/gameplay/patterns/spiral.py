from __future__ import annotations

from dataclasses import dataclass, replace

from bullethell.gameplay.emitters import TAU, Emitter, Script, wait
from bullethell.gameplay.patterns.pattern import Pattern, straighten
from bullethell.gameplay.pools import BulletStyle
from bullethell.gameplay.styles import CYAN_NEEDLE


@dataclass(slots=True)
class Spiral(Pattern):
    """Rotating arms: a small ring every few ticks, each turned a little further. ``curve``
    bends the arms (the bullets' own turn rate, for ``bend`` ticks; 0: for good); ``counter``
    adds a counter-rotating spiral (a child emitter) in that style."""

    arms: int = 3
    speed: float = 13.0
    turn: float = 0.26  # radians the arms rotate between volleys
    interval: int = 6
    volleys: int = 50
    curve: float = 0.0  # rad/s
    bend: int = 0
    accel: float = 0.0
    counter: BulletStyle | None = None
    style: BulletStyle = CYAN_NEEDLE

    def run(self, e: Emitter) -> Script:
        if self.counter is not None:
            e.start(
                replace(self, turn=-self.turn, curve=-self.curve, counter=None, style=self.counter)
            )
        angle = float(e.rng.uniform(0.0, TAU))
        bend = straighten(self.bend, self.speed, self.accel) if self.curve else {}
        for i in range(self.volleys):
            if i:
                yield wait(self.interval)
            e.ring(
                self.arms,
                self.speed,
                self.style,
                angle,
                ang_vel=self.curve,
                accel=self.accel,
                **bend,
            )
            angle += self.turn
