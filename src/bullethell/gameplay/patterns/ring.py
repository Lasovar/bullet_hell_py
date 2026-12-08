from __future__ import annotations

from dataclasses import dataclass

from bullethell.gameplay.emitters import TAU, Emitter, Script, wait
from bullethell.gameplay.patterns.pattern import Pattern
from bullethell.gameplay.pools import BulletStyle
from bullethell.gameplay.styles import PINK_ORB


@dataclass(slots=True)
class Ring(Pattern):
    """Bursts of evenly spaced bullets; each burst turns part of a gap, so rings interleave."""

    count: int = 18
    speed: float = 16.0
    bursts: int = 3
    interval: int = 30  # ticks between bursts
    turn: float = 0.5  # fraction of the gap between bullets that each burst rotates
    aimed: bool = False  # first bullet heads at the player (else a random heading)
    accel: float = 0.0
    style: BulletStyle = PINK_ORB

    def run(self, e: Emitter) -> Script:
        gap = TAU / self.count
        angle = e.angle_to_player() if self.aimed else float(e.rng.uniform(0.0, TAU))
        for i in range(self.bursts):
            if i:
                yield wait(self.interval)
            e.ring(
                self.count, self.speed, self.style, angle + i * self.turn * gap, accel=self.accel
            )
