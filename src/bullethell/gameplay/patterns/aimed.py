from __future__ import annotations

from dataclasses import dataclass

from bullethell.gameplay.emitters import Emitter, Script, wait
from bullethell.gameplay.patterns.pattern import Pattern
from bullethell.gameplay.pools import BulletStyle
from bullethell.gameplay.styles import GOLD_NEEDLE


@dataclass(slots=True)
class AimedBurst(Pattern):
    """Fans aimed at the player; each fan flies at ``rows`` speeds, as stacked chevrons."""

    count: int = 5
    spread: float = 0.7  # radians across the fan
    speed: float = 12.0
    rows: int = 3
    row_speed: float = 2.5  # extra speed per row
    bursts: int = 3
    interval: int = 30
    style: BulletStyle = GOLD_NEEDLE

    def run(self, e: Emitter) -> Script:
        for i in range(self.bursts):
            if i:
                yield wait(self.interval)
            e.aimed(
                self.count,
                self.speed,
                self.style,
                self.spread,
                rows=self.rows,
                row_speed=self.row_speed,
            )
