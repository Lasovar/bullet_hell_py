from __future__ import annotations

import math
from typing import TYPE_CHECKING

from bullethell.gameplay.enemies.enemy import Enemy, turn_towards

if TYPE_CHECKING:
    from bullethell.gameplay.patterns import Pattern
    from bullethell.gameplay.world import World

Vec = tuple[float, float]


class Grunt(Enemy):
    """Light drone: flies one curve (a quadratic Bézier ``start → via → end``) in ``duration``
    ticks, nose first and banking into the turn, and starts ``pattern`` at each age in
    ``fire_at``. Gone (no score) once the curve ends."""

    mesh = "grunt"
    max_hp = 10.0
    radius = 1.5
    points = 100
    BANK = 18.0  # roll per radian of heading change per tick
    MAX_BANK = 0.8

    def __init__(
        self,
        start: Vec,
        via: Vec,
        end: Vec,
        *,
        duration: int = 240,
        fire_at: tuple[int, ...] = (60,),
        pattern: Pattern | None = None,
    ) -> None:
        super().__init__(*start)
        self.path = (start, via, end)
        self.duration = duration
        self.fire_at = fire_at
        self.pattern = pattern
        self._place(0.0)
        self.roll = 0.0
        self.settle()

    def _place(self, t: float) -> None:
        (x0, y0), (x1, y1), (x2, y2) = self.path
        u = 1.0 - t
        self.x = u * u * x0 + 2.0 * u * t * x1 + t * t * x2
        self.y = u * u * y0 + 2.0 * u * t * y1 + t * t * y2
        dx = u * (x1 - x0) + t * (x2 - x1)  # direction of travel (derivative / 2)
        dy = u * (y1 - y0) + t * (y2 - y1)
        heading = turn_towards(self.yaw, math.atan2(dy, dx) - math.pi / 2.0)
        turn, self.yaw = heading - self.yaw, heading
        bank = max(-self.MAX_BANK, min(self.MAX_BANK, -turn * self.BANK))
        self.roll += (bank - self.roll) * 0.2

    def update(self, world: World) -> None:
        if self.age >= self.duration:
            self.escaped = True
            return
        self._place(self.age / self.duration)
        if self.pattern is not None and self.age in self.fire_at:
            world.fire(self, self.pattern)
