from __future__ import annotations

import math
from typing import TYPE_CHECKING

from bullethell.gameplay.enemies.enemy import Enemy, turn_towards

if TYPE_CHECKING:
    from bullethell.gameplay.patterns import Pattern
    from bullethell.gameplay.world import World

Vec = tuple[float, float]


class Grunt(Enemy):
    """Light drone: flies a curve (a quadratic Bézier ``start → via → end``) in ``duration``
    ticks, nose first and banking into the turn, and starts ``pattern`` at each tick of a pass
    in ``fire_at``. Off the screen at the end of the curve, it turns round and, ``RETURN``
    ticks later, flies the curve back the other way, and so on until destroyed: a wave is only
    over once it is shot down. ``passes`` limits the passes (gone, with no score, after the
    last)."""

    mesh = "grunt"
    max_hp = 2.0
    radius = 1.6
    points = 100
    BANK = 18.0  # roll per radian of heading change per tick
    MAX_BANK = 0.8
    RETURN = 50  # ticks off the screen between passes

    def __init__(
        self,
        start: Vec,
        via: Vec,
        end: Vec,
        *,
        duration: int = 150,
        fire_at: tuple[int, ...] = (60,),
        pattern: Pattern | None = None,
        passes: int | None = None,
    ) -> None:
        super().__init__(*start)
        self.path = (start, via, end)
        self.duration = duration
        self.fire_at = fire_at
        self.pattern = pattern
        self.passes = passes  # None: until destroyed
        self.passes_flown = 0
        self._pass_start = 0  # age this pass began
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
        tick = self.age - self._pass_start  # into this pass (<= 0: waiting off the screen)
        if tick >= self.duration:
            self.passes_flown += 1
            if self.passes is not None and self.passes_flown >= self.passes:
                self.escaped = True
                return
            self.path = self.path[::-1]  # back the way it came
            self._pass_start = self.age + self.RETURN
            return
        if tick <= 0:
            return
        self._place(tick / self.duration)
        if self.pattern is not None and tick in self.fire_at:
            world.fire(self, self.pattern)
