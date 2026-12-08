from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from bullethell.core.clock import TICK_DT
from bullethell.gameplay.emitters import Script, Task, wait
from bullethell.gameplay.enemies.enemy import Enemy

if TYPE_CHECKING:
    from bullethell.gameplay.emitters import Emitter
    from bullethell.gameplay.patterns import Pattern
    from bullethell.gameplay.world import World


class Turret(Enemy):
    """Gun platform: glides in from above to ``(x, hold_y)`` over ``enter`` ticks, holds for
    ``hold`` ticks (``None``: until destroyed) firing its patterns in turn with ``rest`` ticks
    between them, then withdraws upwards."""

    mesh = "turret"
    max_hp = 150.0
    radius = 2.2
    points = 1000
    START_Y = 31.0  # just above the field

    def __init__(
        self,
        x: float,
        hold_y: float,
        patterns: Sequence[Pattern],
        *,
        enter: int = 90,
        hold: int | None = 600,
        rest: int = 40,
        spin: float = 0.5,
        hp: float | None = None,
    ) -> None:
        super().__init__(x, self.START_Y)
        if hp is not None:
            self.hp = hp
        self.hold_y = hold_y
        self.patterns = tuple(patterns)
        self.enter, self.hold, self.rest = enter, hold, rest
        self.spin = spin  # rad/s about z, purely visual
        self._climb = 0.0
        self._fire_task: Task | None = None

    def _fire(self, e: Emitter) -> Script:
        while True:
            for pattern in self.patterns:
                yield from pattern.run(e)
                yield wait(self.rest)

    def update(self, world: World) -> None:
        self.yaw += self.spin * TICK_DT
        age, enter = self.age, self.enter
        if age <= enter:
            k = 1.0 - (1.0 - age / enter) ** 3  # ease out
            self.y = self.START_Y + (self.hold_y - self.START_Y) * k
            if age == enter and self.patterns:
                self._fire_task = world.run(self._fire(world.emitter(self)), owner=self)
        elif self.hold is None or age <= enter + self.hold:
            self.y = self.hold_y
        else:
            if self._fire_task is not None:
                self._fire_task.cancel()
                self._fire_task = None
            self._climb += 18.0 * TICK_DT  # accelerate away
            self.y += self._climb * TICK_DT
            if self.y > self.START_Y:
                self.escaped = True
