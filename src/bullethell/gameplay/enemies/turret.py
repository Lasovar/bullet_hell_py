from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from bullethell.core.clock import TICK_DT
from bullethell.gameplay.emitters import Script, Task, until, wait
from bullethell.gameplay.enemies.enemy import Enemy

if TYPE_CHECKING:
    from bullethell.gameplay.emitters import Emitter
    from bullethell.gameplay.patterns import Pattern
    from bullethell.gameplay.turns import Turns
    from bullethell.gameplay.world import World


class Turret(Enemy):
    """Gun platform: glides in from ``start_y`` (above the field) to ``(x, hold_y)`` over
    ``enter`` ticks and holds there, firing its patterns in turn with ``rest`` ticks between
    them, until destroyed; or, with a ``hold`` time, withdraws back above ``start_y`` after
    it (gone, with no score). Turrets sharing ``turns`` take turns to fire (``Turns``)."""

    mesh = "turret"
    max_hp = 80.0
    radius = 2.4
    points = 1000
    drops = (2, 1, 4)

    def __init__(
        self,
        x: float,
        hold_y: float,
        patterns: Sequence[Pattern],
        *,
        start_y: float = 27.0,
        enter: int = 75,
        hold: int | None = None,
        rest: int = 30,
        spin: float = 0.5,
        hp: float | None = None,
        turns: Turns | None = None,
    ) -> None:
        super().__init__(x, start_y)
        self.start_y = start_y
        if hp is not None:
            self.hp = hp
        self.hold_y = hold_y
        self.patterns = tuple(patterns)
        self.enter, self.hold, self.rest = enter, hold, rest
        self.spin = spin  # rad/s about z, purely visual
        self.turns = turns
        self._climb = 0.0
        self._fire_task: Task | None = None

    def _fire(self, e: Emitter) -> Script:
        turns, world = self.turns, e.world
        while True:
            for pattern in self.patterns:
                if turns is not None:
                    yield until(lambda: turns.take(self, world.tick))
                try:
                    yield from pattern.run(e)
                finally:  # also when destroyed mid-pattern (the script is closed)
                    if turns is not None:
                        turns.done(self, world.tick)
                yield wait(self.rest)

    def update(self, world: World) -> None:
        self.yaw += self.spin * TICK_DT
        age, enter = self.age, self.enter
        if age <= enter:
            k = 1.0 - (1.0 - age / enter) ** 3  # ease out
            self.y = self.start_y + (self.hold_y - self.start_y) * k
            if age == enter and self.patterns:
                self._fire_task = world.run(self._fire(world.emitter(self)), owner=self)
        elif self.hold is None or age <= enter + self.hold:
            self.y = self.hold_y
        else:
            if self._fire_task is not None:
                self._fire_task.cancel()
                self._fire_task = None
            self._climb += 40.0 * TICK_DT  # accelerate away
            self.y += self._climb * TICK_DT
            if self.y > self.start_y:
                self.escaped = True
