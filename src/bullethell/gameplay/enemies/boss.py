"""``Boss``: a big enemy fought in phases. Each ``Phase`` has its own hit points, patterns and
``Movement``; breaking a phase clears the screen and, after a short pause, starts the next.

Cold path like every enemy: one object, a few method calls per tick.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from bullethell.gameplay.emitters import Emitter, Script, wait
from bullethell.gameplay.enemies.enemy import Enemy
from bullethell.render.instance import EMISSION, FLASH, B, R

if TYPE_CHECKING:
    import numpy as np

    from bullethell.gameplay.patterns import Pattern
    from bullethell.gameplay.world import World

TAU = 2.0 * math.pi


class Movement(ABC):
    """How a boss moves during a phase: an offset from its home position, starting at 0."""

    @abstractmethod
    def offset(self, t: int) -> tuple[float, float]:
        """Offset (world units) at tick ``t`` of the phase; (0, 0) at t = 0."""


@dataclass(slots=True, frozen=True)
class Hover(Movement):
    """A lazy figure of eight about home."""

    width: float = 6.0
    height: float = 2.0
    period: int = 300  # ticks

    def offset(self, t: int) -> tuple[float, float]:
        a = TAU * t / self.period
        return self.width * math.sin(a), self.height * math.sin(2.0 * a)


@dataclass(slots=True, frozen=True)
class Patrol(Movement):
    """Side to side across the field, dipping a little at each end."""

    width: float = 26.0
    dip: float = 3.0
    period: int = 480

    def offset(self, t: int) -> tuple[float, float]:
        a = TAU * t / self.period
        return self.width * math.sin(a), -self.dip * (1.0 - math.cos(2.0 * a)) / 2.0


@dataclass(slots=True, frozen=True)
class Still(Movement):
    def offset(self, t: int) -> tuple[float, float]:
        return 0.0, 0.0


@dataclass(slots=True, frozen=True)
class Phase:
    name: str  # shown with the boss's health bar
    hp: float
    patterns: tuple[Pattern, ...]  # fired in turn, round and round
    movement: Movement = field(default_factory=Hover)
    rest: int = 30  # ticks between patterns
    bonus: int = 5000  # points for breaking it
    #: Fired over and over for the whole phase, each on its own, underneath ``patterns``.
    under: tuple[Pattern, ...] = ()


class Boss(Enemy):
    """Glides in from above to ``home`` (``ENTER`` ticks, untouchable), then fights its phases
    in order. A phase's hit points running out breaks it: its patterns stop, every enemy bullet
    is cleared, the bonus is scored, and ``BREAK`` ticks later (untouchable, drifting home) the
    next phase starts. The last phase's hit points running out destroys the boss."""

    mesh = "boss"
    max_hp = 1.0  # each phase brings its own
    radius = 4.2
    points = 20000
    drops = (4, 3, 16)
    scale = 0.45
    ENTER = 150
    BREAK = 90
    FLASH_STRENGTH = 0.0  # no hit flash: a boss is hit all the time (it would whiten it); the
    # sparks and the health bar show the hits

    def __init__(
        self,
        name: str,
        phases: Sequence[Phase],
        home: tuple[float, float],
        *,
        start_y: float,
        tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        super().__init__(home[0], start_y)
        self.name = name
        self.phases = tuple(phases)
        self.home = home
        self.start_y = start_y
        self.tint = tint
        self.phase_index = 0
        self.hp = self.phases[0].hp
        self.state = "enter"  # "enter", "fight" or "break"
        self.timer = 0  # ticks in the current state
        self.breaks = 0  # phases broken so far
        self._broken = False
        self._from = (home[0], start_y)  # where a glide home started

    @property
    def phase(self) -> Phase:
        return self.phases[self.phase_index]

    @property
    def hp_fraction(self) -> float:
        """The current phase's hit points left, 0..1 (full while entering or between phases)."""
        if self.state != "fight":
            return 1.0 if self.state == "enter" else 0.0
        return max(self.hp, 0.0) / self.phase.hp

    @property
    def phases_left(self) -> int:
        """Phases after the current one."""
        return len(self.phases) - 1 - self.phase_index

    @property
    def vulnerable(self) -> bool:
        return self.state == "fight" and not self._broken

    def hit(self, damage: float) -> bool:
        if not self.vulnerable:
            return False
        self.hp -= damage
        self.flash = self.FLASH_TICKS
        if self.hp > 0.0:
            return False
        if self.phases_left:
            self._broken = True  # the next ``update`` breaks the phase (it needs the world)
            return False
        return True

    def update(self, world: World) -> None:
        t = self.timer
        self.timer += 1
        self.roll = 0.08 * math.sin(self.age * 0.03)
        if self.state == "enter":
            self._glide(t / self.ENTER)
            if t + 1 >= self.ENTER:
                self._start_phase(world)
        elif self.state == "break":
            self._glide(t / self.BREAK)
            if t + 1 >= self.BREAK:
                self.phase_index += 1
                self._start_phase(world)
        elif self._broken:
            self._break(world)
        else:
            dx, dy = self.phase.movement.offset(t)
            self.x, self.y = self.home[0] + dx, self.home[1] + dy

    def _glide(self, k: float) -> None:
        k = 1.0 - (1.0 - min(k, 1.0)) ** 3  # ease out
        (fx, fy), (hx, hy) = self._from, self.home
        self.x, self.y = fx + (hx - fx) * k, fy + (hy - fy) * k

    def _start_phase(self, world: World) -> None:
        self.state, self.timer = "fight", 0
        self.hp = self.phase.hp
        world.run(self._fire(world.emitter(self), self.phase.patterns), owner=self)
        for pattern in self.phase.under:
            world.run(self._fire(world.emitter(self), (pattern,)), owner=self)

    def _fire(self, e: Emitter, patterns: tuple[Pattern, ...]) -> Script:
        rest = self.phase.rest
        while True:
            for pattern in patterns:
                yield from pattern.run(e)
                yield wait(rest)

    def _break(self, world: World) -> None:
        world.scheduler.cancel_owned(self)  # this phase's patterns and their children
        world.clear_bullets()
        world.score += self.phase.bonus
        world.events.boss_break = True
        self.breaks += 1
        self._broken = False
        self.state, self.timer = "break", 0
        self._from = (self.x, self.y)

    def write_instance(self, row: np.ndarray, alpha: float) -> None:
        super().write_instance(row, alpha)
        row[FLASH] *= self.FLASH_STRENGTH
        row[R : B + 1] = self.tint
        row[EMISSION] = 0.0
