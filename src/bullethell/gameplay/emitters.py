"""Coroutine scheduler and emitters: patterns, enemy fire scripts and stage scripts are Python
generators resumed once per tick. Cold path: per pattern and per enemy, never per bullet.

A script yields what it waits for:

* ``wait(n)``: resume exactly ``n`` ticks later
* ``until(cond)``: resume on the first later tick where ``cond()`` is true
* ``None`` (a bare ``yield``): resume next tick

``Scheduler.start`` runs a script's first step immediately, so a pattern started on tick ``t``
fires on tick ``t``. Tasks run in start order, which keeps a run deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from bullethell.gameplay.patterns.pattern import Pattern
    from bullethell.gameplay.pools import BulletPool, BulletStyle
    from bullethell.gameplay.world import World

TAU = 2.0 * math.pi


@dataclass(slots=True, frozen=True)
class Wait:
    ticks: int


@dataclass(slots=True, frozen=True)
class Until:
    condition: Callable[[], bool]


Command = Wait | Until | None
Script = Generator[Command]


def wait(ticks: int) -> Wait:
    if ticks < 1:
        raise ValueError("wait() takes at least one tick")
    return Wait(int(ticks))


def until(condition: Callable[[], bool]) -> Until:
    return Until(condition)


class Task:
    """A running script. ``owner`` (an enemy, or ``None``) lets the world cancel everything an
    enemy started when it dies or leaves."""

    __slots__ = ("script", "owner", "wake", "condition", "done")

    def __init__(self, script: Script, owner: object | None) -> None:
        self.script = script
        self.owner = owner
        self.wake = 0
        self.condition: Callable[[], bool] | None = None
        self.done = False

    def cancel(self) -> None:
        if not self.done:
            self.done = True
            self.script.close()


class Scheduler:
    def __init__(self) -> None:
        self.tick = 0
        self.tasks: list[Task] = []

    def start(self, script: Script, owner: object | None = None) -> Task:
        """Run the first step of ``script`` now and keep resuming it until it finishes."""
        task = Task(script, owner)
        self.tasks.append(task)
        self._resume(task)
        return task

    def advance(self) -> None:
        """Begin the next tick (call once per tick, before anything can start a task)."""
        self.tick += 1

    def run(self) -> None:
        """Resume every task that is due this tick, in start order. Tasks started meanwhile have
        already run their first step and wait for a later tick."""
        tasks = self.tasks
        finished = False
        for i in range(len(tasks)):
            task = tasks[i]
            if task.done or self.tick < task.wake:
                finished |= task.done
                continue
            if task.condition is not None and not task.condition():
                continue
            self._resume(task)
            finished |= task.done
        if finished:
            self.tasks = [t for t in self.tasks if not t.done]

    def cancel_owned(self, owner: object) -> None:
        """Stop every task ``owner`` started (an enemy destroyed or gone)."""
        for task in self.tasks:
            if task.owner is owner:
                task.cancel()
        # A new list: a ``run`` in progress keeps iterating the old one and skips done tasks.
        self.tasks = [t for t in self.tasks if not t.done]

    def clear(self) -> None:
        for task in self.tasks:
            task.cancel()
        self.tasks = []

    def _resume(self, task: Task) -> None:
        try:
            command = next(task.script)
        except StopIteration:
            task.done = True
            return
        if command is None:
            task.wake, task.condition = self.tick + 1, None
        elif isinstance(command, Wait):
            task.wake, task.condition = self.tick + command.ticks, None
        elif isinstance(command, Until):
            task.wake, task.condition = self.tick + 1, command.condition
        else:
            task.cancel()
            raise TypeError(f"script yielded {command!r}; expected wait(), until() or None")


class Anchor(Protocol):
    """Where an emitter fires from: an enemy, or a fixed ``Point``."""

    x: float
    y: float
    alive: bool


@dataclass(slots=True)
class Point:
    x: float
    y: float
    alive: bool = True


class Emitter:
    """Fires volleys into a bullet pool from an anchor, for one running pattern.

    Every helper builds the volley's angles and speeds as small arrays and spawns it with one
    ``BulletPool.spawn`` (one vectorized write per field), whatever the bullet count. Extra
    keyword arguments (``accel``, ``ang_vel``, ``lifetime``, ``change_at``, ``new_speed``,
    ``new_accel``, ``new_ang_vel``, ``aim``) pass straight to ``spawn``.
    """

    def __init__(
        self,
        world: World,
        anchor: Anchor,
        *,
        pool: BulletPool | None = None,
        offset: tuple[float, float] = (0.0, 0.0),
        owner: object | None = None,
    ) -> None:
        self.world = world
        self.anchor = anchor
        self.pool = pool if pool is not None else world.bullets
        self.offset = offset
        self.owner = owner

    @property
    def position(self) -> tuple[float, float]:
        return self.anchor.x + self.offset[0], self.anchor.y + self.offset[1]

    @property
    def rng(self) -> np.random.Generator:
        """The world's seeded gameplay RNG (keeps runs reproducible)."""
        return self.world.rng

    def angle_to_player(self) -> float:
        x, y = self.position
        player = self.world.player
        return math.atan2(player.hit_y - y, player.x - x)

    def fire(
        self,
        angles: float | np.ndarray,
        speeds: float | np.ndarray,
        style: BulletStyle,
        **motion: object,
    ) -> int:
        """Spawn bullets heading ``angles`` (radians, 0 = +x, counter-clockwise)."""
        if not self.anchor.alive:
            return 0
        x, y = self.position
        return self.pool.spawn(x, y, angles, speeds, style, **motion)  # type: ignore[arg-type]

    def ring(
        self, count: int, speed: float, style: BulletStyle, angle: float = 0.0, **motion: object
    ) -> int:
        """``count`` bullets evenly round a circle, the first heading ``angle``."""
        return self.fire(angle + np.arange(count) * (TAU / count), speed, style, **motion)

    def fan(
        self,
        count: int,
        speed: float,
        style: BulletStyle,
        angle: float,
        spread: float,
        **motion: object,
    ) -> int:
        """``count`` bullets spread evenly over an arc of ``spread`` radians centred on
        ``angle``."""
        offsets = np.linspace(-spread / 2.0, spread / 2.0, count) if count > 1 else np.zeros(1)
        return self.fire(angle + offsets, speed, style, **motion)

    def aimed(
        self,
        count: int,
        speed: float,
        style: BulletStyle,
        spread: float = 0.0,
        *,
        rows: int = 1,
        row_speed: float = 0.0,
        **motion: object,
    ) -> int:
        """A fan centred on the player; ``rows`` copies of it at ``speed + i * row_speed`` fly
        as stacked chevrons."""
        offsets = np.linspace(-spread / 2.0, spread / 2.0, count) if count > 1 else np.zeros(1)
        angles = np.tile(self.angle_to_player() + offsets, rows)
        speeds = np.repeat(speed + np.arange(rows) * row_speed, offsets.size)
        return self.fire(angles, speeds, style, **motion)

    def line(
        self,
        count: int,
        speed: float,
        max_speed: float,
        style: BulletStyle,
        angle: float,
        **motion: object,
    ) -> int:
        """``count`` bullets on one heading with speeds from ``speed`` to ``max_speed``: they
        string out into a line as they fly."""
        return self.fire(angle, np.linspace(speed, max_speed, count), style, **motion)

    def start(self, pattern: Pattern) -> Task:
        """Run another pattern from the same anchor (a child emitter, same owner)."""
        return self.world.fire(self.anchor, pattern, pool=self.pool, owner=self.owner)
