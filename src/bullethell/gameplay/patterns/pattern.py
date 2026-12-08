"""``Pattern``: the base of every bullet pattern."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from bullethell.core.clock import TICK_DT

if TYPE_CHECKING:
    from bullethell.gameplay.emitters import Emitter, Script


def straighten(bend: int, speed: float, accel: float = 0.0) -> dict[str, float | int]:
    """Spawn arguments (a scheduled change) that stop a curving bullet turning ``bend`` ticks
    after it was fired, keeping its speed and acceleration, so it flies straight off the screen
    instead of circling on it. ``bend`` 0: it keeps turning."""
    if bend <= 0:
        return {}
    return {
        "change_at": bend,
        "new_speed": max(speed + accel * bend * TICK_DT, 0.0),
        "new_accel": accel,
    }


class Pattern(ABC):
    """A firing behaviour. ``run`` is a generator (a coroutine the ``Scheduler`` resumes once per
    tick) that fires volleys through an ``Emitter`` and yields ``wait``/``until`` between them.

    Patterns are small parameter objects (dataclasses) that any number of enemies can share: the
    state of one run lives in the generator. Motion comes from per-bullet parameters (speed,
    accel, ang_vel, scheduled change), never from per-bullet Python code.
    """

    __slots__ = ()

    @abstractmethod
    def run(self, e: Emitter) -> Script:
        """Fire the pattern from ``e``; finishing the generator ends the pattern."""
