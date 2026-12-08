"""``Pattern``: the base of every bullet pattern."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bullethell.gameplay.emitters import Emitter, Script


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
