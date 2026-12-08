"""``Turns``: a firing rota that a group of enemies shares."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bullethell.gameplay.emitters import Anchor


class Turns:
    """Enemies sharing a ``Turns`` take turns to fire: each turn is one pattern, at most
    ``at_once`` enemies fire together, they go in the order they asked, and a turn starts no
    sooner than ``gap`` ticks after the last one ended.

    One gunner's attack is readable on its own, but two firing at once easily leave no way out
    (M8 playtest), so groups take turns. An enemy destroyed or gone gives up its place. Per
    pattern and per enemy: a cold path.
    """

    def __init__(self, at_once: int = 1, gap: int = 0) -> None:
        self.at_once = at_once
        self.gap = gap
        self.firing: list[Anchor] = []
        self.waiting: list[Anchor] = []
        self.free_at = 0  # world tick the next turn may start

    def take(self, enemy: Anchor, tick: int) -> bool:
        """Queue ``enemy`` (unless it already is); True if its turn starts now."""
        self.firing = [e for e in self.firing if e.alive]
        self.waiting = [e for e in self.waiting if e.alive]
        if enemy not in self.waiting:
            self.waiting.append(enemy)
        if tick < self.free_at or len(self.firing) >= self.at_once or self.waiting[0] is not enemy:
            return False
        self.waiting.pop(0)
        self.firing.append(enemy)
        return True

    def done(self, enemy: Anchor, tick: int) -> None:
        """``enemy``'s turn is over (its pattern finished, or it was stopped)."""
        if enemy in self.firing:
            self.firing.remove(enemy)
            self.free_at = tick + self.gap
