from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from bullethell.gameplay.enemies.enemy import Enemy

if TYPE_CHECKING:
    from bullethell.gameplay.playfield import Playfield
    from bullethell.gameplay.world import World

FAR = 1.0e6  # stand-in position for enemies that cannot be hit yet


class EnemyGroup:
    """The live enemies, and their hitboxes as arrays for vectorized collision.

    Enemies outside the playfield (entering or leaving) cannot be hit: their array position is
    parked far away, so no special case reaches the collision code.
    """

    def __init__(self, capacity: int = 128) -> None:
        self.members: list[Enemy] = []
        self.capacity = capacity
        self.x = np.full(capacity, FAR, dtype=np.float32)
        self.y = np.full(capacity, FAR, dtype=np.float32)
        self.radius = np.zeros(capacity, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.members)

    def __iter__(self) -> Iterator[Enemy]:
        return iter(self.members)

    def add(self, enemy: Enemy) -> Enemy:
        if len(self.members) >= self.capacity:
            raise RuntimeError(f"more than {self.capacity} enemies at once")
        self.members.append(enemy)
        return enemy

    def update(self, world: World) -> None:
        for enemy in self.members:  # per enemy (dozens)
            enemy.step(world)

    def sync_hitboxes(self, field: Playfield) -> int:
        """Copy positions and radii into the arrays; returns the member count."""
        n = len(self.members)
        if n:
            hw, hh = field.half_width, field.half_height
            inside = [abs(e.x) <= hw and abs(e.y) <= hh for e in self.members]
            self.x[:n] = [e.x if ok else FAR for e, ok in zip(self.members, inside, strict=True)]
            self.y[:n] = [e.y if ok else FAR for e, ok in zip(self.members, inside, strict=True)]
            self.radius[:n] = [e.radius for e in self.members]
        return n

    def remove_gone(self) -> list[Enemy]:
        """Drop destroyed and escaped enemies; returns them."""
        gone = [e for e in self.members if not e.alive or e.escaped]
        if gone:
            self.members = [e for e in self.members if e.alive and not e.escaped]
            for enemy in gone:
                enemy.alive = False
        return gone
