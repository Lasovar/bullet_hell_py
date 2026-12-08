"""``Enemy``: the base of every enemy (ordinary objects: there are dozens, not thousands)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import numpy as np

if TYPE_CHECKING:
    from bullethell.gameplay.world import World


def turn_towards(current: float, target: float) -> float:
    """``target`` moved by whole turns to within half a turn of ``current`` (keeps angles
    continuous, so interpolation never spins the long way round)."""
    return current + (target - current + math.pi) % (2.0 * math.pi) - math.pi


class Enemy(ABC):
    """Hit points, a circular hitbox on the gameplay plane, a mesh, and movement per tick.

    ``step`` (called by the world once per tick) keeps last tick's pose for interpolation, ages
    the enemy and fades its hit flash, then calls the subclass's ``update``, which moves it and
    starts patterns (``world.fire``). Bullets an enemy fires live in the world's pools; its
    running scripts are cancelled when it is destroyed or leaves.
    """

    mesh: ClassVar[str]
    max_hp: ClassVar[float]
    radius: ClassVar[float]  # hitbox, world units (independent of the mesh)
    points: ClassVar[int]
    #: Items dropped when destroyed: (power, big power, score items); see ``World._drop``.
    drops: ClassVar[tuple[int, int, int]] = (1, 0, 0)
    scale: ClassVar[float] = 0.3  # world units per voxel
    FLASH_TICKS: ClassVar[int] = 6

    def __init__(self, x: float, y: float, yaw: float = math.pi) -> None:
        self.x = self.prev_x = x
        self.y = self.prev_y = y
        self.yaw = self.prev_yaw = yaw  # radians; pi = nose down the screen
        self.roll = self.prev_roll = 0.0
        self.hp = float(self.max_hp)
        self.age = 0  # ticks since spawning
        self.flash = 0  # hit-flash ticks left
        self.alive = True  # False once destroyed or gone
        self.escaped = False  # left the field without being destroyed (no score)

    def settle(self) -> None:
        """Make the current pose the previous one too (spawn/teleport: nothing to blend)."""
        self.prev_x, self.prev_y, self.prev_yaw, self.prev_roll = (
            self.x,
            self.y,
            self.yaw,
            self.roll,
        )

    def step(self, world: World) -> None:
        self.settle()
        self.age += 1
        if self.flash:
            self.flash -= 1
        self.update(world)

    @abstractmethod
    def update(self, world: World) -> None:
        """Move one tick and start patterns; set ``escaped`` when done and off the field."""

    def hit(self, damage: float) -> bool:
        """Take ``damage``; True if that destroyed the enemy."""
        self.hp -= damage
        self.flash = self.FLASH_TICKS
        return self.hp <= 0.0

    def write_instance(self, row: np.ndarray, alpha: float) -> None:
        """Fill one instance row with the pose interpolated between the last two ticks."""
        b = 1.0 - alpha
        row[:8] = (
            self.prev_x * b + self.x * alpha,
            self.prev_y * b + self.y * alpha,
            0.0,
            self.scale,
            self.prev_yaw * b + self.yaw * alpha,
            0.0,
            self.prev_roll * b + self.roll * alpha,
            self.flash / self.FLASH_TICKS,
        )
