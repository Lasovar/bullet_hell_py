"""The player ship: movement, focus mode, shooting, lives and respawn invulnerability."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action, InputState
from bullethell.gameplay.styles import PLAYER_SHOT

if TYPE_CHECKING:
    from bullethell.gameplay.playfield import Playfield
    from bullethell.gameplay.world import World

UP = math.pi / 2.0
#: Volleys: x offsets from the ship and headings. Wide spread normally, a tight stream focused.
SPREAD_X = np.array([-0.9, 0.9, -1.5, 1.5], dtype=np.float32)
SPREAD_ANGLE = np.array([UP, UP, UP + 0.12, UP - 0.12], dtype=np.float32)
FOCUS_X = np.array([-0.75, -0.25, 0.25, 0.75], dtype=np.float32)
FOCUS_ANGLE = np.full(4, UP, dtype=np.float32)


class Player:
    SPEED, FOCUS_SPEED = 30.0, 12.0  # world units per second
    BANK = 0.55  # roll at full sideways speed
    BODY = 1.6  # keeps the visible ship inside the field
    HITBOX = 0.22  # the only part that can be hit (classic: much smaller than the ship)
    GRAZE = 1.6  # bullets passing this close score a graze
    SHOT_SPEED = 75.0
    FIRE_EVERY = 4  # ticks between volleys
    LIVES = 3
    INVULNERABLE = 150  # ticks after a hit
    SCALE = 0.3  # world units per voxel

    def __init__(self, field: Playfield) -> None:
        self.field = field
        self.spawn_point = (0.0, -field.half_height * 0.72)
        self.x, self.y = self.spawn_point
        self.roll = 0.0
        self.prev = (self.x, self.y, self.roll)
        self.lives = self.LIVES  # ships left, including this one; 0 = game over
        self.invulnerable = 0  # ticks left
        self.focused = False
        self.firing = False
        self.autofire = False  # benchmark runs
        self.immortal = False  # benchmark runs: never hit
        self._cooldown = 0

    @property
    def alive(self) -> bool:
        return self.lives > 0

    def update(self, input: InputState, world: World) -> None:  # noqa: A002
        self.prev = (self.x, self.y, self.roll)
        if not self.alive:
            return
        if self.invulnerable:
            self.invulnerable -= 1
        dx, dy = input.movement()
        self.focused = input.is_held(Action.FOCUS)
        speed = (self.FOCUS_SPEED if self.focused else self.SPEED) * TICK_DT
        bx = self.field.half_width - self.BODY
        by = self.field.half_height - self.BODY
        self.x = min(max(self.x + dx * speed, -bx), bx)
        self.y = min(max(self.y + dy * speed, -by), by)
        self.roll += (dx * self.BANK - self.roll) * 0.2  # ease into and out of the bank

        self.firing = self.autofire or input.is_held(Action.SHOOT)
        if self._cooldown:
            self._cooldown -= 1
        if self.firing and not self._cooldown:
            xs, angles = (FOCUS_X, FOCUS_ANGLE) if self.focused else (SPREAD_X, SPREAD_ANGLE)
            world.shots.spawn(self.x + xs, self.y + 1.8, angles, self.SHOT_SPEED, PLAYER_SHOT)
            self._cooldown = self.FIRE_EVERY

    def hit(self) -> bool:
        """A bullet or enemy touched the hitbox: lose a ship (unless protected)."""
        if self.invulnerable or self.immortal or not self.alive:
            return False
        self.lives -= 1
        if self.alive:
            self.x, self.y = self.spawn_point
            self.roll = 0.0
            self.prev = (self.x, self.y, self.roll)
            self.invulnerable = self.INVULNERABLE
        return True

    def visible(self, tick: int) -> bool:
        """Blinks while invulnerable."""
        return self.alive and (not self.invulnerable or (tick // 4) % 2 == 0)

    def pose(self, alpha: float) -> tuple[float, float, float]:
        px, py, proll = self.prev
        return (
            px + (self.x - px) * alpha,
            py + (self.y - py) * alpha,
            proll + (self.roll - proll) * alpha,
        )
