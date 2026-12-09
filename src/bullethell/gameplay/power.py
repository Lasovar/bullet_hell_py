"""The player's shot power (PLAN §6, Touhou 6 / Chicken Invaders style).

The main shot starts as two thin streams. Destroyed enemies drop power items; collecting them
raises ``World.power`` through the shot levels below: more streams, then homing shots (teal).
Homing shots fan out to the sides and go for enemies the straight shots cannot reach (outside
their column, ``HOMING_LANE``), falling back on the enemy in front; they hit for less, so a
cornered player still deals damage while the most comes from sitting right under an enemy.
Losing a ship costs power.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bullethell.gameplay.pools import BulletStyle
from bullethell.gameplay.styles import SHOT_Z

UP = math.pi / 2.0
MAX_POWER = 80.0
#: Power needed for each shot level (level 0 is the start).
THRESHOLDS = (0.0, 8.0, 24.0, 48.0, 80.0)
SMALL_POWER, BIG_POWER = 1.0, 8.0  # what the two power items give
DEATH_LOSS = 16.0  # power lost with a ship
OVERFLOW_POINTS = 50  # score per power point collected while already at full power

#: Homing shots: slower than the straight ones, turning at most ``HOMING_TURN`` rad/s; teal and
#: as dim as the straight shots, so they never compete with enemy bullets.
HOMING_SPEED = 119.0
HOMING_TURN = 9.0
HOMING_LANE = 6.0  # half width of the straight shots' column: enemies in it are homed on last
HOMING_SHOT = BulletStyle(
    "shot", radius=0.5, scale=0.12, color=(0.08, 0.4, 0.42), emission=0.0, z=SHOT_Z, damage=0.8
)


def level_of(power: float) -> int:
    """The shot level (0..4) for a power value."""
    return sum(1 for t in THRESHOLDS[1:] if power >= t)


def _f32(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


@dataclass(slots=True, frozen=True)
class Volley:
    """One volley at a shot level: x offsets from the ship and headings, for the straight shots
    (spread and focused) and the homing ones (the same in both modes)."""

    x: np.ndarray
    angle: np.ndarray
    focus_x: np.ndarray
    focus_angle: np.ndarray
    homing_x: np.ndarray
    homing_angle: np.ndarray


_NONE = _f32()
# Launched out to the sides (up and outwards), where the enemies they prefer are.
_TWO_HOMING = (_f32(-1.3, 1.3), _f32(UP + 1.0, UP - 1.0))
_FOUR_HOMING = (_f32(-1.3, 1.3, -1.9, 1.9), _f32(UP + 0.8, UP - 0.8, UP + 1.4, UP - 1.4))

VOLLEYS: tuple[Volley, ...] = (
    Volley(_f32(-0.45, 0.45), _f32(UP, UP), _f32(-0.3, 0.3), _f32(UP, UP), _NONE, _NONE),
    Volley(_f32(-0.45, 0.45), _f32(UP, UP), _f32(-0.3, 0.3), _f32(UP, UP), *_TWO_HOMING),
    Volley(
        _f32(-0.9, 0.9, -1.5, 1.5),
        _f32(UP, UP, UP + 0.12, UP - 0.12),
        _f32(-0.75, -0.25, 0.25, 0.75),
        _f32(UP, UP, UP, UP),
        *_TWO_HOMING,
    ),
    Volley(
        _f32(-0.9, 0.9, -1.5, 1.5),
        _f32(UP, UP, UP + 0.12, UP - 0.12),
        _f32(-0.75, -0.25, 0.25, 0.75),
        _f32(UP, UP, UP, UP),
        *_FOUR_HOMING,
    ),
    Volley(
        _f32(-0.45, 0.45, -1.1, 1.1, -1.7, 1.7),
        _f32(UP, UP, UP + 0.08, UP - 0.08, UP + 0.16, UP - 0.16),
        _f32(-1.0, -0.6, -0.2, 0.2, 0.6, 1.0),
        _f32(UP, UP, UP, UP, UP, UP),
        *_FOUR_HOMING,
    ),
)
