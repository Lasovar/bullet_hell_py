"""The player ship: movement (with momentum), focus mode, shooting, lives and respawn
invulnerability."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action, InputState
from bullethell.gameplay.pools import BulletPool
from bullethell.gameplay.power import HOMING_SHOT, HOMING_SPEED, HOMING_TURN, VOLLEYS
from bullethell.gameplay.styles import PLAYER_SHOT

if TYPE_CHECKING:
    from bullethell.gameplay.playfield import Playfield
    from bullethell.gameplay.world import World


Speed = float | np.ndarray


def steer(
    vx: Speed, vy: Speed, gx: Speed, gy: Speed, up: float, down: float
) -> tuple[Speed, Speed]:
    """The velocity one tick on: ``(vx, vy)`` moved towards the goal velocity ``(gx, gy)``.

    Along the goal's direction it gains at most ``up`` speed in the tick (or loses up to
    ``down`` while still moving the other way, or faster than the goal); the motion across it
    dies away by up to ``down``. So speeding up takes the acceleration time, and stopping,
    braking to turn back and the sideways drift of a turn take the deceleration time.

    Works on floats and on NumPy arrays alike (the playtest bot steps all its inputs at once);
    an infinite ``up``/``down`` reaches the goal at once."""
    s = np.hypot(gx, gy)
    inv = 1.0 / np.maximum(s, 1e-9)
    ux, uy = gx * inv, gy * inv  # direction of the goal (0, 0 when there is none)
    along = vx * ux + vy * uy
    ax, ay = vx - along * ux, vy - along * uy  # the motion across it
    across = np.hypot(ax, ay)
    keep = np.maximum(across - down, 0.0) / np.maximum(across, 1e-9)
    along = np.where(
        along < 0.0,
        np.minimum(along + down, 0.0),
        np.where(along < s, np.minimum(along + up, s), np.maximum(along - down, s)),
    )
    return along * ux + ax * keep, along * uy + ay * keep


class Player:
    SPEED, FOCUS_SPEED = 59.0, 20.0  # world units per second
    #: Momentum: seconds from standing still to full speed, and from full speed to a stop
    #: (0 = instant). Focused speed, being lower, is reached and lost sooner.
    ACCEL_TIME, DECEL_TIME = 0.15, 0.10
    #: Pose that shows where the ship is going: bank (roll) and nose lean (yaw) for sideways,
    #: nose down flying forward / up flying back (pitch). Eased so it reads as momentum.
    BANK, LEAN, PITCH = 0.6, 0.16, 0.3
    EASE = 0.22  # fraction of the way to the target pose per tick
    BODY = 1.8  # keeps the visible ship inside the field
    HITBOX = 0.5  # shown by the glowing core drawn on the ship
    HITBOX_Y = -1.1  # the hitbox sits towards the back of the ship
    GRAZE = 2.0  # bullets passing this close to the hitbox score a graze
    SHOT_SPEED = 168.0
    FIRE_EVERY = 4  # ticks between volleys
    LIVES = 3
    MAX_LIVES = 8  # extra ships earned by score stop here
    INVULNERABLE = 150  # ticks after a hit
    SCALE = 0.3  # world units per voxel
    GLIDE = 6.0  # warp: distance over which the glide home slows down

    def __init__(self, field: Playfield) -> None:
        self.field = field
        self.spawn_point = (0.0, -field.half_height * 0.7)
        self.x, self.y = self.spawn_point
        self.vx = self.vy = 0.0  # world units per second
        self.roll = self.pitch = self.lean = 0.0
        self.thrust = 0.5  # 0 braking (flying back), 0.5 cruising, 1 full ahead: engine flames
        self.prev = self._state()
        self.lives = self.LIVES  # ships left, including this one; 0 = game over
        self.invulnerable = 0  # ticks left
        self.focused = False
        self.firing = False
        self.autofire = False  # benchmark runs
        self.immortal = False  # benchmark runs: never hit
        self._cooldown = 0

    def _state(self) -> tuple[float, ...]:
        return (self.x, self.y, self.roll, self.pitch, self.lean, self.thrust)

    @property
    def hit_y(self) -> float:
        """Centre of the hitbox (and graze ring): behind the ship's centre."""
        return self.y + self.HITBOX_Y

    @property
    def alive(self) -> bool:
        return self.lives > 0

    def update(self, input: InputState, world: World) -> None:  # noqa: A002
        self.prev = self._state()
        if not self.alive:
            return
        if self.invulnerable:
            self.invulnerable -= 1
        warping = world.warp.active
        if warping:  # hands off: glide back to the spawn point, engines at full
            dx, dy = self._glide_home()
            self.focused = False
            top = self.SPEED
            self.vx, self.vy = dx * top, dy * top  # no momentum: the glide is eased already
        else:
            dx, dy = input.movement()
            self.focused = input.is_held(Action.FOCUS)
            top = self.FOCUS_SPEED if self.focused else self.SPEED
            up, down = self.rates()
            vx, vy = steer(self.vx, self.vy, dx * top, dy * top, up, down)
            self.vx, self.vy = float(vx), float(vy)
        bx = self.field.half_width - self.BODY
        by = self.field.half_height - self.BODY
        x, y = self.x + self.vx * TICK_DT, self.y + self.vy * TICK_DT
        self.x, self.y = min(max(x, -bx), bx), min(max(y, -by), by)
        if self.x != x:
            self.vx = 0.0  # stopped by the edge: pulls away without first braking
        if self.y != y:
            self.vy = 0.0
        # The pose follows the motion (fraction of the top speed), eased so it reads as weight.
        mx = min(max(self.vx / top, -1.0), 1.0)
        my = min(max(self.vy / top, -1.0), 1.0)
        ease = self.EASE
        self.roll += (mx * self.BANK - self.roll) * ease
        self.lean += (-mx * self.LEAN - self.lean) * ease  # nose turns into the sideways motion
        self.pitch += (-my * self.PITCH - self.pitch) * ease
        self.thrust += ((1.0 if warping else 0.5 + 0.5 * my) - self.thrust) * ease

        self.firing = not warping and (self.autofire or input.is_held(Action.SHOOT))
        if self._cooldown:
            self._cooldown -= 1
        if self.firing and not self._cooldown:
            self._fire(world)
            self._cooldown = self.FIRE_EVERY
            world.events.fired = True

    def rates(self) -> tuple[float, float]:
        """Most speed (units/s) gained and lost in one tick: ``SPEED`` over ``ACCEL_TIME`` and
        ``DECEL_TIME`` (infinite for a time of 0)."""
        up = self.SPEED * TICK_DT / self.ACCEL_TIME if self.ACCEL_TIME > 0 else math.inf
        down = self.SPEED * TICK_DT / self.DECEL_TIME if self.DECEL_TIME > 0 else math.inf
        return up, down

    def _fire(self, world: World) -> None:
        """One volley at the current shot level (``power.VOLLEYS``): straight shots, a tight
        stream when focused, plus the level's homing shots."""
        volley = VOLLEYS[world.power_level]
        if self.focused:
            xs, angles = volley.focus_x, volley.focus_angle
        else:
            xs, angles = volley.x, volley.angle
        world.shots.spawn(self.x + xs, self.y + 1.8, angles, self.SHOT_SPEED, PLAYER_SHOT)
        if volley.homing_x.size:
            world.shots.spawn(
                self.x + volley.homing_x,
                self.y + 0.6,
                volley.homing_angle,
                HOMING_SPEED,
                HOMING_SHOT,
                kind=BulletPool.KIND_HOMING,
                turn=HOMING_TURN,
                side=volley.homing_x,  # each prefers enemies on the side it starts on
            )

    def _glide_home(self) -> tuple[float, float]:
        """Steering towards the spawn point: full speed when far, easing in over the last
        ``GLIDE`` units."""
        gx = (self.spawn_point[0] - self.x) / self.GLIDE
        gy = (self.spawn_point[1] - self.y) / self.GLIDE
        n = math.hypot(gx, gy)
        return (gx / n, gy / n) if n > 1.0 else (gx, gy)

    def hit(self) -> bool:
        """A bullet or enemy touched the hitbox: lose a ship (unless protected)."""
        if self.invulnerable or self.immortal or not self.alive:
            return False
        self.lives -= 1
        if self.alive:
            self.x, self.y = self.spawn_point
            self.vx = self.vy = 0.0
            self.roll = self.pitch = self.lean = 0.0
            self.thrust = 0.5
            self.prev = self._state()
            self.invulnerable = self.INVULNERABLE
        return True

    def extend(self) -> bool:
        """An extra ship, earned by score; not once the last one is lost, nor past
        ``MAX_LIVES``."""
        if not self.alive or self.lives >= self.MAX_LIVES:
            return False
        self.lives += 1
        return True

    def visible(self, tick: int) -> bool:
        """Blinks while invulnerable."""
        return self.alive and (not self.invulnerable or (tick // 4) % 2 == 0)

    def pose(self, alpha: float) -> tuple[float, ...]:
        """(x, y, roll, pitch, lean, thrust) interpolated between the last two ticks."""
        return tuple(p + (c - p) * alpha for p, c in zip(self.prev, self._state(), strict=True))
