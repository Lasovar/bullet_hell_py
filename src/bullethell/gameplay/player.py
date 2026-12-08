"""The player ship: movement, focus mode, shooting, lives and respawn invulnerability."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action, InputState
from bullethell.gameplay.pools import BulletPool
from bullethell.gameplay.power import HOMING_SHOT, HOMING_SPEED, HOMING_TURN, VOLLEYS
from bullethell.gameplay.styles import PLAYER_SHOT

if TYPE_CHECKING:
    from bullethell.gameplay.playfield import Playfield
    from bullethell.gameplay.world import World


class Player:
    SPEED, FOCUS_SPEED = 42.0, 17.0  # world units per second
    #: Pose that shows where the ship is going: bank (roll) and nose lean (yaw) for sideways,
    #: nose down flying forward / up flying back (pitch). Eased so it reads as momentum.
    BANK, LEAN, PITCH = 0.6, 0.16, 0.3
    EASE = 0.22  # fraction of the way to the target pose per tick
    BODY = 1.8  # keeps the visible ship inside the field
    HITBOX = 0.5  # shown by the glowing core drawn on the ship
    HITBOX_Y = -1.1  # the hitbox sits towards the back of the ship
    GRAZE = 2.0  # bullets passing this close to the hitbox score a graze
    SHOT_SPEED = 120.0
    FIRE_EVERY = 4  # ticks between volleys
    LIVES = 3
    INVULNERABLE = 150  # ticks after a hit
    SCALE = 0.3  # world units per voxel
    GLIDE = 6.0  # warp: distance over which the glide home slows down

    def __init__(self, field: Playfield) -> None:
        self.field = field
        self.spawn_point = (0.0, -field.half_height * 0.7)
        self.x, self.y = self.spawn_point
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
        else:
            dx, dy = input.movement()
            self.focused = input.is_held(Action.FOCUS)
        speed = (self.FOCUS_SPEED if self.focused else self.SPEED) * TICK_DT
        bx = self.field.half_width - self.BODY
        by = self.field.half_height - self.BODY
        self.x = min(max(self.x + dx * speed, -bx), bx)
        self.y = min(max(self.y + dy * speed, -by), by)
        ease = self.EASE
        self.roll += (dx * self.BANK - self.roll) * ease
        self.lean += (-dx * self.LEAN - self.lean) * ease  # nose turns into the sideways motion
        self.pitch += (-dy * self.PITCH - self.pitch) * ease
        self.thrust += ((1.0 if warping else 0.5 + 0.5 * dy) - self.thrust) * ease

        self.firing = not warping and (self.autofire or input.is_held(Action.SHOOT))
        if self._cooldown:
            self._cooldown -= 1
        if self.firing and not self._cooldown:
            self._fire(world)
            self._cooldown = self.FIRE_EVERY
            world.events.fired = True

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
            self.roll = self.pitch = self.lean = 0.0
            self.thrust = 0.5
            self.prev = self._state()
            self.invulnerable = self.INVULNERABLE
        return True

    def visible(self, tick: int) -> bool:
        """Blinks while invulnerable."""
        return self.alive and (not self.invulnerable or (tick // 4) % 2 == 0)

    def pose(self, alpha: float) -> tuple[float, ...]:
        """(x, y, roll, pitch, lean, thrust) interpolated between the last two ticks."""
        return tuple(p + (c - p) * alpha for p, c in zip(self.prev, self._state(), strict=True))
