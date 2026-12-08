"""Sandbox: the voxel models on the fixed-step clock, standing in for the game scene until M3.

* a field of orb bullets orbiting the centre (``--count``, default 5000): one stream, one draw
* the player ship: moved by input, banks into turns, engine glow as a point light
* a formation of drones weaving at the top; one flashes white every 1.5 s (hit feedback)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action, InputState
from bullethell.core.interp import InterpolatedColumns
from bullethell.render.camera import Camera
from bullethell.render.instance import (
    FLASH,
    PITCH,
    ROLL,
    SCALE,
    YAW,
    B,
    R,
    X,
    Y,
    Z,
    new_instances,
)
from bullethell.render.renderer import BackgroundParams, Lighting, Renderer
from bullethell.scenes.pause import PauseScene
from bullethell.scenes.scene import Scene

if TYPE_CHECKING:
    from bullethell.game import Services

F32 = np.float32
VOXEL = 0.3  # world units per voxel for ships


def hsv_to_rgb(h: np.ndarray, s: float, v: float) -> np.ndarray:
    """Vectorized HSV → RGB for hue arrays in [0, 1). Returns (N, 3) float32."""
    k = (np.array([5.0, 3.0, 1.0], dtype=F32) + h[:, None] * 6.0) % 6.0
    return (v - v * s * np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)).astype(F32)


class OrbField:
    """Struct-of-arrays orbits for N bullet orbs, evaluated per tick at gameplay time ``t`` and
    interpolated into the instance array per frame. In-place ufuncs only."""

    RINGS = 24

    def __init__(self, count: int, seed: int = 1234) -> None:
        rng = np.random.default_rng(seed)
        ring = rng.integers(0, self.RINGS, count)
        self.count = count
        self.radius = (3.0 + ring * 0.9 + rng.normal(0.0, 0.2, count)).astype(F32)
        self.phase = rng.uniform(0.0, 2.0 * math.pi, count).astype(F32)
        direction = np.where(ring % 2 == 0, 1.0, -1.0)
        self.omega = (direction * 2.5 / np.sqrt(self.radius)).astype(F32)  # Kepler-ish
        self.z0 = rng.normal(0.0, 0.4, count).astype(F32)
        self.bob = rng.uniform(0.2, 0.8, count).astype(F32)
        self.bob_rate = rng.uniform(0.5, 2.0, count).astype(F32)
        self.spin_rate = rng.uniform(-3.0, 3.0, count).astype(F32)

        self.instances = new_instances(count)
        self.instances[:, SCALE] = rng.uniform(0.16, 0.24, count)
        color = hsv_to_rgb((ring / self.RINGS * 0.8 + 0.55) % 1.0, 0.95, 1.0)
        hot = rng.random(count) < 0.04  # a few extra-bright ones to exercise the HDR target
        color[hot] *= 2.5
        self.instances[:, R : B + 1] = color

        self.state = InterpolatedColumns(self.instances, (X, Y, Z, YAW, PITCH))
        self._x, self._y, self._z, self._yaw, self._pitch = self.state.curr
        self._theta = np.empty(count, dtype=F32)
        self._tmp = np.empty(count, dtype=F32)

    def tick(self, t: float) -> None:
        self.state.begin_tick()
        theta, tmp = self._theta, self._tmp
        np.multiply(self.omega, t, out=theta)
        theta += self.phase
        np.cos(theta, out=tmp)
        np.multiply(tmp, self.radius, out=self._x)
        np.sin(theta, out=tmp)
        np.multiply(tmp, self.radius, out=self._y)
        np.multiply(self.bob_rate, t, out=tmp)
        tmp += self.phase
        np.sin(tmp, out=tmp)
        tmp *= self.bob
        np.add(tmp, self.z0, out=self._z)
        np.multiply(self.spin_rate, t, out=self._yaw)
        np.multiply(self._yaw, 0.61, out=self._pitch)

    def reset(self, t: float) -> None:
        self.tick(t)
        self.state.settle()

    def write_instances(self, alpha: float) -> None:
        self.state.write(alpha)


class PlayerShip:
    """The player-controlled ship (M3 brings shooting, focus hitbox, lives)."""

    SPEED, FOCUS_SPEED = 32.0, 12.0  # world units per second
    BANK = 0.55  # radians of roll at full sideways speed
    BOUNDS = (48.0, 30.0)

    def __init__(self) -> None:
        self.instances = new_instances(1, VOXEL)
        self.state = InterpolatedColumns(self.instances, (X, Y, ROLL))
        self.state.curr[1, 0] = -22.0
        self.state.settle()

    @property
    def position(self) -> tuple[float, float]:
        return float(self.state.curr[0, 0]), float(self.state.curr[1, 0])

    def tick(self, input: InputState) -> None:  # noqa: A002
        self.state.begin_tick()
        x, y, roll = self.state.curr[:, 0]
        dx, dy = input.movement()
        speed = self.FOCUS_SPEED if input.is_held(Action.FOCUS) else self.SPEED
        bx, by = self.BOUNDS
        x = min(max(x + dx * speed * TICK_DT, -bx), bx)
        y = min(max(y + dy * speed * TICK_DT, -by), by)
        roll += (dx * self.BANK - roll) * 0.2  # ease into and out of the bank
        self.state.curr[:, 0] = x, y, roll

    def write_instances(self, alpha: float) -> None:
        self.state.write(alpha)


class DroneSquad:
    """A weaving formation of drones, vectorized over the squad like a pool would be."""

    FLASH_EVERY, FLASH_TICKS = 90, 8

    def __init__(self, count: int = 7) -> None:
        self.count = count
        self.slot = np.arange(count, dtype=F32)
        self.instances = new_instances(count, VOXEL)
        self.state = InterpolatedColumns(self.instances, (X, Y, YAW, ROLL))
        self._flash = self.instances[:, FLASH]

    def tick(self, tick: int) -> None:
        self.state.begin_tick()
        t, i = tick * TICK_DT, self.slot
        sway = t * 0.8 + i * 0.5
        x, y, yaw, roll = self.state.curr
        np.add((i - (self.count - 1) / 2) * 7.0, np.sin(sway) * 3.0, out=x)
        np.add(23.0, np.sin(t * 1.3 + i) * 1.5, out=y)
        np.add(math.pi, np.sin(t * 1.1 + i) * 0.25, out=yaw)  # facing down the screen
        np.multiply(np.cos(sway), -0.4, out=roll)  # bank with the sideways motion
        self._flash[:] = 0.0
        phase = tick % self.FLASH_EVERY
        if phase < self.FLASH_TICKS:
            self._flash[(tick // self.FLASH_EVERY) % self.count] = 1.0 - phase / self.FLASH_TICKS

    def write_instances(self, alpha: float) -> None:
        self.state.write(alpha)


class SandboxScene(Scene):
    def __init__(self, services: Services) -> None:
        super().__init__(services)
        renderer, meshes = services.renderer, services.meshes
        self.orb_mesh = meshes.get("orb")
        self.player_mesh = meshes.get("player")
        self.drone_mesh = meshes.get("grunt")

        self.orbs = OrbField(services.settings.sandbox_count, seed=services.settings.seed)
        self.orbs.reset(0.0)
        self.player = PlayerShip()
        self.drones = DroneSquad()
        self.drones.tick(0)
        self.drones.state.settle()
        self.orb_stream = renderer.create_instance_stream(self.orbs.instances)
        self.player_stream = renderer.create_instance_stream(self.player.instances)
        self.drone_stream = renderer.create_instance_stream(self.drones.instances)

        self.camera = Camera()
        # Deep saturated indigo; M4 replaces the flat clear with the starfield/nebula.
        self.background = BackgroundParams()
        self.lighting = Lighting(point_count=3)
        lights = self.lighting.point_lights
        lights[0, 3:] = (9.0, 1.0, 0.45, 0.12, 2.5)  # player engine: radius, orange, intensity
        lights[1, 3:] = (14.0, 0.2, 0.8, 1.0, 1.5)  # cyan light wandering through the orbs
        lights[2, 3:] = (12.0, 1.0, 0.85, 0.25, 1.2)  # warm light over the drones
        self.ticks = 0  # scene-local: stops while paused

    def update(self, input: InputState) -> None:  # noqa: A002
        if input.pressed(Action.PAUSE):
            self.services.scenes.push(PauseScene(self.services))
            return
        self.ticks += 1
        self.orbs.tick(self.ticks * TICK_DT)
        self.player.tick(input)
        self.drones.tick(self.ticks)

    def render(self, renderer: Renderer, alpha: float) -> None:
        if self.services.scenes.top is not self:
            alpha = 1.0  # paused: hold the last tick instead of re-interpolating
        self.orbs.write_instances(alpha)
        self.player.write_instances(alpha)
        self.drones.write_instances(alpha)

        t = (self.ticks + alpha) * TICK_DT
        lights, ship = self.lighting.point_lights, self.player.instances[0]
        lights[0, :3] = ship[X], ship[Y] - 3.0, 1.5
        lights[1, :3] = math.cos(t * 0.4) * 12.0, math.sin(t * 0.4) * 12.0, 3.0
        lights[2, :3] = 0.0, 21.0, 4.0
        lights[0, 7] = 2.5 + 0.8 * math.sin(t * 23.0)  # engine flicker

        renderer.set_camera(self.camera)
        renderer.set_lighting(self.lighting)
        self.background.time = t
        self.background.scroll = t * 8.0  # cruising
        renderer.draw_background(self.background)
        renderer.draw_instances(self.orb_mesh, self.orb_stream, self.orbs.count)
        renderer.draw_instances(self.drone_mesh, self.drone_stream, self.drones.count)
        renderer.draw_instances(self.player_mesh, self.player_stream, 1)

    def debug_counts(self) -> dict[str, int]:
        return {"orbs": self.orbs.count, "drones": self.drones.count, "tick": self.ticks}
