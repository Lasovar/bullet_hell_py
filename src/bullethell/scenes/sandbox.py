"""M1 sandbox: the M0 orbiting cubes on the fixed-step clock, plus a player-driven marker.

Stands in for the gameplay scene until M3. Shows the full loop working: input actions per tick,
deterministic fixed-step state, render interpolation, two instance streams, pause overlay.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action, InputState
from bullethell.core.interp import lerp_into
from bullethell.render.camera import Camera
from bullethell.render.mesh import unit_cube
from bullethell.render.renderer import INSTANCE_FLOATS, BackgroundParams, Renderer
from bullethell.scenes.pause import PauseScene
from bullethell.scenes.scene import Scene

if TYPE_CHECKING:
    from bullethell.game import Services

F32 = np.float32


def hsv_to_rgb(h: np.ndarray, s: float, v: float) -> np.ndarray:
    """Vectorized HSV → RGB for hue arrays in [0, 1). Returns (N, 3) float32."""
    k = (np.array([5.0, 3.0, 1.0], dtype=F32) + h[:, None] * 6.0) % 6.0
    return (v - v * s * np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)).astype(F32)


class OrbitField:
    """Struct-of-arrays orbit state for N cubes.

    ``tick(t)`` evaluates the state at gameplay time ``t`` into ``curr`` (``prev`` keeps the
    previous tick); ``write_instances(alpha)`` interpolates both into the ``(N, 8)`` instance
    array the renderer uploads. In-place ufuncs only: no Python loop over cubes, no allocation.

    State is stored as component rows ``(4, N)`` = x, y, z, spin. Each row is contiguous, so the
    interpolation is one long 1-D ufunc per component (about 9x faster than lerping ``(N, 3)``
    views, whose 3-element inner loops are dominated by per-row overhead).
    """

    RINGS = 24

    def __init__(self, count: int, seed: int = 1234) -> None:
        rng = np.random.default_rng(seed)
        ring = rng.integers(0, self.RINGS, count)
        self.count = count
        self.radius = (3.0 + ring * 1.3 + rng.normal(0.0, 0.25, count)).astype(F32)
        self.phase = rng.uniform(0.0, 2.0 * math.pi, count).astype(F32)
        direction = np.where(ring % 2 == 0, 1.0, -1.0)
        self.omega = (direction * 3.0 / np.sqrt(self.radius)).astype(F32)  # Kepler-ish
        self.z0 = rng.normal(0.0, 0.5, count).astype(F32)
        self.bob = rng.uniform(0.2, 1.0, count).astype(F32)
        self.bob_rate = rng.uniform(0.5, 2.0, count).astype(F32)
        self.spin_rate = rng.uniform(-3.0, 3.0, count).astype(F32)

        self.instances = np.zeros((count, INSTANCE_FLOATS), dtype=F32)
        self.instances[:, 3] = rng.uniform(0.35, 0.75, count)
        color = hsv_to_rgb((ring / self.RINGS * 0.8 + 0.55) % 1.0, 0.95, 1.0)
        emissive = rng.random(count) < 0.04  # a few hot cubes to exercise the HDR target
        color[emissive] *= 4.0
        self.instances[:, 4:7] = color

        # Simulation state rows (x, y, z, spin) at the last two ticks, plus scratch.
        self.prev = np.zeros((4, count), dtype=F32)
        self.curr = np.zeros((4, count), dtype=F32)
        self._scratch = np.empty(count, dtype=F32)
        self._theta = np.empty(count, dtype=F32)
        self._tmp = np.empty(count, dtype=F32)
        # Views made once (rule: per-frame work only reuses prebuilt objects).
        self._x, self._y, self._z, self._spin = self.curr
        columns = (0, 1, 2, 7)  # instance columns fed by state rows x, y, z, spin
        self._lerps = tuple(
            (self.instances[:, col], self.prev[row], self.curr[row])
            for row, col in enumerate(columns)
        )

    def tick(self, t: float) -> None:
        np.copyto(self.prev, self.curr)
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
        np.multiply(self.spin_rate, t, out=self._spin)

    def reset(self, t: float) -> None:
        """Jump to time ``t`` with no motion to interpolate."""
        self.tick(t)
        np.copyto(self.prev, self.curr)

    def write_instances(self, alpha: float) -> None:
        for out, prev, curr in self._lerps:  # 4 components, not N cubes
            lerp_into(out, prev, curr, alpha, self._scratch)


class PlayerMarker:
    """A single movable cube: exercises per-tick input and interpolation (M3 brings the ship)."""

    SPEED, FOCUS_SPEED = 32.0, 12.0  # world units per second
    BOUNDS = (48.0, 30.0)

    def __init__(self) -> None:
        self.pos = np.zeros(2, dtype=F32)
        self.prev = np.zeros(2, dtype=F32)
        self.spin = 0.0
        self.instances = np.zeros((1, INSTANCE_FLOATS), dtype=F32)
        self.instances[0, 2:7] = (1.2, 1.3, 0.3, 2.2, 4.0)  # z, scale, hot cyan (HDR)

    def tick(self, input: InputState) -> None:  # noqa: A002
        np.copyto(self.prev, self.pos)
        dx, dy = input.movement()
        speed = self.FOCUS_SPEED if input.is_held(Action.FOCUS) else self.SPEED
        bx, by = self.BOUNDS
        self.pos[0] = min(max(self.pos[0] + dx * speed * TICK_DT, -bx), bx)
        self.pos[1] = min(max(self.pos[1] + dy * speed * TICK_DT, -by), by)
        self.spin += 2.0 * TICK_DT

    def write_instances(self, alpha: float) -> None:
        row = self.instances[0]
        row[0:2] = self.prev + (self.pos - self.prev) * alpha
        row[7] = self.spin + 2.0 * TICK_DT * (alpha - 1.0)


class SandboxScene(Scene):
    def __init__(self, services: Services) -> None:
        super().__init__(services)
        renderer = services.renderer
        self.cube = renderer.create_mesh(*unit_cube())
        self.field = OrbitField(services.settings.sandbox_count, seed=services.settings.seed)
        self.field.reset(0.0)
        self.field_stream = renderer.create_instance_stream(self.field.instances)
        self.player = PlayerMarker()
        self.player_stream = renderer.create_instance_stream(self.player.instances)
        self.camera = Camera()
        # Deep saturated indigo; M4 replaces the flat clear with the starfield/nebula.
        self.background = BackgroundParams(clear_color=(0.004, 0.0015, 0.02))
        self.ticks = 0  # scene-local: stops while paused

    def update(self, input: InputState) -> None:  # noqa: A002
        if input.pressed(Action.PAUSE):
            self.services.scenes.push(PauseScene(self.services))
            return
        self.ticks += 1
        self.field.tick(self.ticks * TICK_DT)
        self.player.tick(input)

    def render(self, renderer: Renderer, alpha: float) -> None:
        if self.services.scenes.top is not self:
            alpha = 1.0  # paused: hold the last tick instead of re-interpolating
        self.field.write_instances(alpha)
        self.player.write_instances(alpha)
        renderer.set_camera(self.camera)
        renderer.draw_background(self.background)
        renderer.draw_instances(self.cube, self.field_stream, self.field.count)
        renderer.draw_instances(self.cube, self.player_stream, 1)

    def debug_counts(self) -> dict[str, int]:
        return {"cubes": self.field.count, "player": 1, "tick": self.ticks}
