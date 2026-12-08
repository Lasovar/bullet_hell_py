"""Draws a ``World``: its pools' instance streams, the enemies grouped by mesh, the player, the
focus-mode hitbox and the playfield frame. Rendering only: it never changes the world."""

from __future__ import annotations

import math

import numpy as np

from bullethell.assets.meshes import MeshLibrary
from bullethell.gameplay.pools import BulletPool
from bullethell.gameplay.styles import BULLET_Z
from bullethell.gameplay.world import World
from bullethell.render.camera import Camera
from bullethell.render.instance import (
    EMISSION,
    FLASH,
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
from bullethell.render.renderer import BackgroundParams, InstanceStream, Lighting, Renderer

ENEMY_ROWS = 64  # per enemy mesh
RAIL_VOXEL = 0.3


def frame_rails(half_width: float, half_height: float, size: float = RAIL_VOXEL) -> np.ndarray:
    """Instance rows for a voxel frame just outside the playfield edge."""
    w, h = half_width + size / 2.0, half_height + size / 2.0
    xs = np.arange(-w, w + size / 2.0, size)
    ys = np.arange(-h + size, h - size / 2.0, size)
    points = np.concatenate(
        [
            np.c_[xs, np.full_like(xs, -h)],
            np.c_[xs, np.full_like(xs, h)],
            np.c_[np.full_like(ys, -w), ys],
            np.c_[np.full_like(ys, w), ys],
        ]
    )
    rows = new_instances(len(points), size)
    rows[:, X], rows[:, Y], rows[:, Z] = points[:, 0], points[:, 1], -0.6
    rows[:, R : B + 1] = (0.25, 0.3, 0.9)
    rows[:, EMISSION] = 0.5
    return rows


class WorldView:
    def __init__(self, renderer: Renderer, meshes: MeshLibrary, world: World) -> None:
        self.renderer, self.meshes, self.world = renderer, meshes, world
        field = world.field
        self._streams: list[InstanceStream] = []
        self.bullet_stream = self._stream(world.bullets.instances)
        self.shot_stream = self._stream(world.shots.instances)
        self.enemy_rows: dict[str, tuple[np.ndarray, InstanceStream]] = {}
        self._enemy_counts: dict[str, int] = {}
        # Row 0: the ship; row 1: the hitbox dot shown in focus mode (level with enemy bullets,
        # so what you see overlapping is exactly what collides).
        self.player_rows = new_instances(2)
        self.player_rows[0, SCALE] = world.player.SCALE
        self.player_rows[1, SCALE] = 0.13
        self.player_rows[1, Z] = BULLET_Z
        self.player_rows[1, R : B + 1] = (1.0, 0.12, 0.2)
        self.player_rows[1, EMISSION] = 4.0
        self.player_stream = self._stream(self.player_rows)
        self.rails = frame_rails(field.half_width, field.half_height)
        self.rail_stream = self._stream(self.rails)

        self.camera = Camera()
        self._aspect = 0.0
        self.background = BackgroundParams(clear_color=(0.004, 0.0015, 0.02))
        self.lighting = Lighting(point_count=1)
        self.lighting.point_lights[0, 3:] = (9.0, 1.0, 0.45, 0.12, 2.5)  # player engine

    def _stream(self, array: np.ndarray) -> InstanceStream:
        stream = self.renderer.create_instance_stream(array)
        self._streams.append(stream)
        return stream

    def close(self) -> None:
        for stream in self._streams:
            self.renderer.release_instance_stream(stream)
        self._streams.clear()

    def fit_camera(self, aspect: float) -> None:
        if aspect != self._aspect:
            field = self.world.field
            self.camera.fit(field.half_width, field.half_height, aspect, margin=0.04)
            self._aspect = aspect

    def render(self, renderer: Renderer, alpha: float) -> None:
        world = self.world
        width, height = renderer.size
        self.fit_camera(width / max(height, 1))
        renderer.set_camera(self.camera)
        x, y, roll = world.player.pose(alpha)
        light = self.lighting.point_lights[0]  # set_lighting copies: update lights first
        light[:3] = x, y - 3.0, 1.5
        light[7] = 2.5 + 0.8 * math.sin((world.tick + alpha) / 60.0 * 23.0)  # engine flicker
        self.lighting.point_count = 1 if world.player.alive else 0
        renderer.set_lighting(self.lighting)
        renderer.draw_background(self.background)
        renderer.set_clip_rect(world.field.rect)
        renderer.draw_instances(
            self.meshes.get("cube"), self.rail_stream, len(self.rails), clip=False
        )

        self._draw_enemies(renderer, alpha)
        self._draw_player(renderer, x, y, roll, alpha)
        self._draw_pool(renderer, world.shots, self.shot_stream, alpha)
        self._draw_pool(renderer, world.bullets, self.bullet_stream, alpha)

    def _draw_pool(
        self, renderer: Renderer, pool: BulletPool, stream: InstanceStream, alpha: float
    ) -> None:
        if pool.write_instances(alpha):
            for m, name in enumerate(pool.meshes):  # per mesh type
                if pool.mesh_count[m]:
                    renderer.draw_instances(
                        self.meshes.get(name), stream, pool.mesh_count[m], first=pool.mesh_first[m]
                    )

    def _draw_enemies(self, renderer: Renderer, alpha: float) -> None:
        counts = self._enemy_counts
        for name in counts:
            counts[name] = 0
        for enemy in self.world.enemies:  # per enemy (dozens)
            entry = self.enemy_rows.get(enemy.mesh)
            if entry is None:  # first enemy of a new type: one stream per enemy mesh
                rows = new_instances(ENEMY_ROWS)
                entry = self.enemy_rows[enemy.mesh] = (rows, self._stream(rows))
                counts[enemy.mesh] = 0
            n = counts[enemy.mesh]
            if n < ENEMY_ROWS:
                enemy.write_instance(entry[0][n], alpha)
                counts[enemy.mesh] = n + 1
        for name, n in counts.items():
            renderer.draw_instances(self.meshes.get(name), self.enemy_rows[name][1], n)

    def _draw_player(
        self, renderer: Renderer, x: float, y: float, roll: float, alpha: float
    ) -> None:
        player, rows = self.world.player, self.player_rows
        t = (self.world.tick + alpha) / 60.0
        if not player.visible(self.world.tick):
            return
        rows[0, X], rows[0, Y], rows[0, ROLL] = x, y, roll
        rows[0, FLASH] = 0.0
        renderer.draw_instances(self.meshes.get("player"), self.player_stream, 1)
        if player.focused:
            rows[1, X], rows[1, Y], rows[1, YAW] = x, y, t * 4.0
            renderer.draw_instances(self.meshes.get("orb"), self.player_stream, 1, first=1)
