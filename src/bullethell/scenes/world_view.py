"""Draws a ``World``: its pools' instance streams, the enemies grouped by mesh, the player, the
hitbox core and the playfield frame. Rendering only: it never changes the world."""

from __future__ import annotations

import math

import numpy as np

from bullethell.assets.meshes import MeshLibrary
from bullethell.gameplay.items import LOOKS as ITEM_LOOKS
from bullethell.gameplay.levels import LEVELS
from bullethell.gameplay.pools import BulletPool
from bullethell.gameplay.styles import BULLET_Z
from bullethell.gameplay.world import World
from bullethell.render.camera import Camera
from bullethell.render.instance import (
    EMISSION,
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
    rotation,
)
from bullethell.render.renderer import BackgroundParams, InstanceStream, Lighting, Renderer
from bullethell.render.shake import ScreenShake
from bullethell.scenes.effects import Effects
from bullethell.scenes.skies import SKIES

ENEMY_ROWS = 64  # per enemy mesh
RAIL_VOXEL = 0.35
RAIL_DOTS = 4  # the edge line between the corner brackets: one voxel in every RAIL_DOTS
BRACKET = 10  # corner bracket arm length, voxels
#: Camera framing (NDC margins): the field fits under the HUD strip with room around it.
CAMERA_BOTTOM, CAMERA_SIDE = 0.05, 0.05
#: HUD strip above the field (UI pixels of the 240-line screen, see ``render.text``).
HUD_STRIP = 26  # two rows of text (ui.hud)
#: Player rows: ship, hitbox core, two engine flames.
SHIP, CORE, FLAMES = 0, 1, 2
#: Hot red, stands out on the pale hull and from every bullet. Bright through its colour (HDR),
#: not its emission, which stays under the white-hot threshold (lit.frag) so it stays red.
CORE_COLOR = (2.4, 0.19, 0.53)
#: Engine exhausts in ship space (world units): back face of the two engine pods.
ENGINES = np.array([[-0.6, -2.55, -0.15], [0.6, -2.55, -0.15]])
FLAME_VOXELS = 9  # length of the flame mesh ("shot"), voxels
TRAIL_EXPOSURE = 1.0 / 30.0  # seconds of motion a star's trail shows
ENGINE_LIGHT = (9.0, 1.0, 0.45, 0.12)  # the player's engines: radius, colour
#: Dark rim (world units) around enemies, so they read against any sky. Bullets need none: their
#: white-hot cores (lit.frag) already outshine every backdrop.
ENEMY_OUTLINE = 0.4
ITEM_OUTLINE = 0.25  # items get one too (they are things to pick up, not bullets)


def frame_rails(half_width: float, half_height: float, size: float = RAIL_VOXEL) -> np.ndarray:
    """Instance rows marking the field's edge, just outside it: corner brackets and a faint
    dotted line between them. Only the player is held inside; bullets and enemies fly past."""
    w, h = half_width + size / 2.0, half_height + size / 2.0
    xs = np.arange(-w, w + size / 2.0, size)
    ys = np.arange(-h + size, h - size / 2.0, size)
    ix, iy = np.arange(len(xs)), np.arange(len(ys)) + 1  # steps from the left/bottom corner
    x_arm = np.minimum(ix, len(xs) - 1 - ix) < BRACKET
    y_arm = np.minimum(iy, len(ys) + 1 - iy) < BRACKET
    points = np.concatenate(
        [
            np.c_[xs, np.full_like(xs, -h), x_arm, ix],
            np.c_[xs, np.full_like(xs, h), x_arm, ix],
            np.c_[np.full_like(ys, -w), ys, y_arm, iy],
            np.c_[np.full_like(ys, w), ys, y_arm, iy],
        ]
    )
    arm = points[:, 2] > 0
    points = points[arm | (points[:, 3] % RAIL_DOTS == 0)]
    arm = points[:, 2] > 0
    rows = new_instances(len(points), size)
    rows[:, X], rows[:, Y], rows[:, Z] = points[:, 0], points[:, 1], -0.6
    rows[:, R : B + 1] = (0.25, 0.3, 0.9)
    rows[:, EMISSION] = np.where(arm, 0.45, 0.12)
    rows[~arm, SCALE] = size * 0.6
    return rows


def camera_top() -> float:
    """Top margin (NDC): the HUD strip (120 UI pixels per half-screen) plus a gap."""
    return HUD_STRIP / 120.0 + 0.03


class WorldView:
    def __init__(
        self, renderer: Renderer, meshes: MeshLibrary, world: World, *, shake: bool = True
    ) -> None:
        self.renderer, self.meshes, self.world = renderer, meshes, world
        field = world.field
        self._streams: list[InstanceStream] = []
        self.bullet_stream = self._stream(world.bullets.instances)
        self.shot_stream = self._stream(world.shots.instances)
        self.item_stream = self._stream(world.items.instances)
        self.enemy_rows: dict[str, tuple[np.ndarray, InstanceStream]] = {}
        self._enemy_counts: dict[str, int] = {}
        # The hitbox is shown as it is: a glowing core exactly the hitbox's size, level with
        # the enemy bullets, so what you see overlapping is what collides. Focus mode makes it
        # glow brighter.
        rows = self.player_rows = new_instances(FLAMES + 2)
        rows[SHIP, SCALE] = world.player.SCALE
        rows[CORE, SCALE] = world.player.HITBOX / 2.5  # the orb model: radius 2.5 voxels
        rows[CORE, Z] = BULLET_Z
        rows[CORE, R : B + 1] = CORE_COLOR
        rows[FLAMES:, R : B + 1] = (1.0, 0.42, 0.08)
        self.player_stream = self._stream(self.player_rows)
        self.rails = frame_rails(field.half_width, field.half_height)
        self.rail_stream = self._stream(self.rails)
        self.effects = Effects(renderer, meshes)
        self._streams.append(self.effects.stream)

        self.camera = Camera()
        self._aspect = 0.0
        self._target = self.camera.target.copy()  # framing without shake
        self._clip_rows: list[list[float]] = []
        self.shake = ScreenShake(enabled=shake)
        self.player_uv = (0.5, 0.5)  # the ship on screen this frame (post effects' focus)
        self.background = BackgroundParams()
        self.flash = 0.0  # warp flash this frame (the scene hands it to the post chain)
        self.lighting = Lighting()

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
            self.camera.fit(
                field.half_width,
                field.half_height,
                aspect,
                top=camera_top(),
                bottom=CAMERA_BOTTOM,
                side=CAMERA_SIDE,
            )
            self._target = self.camera.target.copy()
            # Rows x, y, w of the unshaken view-projection: the player's screen position per
            # frame in plain float math (the post effects' focus does not need the shake).
            self._clip_rows = self.camera.view_proj(aspect)[[0, 1, 3]].tolist()
            self._aspect = aspect

    def step(self) -> None:
        """Once per world tick, after it: the view's own animation (particles from this tick's
        events). Not called while paused, so particles hold still with the world."""
        self.effects.step(self.world)

    def render(self, renderer: Renderer, alpha: float, *, shake: bool = True) -> None:
        """Draw the world at ``alpha`` between ticks; ``shake`` False holds the camera still (the
        game is paused or over)."""
        world = self.world
        width, height = renderer.size
        aspect = width / max(height, 1)
        self.fit_camera(aspect)
        dx, dy = self.shake.offset((world.tick + alpha) / 60.0) if shake else (0.0, 0.0)
        self.camera.target[0] = self._target[0] + dx
        self.camera.target[1] = self._target[1] + dy
        renderer.set_camera(self.camera)
        self._update_background(alpha)
        pose = world.player.pose(alpha)
        x, y, thrust = pose[0], pose[1], pose[5]
        (ax, ay, _, at), (bx, by, _, bt), (wx, wy, _, wt) = self._clip_rows
        x, y = float(x), float(y)
        w = wx * x + wy * y + wt
        self.player_uv = (
            0.5 + 0.5 * (ax * x + ay * y + at) / w,
            0.5 - 0.5 * (bx * x + by * y + bt) / w,
        )
        flicker = math.sin((world.tick + alpha) / 60.0 * 23.0)
        lights = self.lighting.point_lights  # set_lighting copies: update lights first
        count = 0
        if world.player.alive:  # the engines' glow, then the explosions still flaring
            lights[0, :7] = x, y - 3.0, 1.5, *ENGINE_LIGHT
            lights[0, 7] = (1.2 + 2.6 * thrust) * (1.0 + 0.25 * flicker)
            count = 1
        count += self.effects.write_lights(lights[count:], alpha)
        self.lighting.point_count = count
        renderer.set_lighting(self.lighting)
        renderer.draw_background(self.background)
        renderer.draw_instances(self.meshes.get("cube"), self.rail_stream, len(self.rails))

        self._draw_enemies(renderer, alpha)
        self._draw_items(renderer, alpha)
        self._draw_player(renderer, pose, flicker, alpha)
        self._draw_pool(renderer, world.shots, self.shot_stream, alpha)
        self._draw_pool(renderer, world.bullets, self.bullet_stream, alpha)
        self.effects.draw(renderer, alpha)

    def _update_background(self, alpha: float) -> None:
        """Sky of the current level, scrolled by the distance flown; star trails and the flash
        follow the warp. Evaluated at the rendered moment between the last two ticks."""
        world, bg = self.world, self.background
        t = world.tick - 1 + alpha
        bg.sky = SKIES[LEVELS[world.level].sky]
        bg.scroll = world.prev_distance + (world.distance - world.prev_distance) * alpha
        bg.trail = world.speed(t) * TRAIL_EXPOSURE
        bg.warp = world.warp.amount(t)
        bg.time = t / 60.0
        self.flash = world.warp.flash(t)

    def _draw_pool(
        self, renderer: Renderer, pool: BulletPool, stream: InstanceStream, alpha: float
    ) -> None:
        if pool.write_instances(alpha):
            for m, name in enumerate(pool.meshes):  # per mesh type
                if pool.mesh_count[m]:
                    renderer.draw_instances(
                        self.meshes.get(name), stream, pool.mesh_count[m], first=pool.mesh_first[m]
                    )

    def _draw_items(self, renderer: Renderer, alpha: float) -> None:
        """Items as solid outlined tiles (like the enemies: they are things, not bullets)."""
        items = self.world.items
        if items.write_instances(alpha):
            for kind, (mesh, *_) in enumerate(ITEM_LOOKS):  # per item kind (3)
                if items.kind_count[kind]:
                    renderer.draw_instances(
                        self.meshes.get(mesh),
                        self.item_stream,
                        items.kind_count[kind],
                        first=items.kind_first[kind],
                        outline=ITEM_OUTLINE,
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
            renderer.draw_instances(
                self.meshes.get(name), self.enemy_rows[name][1], n, outline=ENEMY_OUTLINE
            )

    def _draw_player(
        self, renderer: Renderer, pose: tuple[float, ...], flicker: float, alpha: float
    ) -> None:
        player, rows = self.world.player, self.player_rows
        if not player.visible(self.world.tick):
            return
        x, y, roll, pitch, lean, thrust = pose
        t = (self.world.tick + alpha) / 60.0
        rows[SHIP, X], rows[SHIP, Y] = x, y
        rows[SHIP, YAW], rows[SHIP, PITCH], rows[SHIP, ROLL] = lean, pitch, roll

        # Engine flames: longer and hotter flying forward, short when braking.
        flame = (0.07 + 0.11 * thrust) * (1.0 + 0.08 * flicker)
        local = ENGINES.copy()
        local[:, 1] -= FLAME_VOXELS / 2.0 * flame
        world_pos = local @ rotation(lean, pitch, roll).T
        flames = rows[FLAMES:]
        flames[:, X] = world_pos[:, 0] + x
        flames[:, Y] = world_pos[:, 1] + y
        flames[:, Z] = world_pos[:, 2]
        flames[:, SCALE] = flame
        flames[:, YAW] = lean + math.pi  # the same rotation, turned to point backwards
        flames[:, PITCH], flames[:, ROLL] = -pitch, -roll
        flames[:, EMISSION] = 1.0 + 2.5 * thrust

        focused = player.focused
        rows[CORE, X], rows[CORE, Y], rows[CORE, YAW] = x, y + player.HITBOX_Y, t * 2.0
        rows[CORE, EMISSION] = (0.4 if focused else 0.0) + 0.1 * math.sin(t * 9.0)

        meshes, stream = self.meshes, self.player_stream
        renderer.draw_instances(meshes.get("player"), stream, 1)
        renderer.draw_instances(meshes.get("shot"), stream, 2, first=FLAMES)
        renderer.draw_instances(meshes.get("orb"), stream, 1, first=CORE)
