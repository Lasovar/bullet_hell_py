"""Particle effects: sparks where shots strike, glints off grazed bullets, and ships breaking apart
into their voxels when destroyed, each explosion briefly lighting the ships around it.

Visual only: spawned from the world's tick events (``World.events``) with an RNG of their own,
so gameplay stays deterministic, and drawn as analytic GPU particles (``ParticlePool``), so the
CPU only appends spawn records. Every spawn is vectorized per event (a burst over all of a tick's
hits at once, a shatter per destroyed ship), never per particle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bullethell.assets.meshes import MeshLibrary
from bullethell.core.clock import TICK_DT
from bullethell.gameplay.player import Player
from bullethell.gameplay.pools import ParticlePool
from bullethell.gameplay.styles import BULLET_Z, SHOT_Z
from bullethell.gameplay.world import World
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
from bullethell.render.renderer import InstanceStream, Renderer

PARTICLES = 32768  # records: a full screen of turrets shattering at once still fits
#: Explosion light: a point light flaring at each kill (the newest few), fading over its life.
FLASH_LIFE = 16  # ticks
FLASH_RADIUS = 14.0  # world units
FLASH_COLOR = (1.0, 0.62, 0.3)
FLASH_KILL = 4.0  # intensity, plus FLASH_PER_POINT per point the enemy was worth
FLASH_PER_POINT = 0.004
FLASH_DEATH = 9.0
#: Hits that spark in one tick (the first ones): a boss soaking a full volley every few ticks
#: would otherwise sit in a haze of sparks.
SPARKING_HITS = 4

#: Debris drifts back (the ship flies on) and sinks away from the camera.
DEBRIS_FALL = (0.0, -9.0, -14.0)
_BLANK_POSE = new_instances(1)[0]


@dataclass(slots=True, frozen=True)
class Burst:
    """A spray of sparks from each of a set of points."""

    count: int  # sparks per point
    speed: tuple[float, float]  # units/s, uniform in this range
    spread: float  # radians either side of the burst's direction (pi: all round)
    life: tuple[int, int]  # ticks
    size: float
    color: tuple[float, float, float]
    emission: float = 3.0
    stretch: float = 0.03  # length added per unit/s of speed (sparks are streaks)
    drag: float = 5.0
    lift: float = 0.35  # vertical speed, as a fraction of the spark's speed (up to)


# Sparks are thin (under a CRT line) but long while fast, and glow, so they read as streaks.
#: Shots striking an enemy: sprayed back down, the shot's colour; dim (below the white-hot
#: threshold), so the player's own fire stays out of the way.
HIT_SPARKS = Burst(
    count=2, speed=(14.0, 30.0), spread=1.1, life=(8, 14), size=0.14,
    color=(0.35, 0.6, 0.95), emission=1.1, stretch=0.05,
)  # fmt: skip
#: A bullet grazing the player's hitbox: a faint glint.
GRAZE_GLINTS = Burst(
    count=2, speed=(6.0, 14.0), spread=math.pi, life=(8, 14), size=0.12,
    color=(0.85, 0.9, 1.0), emission=2.5, stretch=0.05,
)  # fmt: skip
#: Bullets wiped (a boss phase broken, a ship lost): each becomes a brief glint.
CLEAR_GLINTS = Burst(
    count=1, speed=(2.0, 6.0), spread=math.pi, life=(10, 22), size=0.22,
    color=(1.0, 0.9, 0.75), emission=2.5, stretch=0.0, drag=3.0,
)  # fmt: skip
#: An enemy destroyed (with its shatter).
KILL_SPARKS = Burst(
    count=24, speed=(18.0, 42.0), spread=math.pi, life=(14, 30), size=0.2,
    color=(1.0, 0.8, 0.45), emission=4.0, stretch=0.08, drag=3.5,
)  # fmt: skip
#: The player's ship destroyed: more, faster, red-hot.
DEATH_SPARKS = Burst(
    count=40, speed=(20.0, 50.0), spread=math.pi, life=(16, 36), size=0.24,
    color=(1.0, 0.35, 0.3), emission=5.0, stretch=0.08, drag=3.5,
)  # fmt: skip
#: The fireball: a few big, hot, slow cubes that flare (through the bloom) and shrink away.
FIREBALL = Burst(
    count=7, speed=(1.0, 6.0), spread=math.pi, life=(8, 14), size=0.75,
    color=(1.0, 0.7, 0.35), emission=6.0, stretch=0.0, drag=2.0,
)  # fmt: skip


@dataclass(slots=True, frozen=True)
class Shatter:
    """How a destroyed ship's surface voxels fly apart."""

    speed: tuple[float, float] = (5.0, 16.0)  # outward from the centre, units/s
    pop: tuple[float, float] = (2.0, 9.0)  # up towards the camera, units/s
    jitter: float = 2.0  # random velocity added, units/s (standard deviation)
    life: tuple[int, int] = (45, 86)  # ticks
    spin: tuple[float, float] = (3.0, 12.0)  # tumble, rad/s
    heat: float = 1.2  # glow at the start, cooling to the voxel's own emission
    drag: float = 1.6


ENEMY_SHATTER = Shatter()
PLAYER_SHATTER = Shatter(speed=(6.0, 20.0), heat=2.0)


class Effects:
    """Owns the particle pool and its GPU stream; turns each tick's events into particles."""

    def __init__(self, renderer: Renderer, meshes: MeshLibrary, *, seed: int = 11) -> None:
        self.meshes = meshes
        self.pool = ParticlePool(PARTICLES)
        self.stream: InstanceStream = renderer.create_particle_stream(self.pool.rows)
        self.rng = np.random.default_rng(seed)
        self._pose = new_instances(1)[0]  # scratch: a destroyed ship's last instance row
        self.flashes: list[tuple[float, float, int, float]] = []  # x, y, birth tick, intensity
        self._point = np.zeros((2, 1), dtype=np.float32)  # scratch: one burst origin

    def step(self, world: World) -> None:
        """Once per world tick, after it: age the particles, then spawn this tick's."""
        self.pool.update()
        tick = self.pool.tick
        self.flashes = [f for f in self.flashes if tick - f[2] < FLASH_LIFE]
        events = world.events
        if events.hits.shape[1]:
            hits = events.hits[:, :SPARKING_HITS]
            self.burst(hits, HIT_SPARKS, SHOT_Z, direction=-math.pi / 2.0)
        if events.graze_points.shape[1]:
            self.burst(events.graze_points, GRAZE_GLINTS, BULLET_Z)
        if events.cleared.shape[1]:
            self.burst(events.cleared, CLEAR_GLINTS, BULLET_Z)
        pose = self._pose
        for enemy in events.destroyed:  # a handful per tick at most
            pose[:] = _BLANK_POSE
            enemy.write_instance(pose, 1.0)
            velocity = ((enemy.x - enemy.prev_x) / TICK_DT, (enemy.y - enemy.prev_y) / TICK_DT)
            self.shatter(enemy.mesh, pose, velocity, ENEMY_SHATTER)
            self.burst(self._at(pose[X], pose[Y]), KILL_SPARKS, 0.5)
            self.burst(self._point, FIREBALL, 0.5)
            self.flashes.append(
                (float(pose[X]), float(pose[Y]), tick, FLASH_KILL + enemy.points * FLASH_PER_POINT)
            )
        if events.player_pose is not None:
            x, y, roll, pitch, lean, _ = events.player_pose
            pose[:] = _BLANK_POSE
            pose[X], pose[Y], pose[SCALE] = x, y, Player.SCALE
            pose[YAW], pose[PITCH], pose[ROLL] = lean, pitch, roll
            self.shatter("player", pose, (0.0, 0.0), PLAYER_SHATTER)
            self.burst(self._at(x, y + Player.HITBOX_Y), DEATH_SPARKS, BULLET_Z)
            self.burst(self._point, FIREBALL, BULLET_Z)
            self.flashes.append((x, y, tick, FLASH_DEATH))

    def _at(self, x: float, y: float) -> np.ndarray:
        self._point[0, 0], self._point[1, 0] = x, y
        return self._point

    def burst(self, points: np.ndarray, burst: Burst, z: float, *, direction: float = 0.0) -> int:
        """Sparks from every point of a ``(2, k)`` array, sprayed around ``direction``
        (radians; ``spread`` pi = all round). Returns how many were spawned."""
        n = points.shape[1] * burst.count
        if not n:
            return 0
        rng = self.rng
        angle = direction + rng.uniform(-burst.spread, burst.spread, n)
        speed = rng.uniform(*burst.speed, n)
        return self.pool.spawn(
            n,
            x=np.repeat(points[0], burst.count),
            y=np.repeat(points[1], burst.count),
            z=z,
            vx=np.cos(angle) * speed,
            vy=np.sin(angle) * speed,
            vz=rng.uniform(-0.5, 1.0, n) * burst.lift * speed,
            size=burst.size,
            life=rng.integers(*burst.life, n),
            drag=burst.drag,
            stretch=burst.stretch,
            emission=burst.emission,
            color=burst.color,
            seed=rng.random(n),
        )

    def shatter(
        self, mesh: str, pose: np.ndarray, velocity: tuple[float, float], how: Shatter
    ) -> int:
        """Break a model posed by an instance row into its surface voxels, each flying outward
        from the centre (plus the ship's own velocity), tumbling, glowing hot, then falling
        away. Returns how many were spawned."""
        voxels = self.meshes.voxels(mesh)
        n = len(voxels)
        rng = self.rng
        turn = rotation(float(pose[YAW]), float(pose[PITCH]), float(pose[ROLL]))
        offset = (voxels[:, :3] * pose[SCALE]) @ turn.T  # (n, 3) from the centre
        out = offset / np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-3)
        velocity3 = out * rng.uniform(*how.speed, (n, 1)) + rng.normal(0.0, how.jitter, (n, 3))
        velocity3[:, 0] += velocity[0]
        velocity3[:, 1] += velocity[1]
        velocity3[:, 2] += rng.uniform(*how.pop, n)
        position = offset + pose[X : Z + 1]
        return self.pool.spawn(
            n,
            x=position[:, 0],
            y=position[:, 1],
            z=position[:, 2],
            vx=velocity3[:, 0],
            vy=velocity3[:, 1],
            vz=velocity3[:, 2],
            size=float(pose[SCALE]) * 0.92,
            life=rng.integers(*how.life, n),
            drag=how.drag,
            accel=DEBRIS_FALL,
            spin=rng.uniform(*how.spin, n) * rng.choice((-1.0, 1.0), n),
            emission=voxels[:, 6] + pose[EMISSION] + how.heat,
            color=voxels[:, 3:6] * pose[R : B + 1],
            seed=rng.random(n),
        )

    def write_lights(self, lights: np.ndarray, alpha: float) -> int:
        """Fill point-light rows (``Lighting.point_lights`` layout) with the newest explosions
        still glowing, at ``alpha`` between ticks; returns how many rows were used."""
        time = self.pool.tick - 1 + alpha
        n = 0
        for x, y, born, intensity in reversed(self.flashes):  # newest first: a few at most
            if n == len(lights):
                break
            fade = 1.0 - max(time - born, 0.0) / FLASH_LIFE
            if fade > 0.0:
                lights[n] = (x, y, 2.0, FLASH_RADIUS, *FLASH_COLOR, intensity * fade * fade)
                n += 1
        return n

    def draw(self, renderer: Renderer, alpha: float) -> None:
        pool = self.pool
        if pool.high:
            time = pool.tick - 1 + alpha  # the same moment the rest of the frame shows
            renderer.draw_particles(self.meshes.get("cube"), self.stream, pool.high, time)
