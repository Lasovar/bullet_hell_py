"""Objects or arrays for bullets? The same per-tick bullet work done both ways.

    uv run python tests/bench_objects.py [--ticks N]

Per tick, for N bullets: move them (speed, acceleration, turning), drop the ones that left the
field, test them against the player's hitbox, and pack the survivors into float32 rows for the
GPU. ``objects`` keeps one Python object per bullet in a list (the textbook OOP design);
``arrays`` is the game's ``BulletPool`` (one NumPy array per field, PLAN §6) with the same
vectorized collision the world uses. Both start from the same bullets and are respawned the
same way, so they do the same work.

Then the player's shots against the enemies, every pair each tick (500 shots x 50 enemies at
the reference load): nested loops over objects, or one broadcast matrix.

The evidence for the design write-up (docs/report/).
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from bullethell.core.clock import TICK_DT
from bullethell.gameplay import collision
from bullethell.gameplay.playfield import Playfield
from bullethell.gameplay.pools import BulletPool
from bullethell.gameplay.styles import PINK_ORB

FIELD = Playfield()
BOUNDS = FIELD.despawn_bounds
PLAYER = (0.0, -0.7 * FIELD.half_height, 0.5)  # x, y, hitbox radius (the ship's start)
SIZES = (1000, 5000, 20000)


class Bullet:
    """One bullet as an object: what a first OOP design would write."""

    __slots__ = ("x", "y", "angle", "speed", "accel", "ang_vel", "radius")

    def __init__(self, x: float, y: float, angle: float, speed: float, ang_vel: float) -> None:
        self.x, self.y, self.angle = x, y, angle
        self.speed, self.accel, self.ang_vel = speed, 0.0, ang_vel
        self.radius = PINK_ORB.radius

    def update(self) -> None:
        self.speed = max(self.speed + self.accel * TICK_DT, 0.0)
        self.angle += self.ang_vel * TICK_DT
        step = self.speed * TICK_DT
        self.x += math.cos(self.angle) * step
        self.y += math.sin(self.angle) * step

    def inside(self) -> bool:
        x0, y0, x1, y1 = BOUNDS
        return x0 <= self.x <= x1 and y0 <= self.y <= y1

    def touches(self, px: float, py: float, r: float) -> bool:
        reach = self.radius + r
        return (self.x - px) ** 2 + (self.y - py) ** 2 < reach * reach


def volley(rng: np.random.Generator, n: int) -> tuple[np.ndarray, ...]:
    """``n`` bullets scattered over the upper field, heading every way, some curving."""
    hw, hh = FIELD.half_width, FIELD.half_height
    x = rng.uniform(-1.2 * hw, 1.2 * hw, n)
    y = rng.uniform(-0.3 * hh, 1.35 * hh, n)
    angle = rng.uniform(0.0, 2.0 * math.pi, n)
    speed = rng.uniform(8.0, 20.0, n)
    ang_vel = np.where(rng.random(n) < 0.3, rng.uniform(-0.6, 0.6, n), 0.0)
    return x, y, angle, speed, ang_vel


def bench_objects(n: int, ticks: int) -> float:
    rng = np.random.default_rng(1)
    bullets = [Bullet(*map(float, b)) for b in zip(*volley(rng, n), strict=True)]
    px, py, pr = PLAYER
    times = []
    for _ in range(ticks):
        t0 = time.perf_counter()
        for b in bullets:
            b.update()
        bullets = [b for b in bullets if b.inside()]
        hit = any(b.touches(px, py, pr) for b in bullets)
        rows = np.array([(b.x, b.y, 1.0, 0.18, b.angle) for b in bullets], dtype=np.float32)
        times.append(time.perf_counter() - t0)
        del hit, rows
        missing = n - len(bullets)  # keep n alive (outside the timing, like the pool's spawns)
        if missing:
            bullets += [Bullet(*map(float, b)) for b in zip(*volley(rng, missing), strict=True)]
    return float(np.median(times)) * 1000.0


def bench_arrays(n: int, ticks: int) -> float:
    rng = np.random.default_rng(1)
    pool = BulletPool(n, BOUNDS)
    x, y, angle, speed, ang_vel = volley(rng, n)
    pool.spawn(x, y, angle, speed, PINK_ORB, ang_vel=ang_vel)
    pool.mesh_id(PINK_ORB.mesh)
    px, py, pr = PLAYER
    d2, tmp = np.empty(n, np.float32), np.empty(n, np.float32)
    touching = np.empty(n, bool)
    times = []
    for _ in range(ticks):
        t0 = time.perf_counter()
        pool.update()
        m = pool.high
        collision.distance_sq(pool.x[:m], pool.y[:m], px, py, d2[:m], tmp[:m])
        hit = collision.within(d2[:m], pool.radius[:m], pr, touching[:m], tmp[:m])
        hit &= pool.alive[:m]
        bool(hit.any())
        pool.write_instances(1.0)
        times.append(time.perf_counter() - t0)
        missing = n - pool.count
        if missing:
            x, y, angle, speed, ang_vel = volley(rng, missing)
            pool.spawn(x, y, angle, speed, PINK_ORB, ang_vel=ang_vel)
    return float(np.median(times)) * 1000.0


def bench_pairs(shots: int, enemies: int, ticks: int) -> tuple[float, float]:
    """Shots against enemies, every pair: (objects, arrays) median ms per tick."""
    rng = np.random.default_rng(2)
    hw, hh = FIELD.half_width, FIELD.half_height
    sx, sy = rng.uniform(-hw, hw, shots), rng.uniform(-0.9 * hh, 1.2 * hh, shots)
    ex, ey = rng.uniform(-hw, hw, enemies), rng.uniform(0.0, 1.2 * hh, enemies)
    sr, er = np.full(shots, 0.6), np.full(enemies, 1.6)
    shot_objs = [Bullet(float(x), float(y), 0.0, 0.0, 0.0) for x, y in zip(sx, sy, strict=True)]
    enemy_objs = [Bullet(float(x), float(y), 0.0, 0.0, 0.0) for x, y in zip(ex, ey, strict=True)]
    for e in enemy_objs:
        e.radius = 1.6
    obj_times, arr_times = [], []
    for _ in range(ticks):
        t0 = time.perf_counter()
        hits = [s for s in shot_objs if any(s.touches(e.x, e.y, e.radius) for e in enemy_objs)]
        obj_times.append(time.perf_counter() - t0)
        del hits
    f32 = np.float32
    ax, ay, ar = sx.astype(f32), sy.astype(f32), sr.astype(f32)
    bx, by, br = ex.astype(f32), ey.astype(f32), er.astype(f32)
    out = np.empty((shots, enemies), bool)
    d2, tmp = np.empty((shots, enemies), f32), np.empty((shots, enemies), f32)
    any_hit = np.empty(shots, bool)
    for _ in range(ticks):
        t0 = time.perf_counter()
        pair = collision.pairwise_overlap(ax, ay, ar, bx, by, br, out, d2, tmp)
        np.any(pair, axis=1, out=any_hit)
        arr_times.append(time.perf_counter() - t0)
    return float(np.median(obj_times)) * 1000.0, float(np.median(arr_times)) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ticks", type=int, default=300)
    args = parser.parse_args()
    print("median ms per tick: move, cull, hit test, pack GPU rows")
    print(f"{'bullets':>8s} {'objects':>9s} {'arrays':>8s} {'ratio':>6s}")
    for n in SIZES:
        objects = bench_objects(n, args.ticks)
        arrays = bench_arrays(n, args.ticks)
        print(f"{n:8d} {objects:9.3f} {arrays:8.3f} {objects / arrays:5.0f}x")
    objects, arrays = bench_pairs(500, 50, args.ticks)
    print("median ms per tick: 500 shots x 50 enemies, every pair")
    print(f"{'':8s} {objects:9.3f} {arrays:8.3f} {objects / arrays:5.0f}x")
    print("budget: the whole gameplay tick < 6 ms (PLAN §7); one frame at 60 Hz is 16.7 ms")


if __name__ == "__main__":
    main()
