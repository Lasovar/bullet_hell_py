from __future__ import annotations

import math

import numpy as np
import pytest

from bullethell.core.clock import TICK_DT
from bullethell.gameplay.pools import BulletPool, BulletStyle
from bullethell.render.instance import EMISSION, PITCH, SCALE, YAW, B, R, X, Z

ORB = BulletStyle("orb", radius=0.3, scale=0.2, color=(1.0, 0.5, 0.25), emission=0.7, spin=2.0)
NEEDLE = BulletStyle("needle", radius=0.2, z=1.0)
BOUNDS = (-100.0, -100.0, 100.0, 100.0)


def check_invariants(pool: BulletPool) -> None:
    alive = np.flatnonzero(pool.alive)
    assert pool.count == alive.size
    free = pool._free[: pool._free_count]
    assert np.unique(free).size == free.size  # no slot on the stack twice
    assert set(free.tolist()) == set(np.flatnonzero(~pool.alive).tolist())
    assert alive.size == 0 or pool.high >= alive[-1] + 1


def test_free_list_invariants_under_random_spawns_and_kills() -> None:
    rng = np.random.default_rng(3)
    pool = BulletPool(256, BOUNDS)
    for _ in range(300):
        if rng.random() < 0.6:
            pool.spawn(0.0, 0.0, rng.uniform(0, 6, rng.integers(1, 40)), 1.0, ORB)
        else:
            mask = rng.random(pool.capacity) < 0.3
            pool.kill_where(mask)
        pool.refresh()
        check_invariants(pool)
        assert np.array_equal(pool.live, np.flatnonzero(pool.alive))
        assert pool.high == (pool.live[-1] + 1 if pool.live.size else 0)


def test_spawn_truncates_when_full_and_low_slots_come_first() -> None:
    pool = BulletPool(10, BOUNDS)
    assert pool.spawn(0.0, 0.0, np.zeros(4), 1.0, ORB) == 4
    assert np.flatnonzero(pool.alive).tolist() == [0, 1, 2, 3]
    assert pool.spawn(0.0, 0.0, np.zeros(8), 1.0, ORB) == 6
    assert pool.count == 10 and pool.spawn(0.0, 0.0, 0.0, 1.0, ORB) == 0
    pool.kill(np.array([2, 5]))
    assert pool.spawn(0.0, 0.0, np.zeros(2), 1.0, ORB) == 2
    check_invariants(pool)


def test_straight_line_accel_clamp_and_curving() -> None:
    pool = BulletPool(8, BOUNDS)
    pool.spawn(0.0, 0.0, 0.0, 6.0, ORB)  # slot 0: +x at 6 units/s
    pool.spawn(0.0, 0.0, math.pi / 2, 3.0, ORB, accel=-6.0)  # slot 1: stops after 0.5 s
    pool.spawn(0.0, 0.0, 0.0, 0.0, ORB, ang_vel=1.5)  # slot 2: turns in place
    for _ in range(60):
        pool.update()
    assert pool.x[0] == pytest.approx(6.0, rel=1e-4) and pool.y[0] == pytest.approx(0.0)
    assert pool.speed[1] == 0.0  # never negative
    assert pool.y[1] == pytest.approx(0.75, abs=0.03)  # v²/2a
    assert pool.angle[2] == pytest.approx(1.5, rel=1e-4)
    assert pool.age[:3].tolist() == [60, 60, 60]


def test_lifetime_and_bounds_remove_bullets() -> None:
    pool = BulletPool(8, (-1.0, -1.0, 1.0, 1.0))
    pool.spawn(0.0, 0.0, 0.0, 0.0, ORB, lifetime=5)
    pool.spawn(0.0, 0.0, 0.0, 30.0, ORB)  # 0.5 units per tick: out after 3 ticks
    for tick in range(1, 6):
        pool.update()
        assert pool.alive[0] == (tick < 5)
        assert pool.alive[1] == (tick < 3)
    assert pool.count == 0 and pool.high == 0


def test_scheduled_change_turns_towards_target_the_short_way() -> None:
    pool = BulletPool(4, BOUNDS)
    pool.target = (0.0, -10.0)  # straight below the start
    pool.spawn(
        0.0, 0.0, 4.0 * math.pi, 5.0, ORB, change_at=10, new_speed=2.0, new_accel=1.0, aim=True
    )
    for _ in range(9):
        pool.update()
    assert pool.speed[0] == pytest.approx(5.0)
    pool.update()  # tick 10: the change applies, then the bullet moves
    heading = pool.angle[0]
    assert pool.speed[0] == pytest.approx(2.0 + TICK_DT)
    assert abs(heading - 4.0 * math.pi) <= math.pi  # continuous: no jump by whole turns
    want = math.atan2(-10.0 - pool.y[0], -pool.x[0])
    assert math.cos(heading - want) > 0.99


def test_write_instances_groups_by_mesh_and_interpolates() -> None:
    pool = BulletPool(16, BOUNDS)
    pool.spawn(np.arange(3.0), 0.0, 0.0, 6.0, ORB)
    pool.spawn(0.0, np.arange(2.0), math.pi / 2, 6.0, NEEDLE)
    pool.spawn(10.0, 0.0, 0.0, 6.0, ORB)
    pool.update()
    n = pool.write_instances(0.0)
    assert n == 6 and pool.meshes == ["orb", "needle"]
    assert (pool.mesh_first, pool.mesh_count) == ([0, 4], [4, 2])
    rows = pool.instances[:n]
    assert rows[:4, X].tolist() == [0.0, 1.0, 2.0, 10.0]  # alpha 0: previous tick
    assert np.allclose(rows[4:, YAW], 0.0)  # heading +y = nose forward
    assert np.allclose(rows[:4, YAW], -math.pi / 2)
    assert np.allclose(rows[:4, R : B + 1], ORB.color) and np.allclose(rows[:4, EMISSION], 0.7)
    assert np.allclose(rows[:4, SCALE], 0.2) and np.allclose(rows[4:, Z], 1.0)
    pool.write_instances(1.0)
    assert np.allclose(rows[:4, X], [0.1, 1.1, 2.1, 10.1])
    assert np.allclose(rows[:4, PITCH], 2.0 * TICK_DT)  # spin x age
    assert np.allclose(rows[4:, PITCH], 0.0)


def test_buffers_are_float32_and_never_reallocated() -> None:
    pool = BulletPool(512, BOUNDS)
    buffers = (pool.state, pool.prev, pool.speed, pool.instances, pool.look, pool.alive)
    pointers = [b.ctypes.data for b in buffers]
    rng = np.random.default_rng(1)
    for _ in range(50):
        pool.spawn(0.0, 0.0, rng.uniform(0, 6, 20), rng.uniform(1, 30, 20), ORB, lifetime=30)
        pool.update()
        pool.write_instances(0.5)
    assert [b.ctypes.data for b in buffers] == pointers
    assert all(b.dtype == np.float32 for b in buffers[:5])
