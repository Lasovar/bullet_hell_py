from __future__ import annotations

import math

import numpy as np

from bullethell.core.input import InputState
from bullethell.gameplay.emitters import Point
from bullethell.gameplay.patterns import AimedBurst, Converge, Pattern, Petals, Ring, Spiral
from bullethell.gameplay.styles import GOLD_NEEDLE
from bullethell.gameplay.world import World

NO_INPUT = InputState({})


def spawns_per_tick(pattern: Pattern, ticks: int, seed: int = 5) -> tuple[World, list[int]]:
    """Fire ``pattern`` from above an immortal player; bullets spawned on each tick."""
    world = World(seed)
    world.player.immortal = True
    world.fire(Point(0.0, 15.0), pattern)
    counts = [world.bullets.spawned]
    for _ in range(ticks):
        before = world.bullets.spawned
        world.step(NO_INPUT)
        counts.append(world.bullets.spawned - before)
    return world, counts


def fired_on(counts: list[int]) -> dict[int, int]:
    return {tick: n for tick, n in enumerate(counts) if n}


def test_ring_bursts_on_schedule() -> None:
    _, counts = spawns_per_tick(Ring(count=12, bursts=3, interval=20), 80)
    assert fired_on(counts) == {0: 12, 20: 12, 40: 12}


def test_spiral_with_counter_spiral_doubles_each_volley() -> None:
    _, counts = spawns_per_tick(Spiral(arms=3, interval=4, volleys=5, counter=GOLD_NEEDLE), 40)
    assert fired_on(counts) == {t: 6 for t in (0, 4, 8, 12, 16)}


def test_aimed_burst_heads_at_the_player() -> None:
    world = World(5)
    world.player.immortal = True
    world.player.x = 7.0
    world.fire(Point(0.0, 15.0), AimedBurst(count=5, spread=0.6, rows=2, bursts=1))
    pool = world.bullets
    want = math.atan2(world.player.hit_y - 15.0, 7.0)  # at the hitbox
    offsets = pool.angle[: pool.count] - want
    assert pool.count == 10 and np.all(np.abs(offsets) <= 0.3 + 1e-6)


def test_converge_brakes_then_turns_on_the_player() -> None:
    pattern = Converge(count=8, speed=14.0, brake=30, hold=20, bursts=1)
    world, _ = spawns_per_tick(pattern, 40)
    pool = world.bullets
    assert pool.count == 8 and np.all(pool.speed[:8] == 0.0)  # stopped, hanging
    for _ in range(15):
        world.step(NO_INPUT)
    p = world.player
    to_player = np.arctan2(p.hit_y - pool.y[:8], p.x - pool.x[:8])
    assert np.all(pool.speed[:8] > 0.0)
    assert np.all(np.cos(pool.angle[:8] - to_player) > 0.99)


def test_patterns_are_deterministic_for_a_seed() -> None:
    a, _ = spawns_per_tick(Spiral(volleys=20), 100, seed=9)
    b, _ = spawns_per_tick(Spiral(volleys=20), 100, seed=9)
    assert np.array_equal(a.bullets.state, b.bullets.state)


def test_petals_curve_for_a_while_then_fly_straight_off() -> None:
    world, _ = spawns_per_tick(Petals(count=6, curve=0.6, bend=10, rings=1), 0)
    pool = world.bullets
    start = pool.angle[:6].copy()
    for _ in range(9):
        world.step(NO_INPUT)
    assert np.all(pool.ang_vel[:6] == np.float32(0.6))  # still curving
    for _ in range(20):
        world.step(NO_INPUT)
    assert np.all(pool.ang_vel[:6] == 0.0) and np.all(pool.speed[:6] == np.float32(13.0))
    turned = pool.angle[:6] - start
    assert np.allclose(turned, 0.6 * 9 / 60, atol=1e-5)  # nine ticks of turning, then none
