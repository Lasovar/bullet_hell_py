"""The ship's movement: momentum (acceleration and deceleration times), focus, the field's edge."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action, InputState
from bullethell.gameplay.player import Player, steer
from bullethell.gameplay.world import World

SPEED, FOCUS = Player.SPEED, Player.FOCUS_SPEED


def ticks(seconds: float) -> int:
    return math.ceil(seconds / TICK_DT - 1e-6)


ACCEL, DECEL = ticks(Player.ACCEL_TIME), ticks(Player.DECEL_TIME)


def setup(*held: Action) -> tuple[World, InputState]:
    world = World(1)
    world.player.immortal = True
    input = InputState({})  # noqa: A001
    hold(input, *held)
    return world, input


def hold(input: InputState, *actions: Action) -> None:  # noqa: A002
    input.held[:] = False
    for action in actions:
        input.held[action] = True


def run(world: World, input: InputState, n: int) -> None:  # noqa: A002
    for _ in range(n):
        world.step(input)


def test_momentum_is_on() -> None:
    assert Player.ACCEL_TIME > 0 and Player.DECEL_TIME > 0  # the tests below rely on it


def test_the_ship_speeds_up_over_the_acceleration_time() -> None:
    world, input = setup(Action.RIGHT)
    p, x0 = world.player, world.player.x
    run(world, input, 1)
    assert 0.0 < p.vx < SPEED / 2
    assert p.x - x0 < SPEED * TICK_DT / 2  # a tap moves less than at full speed
    run(world, input, ACCEL - 2)
    assert p.vx < SPEED
    run(world, input, 1)
    assert p.vx == pytest.approx(SPEED) and p.vy == 0.0


def test_the_ship_glides_to_a_stop_over_the_deceleration_time() -> None:
    world, input = setup(Action.RIGHT)
    p = world.player
    run(world, input, ACCEL)
    hold(input)
    x0 = p.x
    run(world, input, DECEL - 1)
    assert p.vx > 0.0
    run(world, input, 1)
    assert p.vx == pytest.approx(0.0, abs=1e-9)
    # Stopping distance: about half of full speed for the deceleration time.
    assert p.x - x0 == pytest.approx(0.5 * SPEED * Player.DECEL_TIME, rel=0.25)


def test_turning_back_brakes_then_speeds_up() -> None:
    world, input = setup(Action.RIGHT)
    p = world.player
    run(world, input, ACCEL)
    hold(input, Action.LEFT)
    run(world, input, DECEL - 1)
    assert p.vx > 0.0  # still braking
    run(world, input, ACCEL + 2)
    assert p.vx == pytest.approx(-SPEED)


def test_a_sideways_turn_bleeds_off_the_old_motion() -> None:
    world, input = setup(Action.RIGHT)
    p = world.player
    run(world, input, ACCEL)
    hold(input, Action.UP)
    run(world, input, 1)
    assert 0.0 < p.vx < SPEED and p.vy > 0.0
    run(world, input, max(ACCEL, DECEL))
    assert p.vx == pytest.approx(0.0, abs=1e-9) and p.vy == pytest.approx(SPEED)


def test_focus_speed_is_reached_and_lost_sooner() -> None:
    world, input = setup(Action.RIGHT, Action.FOCUS)
    p = world.player
    run(world, input, ticks(Player.ACCEL_TIME * FOCUS / SPEED))
    assert p.vx == pytest.approx(FOCUS)
    hold(input, Action.RIGHT)
    run(world, input, ACCEL)
    assert p.vx == pytest.approx(SPEED)
    hold(input, Action.RIGHT, Action.FOCUS)  # focusing at full speed slows to focus speed
    run(world, input, ticks(Player.DECEL_TIME * (SPEED - FOCUS) / SPEED))
    assert p.vx == pytest.approx(FOCUS)


def test_zero_times_move_at_full_speed_at_once() -> None:
    world, input = setup(Action.RIGHT)
    p, x0 = world.player, world.player.x
    p.ACCEL_TIME = p.DECEL_TIME = 0.0
    run(world, input, 1)
    assert p.x - x0 == pytest.approx(SPEED * TICK_DT)
    hold(input)
    run(world, input, 1)
    assert p.vx == 0.0


def test_the_edge_stops_the_ship_dead() -> None:
    world, input = setup(Action.RIGHT)
    p = world.player
    edge = world.field.half_width - p.BODY
    run(world, input, ACCEL)
    p.x = edge - 0.1
    run(world, input, 1)
    assert p.x == edge and p.vx == 0.0
    hold(input, Action.LEFT)  # pulls away without braking first
    run(world, input, 1)
    assert p.vx < 0.0 and p.x < edge


def test_a_hit_stops_the_ship() -> None:
    world, input = setup(Action.RIGHT)
    p = world.player
    p.immortal = False
    run(world, input, ACCEL)
    assert p.hit()
    assert (p.vx, p.vy) == (0.0, 0.0)


def test_steer_on_arrays_matches_floats() -> None:
    rng = np.random.default_rng(3)
    vx, vy, gx, gy = rng.uniform(-60.0, 60.0, (4, 64))
    gx[:8] = gy[:8] = 0.0  # no input: just stopping
    up, down = Player(World(1).field).rates()
    ax, ay = steer(vx, vy, gx, gy, up, down)
    for i in range(64):
        x, y = steer(float(vx[i]), float(vy[i]), float(gx[i]), float(gy[i]), up, down)
        assert (float(x), float(y)) == pytest.approx((ax[i], ay[i]))
    assert np.all(np.hypot(ax[:8], ay[:8]) <= np.hypot(vx[:8], vy[:8]))
