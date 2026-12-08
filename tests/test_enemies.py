from __future__ import annotations

import math

import numpy as np
import pytest

from bullethell.core.input import InputState
from bullethell.gameplay.emitters import Point
from bullethell.gameplay.enemies import Enemy, Grunt, Turret
from bullethell.gameplay.patterns import Ring
from bullethell.gameplay.turns import Turns
from bullethell.gameplay.world import World
from bullethell.render.instance import FLASH, X, Y, new_instances

IDLE = InputState({})


def test_enemy_is_abstract() -> None:
    with pytest.raises(TypeError):
        Enemy(0.0, 0.0)  # type: ignore[abstract]


def test_grunt_flies_its_curve_nose_first_then_leaves() -> None:
    world = World(1)
    world.player.immortal = True
    grunt = world.spawn(
        Grunt((-10.0, 20.0), (0.0, 0.0), (10.0, 20.0), duration=60, fire_at=(), passes=1)
    )
    assert (grunt.x, grunt.y) == (-10.0, 20.0)
    for _ in range(30):
        world.step(IDLE)
    assert grunt.x == pytest.approx(0.0) and grunt.y == pytest.approx(10.0)
    assert math.sin(grunt.yaw) == pytest.approx(-1.0)  # flying +x: nose (+y) turned by -pi/2
    for _ in range(31):
        world.step(IDLE)
    assert grunt.escaped and not grunt.alive and len(world.enemies) == 0


def test_grunts_come_back_the_way_they_left_until_destroyed() -> None:
    world = World(1)
    world.player.immortal = True
    grunt = world.spawn(
        Grunt((-10.0, 20.0), (0.0, 0.0), (10.0, 20.0), duration=60, fire_at=(30,),
              pattern=Ring(count=4, bursts=1)),
    )  # fmt: skip
    for _ in range(60):
        world.step(IDLE)
    assert grunt.passes_flown == 1 and not grunt.escaped and grunt in world.enemies
    end = (grunt.x, grunt.y)
    for _ in range(Grunt.RETURN):
        world.step(IDLE)
    assert (grunt.x, grunt.y) == end  # turning round off the screen
    for _ in range(30):
        world.step(IDLE)
    assert grunt.x == pytest.approx(0.0) and grunt.y == pytest.approx(10.0)  # halfway back
    assert math.sin(grunt.yaw) == pytest.approx(1.0)  # flying -x, nose first
    assert world.bullets.spawned == 8  # fired on both passes


def test_grunt_fires_on_schedule() -> None:
    world = World(1)
    world.player.immortal = True
    world.spawn(
        Grunt((0.0, 10.0), (0.0, 10.0), (0.0, 10.0), duration=100, fire_at=(5, 9),
              pattern=Ring(count=6, bursts=1)),
    )  # fmt: skip
    counts = []
    for _ in range(12):
        world.step(IDLE)
        counts.append(world.bullets.count)
    assert counts[3] == 0 and counts[4] == 6 and counts[8] == 12


def test_turret_enters_holds_firing_then_withdraws() -> None:
    world = World(1)
    world.player.immortal = True
    turret = world.spawn(Turret(0.0, 12.0, [Ring(count=8, bursts=1)], enter=30, hold=60, rest=20))
    for _ in range(29):
        world.step(IDLE)
    assert world.bullets.count == 0 and turret.y > 12.0
    world.step(IDLE)
    assert turret.y == pytest.approx(12.0) and world.bullets.spawned == 8
    for _ in range(60):
        world.step(IDLE)
    assert world.bullets.spawned == 32  # fired at 30, 50, 70, 90 (pattern, then 20 ticks rest)
    world.step(IDLE)
    assert turret.y > 12.0 and not any(t.owner is turret for t in world.scheduler.tasks)
    for _ in range(400):
        world.step(IDLE)
    assert turret.escaped and len(world.enemies) == 0


def test_a_rota_hands_out_turns_in_order_after_a_gap() -> None:
    a, b, c = Point(0.0, 0.0), Point(1.0, 0.0), Point(2.0, 0.0)
    turns = Turns(gap=3)
    assert turns.take(a, 0) and not turns.take(b, 0) and not turns.take(c, 0)
    turns.done(a, 5)
    assert not turns.take(b, 7) and not turns.take(a, 7)  # the gap; a queues behind c
    assert not turns.take(c, 8) and turns.take(b, 8)  # b asked first
    b.alive = False  # destroyed mid-turn: its turn is over
    assert turns.take(c, 9) and turns.firing == [c]
    two = Turns(at_once=2)
    assert two.take(a, 0) and two.take(c, 0) and not two.take(Point(3.0, 0.0), 0)


def test_turrets_sharing_turns_never_fire_together() -> None:
    world = World(1)
    world.player.immortal = True
    turns = Turns(gap=5)
    ring = Ring(count=4, bursts=2, interval=10)
    left = world.spawn(Turret(-10.0, 12.0, [ring], enter=1, rest=1, turns=turns))
    world.spawn(Turret(10.0, 12.0, [ring], enter=1, rest=1, turns=turns))
    pool = world.bullets
    volleys: list[tuple[int, float]] = []  # (tick, side) of each volley
    for _ in range(80):
        world.step(IDLE)
        fresh = pool.live[pool.age[pool.live] == 1]  # spawned this tick
        sides = set(np.sign(pool.x[fresh]).tolist())
        assert len(sides) <= 1  # one turret at a time
        if sides:
            volleys.append((world.tick, sides.pop()))
    ticks = [t for t, _ in volleys]
    assert [side for _, side in volleys][:6] == [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
    assert ticks[2] - ticks[1] == 5 and ticks[1] - ticks[0] == 10  # a turn, then the gap
    while turns.firing != [left]:
        world.step(IDLE)
    left.alive = False  # destroyed mid-turn: its turn ends, the other carries on alone
    world.step(IDLE)
    assert left not in turns.firing and len(world.enemies) == 1
    before = pool.spawned
    for _ in range(20):
        world.step(IDLE)
    assert pool.spawned - before >= 4


def test_hit_flash_and_interpolated_instance_row() -> None:
    turret = Turret(0.0, 10.0, [])
    turret.prev_x, turret.x, turret.prev_y, turret.y = 0.0, 2.0, 10.0, 10.0
    assert not turret.hit(1.0)
    row = new_instances(1)[0]
    turret.write_instance(row, 0.25)
    assert row[X] == pytest.approx(0.5) and row[Y] == pytest.approx(10.0) and row[FLASH] == 1.0
    assert turret.hit(1e9)
