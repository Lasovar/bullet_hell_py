from __future__ import annotations

import math

import numpy as np
import pytest

from bullethell.gameplay.emitters import Point, Scheduler, until, wait
from bullethell.gameplay.pools import BulletStyle
from bullethell.gameplay.world import World

ORB = BulletStyle("orb", radius=0.3)


def run_ticks(scheduler: Scheduler, ticks: int) -> None:
    for _ in range(ticks):
        scheduler.advance()
        scheduler.run()


def test_wait_resumes_exactly_n_ticks_later_and_first_step_is_immediate() -> None:
    s, log = Scheduler(), []

    def script():
        log.append(s.tick)
        yield wait(3)
        log.append(s.tick)
        yield  # bare yield: next tick
        log.append(s.tick)

    task = s.start(script())
    assert log == [0]
    run_ticks(s, 10)
    assert log == [0, 3, 4] and task.done and s.tasks == []


def test_until_resumes_on_first_later_tick_the_condition_holds() -> None:
    s, log, flag = Scheduler(), [], [False]

    def script():
        yield until(lambda: flag[0])
        log.append(s.tick)

    s.start(script())
    run_ticks(s, 5)
    flag[0] = True
    run_ticks(s, 1)
    assert log == [6]


def test_cancel_by_owner_closes_the_script() -> None:
    s, log = Scheduler(), []
    owner = object()

    def script():
        try:
            while True:
                yield wait(1)
        finally:
            log.append("closed")

    s.start(script(), owner)
    other = s.start(script())
    s.cancel_owned(owner)
    run_ticks(s, 2)
    assert log == ["closed"] and not other.done


def test_tasks_started_during_a_tick_wait_for_the_next() -> None:
    s, log = Scheduler(), []

    def child():
        log.append(("child", s.tick))
        yield wait(1)
        log.append(("child", s.tick))

    def parent():
        yield wait(1)
        s.start(child())
        log.append(("parent", s.tick))

    s.start(parent())
    run_ticks(s, 3)
    assert log == [("child", 1), ("parent", 1), ("child", 2)]


def test_bad_commands_are_rejected() -> None:
    with pytest.raises(ValueError):
        wait(0)

    def script():
        yield 5

    with pytest.raises(TypeError):
        Scheduler().start(script())


@pytest.fixture
def world() -> World:
    w = World(seed=1)
    w.player.x, w.player.y = 0.0, -10.0
    return w


def headings(world: World) -> np.ndarray:
    return world.bullets.angle[: world.bullets.high][world.bullets.alive[: world.bullets.high]]


def test_ring_fan_aimed_and_line_shapes(world: World) -> None:
    e = world.emitter(Point(0.0, 10.0))
    assert e.ring(8, 5.0, ORB, angle=0.1) == 8
    assert np.allclose(np.diff(headings(world)), math.tau / 8)
    world.bullets.clear()

    e.fan(5, 5.0, ORB, angle=1.0, spread=0.8)
    assert np.allclose(headings(world), np.linspace(0.6, 1.4, 5))
    world.bullets.clear()

    e.aimed(3, 10.0, ORB, spread=0.4, rows=2, row_speed=4.0)
    down = -math.pi / 2  # the player is straight below
    assert np.allclose(np.sort(headings(world)), np.repeat([down - 0.2, down, down + 0.2], 2))
    assert sorted(world.bullets.speed[:6].tolist()) == [10.0] * 3 + [14.0] * 3
    world.bullets.clear()

    e.line(4, 2.0, 8.0, ORB, angle=0.0)
    assert world.bullets.speed[:4].tolist() == [2.0, 4.0, 6.0, 8.0]


def test_dead_anchor_fires_nothing(world: World) -> None:
    anchor = Point(0.0, 0.0)
    e = world.emitter(anchor)
    anchor.alive = False
    assert e.ring(8, 5.0, ORB) == 0 and world.bullets.count == 0
