from __future__ import annotations

import math

import numpy as np
import pytest

from bullethell.core.input import Action, InputState
from bullethell.gameplay import power as P
from bullethell.gameplay.enemies import Grunt, Turret
from bullethell.gameplay.items import BIG_POWER, POINT, POWER, ItemPool
from bullethell.gameplay.pools import BulletPool
from bullethell.gameplay.styles import PINK_ORB, PLAYER_SHOT
from bullethell.gameplay.world import World
from bullethell.scenes.game import GameScene
from test_game_scene import FakeRenderer, make_services

IDLE = InputState({})
BOUNDS = (-50.0, -40.0, 50.0, 40.0)


def shooting() -> InputState:
    state = InputState({1: Action.SHOOT})
    state.key_event(1, True)
    return state


def test_power_levels() -> None:
    assert [P.level_of(p) for p in (0, 7.9, 8, 23, 24, 48, 79, 80)] == [0, 0, 1, 1, 2, 3, 3, 4]
    assert len(P.VOLLEYS) == 5
    sizes = [v.x.size + v.homing_x.size for v in P.VOLLEYS]
    assert sizes == sorted(sizes) and P.VOLLEYS[0].homing_x.size == 0  # grows from 2 streams
    for v in P.VOLLEYS:
        assert v.x.size == v.angle.size == v.focus_x.size == v.focus_angle.size
        assert v.homing_x.size == v.homing_angle.size and v.x.dtype == np.float32


def test_one_starting_volley_destroys_a_grunt() -> None:
    first = P.VOLLEYS[0]
    assert len(first.x) * PLAYER_SHOT.damage >= Grunt.max_hp
    assert len(first.focus_x) * PLAYER_SHOT.damage >= Grunt.max_hp


def test_items_pop_up_fall_and_leave_at_the_bottom() -> None:
    pool = ItemPool(8, BOUNDS)
    assert pool.spawn(0.0, 0.0, POWER, np.array([0.0], np.float32), np.array([10.0], np.float32))
    pool.update(100.0, 100.0)  # the ship far away
    assert pool.y[0] > 0.0  # thrown up first
    for _ in range(60):
        pool.update(100.0, 100.0)
    assert pool.y[0] < 0.0 and abs(pool.vy[0] + ItemPool.FALL) < 1e-4  # then falls, capped
    for _ in range(600):
        pool.update(100.0, 100.0)
    assert pool.count == 0  # gone off the bottom


def test_items_fly_to_a_ship_nearby_or_above_the_line_and_are_collected() -> None:
    pool = ItemPool(8, BOUNDS)
    zero = np.zeros(2, np.float32)
    pool.spawn(0.0, 0.0, np.array([POWER, POINT], np.uint8), zero, zero)
    for _ in range(ItemPool.SETTLE - 1):
        pool.update(0.0, -ItemPool.MAGNET + 1.0)
    assert not pool.attracted[:2].any()  # not straight after the drop
    pool.update(0.0, -ItemPool.MAGNET + 1.0)  # settled, within the magnet: both fly in
    assert pool.attracted[:2].all() and pool.vy[0] < -40.0
    picked = np.array([], np.intp)
    for _ in range(20):
        pool.update(0.0, -5.0)
        picked = pool.collect(0.0, -5.0)
        if picked.size:
            break
    assert pool.collected_kinds(picked).tolist() == [1, 0, 1] and pool.count == 0

    far = ItemPool(8, BOUNDS)
    far.spawn(30.0, 30.0, BIG_POWER, zero[:1], zero[:1])
    far.age[0] = ItemPool.SETTLE
    far.update(-30.0, -30.0, attract_all=True)  # the ship above the line: everything comes
    assert far.attracted[0] and far.vx[0] < 0.0 and far.vy[0] < 0.0


def test_homing_shots_turn_towards_the_nearest_target_at_a_limited_rate() -> None:
    pool = BulletPool(16, (-100.0, -100.0, 100.0, 100.0), max_targets=4)
    up = math.pi / 2
    pool.spawn(np.array([0.0, 0.0]), 0.0, up, 0.0, PLAYER_SHOT,
               kind=BulletPool.KIND_HOMING, turn=6.0)  # fmt: skip
    pool.spawn(1.0, 0.0, up, 0.0, PLAYER_SHOT)  # plain: never steers
    targets_x = np.array([1e6, 20.0, -20.0], np.float32)  # parked, right, left (farther)
    targets_y = np.array([1e6, 0.0, 1.0], np.float32)
    pool.targets = (targets_x, targets_y)
    pool.update()
    turned = pool.angle[0] - up
    assert turned == pytest.approx(-6.0 / 60.0, abs=1e-5)  # right, by one tick's limit
    assert pool.angle[2] == pytest.approx(up)
    for _ in range(60):
        pool.update()
    assert pool.angle[0] == pytest.approx(0.0, abs=1e-4)  # locked on: heading straight at it
    pool.targets = (targets_x[:1], targets_y[:1])  # only the parked one: no steering
    before = float(pool.angle[1])
    pool.update()
    assert pool.angle[1] == pytest.approx(before)


def test_homing_shots_prefer_enemies_out_to_their_side_over_the_one_in_front() -> None:
    pool = BulletPool(16, (-100.0, -100.0, 100.0, 100.0), max_targets=4)
    up = math.pi / 2
    pool.spawn(np.array([-1.0, 1.0]), 0.0, up, 0.0, PLAYER_SHOT,
               kind=BulletPool.KIND_HOMING, turn=60.0, side=np.array([-1.0, 1.0]))  # fmt: skip
    pool.lane = (0.0, 6.0)
    front, left, right = (0.0, 12.0), (-30.0, 10.0), (40.0, 0.0)  # the front one is nearest

    def headings(*targets: tuple[float, float]) -> list[float]:
        xs, ys = zip(*targets, strict=True)
        pool.targets = (np.array(xs, np.float32), np.array(ys, np.float32))
        for _ in range(30):
            pool.update()
        return [float(a) for a in pool.angle[:2]]

    def towards(target: tuple[float, float], i: int) -> float:
        return math.atan2(target[1] - pool.y[i], target[0] - pool.x[i])

    left_shot, right_shot = headings(front, left, right)
    assert left_shot == pytest.approx(towards(left, 0), abs=1e-3)  # each takes its own side
    assert right_shot == pytest.approx(towards(right, 1), abs=1e-3)
    left_shot, right_shot = headings(front, right)  # nothing out to the left: cross over
    assert math.cos(left_shot - towards(right, 0)) == pytest.approx(1.0, abs=1e-5)
    left_shot, right_shot = headings(front)  # only the one in front: both take it
    assert math.cos(left_shot - towards(front, 0)) == pytest.approx(1.0, abs=1e-5)
    assert math.cos(right_shot - towards(front, 1)) == pytest.approx(1.0, abs=1e-5)


def test_kills_drop_items_that_raise_the_shot_level() -> None:
    world = World(3)
    p = world.player
    grunt = world.spawn(Grunt((p.x, 10.0), (p.x, 10.0), (p.x, 10.0), duration=10**6))
    world.step(IDLE)
    grunt.hp = 0.5
    world.shots.spawn(np.array([grunt.x]), grunt.y - 0.5, math.pi / 2, 1.0, PLAYER_SHOT)
    world.step(IDLE)
    assert world.kills == 1 and world.items.count >= 1
    for _ in range(600):  # they fall onto the ship (pulled in by the magnet)
        world.step(IDLE)
        if world.power:
            break
    assert world.power == P.SMALL_POWER and world.items.count == 0

    world.power = P.THRESHOLDS[1] - 0.5
    before = world.shots.count
    world.step(shooting())
    assert world.shots.count - before == P.VOLLEYS[0].x.size
    world.power = P.MAX_POWER
    world.player._cooldown = 0
    before = world.shots.count
    world.step(shooting())
    top = P.VOLLEYS[-1]
    assert world.shots.count - before == top.x.size + top.homing_x.size


def test_full_power_turns_power_items_into_points() -> None:
    world = World(3)
    world.power = P.MAX_POWER
    p = world.player
    zero = np.zeros(2, np.float32)
    world.items.spawn(p.x, p.y, np.array([POWER, BIG_POWER], np.uint8), zero, zero)
    world.items.age[:2] = ItemPool.SETTLE
    world.step(IDLE)
    assert world.power == P.MAX_POWER
    assert world.score == (P.SMALL_POWER + P.BIG_POWER) * P.OVERFLOW_POINTS
    assert world.events.items == 2 and not world.events.power_up


def test_losing_a_ship_costs_power_and_throws_some_back() -> None:
    world = World(3)
    world.power = 30.0
    p = world.player
    world.bullets.spawn(np.array([p.x]), p.hit_y, 0.0, 0.0, PINK_ORB)
    world.step(IDLE)
    assert world.events.player_hit and world.power == 30.0 - P.DEATH_LOSS
    assert world.items.count == 5


def test_turrets_drop_more_and_items_draw_outlined_by_kind() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stage1")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    world = scene.world
    turret = world.spawn(Turret(0.0, 20.0, [], enter=1))
    world.step(IDLE)
    turret.hp = 0.5
    world.shots.spawn(np.array([turret.x]), turret.y - 0.5, math.pi / 2, 1.0, PLAYER_SHOT)
    world.step(IDLE)
    assert world.items.count == sum(Turret.drops)
    renderer.begin_frame()
    services.scenes.render(renderer, 0.5)
    drawn = [d for d in renderer.draws if d[1] == scene.view.item_stream.id]
    assert len(drawn) == 3 and sum(d[3] for d in drawn) == world.items.count
    assert renderer.outlines[scene.view.item_stream.id] > 0.0
