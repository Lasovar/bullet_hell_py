from __future__ import annotations

import math

import numpy as np
import pytest

from bullethell.core.input import Action, InputState
from bullethell.gameplay.emitters import Point
from bullethell.gameplay.enemies import Grunt, Turret
from bullethell.gameplay.levels import STAGES
from bullethell.gameplay.patterns import Ring
from bullethell.gameplay.player import Player
from bullethell.gameplay.styles import PINK_ORB
from bullethell.gameplay.world import World

KEYS = {1: Action.LEFT, 2: Action.RIGHT, 3: Action.SHOOT, 4: Action.FOCUS}


def scripted_input(tick: int, input: InputState) -> None:  # noqa: A002
    """A fixed, wiggly input sequence: shoot, weave left and right, focus now and then."""
    input.held[:] = False
    input.held[Action.SHOOT] = True
    input.held[Action.LEFT if (tick // 50) % 2 else Action.RIGHT] = True
    input.held[Action.FOCUS] = (tick // 120) % 2 == 1


def test_a_run_is_deterministic_for_a_seed_and_input() -> None:
    worlds = [World(42, STAGES["stage1"]) for _ in range(2)]
    for world in worlds:
        input = InputState(KEYS)  # noqa: A001
        for tick in range(1500):
            scripted_input(tick, input)
            world.step(input)
    a, b = worlds
    assert a.score > 0 and a.kills > 0  # something actually happened
    assert (a.score, a.kills, a.grazes, a.player.lives) == (
        b.score,
        b.kills,
        b.grazes,
        b.player.lives,
    )
    assert np.array_equal(a.bullets.state, b.bullets.state)
    assert np.array_equal(a.bullets.alive, b.bullets.alive)
    assert [(e.x, e.y, e.hp) for e in a.enemies] == [(e.x, e.y, e.hp) for e in b.enemies]


def bullet_at(world: World, x: float, y: float) -> None:
    world.bullets.spawn(x, y, 0.0, 0.0, PINK_ORB)


def test_hit_costs_a_ship_clears_bullets_and_grants_invulnerability() -> None:
    world, idle = World(1), InputState({})
    p = world.player
    bullet_at(world, p.x, p.hit_y)
    bullet_at(world, 10.0, 10.0)
    world.step(idle)
    assert world.events.player_hit and p.lives == Player.LIVES - 1
    assert world.bullets.count == 0 and p.invulnerable == Player.INVULNERABLE
    assert (p.x, p.y) == p.spawn_point
    bullet_at(world, p.x, p.hit_y)
    world.step(idle)
    assert not world.events.player_hit and p.lives == Player.LIVES - 1


def test_the_hitbox_is_at_the_back_of_the_ship() -> None:
    world, idle = World(1), InputState({})
    p = world.player
    bullet_at(world, p.x, p.y + 1.0)  # over the nose: misses (and grazes)
    world.step(idle)
    assert not world.events.player_hit and world.grazes == 1
    bullet_at(world, p.x, p.y + Player.HITBOX_Y - 0.6)  # just behind the core: hits
    world.step(idle)
    assert world.events.player_hit


def test_graze_scores_once_per_bullet() -> None:
    world, idle = World(1), InputState({})
    p = world.player
    bullet_at(world, p.x + 1.5, p.hit_y)  # outside the hitbox (0.5 + 0.4), inside the graze ring
    for _ in range(5):
        world.step(idle)
    assert world.grazes == 1 and world.score == World.GRAZE_POINTS and p.lives == Player.LIVES


def test_the_world_plays_on_after_the_last_ship_then_freezes() -> None:
    world, idle = World(1), InputState({})
    for _ in range(Player.LIVES):
        world.player.invulnerable = 0
        bullet_at(world, world.player.x, world.player.hit_y)
        world.step(idle)
    assert not world.player.alive and world.died_at == world.tick and not world.game_over
    for _ in range(World.DEATH_DELAY - 1):
        world.step(idle)
    assert not world.game_over  # the death plays out
    world.step(idle)
    assert world.game_over
    tick = world.tick
    world.step(idle)
    assert world.tick == tick


def test_shots_destroy_an_enemy_score_it_and_stop_its_patterns() -> None:
    world = World(1)
    shoot = InputState(KEYS)
    shoot.held[Action.SHOOT] = True
    p = world.player
    p.immortal = True  # no hits or grazes: the score is the kill alone
    turret = world.spawn(
        Turret(p.x, 0.0, [Ring(count=4, bursts=100, interval=10)], enter=1, hp=5.0)
    )
    for _ in range(120):
        world.step(shoot)
        if not turret.alive:
            break
    assert not turret.alive and world.kills == 1 and world.score == Turret.points
    assert len(world.enemies) == 0
    assert all(task.owner is not turret for task in world.scheduler.tasks)


def test_enemies_off_screen_cannot_be_hit_and_escapes_score_nothing() -> None:
    world = World(1)
    y = world.field.view[3] + 1.5  # above the screen, still inside the shots' bounds
    grunt = world.spawn(Grunt((0.0, y), (0.0, y), (0.0, y), duration=30, passes=1))
    world.shots.spawn(0.0, y, math.pi / 2, 0.0, PINK_ORB)  # parked on top of it
    for _ in range(31):
        world.step(InputState({}))
    assert grunt.escaped and grunt.hp == Grunt.max_hp and world.score == 0
    assert len(world.enemies) == 0


def test_enemy_bodies_hurt() -> None:
    world = World(1)
    p = world.player
    world.spawn(Grunt((p.x, p.hit_y), (p.x, p.hit_y), (p.x, p.hit_y), duration=100))
    world.step(InputState({}))
    assert world.events.player_hit


@pytest.mark.parametrize("name", sorted(set(STAGES) - {"warp"}))
def test_stages_run(name: str) -> None:
    world, idle = World(3, STAGES[name]), InputState({})
    world.player.immortal = True
    most = 0
    for _ in range(1200):
        world.step(idle)
        most = max(most, world.bullets.count)
    assert world.tick == 1200 and most > 0 and len(world.enemies) > 0


def test_patterns_fired_from_a_point_outlive_nothing() -> None:
    world = World(1)
    world.fire(Point(0.0, 0.0), Ring(count=4, bursts=1))
    world.step(InputState({}))
    assert world.scheduler.tasks == []  # one burst, then the script ends


def test_extend_scores_follow_the_table_then_a_fixed_step() -> None:
    first = [World.extend_score(n) for n in range(len(World.EXTENDS) + 2)]
    last = World.EXTENDS[-1]
    assert first == [*World.EXTENDS, last + World.EXTEND_EVERY, last + 2 * World.EXTEND_EVERY]


def test_passing_an_extend_score_earns_one_ship_once() -> None:
    world, idle = World(1), InputState({})
    p = world.player
    world.score = World.EXTENDS[0] - 1
    world.step(idle)
    assert p.lives == Player.LIVES and not world.events.extend
    world.score += 1
    world.step(idle)
    assert p.lives == Player.LIVES + 1 and world.events.extend
    assert world.extended_at == world.tick
    world.step(idle)
    assert p.lives == Player.LIVES + 1 and not world.events.extend


def test_a_big_bonus_can_pass_several_extend_scores_at_once() -> None:
    world = World(1)
    world.score = World.EXTENDS[1]
    world.step(InputState({}))
    assert world.player.lives == Player.LIVES + 2 and world.extends == 2


def test_extends_stop_at_the_most_ships_and_the_spent_score_is_not_banked() -> None:
    world, idle = World(1), InputState({})
    p = world.player
    p.lives = Player.MAX_LIVES
    world.score = World.EXTENDS[0]
    world.step(idle)
    assert p.lives == Player.MAX_LIVES and not world.events.extend and world.extends == 1
    p.lives -= 1
    world.step(idle)
    assert p.lives == Player.MAX_LIVES - 1  # that extend is gone; the next one is still ahead


def test_no_extend_brings_back_a_lost_last_ship() -> None:
    world, idle = World(1), InputState({})
    p = world.player
    p.lives = 1
    bullet_at(world, p.x, p.hit_y)
    world.step(idle)
    assert not p.alive
    world.score = World.EXTENDS[0]
    world.step(idle)
    assert not p.alive and not world.events.extend
