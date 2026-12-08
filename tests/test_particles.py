from __future__ import annotations

import math

import numpy as np
import pytest

from bullethell.assets.meshes import MeshLibrary, load_mesh_arrays
from bullethell.core.input import Action, InputState
from bullethell.gameplay.enemies import Turret
from bullethell.gameplay.player import Player
from bullethell.gameplay.pools import ParticlePool
from bullethell.gameplay.styles import PINK_ORB, PLAYER_SHOT
from bullethell.gameplay.world import World
from bullethell.render import particles as P
from bullethell.render.instance import SCALE, YAW, X, Y, Z, new_instances, rotation
from bullethell.scenes import effects as fx
from bullethell.scenes.game import GameScene
from test_game_scene import FakeRenderer, make_services
from test_mesher import mesh

IDLE = InputState({})


def test_particles_expire_by_their_own_life_and_the_drawn_range_shrinks() -> None:
    pool = ParticlePool(8)
    assert pool.spawn(3, x=np.array([1.0, 2.0, 3.0]), y=5.0, life=np.array([2.0, 4.0, 1.0])) == 3
    rows = pool.rows[:3]
    assert rows[:, P.PX].tolist() == [1.0, 2.0, 3.0] and np.all(rows[:, P.PY] == 5.0)
    assert np.all(rows[:, P.BIRTH] == 0.0) and pool.high == 3
    pool.update()  # tick 1: the last slot (life 1) is gone, so the drawn range shrinks
    assert pool.count == 2 and pool.high == 2
    pool.update()
    pool.update()
    assert pool.count == 1 and pool.high == 2  # slot 0 gone, slot 1 (life 4) still drawn
    pool.update()
    assert pool.count == 0 and pool.high == 0


def test_a_full_pool_drops_the_newest_and_clear_hides_everything() -> None:
    pool = ParticlePool(4)
    color = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], np.float32)
    assert pool.spawn(3, x=0.0, y=0.0, color=color) == 3
    assert pool.spawn(3, x=0.0, y=0.0, color=color) == 1  # one slot left
    assert pool.rows[3, P.PR : P.PB + 1].tolist() == [1.0, 0.0, 0.0]  # first of the second batch
    pool.clear()
    assert pool.count == 0 and pool.high == 0 and np.all(pool.rows[:, P.LIFE] == 0.0)


def test_surface_voxels_skip_the_hidden_core() -> None:
    grid = np.ones((3, 3, 3))
    grid[1, 1, 1] = 2  # hidden in the middle: never thrown by a shatter
    voxels = mesh(grid).voxels
    assert voxels.shape == (26, 7)
    assert np.allclose(voxels[:, :3].mean(axis=0), 0.0)  # centred like the mesh
    assert np.abs(voxels[:, :3]).max() == 1.0 and np.all(voxels[:, 6] == 0.0)


def test_built_meshes_carry_their_voxels() -> None:
    player = load_mesh_arrays("player")
    assert player.voxels.dtype == np.float32 and player.voxels.shape[1] == 7
    assert 100 < len(player.voxels) <= int(np.prod(player.size))
    half = np.array(player.size) / 2.0
    assert np.all(np.abs(player.voxels[:, :3]) < half)
    assert len(load_mesh_arrays("cube").voxels) == 1


def test_the_world_reports_where_shots_hit_and_bullets_grazed() -> None:
    world = World(1)
    turret = world.spawn(Turret(0.0, 10.0, [], enter=1))
    world.step(IDLE)
    world.shots.spawn(np.array([0.2]), turret.y - 0.5, math.pi / 2, 1.0, PLAYER_SHOT)
    p = world.player
    world.bullets.spawn(np.array([p.x + 1.5]), p.hit_y, 0.0, 0.0, PINK_ORB)  # inside graze
    world.step(IDLE)
    hits, grazes = world.events.hits, world.events.graze_points
    assert hits.shape == (2, 1) and abs(hits[0, 0] - 0.2) < 0.1
    assert grazes.shape == (2, 1) and grazes[:, 0].tolist() == pytest.approx([p.x + 1.5, p.hit_y])
    world.step(IDLE)
    assert world.events.hits.shape == (2, 0) and world.events.graze_points.shape == (2, 0)


def test_the_world_reports_where_the_ship_was_hit_before_it_respawns() -> None:
    world = World(1)
    p = world.player
    p.x, p.y = 12.0, -5.0
    world.bullets.spawn(np.array([12.0]), p.hit_y, 0.0, 0.0, PINK_ORB)
    world.step(IDLE)
    assert world.events.player_hit and world.events.player_pose is not None
    assert world.events.player_pose[:2] == pytest.approx((12.0, -5.0))
    assert (p.x, p.y) == p.spawn_point  # respawned


class Headless(FakeRenderer):
    pass


def effects() -> fx.Effects:
    renderer = Headless()
    return fx.Effects(renderer, MeshLibrary(renderer))


def test_a_shatter_throws_each_surface_voxel_from_where_it_was_drawn() -> None:
    e = effects()
    pose = new_instances(1)[0]
    pose[X], pose[Y], pose[Z], pose[SCALE], pose[YAW] = 10.0, -4.0, 0.0, 0.3, math.pi / 2
    n = e.shatter("grunt", pose, (5.0, 0.0), fx.ENEMY_SHATTER)
    voxels = e.meshes.voxels("grunt")
    assert n == len(voxels) == e.pool.count
    rows = e.pool.rows[:n]
    expected = (voxels[:, :3] * 0.3) @ rotation(math.pi / 2, 0.0, 0.0).T + (10.0, -4.0, 0.0)
    assert np.allclose(rows[:, P.PX : P.PZ + 1], expected, atol=1e-5)
    outward = rows[:, P.PX : P.PY + 1] - (10.0, -4.0)
    moving_out = np.einsum("ij,ij->i", outward, rows[:, P.VX : P.VY + 1] - (5.0, 0.0))
    assert np.mean(moving_out > 0) > 0.9  # flying apart (the jitter turns a few)
    assert np.all(rows[:, P.STRETCH] == 0.0)  # chunks tumble, they are not streaks
    assert np.allclose(rows[:, P.PR : P.PB + 1], voxels[:, 3:6])  # the model's own colours


def test_bursts_spray_from_every_point() -> None:
    e = effects()
    points = np.array([[0.0, 20.0], [0.0, 5.0]], np.float32)
    n = e.burst(points, fx.HIT_SPARKS, 0.3, direction=-math.pi / 2)
    assert n == 2 * fx.HIT_SPARKS.count
    rows = e.pool.rows[:n]
    assert sorted(set(rows[:, P.PX].tolist())) == [0.0, 20.0]
    assert np.all(rows[:, P.VY] < 0.0)  # sprayed back down, within the spread
    assert np.all(rows[:, P.STRETCH] > 0.0)  # sparks are streaks


def test_kills_and_lost_ships_shatter_in_game_and_draw_as_particles() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stage1")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    world, pool = scene.world, scene.view.effects.pool
    world.player.immortal = True
    shoot = InputState({1: Action.SHOOT})
    shoot.key_event(1, True)
    for _ in range(1200):
        services.scenes.update(shoot)
        if world.kills:
            break
    assert world.kills and pool.count > len(scene.view.meshes.voxels("grunt")) // 2
    renderer.begin_frame()
    services.scenes.render(renderer, 0.25)
    ((mesh, stream, count, time),) = renderer.particle_draws
    assert count == pool.high and time == pool.tick - 1 + 0.25
    assert stream == scene.view.effects.stream.id

    before = pool.count
    world.player.immortal = False
    world.player.invulnerable = 0
    world.bullets.spawn(np.array([world.player.x]), world.player.hit_y, 0.0, 0.0, PINK_ORB)
    services.scenes.update(services.input)
    assert world.player.lives == Player.LIVES - 1
    assert pool.count >= before + len(scene.view.meshes.voxels("player"))
