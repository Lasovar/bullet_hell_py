from __future__ import annotations

import math

import numpy as np

from bullethell.audio.music import SONGS
from bullethell.core.input import InputState
from bullethell.gameplay import bosses
from bullethell.gameplay.emitters import Emitter, Point, until
from bullethell.gameplay.enemies import Boss, Hover, Patrol, Phase, Still
from bullethell.gameplay.levels import LEVELS, STAGES
from bullethell.gameplay.patterns import Petals, Ring, Wave
from bullethell.gameplay.styles import PINK_ORB, PLAYER_SHOT
from bullethell.gameplay.world import World
from bullethell.scenes.game import GameScene
from bullethell.scenes.skies import SKIES
from test_game_scene import FakeRenderer, make_services

IDLE = InputState({})


def small_boss(w: World) -> Boss:
    phases = (
        Phase("ONE", 10.0, (Ring(count=8, bursts=1, interval=10),), Still(), rest=5, bonus=100),
        Phase("TWO", 20.0, (Ring(count=8, bursts=1, interval=10),), Hover(), rest=5, bonus=200),
    )
    return Boss("TEST", phases, (0.0, 10.0), start_y=w.field.entry_y)


def fight(world: World) -> Boss:
    boss = world.spawn(small_boss(world))
    world.player.immortal = True
    return boss


def test_movements_start_at_home() -> None:
    for movement in (Hover(), Patrol(), Still()):
        assert movement.offset(0) == (0.0, 0.0)
    assert Patrol(20.0).offset(120)[0] == 20.0 * math.sin(2 * math.pi * 120 / 480)


def test_a_boss_enters_untouchable_then_fights_its_phases_in_turn() -> None:
    world = World(1)
    boss = fight(world)
    world.step(IDLE)
    assert boss.state == "enter" and not boss.hit(5.0) and boss.hp == 10.0
    for _ in range(Boss.ENTER):
        world.step(IDLE)
    assert boss.state == "fight" and (boss.x, boss.y) == (0.0, 10.0)
    for _ in range(20):
        world.step(IDLE)
    assert world.bullets.count > 0  # phase one is firing
    assert boss.hp_fraction == 1.0 and boss.phases_left == 1

    assert not boss.hit(10.0)  # out of hit points, but there is another phase
    score = world.score
    world.step(IDLE)
    assert boss.state == "break" and world.events.boss_break and boss.breaks == 1
    assert world.bullets.count == 0 and world.events.cleared.shape[1] > 0  # wiped, as glints
    assert world.score == score + 100 and boss.hp_fraction == 0.0
    assert not boss.hit(50.0)  # untouchable between phases
    for _ in range(Boss.BREAK):
        world.step(IDLE)
    assert boss.state == "fight" and boss.phase.name == "TWO" and boss.hp == 20.0
    assert boss.phases_left == 0 and world.boss is boss


def step_until_fired(world: World, limit: int = 300) -> int:
    """Steps until the enemy bullet count changes; returns the new count."""
    count = world.bullets.count
    for _ in range(limit):
        world.step(IDLE)
        if world.bullets.count != count:
            return world.bullets.count
    raise AssertionError("nothing fired")


def test_under_patterns_fire_alongside_the_phase_until_it_breaks() -> None:
    world = World(1)
    ring, under = Ring(count=8, bursts=1), Ring(count=5, bursts=1)
    phases = (
        Phase("ONE", 10.0, (ring,), Still(), rest=5, under=(under,)),
        Phase("TWO", 20.0, (ring,), Still(), rest=5),
    )
    boss = world.spawn(Boss("TEST", phases, (0.0, 10.0), start_y=world.field.entry_y))
    world.player.immortal = True
    assert step_until_fired(world) == 8 + 5  # both start with the phase
    assert step_until_fired(world) == 2 * (8 + 5)  # and repeat, each on its own loop
    assert not boss.hit(10.0)
    world.step(IDLE)
    assert boss.state == "break" and world.bullets.count == 0
    assert step_until_fired(world) == 8  # phase two has no under pattern: it stopped
    assert boss.phase.name == "TWO"


def test_the_last_phase_destroys_the_boss_and_it_drops_its_items() -> None:
    world = World(1)
    boss = fight(world)
    for _ in range(Boss.ENTER + 2):
        world.step(IDLE)
    boss.phase_index = 1
    boss.hp = 0.5
    world.shots.spawn(np.array([boss.x]), boss.y - 0.5, math.pi / 2, 1.0, PLAYER_SHOT)
    world.step(IDLE)
    assert not boss.alive and world.boss is None and world.events.destroyed == [boss]
    assert world.items.count == sum(Boss.drops)
    assert world.score >= Boss.points


def test_the_boss_fight_script_warns_then_waits_for_the_kill() -> None:
    def stage(w: World):
        yield from bosses.boss_fight(w, small_boss)
        w.show_banner("DONE")
        yield until(lambda: False)

    world = World(1, stage)
    world.step(IDLE)
    assert world.events.banner == "WARNING" and world.boss is None
    for _ in range(bosses.WARNING_TICKS + 1):
        world.step(IDLE)
    boss = world.boss
    assert boss is not None
    boss.alive = False
    world.step(IDLE)
    world.step(IDLE)
    assert world.banner is not None and world.banner[0] == "DONE"


def test_every_boss_has_phases_and_every_level_a_sky_and_a_song() -> None:
    world = World(1)
    for make in (bosses.warden, bosses.furnace, bosses.leviathan):
        boss = make(world)
        assert len(boss.phases) >= 3 and all(p.hp > 0 and p.patterns for p in boss.phases)
    assert len(LEVELS) == 3 and "stage3" in STAGES
    for level in LEVELS:
        assert level.sky in SKIES and level.music in SONGS


def test_petals_alternate_their_curve_and_waves_weave() -> None:
    world = World(1)
    e = Emitter(world, Point(0.0, 0.0))
    task = world.run(Petals(count=6, rings=2, interval=3, curve=0.5).run(e))
    world.scheduler.run()
    assert world.bullets.count == 6 and np.all(world.bullets.ang_vel[:6] == 0.5)
    for _ in range(3):
        world.scheduler.advance()
        world.scheduler.run()
    assert world.bullets.count == 12 and np.all(world.bullets.ang_vel[6:12] == -0.5)
    assert task.done
    world.bullets.clear()
    world.run(Wave(count=2, volleys=2, interval=1, mirror=True, style=PINK_ORB).run(e))
    world.scheduler.run()
    assert world.bullets.count == 4  # a fan and its mirror


def test_the_boss_brings_its_song_and_breaks_rattle_the_screen() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stage1")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    world = scene.world
    boss = fight(world)
    for _ in range(Boss.ENTER + 30):
        services.scenes.update(IDLE)
    assert services.audio.song == "boss"
    boss.hit(10.0)
    services.scenes.update(IDLE)
    assert services.audio.played[-1] == "explode_big"
    assert scene.view.effects.pool.count > 0  # the wiped bullets glint
