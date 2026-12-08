from __future__ import annotations

import pytest

from bullethell.core.input import Action, InputState
from bullethell.gameplay import levels
from bullethell.gameplay.emitters import Point, Script, wait
from bullethell.gameplay.levels import LEVELS, Level, campaign
from bullethell.gameplay.patterns import Ring
from bullethell.gameplay.player import Player
from bullethell.gameplay.warp import Warp
from bullethell.gameplay.world import World

IDLE = InputState({})


def test_warp_ramps_up_holds_and_drops_with_the_flash_at_the_peak() -> None:
    warp = Warp()
    assert warp.amount(5.0) == 0.0 and warp.flash(5.0) == 0.0 and warp.speed_factor(5.0) == 1.0
    warp.begin(100, 1, 0)
    start, peak, end = 100, 100 + Warp.PEAK, 100 + Warp.DURATION
    assert warp.amount(start) == 0.0 and warp.amount(end) == 0.0
    assert warp.amount(peak) == 1.0 and warp.speed_factor(peak) == 1.0 + Warp.BOOST
    assert warp.flash(peak) > 0.99 and warp.flash(start + 30) < 0.01
    ramp = [warp.amount(start + t) for t in range(Warp.PEAK + 1)]
    assert ramp == sorted(ramp)  # never dips on the way up


def warping_world() -> World:
    world = World(1)
    world.fire(Point(0.0, 10.0), Ring(count=12, bursts=1))
    world.step(IDLE)
    world.player.x, world.player.y = 20.0, 10.0
    world.run(world.warp_to(1))
    return world


def test_warp_clears_bullets_switches_level_at_the_peak_and_ends() -> None:
    world = warping_world()
    begun = world.tick
    assert world.warp.active and world.bullets.count == 0
    levels_seen = []
    for _ in range(Warp.DURATION + 2):
        world.step(IDLE)
        levels_seen.append((world.tick - begun, world.level))
    switch = next(t for t, level in levels_seen if level == 1)
    assert switch == Warp.PEAK and not world.warp.active


def test_player_glides_home_cannot_shoot_or_be_hit_during_a_warp() -> None:
    world = warping_world()
    shoot = InputState({})
    shoot.held[Action.SHOOT] = True
    for _ in range(Warp.PEAK):
        world.step(shoot)
        world.fire(Point(world.player.x, world.player.hit_y), Ring(count=8, bursts=1))
    p = world.player
    assert world.shots.count == 0 and p.lives == Player.LIVES
    assert abs(p.x - p.spawn_point[0]) < 0.1 and abs(p.y - p.spawn_point[1]) < 0.1
    assert p.thrust > 0.95  # engines at full


def test_distance_flown_speeds_up_in_a_warp() -> None:
    world = World(1)
    world.step(IDLE)
    cruise = world.distance - world.prev_distance
    assert cruise == pytest.approx(World.CRUISE / 60.0)
    world.run(world.warp_to(1))
    for _ in range(Warp.PEAK):
        world.step(IDLE)
    assert world.distance - world.prev_distance > 50.0 * cruise


def test_campaign_warps_through_every_level_and_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    def quick(w: World) -> Script:
        yield wait(5)

    monkeypatch.setattr(
        levels,
        "LEVELS",
        (Level("a", "violet", quick, "violet"), Level("b", "ember", quick, "ember")),
    )
    world = World(2, campaign)
    world.player.immortal = True
    seen: list[tuple[int, int]] = []
    for _ in range(1600):
        world.step(IDLE)
        if not seen or seen[-1] != (world.loop, world.level):
            seen.append((world.loop, world.level))
    assert seen[:3] == [(0, 0), (0, 1), (1, 0)]
    assert world.score >= 2 * levels.CLEAR_BONUS


def test_every_level_names_a_known_sky() -> None:
    from bullethell.scenes.skies import SKIES

    assert all(level.sky in SKIES for level in LEVELS)
