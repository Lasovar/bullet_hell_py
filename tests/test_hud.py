from __future__ import annotations

from bullethell.core.input import InputState
from bullethell.gameplay import power as P
from bullethell.gameplay.enemies import Boss
from bullethell.render.text import POWER, SHIP
from bullethell.scenes.game import GameScene
from bullethell.ui.hud import StageLabel, ships
from test_boss import small_boss
from test_game_scene import FakeRenderer, make_services

IDLE = InputState({})


def hud_text(renderer: FakeRenderer, services) -> list[str]:
    renderer.begin_frame()
    services.scenes.render(renderer, 0.5)
    return list(renderer.text)


def test_the_hud_shows_score_hi_score_lives_grazes_and_power() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stage1")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    world = scene.world
    world.score, world.grazes, world.power = 1234, 7, P.THRESHOLDS[2]
    text = hud_text(renderer, services)
    assert "000001234" in text and "000050000" in text  # the table's best is still higher
    assert SHIP * 3 in text and "7" in text and "L2" in text and "STAGE 1-1" in text
    world.score = 60000
    world.power = P.MAX_POWER
    text = hud_text(renderer, services)
    assert text.count("000060000") == 2 and "MAX" in text  # score, and hi-score follows it


def test_a_boss_gets_a_health_bar_and_the_banner_warns() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stage1")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    world = scene.world
    world.show_banner("WARNING", 30)
    assert "WARNING" in hud_text(renderer, services)
    world.spawn(small_boss(world))
    for _ in range(Boss.ENTER + 2):
        world.step(IDLE)
    text = hud_text(renderer, services)
    assert f"TEST {POWER}" in text and "ONE" in text  # one phase still to come


def test_many_ships_show_as_a_count() -> None:
    assert ships(3) == SHIP * 3 and ships(0) == ""
    assert ships(99) == f"{SHIP}x99" and len(ships(12)) <= 5


def test_an_extra_ship_flashes_extend_in_place_of_the_stage_for_a_while() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stage1")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    world = scene.world
    assert "EXTEND" not in hud_text(renderer, services)
    world.score = world.EXTENDS[0]
    world.step(IDLE)
    world.banner = None  # the opening "STAGE 1-1" banner, not the label
    assert SHIP * 4 in hud_text(renderer, services)
    seen = set()
    for _ in range(StageLabel.EXTEND_SHOWN - 1):
        world.step(IDLE)
        text = hud_text(renderer, services)
        assert "STAGE 1-1" not in text
        seen.add("EXTEND" in text)
    assert seen == {True, False}  # it flashes
    world.step(IDLE)
    text = hud_text(renderer, services)
    assert "EXTEND" not in text and "STAGE 1-1" in text
