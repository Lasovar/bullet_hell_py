from __future__ import annotations

import math

import numpy as np

from bullethell.gameplay.styles import PINK_ORB
from bullethell.gameplay.world import World
from bullethell.tools.playtest import EXPERT, NOVICE, PLAYER, Bot, BotInput, play


def test_the_bot_steps_out_of_a_bullet_aimed_at_it() -> None:
    for skill in (EXPERT, PLAYER, NOVICE):
        world = World(3)
        p = world.player
        angles = math.atan2(-1.0, 0.0) + np.linspace(-0.05, 0.05, 3)  # a tight fan, dead on
        world.bullets.spawn(p.x, p.hit_y + 20.0, angles, 20.0, PINK_ORB)
        bot, inp = Bot(skill), BotInput()
        for _ in range(120):
            bot.decide(world, inp)
            world.step(inp)  # type: ignore[arg-type]
            assert not world.events.player_hit
        assert p.lives == p.LIVES and world.player.firing  # it shoots all along


def test_a_boss_playtest_reports_its_phases() -> None:
    report = play(0, 1, power=80.0, boss_only=True, limit=60 * 30, skill=EXPERT)
    phases = [name for name, _ in report.phases]
    assert phases and phases[0] == "PETAL STORM"
    assert any(s.aiming for s in report.stretches.values())
