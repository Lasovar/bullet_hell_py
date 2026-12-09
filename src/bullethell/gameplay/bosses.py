"""The bosses that end each level: phases of patterns (``Boss``/``Phase``), and the fight's
script (``boss_fight``). Data, like the wave scripts."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from bullethell.gameplay.emitters import Script, until, wait
from bullethell.gameplay.enemies import Boss, Hover, Patrol, Phase, Still
from bullethell.gameplay.patterns import AimedBurst, Converge, Petals, Ring, Spiral, Wave
from bullethell.gameplay.styles import (
    GOLD_NEEDLE,
    GOLD_ORB,
    PINK_NEEDLE,
    PINK_ORB,
    VIOLET_ORB,
)

if TYPE_CHECKING:
    from bullethell.gameplay.world import World

WARNING_TICKS = 150


def boss_fight(w: World, make: Callable[[World], Boss]) -> Script:
    """Once the field is clear: a warning, then the boss; returns when it is destroyed."""
    yield until(lambda: len(w.enemies) == 0)
    w.show_banner("WARNING", WARNING_TICKS)
    yield wait(WARNING_TICKS)
    boss = w.spawn(make(w))
    yield until(lambda: not boss.alive)


def _boss(w: World, name: str, phases: tuple[Phase, ...], tint) -> Boss:
    home = (0.0, 0.5 * w.field.half_height)
    return Boss(name, phases, home, start_y=w.field.entry_y, tint=tint)


def warden(w: World) -> Boss:
    """Level 1: three phases, each readable on its own: twisting petals that open out and fly
    off, with an aimed fan; three needle streams swaying together (the lanes between them never
    close); then a turning crown of spirals."""
    return _boss(
        w,
        "WARDEN",
        (
            Phase(
                "PETAL STORM",
                1100.0,
                (Petals(count=12, speed=11.0, curve=0.6, bend=40, rings=6, interval=22,
                        style=PINK_ORB, second=VIOLET_ORB),
                 AimedBurst(count=3, spread=0.35, speed=15.0, rows=2, row_speed=4.0, bursts=3,
                            interval=18)),
                Hover(8.0, 2.5, 300),
                rest=40,
            ),
            Phase(
                "NEEDLE WEAVE",
                1300.0,
                (Wave(count=3, spread=0.6, speed=15.0, amplitude=0.5, period=240, volleys=30,
                      interval=6, mirror=False),
                 AimedBurst(count=3, spread=0.5, speed=16.0, rows=2, bursts=2, interval=24)),
                Patrol(20.0, 3.0, 600),
                under=(Ring(count=16, speed=10.0, bursts=2, interval=45, style=VIOLET_ORB),),
            ),
            Phase(
                "CROWN OF THORNS",
                1500.0,
                (Spiral(arms=5, speed=12.0, turn=0.17, interval=7, volleys=45,
                        style=GOLD_NEEDLE),
                 Ring(count=20, speed=10.0, bursts=3, interval=30, style=PINK_ORB)),
                Hover(5.0, 2.0, 240),
            ),
        ),
        (1.0, 0.35, 0.8),
    )  # fmt: skip


def furnace(w: World) -> Boss:
    """Level 2: four phases of molten gold and pink."""
    return _boss(
        w,
        "FURNACE",
        (
            Phase(
                "SLAG RAIN",
                1400.0,
                (Converge(count=16, speed=20.0, bursts=3, style=GOLD_ORB),
                 Ring(count=20, speed=13.0, bursts=3, interval=26, aimed=True, style=PINK_ORB)),
                Hover(10.0, 2.0, 360),
            ),
            Phase(
                "BELLOWS",
                1400.0,
                (Wave(count=4, spread=0.6, speed=15.0, amplitude=0.5, period=240, volleys=26,
                      interval=12, style=GOLD_NEEDLE),),
                Patrol(24.0, 3.0, 600),
            ),
            Phase(
                "SOLAR FLARE",
                1700.0,
                (Petals(count=16, speed=12.0, curve=0.45, bend=50, rings=8, interval=14,
                        style=GOLD_ORB, second=PINK_ORB),
                 AimedBurst(count=5, spread=0.8, speed=19.0, rows=2, bursts=3, interval=20,
                            style=PINK_NEEDLE)),
                Hover(6.0, 3.0, 280),
            ),
            Phase(
                "MELTDOWN",
                2000.0,
                (Spiral(arms=5, speed=12.0, turn=0.19, interval=6, volleys=60, curve=0.25,
                        bend=60, counter=PINK_NEEDLE, style=GOLD_NEEDLE),
                 Converge(count=18, speed=20.0, bursts=2, style=VIOLET_ORB)),
                Still(),
            ),
        ),
        (1.0, 0.55, 0.2),
    )  # fmt: skip


def leviathan(w: World) -> Boss:
    """Level 3: four phases; no cyan, so its bullets stand out against the teal sky."""
    return _boss(
        w,
        "LEVIATHAN",
        (
            Phase(
                "TIDE",
                1300.0,
                (Wave(count=3, spread=0.5, speed=15.0, amplitude=0.55, period=260, volleys=30,
                      interval=12, style=PINK_NEEDLE),),
                Patrol(26.0, 3.0, 600),
            ),
            Phase(
                "UNDERTOW",
                1700.0,
                (Converge(count=18, speed=20.0, bursts=4, interval=34, style=VIOLET_ORB),
                 Petals(count=14, speed=12.0, rings=8, interval=14, style=PINK_ORB,
                        second=GOLD_ORB)),
                Hover(8.0, 3.0, 300),
            ),
            Phase(
                "MAELSTROM",
                1900.0,
                (Spiral(arms=5, speed=12.0, turn=0.19, interval=6, volleys=60, curve=0.35,
                        bend=60, counter=GOLD_NEEDLE, style=PINK_NEEDLE),),
                Still(),
            ),
            Phase(
                "ABYSS",
                2400.0,
                (Ring(count=26, speed=11.0, bursts=4, interval=22, style=VIOLET_ORB),
                 AimedBurst(count=7, spread=1.0, speed=20.0, rows=2, bursts=3, interval=18),
                 Petals(count=18, speed=11.0, curve=0.5, rings=6, interval=16, style=PINK_ORB)),
                Hover(10.0, 3.0, 360),
            ),
        ),
        (0.3, 1.0, 0.85),
    )  # fmt: skip
