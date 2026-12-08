"""Level scripts: coroutines (run by the world's scheduler) that spawn enemies over time. A
level's script returns once its last wave is cleared (``levels.campaign`` strings them together).

Positions are fractions of the playfield (``hw``, ``hh`` = half width/height), so the scripts
follow the field's size; enemies enter from above the top of the screen.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from bullethell.gameplay.bosses import boss_fight, furnace, leviathan, warden
from bullethell.gameplay.emitters import Script, until, wait
from bullethell.gameplay.enemies import Grunt, Turret
from bullethell.gameplay.patterns import AimedBurst, Converge, Petals, Ring, Spiral, Wave
from bullethell.gameplay.power import MAX_POWER
from bullethell.gameplay.styles import (
    CYAN_NEEDLE,
    CYAN_ORB,
    GOLD_NEEDLE,
    GOLD_ORB,
    PINK_NEEDLE,
    PINK_ORB,
    VIOLET_ORB,
)

if TYPE_CHECKING:
    from bullethell.gameplay.world import World


def _top(w: World) -> float:
    return w.field.entry_y


def _swoop(
    w: World, count: int, side: float, *, gap: int = 16, fire_at: tuple[int, ...] = (45,)
) -> Script:
    """``count`` grunts dive in from the top on one side (``side`` -1 left, +1 right), sweep
    across the lower field and leave over the other side, each firing an aimed burst; they
    come back the way they left, again and again, until shot down."""
    hw, hh = w.field.half_width, w.field.half_height
    burst = AimedBurst(bursts=1)
    for i in range(count):
        w.spawn(
            Grunt(
                (side * (0.55 * hw - i * 1.2), _top(w)),
                (side * 0.1 * hw, -0.75 * hh),
                (-side * (w.field.view[2] + 6.0), 0.55 * hh),  # off the side of the screen
                fire_at=fire_at,
                pattern=burst,
            )
        )
        yield wait(gap)


def no_enemies(w: World) -> Callable[[], bool]:
    return lambda: len(w.enemies) == 0


def level_one(w: World) -> Script:
    """Swooping grunt waves, a turret pair, a mixed finale, then the Warden."""
    hw, hh = w.field.half_width, w.field.half_height
    yield from _swoop(w, 5, -1.0)
    yield wait(30)
    yield from _swoop(w, 5, 1.0)
    yield until(no_enemies(w))

    spiral = Spiral(counter=PINK_NEEDLE, volleys=40)
    rings = Ring(bursts=3, style=GOLD_ORB)
    w.spawn(Turret(-0.45 * hw, 0.45 * hh, [spiral, rings], start_y=_top(w)))
    w.spawn(Turret(0.45 * hw, 0.45 * hh, [rings, spiral], start_y=_top(w)))
    yield wait(150)
    yield from _swoop(w, 4, -1.0, gap=20)
    yield until(no_enemies(w))

    finale = [Converge(bursts=3), Ring(count=22, bursts=3, style=CYAN_ORB)]
    w.spawn(Turret(0.0, 0.4 * hh, finale, start_y=_top(w)))
    for _ in range(3):
        yield wait(100)
        yield from _swoop(w, 3, 1.0, gap=18)
        yield wait(40)
        yield from _swoop(w, 3, -1.0, gap=18)
    yield until(no_enemies(w))
    yield from boss_fight(w, warden)


def level_two(w: World) -> Script:
    """A turret line, swoops crossing from both sides at once, a converging pair, then the
    Furnace."""
    hw, hh = w.field.half_width, w.field.half_height
    sides = [Ring(count=16, bursts=4, interval=36, aimed=True, style=VIOLET_ORB)]
    middle = [Spiral(arms=4, turn=-0.22, volleys=45, style=CYAN_NEEDLE)]
    for x, y, patterns in ((-0.6, 0.5, sides), (0.0, 0.62, middle), (0.6, 0.5, sides)):
        w.spawn(Turret(x * hw, y * hh, patterns, start_y=_top(w)))
        yield wait(40)
    yield until(no_enemies(w))

    for _ in range(3):
        w.run(_swoop(w, 4, -1.0, gap=14))
        yield from _swoop(w, 4, 1.0, gap=14)
        yield wait(60)
    yield until(no_enemies(w))

    pair = [Converge(count=12, bursts=4, style=PINK_ORB), Ring(bursts=2, style=GOLD_ORB)]
    w.spawn(Turret(-0.3 * hw, 0.42 * hh, pair, start_y=_top(w)))
    w.spawn(Turret(0.3 * hw, 0.42 * hh, pair[::-1], start_y=_top(w)))
    yield wait(120)
    yield from _swoop(w, 5, 1.0, gap=16)
    yield until(no_enemies(w))
    yield from boss_fight(w, furnace)


def level_three(w: World) -> Script:
    """Weaving turrets over crossing swoops, a line of petal turrets, a finale, then the
    Leviathan. No cyan bullets: they would melt into the teal sky."""
    hw, hh = w.field.half_width, w.field.half_height
    weave = [
        Wave(count=2, spread=0.3, speed=18.0, amplitude=0.7, volleys=36, interval=6,
             style=PINK_NEEDLE)
    ]  # fmt: skip
    w.spawn(Turret(-0.5 * hw, 0.5 * hh, weave, start_y=_top(w)))
    w.spawn(Turret(0.5 * hw, 0.5 * hh, weave, start_y=_top(w)))
    yield wait(90)
    yield from _swoop(w, 5, -1.0, gap=14)
    yield from _swoop(w, 5, 1.0, gap=14)
    yield until(no_enemies(w))

    petals = [Petals(count=12, speed=13.0, rings=6, interval=18, style=GOLD_ORB, second=PINK_ORB)]
    for x in (-0.6, -0.2, 0.2, 0.6):
        w.spawn(Turret(x * hw, 0.55 * hh, petals, start_y=_top(w), rest=50))
        yield wait(30)
    for _ in range(2):
        w.run(_swoop(w, 4, -1.0, gap=12))
        yield from _swoop(w, 4, 1.0, gap=12)
        yield wait(90)
    yield until(no_enemies(w))

    finale = [
        Converge(count=16, bursts=3, style=VIOLET_ORB),
        AimedBurst(count=5, spread=0.8, rows=3, bursts=3, style=GOLD_NEEDLE),
    ]
    w.spawn(Turret(0.0, 0.45 * hh, finale, start_y=_top(w)))
    for _ in range(3):
        yield wait(80)
        w.run(_swoop(w, 3, -1.0, gap=16))
        yield from _swoop(w, 3, 1.0, gap=16)
    yield until(no_enemies(w))
    yield from boss_fight(w, leviathan)


def stress(w: World) -> Script:
    """Benchmark load (PLAN §7): 50 turrets that never leave or die, keeping about 5000 enemy
    bullets alive; the player autofires and cannot be hit."""
    w.player.immortal = True
    w.player.autofire = True
    w.power = MAX_POWER  # full volleys, homing shots included
    hw, hh = w.field.half_width, w.field.half_height
    ring = Ring(count=20, bursts=1, style=PINK_ORB)
    for row in range(5):
        for col in range(10):
            x = -hw + 3.0 + col * (2.0 * hw - 6.0) / 9.0
            y = hh - 3.0 - row * 3.5
            w.spawn(Turret(x, y, [ring], start_y=_top(w), hold=None, rest=42, hp=float("inf")))
            yield None
