"""Level scripts: coroutines (run by the world's scheduler) that spawn enemies over time. A
level's script returns once its last wave is cleared (``levels.campaign`` strings them together).

Positions are fractions of the playfield (``hw``, ``hh`` = half width/height), so the scripts
follow the field's size; enemies enter from above the top of the screen.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from bullethell.gameplay.emitters import Script, until, wait
from bullethell.gameplay.enemies import Grunt, Turret
from bullethell.gameplay.patterns import AimedBurst, Converge, Ring, Spiral
from bullethell.gameplay.power import MAX_POWER
from bullethell.gameplay.styles import (
    CYAN_NEEDLE,
    CYAN_ORB,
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
    """Swooping grunt waves, a turret pair, then a mixed finale."""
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


def level_two(w: World) -> Script:
    """A turret line, swoops crossing from both sides at once, then a converging pair."""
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
