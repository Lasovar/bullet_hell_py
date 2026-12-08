"""Stage scripts: coroutines (run by the world's scheduler) that spawn enemies over time.

Coordinates are in the default 40 x 52 playfield (x in -20..20, y in -26..26); enemies enter
from just above the top edge (y = 29).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from bullethell.gameplay.emitters import Script, until, wait
from bullethell.gameplay.enemies import Grunt, Turret
from bullethell.gameplay.patterns import AimedBurst, Converge, Ring, Spiral
from bullethell.gameplay.styles import CYAN_ORB, GOLD_ORB, PINK_NEEDLE, PINK_ORB

if TYPE_CHECKING:
    from bullethell.gameplay.world import Stage, World

TOP = 29.0


def _swoop(
    w: World, count: int, side: float, *, gap: int = 24, fire_at: tuple[int, ...] = (70,)
) -> Script:
    """``count`` grunts dive in from the top on one side (``side`` -1 left, +1 right), sweep
    across the lower field and leave on the other side, each firing an aimed burst."""
    burst = AimedBurst(count=3, spread=0.45, speed=11.0, rows=2, row_speed=3.0, bursts=1)
    for i in range(count):
        w.spawn(
            Grunt(
                (side * (14.0 - i * 0.6), TOP),
                (side * 6.0, -14.0),
                (-side * 25.0, 14.0),
                duration=230,
                fire_at=fire_at,
                pattern=burst,
            )
        )
        yield wait(gap)


def _no_enemies(w: World):
    return lambda: len(w.enemies) == 0


def stage_one(w: World) -> Script:
    """The M3 test stage: swooping grunt waves, a turret pair, then a mixed finale. Loops, with
    a banner between loops."""
    while True:
        w.show_banner(f"STAGE 1-{w.loop + 1}", 120)
        yield wait(90)
        yield from _swoop(w, 6, -1.0)
        yield wait(60)
        yield from _swoop(w, 6, 1.0)
        yield until(_no_enemies(w))

        spiral = Spiral(arms=3, speed=8.0, turn=0.22, interval=5, volleys=72, counter=PINK_NEEDLE)
        rings = Ring(count=28, speed=7.5, bursts=4, interval=24, style=GOLD_ORB)
        w.spawn(Turret(-10.0, 15.0, [spiral, rings], hold=720))
        w.spawn(Turret(10.0, 15.0, [rings, spiral], hold=720))
        yield wait(240)
        yield from _swoop(w, 4, -1.0, gap=28)
        yield until(_no_enemies(w))

        converge = Converge(count=20, bursts=3, interval=55)
        w.spawn(
            Turret(
                0.0, 13.0, [converge, Ring(count=32, speed=6.5, bursts=3, style=CYAN_ORB)], hold=900
            )
        )
        for _ in range(3):
            yield wait(150)
            yield from _swoop(w, 3, 1.0, gap=26)
            yield wait(60)
            yield from _swoop(w, 3, -1.0, gap=26)
        yield until(_no_enemies(w))

        w.show_banner("STAGE CLEAR", 150)
        w.score += 5000
        yield wait(180)
        w.loop += 1


def stress(w: World) -> Script:
    """Benchmark load (PLAN §7): 50 turrets that never leave or die, keeping about 5000 enemy
    bullets alive; the player autofires and cannot be hit."""
    w.player.immortal = True
    w.player.autofire = True
    hw = w.field.half_width
    ring = Ring(count=20, speed=6.0, bursts=1, style=PINK_ORB)
    for row in range(5):
        for col in range(10):
            x = -hw + 2.0 + col * (2.0 * hw - 4.0) / 9.0
            w.spawn(Turret(x, 22.0 - row * 4.0, [ring], hold=None, rest=54, hp=float("inf")))
            yield None


STAGES: dict[str, Stage] = {"stage1": stage_one, "stress": stress}
