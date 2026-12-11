"""The in-game HUD, built from widgets that read the world every frame.

Two rows above the field (``HUD_STRIP`` UI pixels): score, stage (``EXTEND`` flashing in its
place when the score has just earned a ship) and hi-score; then the ships left, grazes and the
power gauge. Inside the top of the field, while a boss is up, its bar: name, a diamond per
phase still to come, health, and the phase's name. The world's banner ("STAGE 1-1", "WARNING",
...) in the middle.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from bullethell.gameplay import power as P
from bullethell.render.text import GLYPH_PX, POWER, SHIP
from bullethell.ui.widget import (
    DANGER,
    DIM,
    LABEL,
    TITLE,
    VALUE,
    Canvas,
    HealthBar,
    Label,
    Widget,
    pulse,
)

if TYPE_CHECKING:
    from bullethell.core.scores import HighScores
    from bullethell.gameplay.world import World

MARGIN = 12.0  # UI px from the screen's sides
ROW1, ROW2 = 3.0, 14.0  # UI px from the top
SHIP_COLOR = (0.85, 0.9, 1.0, 1.0)
MAX_SHIP_ICONS = 5  # more ships than this show as a count (room before GRAZE)


def ships(n: int) -> str:
    """Ships left as icons, or one icon and a count when there are many (playtest runs)."""
    return SHIP * n if n <= MAX_SHIP_ICONS else f"{SHIP}x{min(n, 99)}"


POWER_COLOR = (1.0, 0.7, 0.2, 1.0)
POWER_CELLS = 10
BOSS_Y = 31.0  # the boss's name row, just inside the field; its bar below
BOSS_CELLS = 30


class BossBar(Widget):
    """The boss's name and phases to come, its health, and the current phase's name."""

    def __init__(self, world: World) -> None:
        super().__init__(0.5, BOSS_Y)
        self.world = world
        self.bar = HealthBar(self._fraction, 0.5, BOSS_Y + 10.0, cells=BOSS_CELLS, color=DANGER)

    def _fraction(self) -> float:
        boss = self.world.boss
        return boss.hp_fraction if boss is not None else 0.0

    def draw(self, canvas: Canvas, time: float) -> None:
        boss = self.world.boss
        if boss is None:
            return
        left = canvas.x(0.5) - BOSS_CELLS * GLYPH_PX / 2.0
        name = f"{boss.name} {POWER * boss.phases_left}"
        canvas.text(name, left, BOSS_Y, color=TITLE)
        if boss.state == "fight":
            phase = boss.phase.name
            canvas.text(phase, left + BOSS_CELLS * GLYPH_PX, BOSS_Y, color=LABEL, align=1.0)
        self.bar.draw(canvas, time)


class Hud:
    def __init__(self, world: World, scores: HighScores) -> None:
        self.world = world
        w = world
        right = -MARGIN
        self.widgets: list[Widget] = [
            Label("SCORE", 0.0, ROW1, dx=MARGIN, align=0.0, color=LABEL),
            Label(lambda: f"{w.score:09d}", 0.0, ROW1, dx=MARGIN + 6 * GLYPH_PX, align=0.0,
                  color=VALUE),
            StageLabel(w),
            Label(lambda: f"{max(scores.best, w.score):09d}", 1.0, ROW1, dx=right, align=1.0,
                  color=VALUE),
            Label("HI", 1.0, ROW1, dx=right - 10 * GLYPH_PX, align=1.0, color=LABEL),
            Label(lambda: ships(w.player.lives), 0.0, ROW2, dx=MARGIN, align=0.0,
                  color=SHIP_COLOR),
            Label("GRAZE", 0.0, ROW2, dx=MARGIN + 6 * GLYPH_PX, align=0.0, color=LABEL),
            Label(lambda: f"{w.grazes}", 0.0, ROW2, dx=MARGIN + 12 * GLYPH_PX, align=0.0,
                  color=VALUE),
            Label("POWER", 1.0, ROW2, dx=right - (POWER_CELLS + 5) * GLYPH_PX, align=1.0,
                  color=LABEL),
            HealthBar(lambda: w.power / P.MAX_POWER, 1.0, ROW2,
                      dx=right - 4 * GLYPH_PX, align=1.0, cells=POWER_CELLS, color=POWER_COLOR),
            PowerLevel(w, 1.0, ROW2, dx=right, align=1.0),
            BossBar(w),
            Banner(w),
        ]  # fmt: skip

    def draw(self, canvas: Canvas, time: float) -> None:
        for widget in self.widgets:
            if widget.visible:
                widget.draw(canvas, time)


class PowerLevel(Widget):
    """The shot level next to the gauge: ``L2``, or a pulsing ``MAX``."""

    def __init__(self, world: World, x: float, y: float, *, dx: float, align: float) -> None:
        super().__init__(x, y, dx=dx, align=align)
        self.world = world

    def draw(self, canvas: Canvas, time: float) -> None:
        level = self.world.power_level
        full = self.world.power >= P.MAX_POWER
        text, color = ("MAX", pulse(POWER_COLOR, time, rate=6.0)) if full else (f"L{level}", VALUE)
        canvas.text(text, canvas.x(self.x, self.dx), self.y, color=color, align=self.align)


class StageLabel(Widget):
    """The stage (``STAGE 1-2``); for a while after the score earns a ship, ``EXTEND`` flashes in
    its place (the one spot of the strip with room at any window shape)."""

    EXTEND_SHOWN = 180  # ticks

    def __init__(self, world: World) -> None:
        super().__init__(0.5, ROW1)
        self.world = world

    def draw(self, canvas: Canvas, time: float) -> None:
        w, x = self.world, canvas.x(self.x)
        if w.extended_at is not None and w.tick - w.extended_at < self.EXTEND_SHOWN:
            if int(time * 8.0) % 2 == 0:
                canvas.text("EXTEND", x, self.y, color=SHIP_COLOR, align=0.5)
            return
        canvas.text(f"STAGE {w.loop + 1}-{w.level + 1}", x, self.y, color=LABEL, align=0.5)


class Banner(Widget):
    """The world's banner, big in the middle of the field; WARNING blinks red."""

    def __init__(self, world: World) -> None:
        super().__init__(0.5, 100.0)
        self.world = world

    def draw(self, canvas: Canvas, time: float) -> None:
        banner = self.world.banner
        if banner is None:
            return
        text = banner[0]
        warning = text == "WARNING"
        if warning and int(time * 4.0) % 2:
            return
        color = DANGER if warning else VALUE
        canvas.text(text, canvas.x(0.5), self.y, scale=3, color=color, align=0.5)
        if warning:
            canvas.text("A BOSS APPROACHES", canvas.x(0.5), self.y + 30.0, color=DIM, align=0.5)
