"""UI widgets drawn with the bitmap font: labels, menus and their rows, the score table, bars.

Layout is in UI pixels of the 240-line screen (one glyph = 8 UI px = 8 CRT scanlines), so every
font pixel lands on a scanline. A widget's ``x`` is a fraction of the screen width (0 left,
1 right) plus ``dx`` UI pixels, because the width in UI pixels follows the window's aspect;
``align`` says which part of the widget sits there (0 its left edge, 0.5 its centre, 1 its
right edge). ``y`` is UI pixels from the top.

Cold path: a few dozen widgets, drawn once a frame through ``Renderer.draw_text``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from bullethell.core.input import GAMEPAD, Action
from bullethell.core.scores import NAME_LENGTH, NAME_LETTERS
from bullethell.render.text import ARROW, BAR_PARTS, BLOCK, GLYPH_PX, UI_LINES, ui_pixel

if TYPE_CHECKING:
    from bullethell.core.input import InputState
    from bullethell.core.scores import ScoreEntry
    from bullethell.render.renderer import Renderer

Color = tuple[float, float, float, float]

# The UI palette: cool labels, warm values, a gold highlight that pulses.
LABEL: Color = (0.55, 0.62, 1.0, 1.0)
VALUE: Color = (1.0, 0.95, 0.55, 1.0)
TITLE: Color = (1.0, 0.78, 0.25, 1.0)
NORMAL: Color = (0.72, 0.78, 1.0, 1.0)
HIGHLIGHT: Color = (1.0, 0.95, 0.45, 1.0)
DIM: Color = (0.4, 0.45, 0.65, 1.0)
DANGER: Color = (1.0, 0.3, 0.42, 1.0)


def pulse(color: Color, time: float, rate: float = 5.0, depth: float = 0.25) -> Color:
    """``color`` breathing in brightness over time (selected rows, prompts)."""
    k = 1.0 + depth * math.sin(time * rate)
    return (color[0] * k, color[1] * k, color[2] * k, color[3])


class Canvas:
    """The UI screen of one frame: ``width`` x 240 UI pixels over the renderer's output."""

    def __init__(self, renderer: Renderer) -> None:
        width, height = renderer.size
        self.renderer = renderer
        self.unit = ui_pixel(height)  # output pixels per UI pixel
        self.width = width / self.unit
        self.height = float(UI_LINES)

    def x(self, anchor: float, offset: float = 0.0) -> float:
        return anchor * self.width + offset

    def text(
        self,
        text: str,
        x: float,
        y: float,
        *,
        scale: int = 1,
        color: Color = NORMAL,
        align: float = 0.0,
    ) -> float:
        """One line with ``align`` of it at x (UI px); returns its left edge. Positions snap to
        whole UI pixels, so glyph pixels stay on scanlines."""
        size = GLYPH_PX * scale
        left = round(x - len(text) * size * align)
        u = self.unit
        self.renderer.draw_text(text, left * u, round(y) * u, size=size * u, color=color)
        return left

    def panel(self, x: float, y: float, width: float, height: float, color: Color) -> None:
        """A filled rectangle (UI px), from solid font cells as tall as the panel: whole cells,
        then a partly filled one for the rest, so translucent panels never overlap themselves."""
        if width <= 0.0 or height <= 0.0:
            return
        cells, rest = divmod(width, height)
        run = BLOCK * int(cells)
        part = round(rest / height * 8.0)
        if part >= 8:
            run += BLOCK
        elif part > 0:
            run += BAR_PARTS[part - 1]
        u = self.unit
        self.renderer.draw_text(run, x * u, y * u, size=height * u, color=color)

    def dim(self, amount: float) -> None:
        """Darken everything drawn so far (overlays over the game: pause, game over)."""
        self.panel(0.0, 0.0, self.width, self.height, (0.0, 0.0, 0.0, amount))


class Widget(ABC):
    """Something on the UI screen. Interactive widgets also take input through ``handle``."""

    def __init__(self, x: float = 0.5, y: float = 0.0, *, dx: float = 0.0, align: float = 0.5):
        self.x, self.dx, self.y, self.align = x, dx, y, align
        self.visible = True

    def handle(self, input: InputState) -> str | None:  # noqa: A002
        """React to this tick's input; returns what happened (for sounds) or None."""
        return None

    @abstractmethod
    def draw(self, canvas: Canvas, time: float) -> None:
        """Draw at the current layout; ``time`` (seconds) animates highlights."""


class Label(Widget):
    """A line of text; ``text`` may be a function, read every frame (scores, counters)."""

    def __init__(
        self,
        text: str | Callable[[], str],
        x: float = 0.5,
        y: float = 0.0,
        *,
        dx: float = 0.0,
        align: float = 0.5,
        scale: int = 1,
        color: Color = NORMAL,
        blink: bool = False,
    ) -> None:
        super().__init__(x, y, dx=dx, align=align)
        self.text, self.scale, self.color, self.blink = text, scale, color, blink

    def draw(self, canvas: Canvas, time: float) -> None:
        if self.blink and math.sin(time * 6.0) < -0.3:
            return
        text = self.text() if callable(self.text) else self.text
        x = canvas.x(self.x, self.dx)
        canvas.text(text, x, self.y, scale=self.scale, color=self.color, align=self.align)


class Hint(Label):
    """The controls line at the bottom of a screen, for the device used last: ``keys``, or
    ``pad`` with ``{south}``, ``{east}``, ``{west}`` and ``{north}`` naming that gamepad's face
    buttons (A/B/X/Y, CROSS/CIRCLE/...)."""

    def __init__(self, input: InputState, keys: str, pad: str, y: float = 214.0) -> None:  # noqa: A002
        super().__init__(self._text, y=y, color=DIM)
        self.input, self.keys, self.pad = input, keys, pad

    def _text(self) -> str:
        if self.input.device == GAMEPAD:
            return self.pad.format(**self.input.faces)
        return self.keys


class Button(Widget):
    """A menu row: its label, and ``on_select`` to run when chosen. Laid out by its ``Menu``."""

    def __init__(self, label: str, on_select: Callable[[], None] | None = None) -> None:
        super().__init__()
        self.label = label
        self.on_select = on_select
        self.selected = False
        self.scale = 1

    def caption(self) -> str:
        return self.label

    def select(self) -> str | None:
        if self.on_select is not None:
            self.on_select()
        return "select"

    def adjust(self, step: int) -> str | None:  # noqa: ARG002 - only settings adjust
        """Left/right on this row; returns what happened, or None if it ignores them."""
        return None

    def draw(self, canvas: Canvas, time: float) -> None:
        text = self.caption()
        color = pulse(HIGHLIGHT, time) if self.selected else NORMAL
        x = canvas.x(self.x, self.dx)
        left = canvas.text(text, x, self.y, scale=self.scale, color=color, align=self.align)
        if self.selected:
            glyph = GLYPH_PX * self.scale
            canvas.text(ARROW, left - glyph * 1.5, self.y, scale=self.scale, color=color)


class Choice(Button):
    """A setting row, ``LABEL   value``: left/right (or select) steps through ``values``.
    ``get`` and ``put`` read and write the current index."""

    def __init__(
        self,
        label: str,
        values: Sequence[str],
        get: Callable[[], int],
        put: Callable[[int], None],
        *,
        width: int = 22,
    ) -> None:
        super().__init__(label)
        self.values, self.get, self.put, self.width = tuple(values), get, put, width

    def caption(self) -> str:
        value = self.values[self.get()]
        return f"{self.label:<{self.width - len(value) - 4}}< {value} >"

    def select(self) -> str | None:
        return self.adjust(1)

    def adjust(self, step: int) -> str | None:
        self.put((self.get() + step) % len(self.values))
        return "adjust"


class Menu(Widget):
    """Rows of buttons, one selected: up/down move (wrapping), Enter/Z chooses, left/right
    adjusts a setting row. ``handle`` returns "move", "select", "adjust" or None."""

    def __init__(
        self,
        buttons: Sequence[Button],
        x: float = 0.5,
        y: float = 120.0,
        *,
        dx: float = 0.0,
        align: float = 0.5,
        spacing: float = 14.0,
    ) -> None:
        super().__init__(x, y, dx=dx, align=align)
        self.buttons = list(buttons)
        self.spacing = spacing
        self.index = 0

    @property
    def current(self) -> Button:
        return self.buttons[self.index]

    def handle(self, input: InputState) -> str | None:  # noqa: A002
        if input.pressed(Action.UP) or input.pressed(Action.DOWN):
            step = -1 if input.pressed(Action.UP) else 1
            self.index = (self.index + step) % len(self.buttons)
            return "move"
        if input.pressed(Action.LEFT) or input.pressed(Action.RIGHT):
            return self.current.adjust(-1 if input.pressed(Action.LEFT) else 1)
        if input.pressed(Action.CONFIRM) or input.pressed(Action.SHOOT):
            return self.current.select()
        return None

    def draw(self, canvas: Canvas, time: float) -> None:
        for i, button in enumerate(self.buttons):
            button.x, button.dx, button.align = self.x, self.dx, self.align
            button.y = self.y + i * self.spacing
            button.selected = i == self.index
            button.draw(canvas, time)


class ScoreBoard(Widget):
    """The high score table; the row at ``highlight`` (a fresh entry) pulses."""

    def __init__(
        self,
        entries: Callable[[], Sequence[ScoreEntry]],
        x: float = 0.5,
        y: float = 60.0,
        *,
        highlight: int | None = None,
        spacing: float = 12.0,
    ) -> None:
        super().__init__(x, y)
        self.entries, self.highlight, self.spacing = entries, highlight, spacing

    def draw(self, canvas: Canvas, time: float) -> None:
        x = canvas.x(self.x, self.dx)
        header = f"    {'NAME':<5}{'SCORE':>10}  {'STAGE':>5}"
        width = len(header)
        canvas.text(header, x, self.y, color=LABEL, align=0.5)
        for rank, entry in enumerate(self.entries()):
            row = f"{rank + 1:>2}. {entry.name:<5}{entry.score:>10}  {entry.stage:>5}"
            color = TITLE if rank == 0 else NORMAL
            if rank == self.highlight:
                color = pulse(HIGHLIGHT, time, depth=0.4)
            y = self.y + (rank + 1.5) * self.spacing
            canvas.text(f"{row:<{width}}", x, y, color=color, align=0.5)


class HealthBar(Widget):
    """A bar ``cells`` glyphs long filling from the left with ``fraction()`` (0..1), over a dim
    track, to the column (each glyph cell is 8 columns)."""

    def __init__(
        self,
        fraction: Callable[[], float],
        x: float = 0.5,
        y: float = 0.0,
        *,
        dx: float = 0.0,
        align: float = 0.5,
        cells: int = 24,
        color: Color = DANGER,
        track: Color = (0.2, 0.22, 0.35, 1.0),
    ) -> None:
        super().__init__(x, y, dx=dx, align=align)
        self.fraction, self.cells, self.color, self.track = fraction, cells, color, track

    def draw(self, canvas: Canvas, time: float) -> None:
        left = canvas.x(self.x, self.dx) - self.cells * GLYPH_PX * self.align
        canvas.text(BLOCK * self.cells, left, self.y, color=self.track)
        columns = round(max(0.0, min(1.0, self.fraction())) * self.cells * 8)
        full, part = divmod(columns, 8)
        bar = BLOCK * full + (BAR_PARTS[part - 1] if part else "")
        if bar:
            canvas.text(bar, left, self.y, color=self.color)


class NameField(Widget):
    """Arcade name entry: up/down change the letter under the cursor, left/right (or Z and X)
    move between letters, Enter (or Z on the last letter) accepts; then ``done`` is True."""

    def __init__(self, name: str = "AAA", x: float = 0.5, y: float = 0.0, *, scale: int = 2):
        super().__init__(x, y)
        self.scale = scale
        name = name.upper().ljust(NAME_LENGTH)[:NAME_LENGTH]
        self.letters = [NAME_LETTERS.find(c) if c in NAME_LETTERS else 0 for c in name]
        self.cursor = 0
        self.done = False

    @property
    def name(self) -> str:
        return "".join(NAME_LETTERS[i] for i in self.letters)

    def handle(self, input: InputState) -> str | None:  # noqa: A002
        if self.done:
            return None
        if input.pressed(Action.UP) or input.pressed(Action.DOWN):
            step = 1 if input.pressed(Action.UP) else -1
            self.letters[self.cursor] = (self.letters[self.cursor] + step) % len(NAME_LETTERS)
            return "move"
        last = self.cursor == NAME_LENGTH - 1
        if input.pressed(Action.CONFIRM) or (input.pressed(Action.SHOOT) and last):
            self.done = True
            return "select"
        if input.pressed(Action.RIGHT) or input.pressed(Action.SHOOT):
            self.cursor = min(self.cursor + 1, NAME_LENGTH - 1)
            return "move"
        if input.pressed(Action.LEFT) or input.pressed(Action.BOMB) or input.pressed(Action.BACK):
            self.cursor = max(self.cursor - 1, 0)
            return "move"
        return None

    def draw(self, canvas: Canvas, time: float) -> None:
        glyph = GLYPH_PX * self.scale
        step = glyph * 2  # a letter, then a letter-wide gap
        left = canvas.x(self.x, self.dx) - (NAME_LENGTH * step - glyph) * self.align
        for i, letter in enumerate(self.name):
            current = i == self.cursor and not self.done
            color = pulse(HIGHLIGHT, time, rate=8.0, depth=0.4) if current else VALUE
            canvas.text(letter, left + i * step, self.y, scale=self.scale, color=color)
            if current:
                canvas.panel(left + i * step, self.y + glyph + 2, glyph, 2, color)
