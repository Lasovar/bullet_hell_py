"""Pause overlay: freezes the scenes below it (they still draw) until resumed."""

from __future__ import annotations

from bullethell.core.input import Action, InputState
from bullethell.render.renderer import Renderer
from bullethell.render.text import GLYPH_PX, ui_pixel
from bullethell.scenes.scene import Scene


class PauseScene(Scene):
    blocks_update = True
    draws_below = True

    TITLE = "PAUSED"
    HINT = "Esc resume    Q quit"

    def update(self, input: InputState) -> None:  # noqa: A002
        if input.pressed(Action.PAUSE) or input.pressed(Action.CONFIRM):
            self.services.scenes.pop()
        elif input.pressed(Action.QUIT) or input.pressed(Action.BACK):
            self.services.quit_requested = True

    def render(self, renderer: Renderer, alpha: float) -> None:
        width, height = renderer.size
        unit = GLYPH_PX * ui_pixel(height)  # one glyph = 8 scanlines
        big, small = unit * 4, unit
        renderer.draw_text(
            self.TITLE,
            (width - len(self.TITLE) * big) / 2,
            height * 0.42 - big / 2,
            size=big,
            color=(1.0, 0.95, 0.3, 1.0),
        )
        renderer.draw_text(
            self.HINT,
            (width - len(self.HINT) * small) / 2,
            height * 0.42 + big,
            size=small,
            color=(0.85, 0.9, 1.0, 1.0),
        )
