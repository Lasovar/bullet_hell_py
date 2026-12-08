"""Game-over overlay: the run below stays on screen, frozen, until retry or quit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from bullethell.core.input import Action, InputState
from bullethell.render.renderer import Renderer
from bullethell.render.text import GLYPH_PX, ui_pixel
from bullethell.scenes.scene import Scene

if TYPE_CHECKING:
    from bullethell.game import Services
    from bullethell.scenes.game import GameScene


class GameOverScene(Scene):
    blocks_update = True
    draws_below = True

    HINT = "Enter retry    Q quit"

    def __init__(self, services: Services, game: GameScene) -> None:
        super().__init__(services)
        self.game = game

    def update(self, input: InputState) -> None:  # noqa: A002
        if input.pressed(Action.CONFIRM) or input.pressed(Action.SHOOT):
            self.game.restart()
            self.services.scenes.pop()
        elif input.pressed(Action.QUIT) or input.pressed(Action.BACK):
            self.services.quit_requested = True

    def render(self, renderer: Renderer, alpha: float) -> None:
        width, height = renderer.size
        unit = GLYPH_PX * ui_pixel(height)  # one glyph = 8 scanlines
        lines = [
            ("GAME OVER", unit * 4, (1.0, 0.25, 0.4, 1.0)),
            (f"SCORE {self.game.world.score}", unit * 2, (1.0, 0.95, 0.5, 1.0)),
            (self.HINT, unit, (0.85, 0.9, 1.0, 1.0)),
        ]
        y = height * 0.38
        for text, size, color in lines:
            renderer.draw_text(text, (width - len(text) * size) / 2, y, size=size, color=color)
            y += size * 1.8
