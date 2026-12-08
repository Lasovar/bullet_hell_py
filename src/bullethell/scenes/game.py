"""The game: one ``World`` run, its view, the HUD, pause and game over."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from bullethell.core.input import Action, InputState
from bullethell.gameplay.waves import STAGES
from bullethell.gameplay.world import World
from bullethell.render.post.crt import CRTEffect
from bullethell.render.renderer import Renderer
from bullethell.render.text import GLYPH_PX, pixel_scale
from bullethell.scenes.game_over import GameOverScene
from bullethell.scenes.pause import PauseScene
from bullethell.scenes.scene import Scene
from bullethell.scenes.world_view import WorldView

if TYPE_CHECKING:
    from bullethell.game import Services

LABEL = (0.55, 0.62, 1.0, 1.0)
VALUE = (1.0, 0.95, 0.55, 1.0)


class GameScene(Scene):
    def __init__(self, services: Services, stage: str = "stage1") -> None:
        super().__init__(services)
        self.stage = stage
        self.best = 0  # best score this session (persistent high scores come in M7)
        self._game_over_shown = False
        self._layout_key: tuple | None = None
        self._layout = (0.0, 0.0, 0.0, 0.0, 0.0)  # left x, right x, top y, text size, unit
        self._new_world()

    def _new_world(self) -> None:
        s = self.services
        self.world = World(s.settings.seed, STAGES[self.stage])
        self.view = WorldView(s.renderer, s.meshes, self.world)

    def restart(self) -> None:
        self.view.close()
        self._new_world()
        self._game_over_shown = False
        self._layout_key = None

    def exit(self) -> None:
        self.view.close()

    def update(self, input: InputState) -> None:  # noqa: A002
        if input.pressed(Action.PAUSE):
            self.services.scenes.push(PauseScene(self.services))
            return
        world = self.world
        world.step(input)
        self.best = max(self.best, world.score)
        if world.events.player_hit:
            try:
                self.services.post.get(CRTEffect).trigger_glitch()
            except KeyError:
                pass
        if world.game_over and not self._game_over_shown:
            self._game_over_shown = True
            self.services.scenes.push(GameOverScene(self.services, self))

    def render(self, renderer: Renderer, alpha: float) -> None:
        if self.services.scenes.top is not self:
            alpha = 1.0  # paused / game over: hold the last tick
        self.view.render(renderer, alpha)
        self._draw_hud(renderer)

    def _draw_hud(self, renderer: Renderer) -> None:
        """Score on the left of the field, lives and stage on the right (screen pixels)."""
        world = self.world
        width, height = renderer.size
        if self._layout_key != (width, height):  # cold: only when the window size changes
            self._layout_key = (width, height)
            self._layout = self._hud_layout(width, height)
        left, right, top, size, unit = self._layout
        gap = size * 1.6

        x = max(left - unit - 9 * size, unit)
        y = top
        for label, value in (
            ("SCORE", f"{world.score:09d}"),
            ("BEST", f"{self.best:09d}"),
            ("GRAZE", f"{world.grazes}"),
        ):
            renderer.draw_text(label, x, y, size=size * 0.75, color=LABEL)
            renderer.draw_text(value, x, y + gap * 0.6, size=size, color=VALUE)
            y += gap * 2.0

        x = right + unit
        y = top
        for label, value in (
            ("LIVES", f"{world.player.lives}"),
            ("STAGE", f"1-{world.loop + 1}"),
        ):
            renderer.draw_text(label, x, y, size=size * 0.75, color=LABEL)
            renderer.draw_text(value, x, y + gap * 0.6, size=size, color=VALUE)
            y += gap * 2.0

        if world.banner is not None:
            text = world.banner[0]
            big = min(unit * 3.0, (right - left) / max(len(text), 1))
            renderer.draw_text(
                text, (width - len(text) * big) / 2.0, height * 0.4, size=big, color=VALUE
            )

    def _hud_layout(self, width: int, height: int) -> tuple[float, float, float, float, float]:
        """Screen x of the field's left and right edges (at the bottom, where it is widest), y
        of its top edge, the HUD text size and the UI pixel unit."""
        self.view.fit_camera(width / max(height, 1))
        hw, hh = self.world.field.half_width, self.world.field.half_height
        corners = np.array([[-hw, -hh, 0.0], [hw, -hh, 0.0], [-hw, hh, 0.0]])
        ndc = self.view.camera.project(corners, width / max(height, 1))
        left = (ndc[0, 0] + 1.0) * 0.5 * width
        right = (ndc[1, 0] + 1.0) * 0.5 * width
        top = (1.0 - ndc[2, 1]) * 0.5 * height
        unit = GLYPH_PX * pixel_scale(height)
        size = max(min(unit * 1.5, (left - unit * 2.0) / 9.0), GLYPH_PX)
        return left, right, top, size, unit

    def debug_counts(self) -> dict[str, int]:
        w = self.world
        return {
            "bullets": w.bullets.count,
            "shots": w.shots.count,
            "enemies": len(w.enemies),
            "tasks": len(w.scheduler.tasks),
            "tick": w.tick,
        }
