"""The game: one ``World`` run, its view, the HUD, pause and game over."""

from __future__ import annotations

from typing import TYPE_CHECKING

from bullethell.core.input import Action, InputState
from bullethell.gameplay.levels import STAGES
from bullethell.gameplay.world import World
from bullethell.render.post.crt import CRTEffect
from bullethell.render.post.tonemap import TonemapEffect
from bullethell.render.renderer import Renderer
from bullethell.render.text import GLYPH_PX, ui_pixel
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
        self._new_world()

    def _new_world(self) -> None:
        s = self.services
        self.world = World(s.settings.seed, STAGES[self.stage])
        self.view = WorldView(s.renderer, s.meshes, self.world)

    def restart(self) -> None:
        self.view.close()
        self._new_world()
        self._game_over_shown = False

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
        try:
            self.services.post.get(TonemapEffect).flash = self.view.flash
        except KeyError:
            pass
        self._draw_hud(renderer)

    def _draw_hud(self, renderer: Renderer) -> None:
        """One line above the field: score and grazes on the left, stage and lives on the right.
        Sized in UI pixels (one glyph = 8 scanlines of the CRT)."""
        world = self.world
        width, height = renderer.size
        u = ui_pixel(height)
        glyph = GLYPH_PX * u
        y = 4.0 * u
        left = [("SCORE ", LABEL), (f"{world.score:09d}", VALUE), ("  GRAZE ", LABEL),
                (f"{world.grazes}", VALUE)]  # fmt: skip
        stage = f"{world.loop + 1}-{world.level + 1}"
        right = [("STAGE ", LABEL), (stage, VALUE), ("  LIVES ", LABEL),
                 (f"{world.player.lives}", VALUE)]  # fmt: skip
        self._draw_runs(renderer, left, 12.0 * u, y, glyph)
        right_width = sum(len(text) for text, _ in right) * glyph
        self._draw_runs(renderer, right, width - 12.0 * u - right_width, y, glyph)

        if world.banner is not None:
            text, big = world.banner[0], glyph * 3.0
            renderer.draw_text(
                text, (width - len(text) * big) / 2.0, height * 0.4, size=big, color=VALUE
            )

    @staticmethod
    def _draw_runs(
        renderer: Renderer,
        runs: list[tuple[str, tuple[float, float, float, float]]],
        x: float,
        y: float,
        glyph: float,
    ) -> None:
        for text, color in runs:
            renderer.draw_text(text, x, y, size=glyph, color=color)
            x += len(text) * glyph

    def debug_counts(self) -> dict[str, int]:
        w = self.world
        return {
            "bullets": w.bullets.count,
            "shots": w.shots.count,
            "enemies": len(w.enemies),
            "tasks": len(w.scheduler.tasks),
            "tick": w.tick,
        }
