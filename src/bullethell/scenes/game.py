"""The game: one ``World`` run, its view, the HUD, pause and game over."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action, InputState
from bullethell.gameplay.levels import LEVELS, STAGES
from bullethell.gameplay.world import World
from bullethell.render.post.crt import CRTEffect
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
HIT_PULSE = 10.0  # ticks: decay time of the impact blur and aberration
HIT_SHAKE = 0.7  # trauma added when the player is hit
DEATH_SHAKE = 1.0  # ... and when it was the last ship
#: Punches (world units; a CRT line is about 0.28): every kill visibly jolts the view, bigger
#: enemies more (a punch alone: trauma noise could cancel part of it); a hit or the last ship's
#: loss jolts it hard, on top of the trauma.
KILL_PUNCH = 0.5
KILL_PUNCH_MAX = 1.0
HIT_PUNCH = 1.2
DEATH_PUNCH = 1.8
BREAK_PUNCH = 1.4  # a boss phase broken
WARP_RUMBLE = 0.35  # trauma held at full warp
BIG_KILL = 500  # points: enemies worth this much go out with the big explosion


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
        shake = "shake" not in s.settings.effects_off
        self.view = WorldView(s.renderer, s.meshes, self.world, shake=shake)
        self._hit_tick: int | None = None  # tick of the last hit on the player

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
        self._react(world)
        self._sound(world)
        if world.game_over and not self._game_over_shown:
            self._game_over_shown = True
            self.services.scenes.push(GameOverScene(self.services, self))

    def _react(self, world: World) -> None:
        """Visual reactions to this tick's events: particles, shake, impact pulse, CRT glitch."""
        self.view.step()
        shake, events = self.view.shake, world.events
        shake.enabled = "shake" not in self.services.settings.effects_off  # options apply live
        shake.tick(TICK_DT)
        shake.hold(WARP_RUMBLE * world.warp.amount(world.tick))
        now = world.tick / 60.0  # the shake's clock (seconds of world time)
        for enemy in events.destroyed:  # a handful per tick at most
            shake.punch(min(KILL_PUNCH_MAX, KILL_PUNCH + enemy.points / 2000.0), now)
        if events.boss_break:  # a phase broken: a big jolt and a glitch, like a hit
            shake.punch(BREAK_PUNCH, now)
            self._glitch()
        if events.player_hit:
            alive = world.player.alive
            shake.add(HIT_SHAKE if alive else DEATH_SHAKE)
            shake.punch(HIT_PUNCH if alive else DEATH_PUNCH, now)
            self._hit_tick = world.tick
            self._glitch()

    def _glitch(self) -> None:
        try:
            self.services.post.get(CRTEffect).trigger_glitch()
        except KeyError:
            pass

    def _sound(self, world: World) -> None:
        """This tick's sounds (one of each kind at most) and the level's song."""
        audio, events = self.services.audio, world.events
        if not world.game_over and world.died_at is None:
            audio.music("boss" if world.boss is not None else LEVELS[world.level].music)
        if events.fired:
            audio.play("shot")
        if events.hits.shape[1]:
            audio.play("hit")
        if events.grazes:
            audio.play("graze")
        if events.power_up:
            audio.play("power_up")
        elif events.items:
            audio.play("pickup")
        if events.destroyed:
            big = max(e.points for e in events.destroyed) >= BIG_KILL
            audio.play("explode_big" if big else "explode")
        if events.player_hit:
            audio.play("death")
        if events.warp_started:
            audio.play("warp")
        if events.banner == "STAGE CLEAR":
            audio.play("clear")
        elif events.banner == "WARNING":
            audio.play("alarm")
        if events.boss_break:
            audio.play("explode_big")

    def render(self, renderer: Renderer, alpha: float) -> None:
        live = self.services.scenes.top is self
        if not live:
            alpha = 1.0  # paused / game over: hold the last tick, still (no shake or impact)
        view = self.view
        view.render(renderer, alpha, shake=live)
        signals = self.services.post.signals
        signals.warp, signals.flash = view.background.warp, view.flash
        signals.focus = view.player_uv
        if live and self._hit_tick is not None:
            age = self.world.tick - 1 + alpha - self._hit_tick
            signals.hit = math.exp(-max(age, 0.0) / HIT_PULSE) if age < 6 * HIT_PULSE else 0.0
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
