"""The game: one ``World`` run, its view, the HUD, pause and game over."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action, InputState
from bullethell.gameplay.enemies import Boss
from bullethell.gameplay.levels import LEVELS, STAGES
from bullethell.gameplay.world import World
from bullethell.render.post.crt import CRTEffect
from bullethell.render.renderer import Renderer
from bullethell.scenes.game_over import GameOverScene
from bullethell.scenes.pause import PauseScene
from bullethell.scenes.scene import Scene
from bullethell.scenes.world_view import WorldView
from bullethell.ui.hud import Hud
from bullethell.ui.widget import Canvas

if TYPE_CHECKING:
    from bullethell.game import Services

HIT_PULSE = 10.0  # ticks: decay time of the impact blur and aberration
HIT_SHAKE = 0.7  # trauma added when the player is hit
DEATH_SHAKE = 1.0  # ... and when it was the last ship
#: Punches (world units; a CRT line is about 0.28): every kill visibly jolts the view, bigger
#: enemies more (a punch alone: trauma noise could cancel part of it); a hit or the last ship's
#: loss jolts it hard, on top of the trauma.
KILL_PUNCH = 0.7
KILL_PUNCH_MAX = 1.4
HIT_PUNCH = 1.7
DEATH_PUNCH = 2.5
BREAK_PUNCH = 2.0  # a boss phase broken
WARP_RUMBLE = 0.35  # trauma held at full warp
BIG_KILL = 500  # points: enemies worth this much go out with the big explosion
#: Gamepad rumble (heavy motor, light motor, ms) for a tick's events; the strongest one plays.
KILL_RUMBLE = (0.0, 0.3, 70)  # a light buzz
BIG_KILL_RUMBLE = (0.45, 0.35, 200)
BREAK_RUMBLE = (0.7, 0.5, 350)  # a boss phase broken
BOSS_RUMBLE = (1.0, 0.6, 600)  # a boss destroyed
HIT_RUMBLE = (0.75, 1.0, 350)
DEATH_RUMBLE = (1.0, 1.0, 700)  # the last ship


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
        self.hud = Hud(self.world, s.scores)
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
        self._rumble(world)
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
            shake.punch(min(KILL_PUNCH_MAX, KILL_PUNCH + enemy.points / 1400.0), now)
        if events.boss_break:  # a phase broken: a big jolt and a glitch, like a hit
            shake.punch(BREAK_PUNCH, now)
            self._glitch()
        if events.player_hit:
            alive = world.player.alive
            shake.add(HIT_SHAKE if alive else DEATH_SHAKE)
            shake.punch(HIT_PUNCH if alive else DEATH_PUNCH, now)
            self._hit_tick = world.tick
            self._glitch()

    def _rumble(self, world: World) -> None:
        """The gamepad's answer to this tick's events (if there is one, and rumble is on)."""
        pads, events = self.services.gamepads, world.events
        if pads is None or "rumble" in self.services.settings.effects_off:
            return
        if events.player_hit:
            pads.rumble(*(HIT_RUMBLE if world.player.alive else DEATH_RUMBLE))
        elif any(isinstance(e, Boss) for e in events.destroyed):
            pads.rumble(*BOSS_RUMBLE)
        elif events.boss_break:
            pads.rumble(*BREAK_RUMBLE)
        elif events.destroyed:
            big = max(e.points for e in events.destroyed) >= BIG_KILL
            pads.rumble(*(BIG_KILL_RUMBLE if big else KILL_RUMBLE))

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
        if events.extend:
            audio.play("extend")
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
        self.hud.draw(Canvas(renderer), self.world.tick / 60.0)

    def debug_counts(self) -> dict[str, int]:
        w = self.world
        return {
            "bullets": w.bullets.count,
            "shots": w.shots.count,
            "enemies": len(w.enemies),
            "tasks": len(w.scheduler.tasks),
            "tick": w.tick,
        }
