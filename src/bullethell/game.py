"""``Game``: owns the services and the scene stack, and runs the frame loop.

Frame: poll events → 0..n fixed ticks (scenes update) → render(alpha) → present.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bullethell.assets.meshes import MeshLibrary
from bullethell.audio.audio import Audio, NullAudio
from bullethell.core.clock import FixedStepClock
from bullethell.core.events import EventPump
from bullethell.core.frame_stats import FrameStats
from bullethell.core.gamepads import Gamepads
from bullethell.core.input import Action, InputState, default_key_bindings, default_pad_bindings
from bullethell.core.preferences import Preferences
from bullethell.core.scores import HighScores
from bullethell.render.post.aberration import ChromaticAberrationEffect
from bullethell.render.post.bloom import BloomEffect
from bullethell.render.post.crt import CRTEffect
from bullethell.render.post.effect import EFFECT_OPTIONS, PostChain
from bullethell.render.post.motion import HitBlurEffect, WarpBlurEffect
from bullethell.render.post.tonemap import TonemapEffect
from bullethell.render.renderer import Renderer
from bullethell.render.sdl3.context import GpuContext
from bullethell.render.sdl3.renderer import SDL3GPURenderer
from bullethell.scenes.scene import SceneManager
from bullethell.ui.dev_overlay import DevOverlay


@dataclass(slots=True)
class Settings:
    dev: bool = False  # shader hot-reload, overlay on at start, F2/F4 dev keys
    vsync: bool = True
    render_scale: float = 1.0
    seed: int = 1234
    sandbox_count: int = 5000
    driver: str | None = None
    window: tuple[int, int] = (1280, 720)  # initial window size (points)
    effects_off: frozenset[str] = frozenset()  # names from post.effect.EFFECT_OPTIONS
    data_dir: Path | None = None  # high scores and options; None: kept in memory only
    last_name: str = ""  # the name last entered for a high score (offered again)
    mute: bool = False  # no audio device at all (benchmarks)


@dataclass(slots=True)
class Services:
    """Everything a scene may use. Passed explicitly; no other global mutable state."""

    renderer: Renderer
    meshes: MeshLibrary
    input: InputState
    clock: FixedStepClock
    rng: np.random.Generator  # gameplay RNG: seeded, so a run is reproducible
    scenes: SceneManager
    post: PostChain
    settings: Settings
    scores: HighScores = field(default_factory=HighScores)
    preferences: Preferences = field(default_factory=Preferences)
    audio: Audio = field(default_factory=NullAudio)
    gamepads: Gamepads | None = None  # None without SDL (tests)
    quit_requested: bool = False


def open_audio(mute: bool) -> Audio:
    """SDL3_mixer on the default device; silent if muted or there is no device."""
    if mute:
        return NullAudio()
    from bullethell.audio.sdl_audio import AudioUnavailable, SDLMixerAudio

    try:
        return SDLMixerAudio()
    except AudioUnavailable as exc:
        print(f"audio off: {exc}")
        return NullAudio()


class Game:
    def __init__(self, settings: Settings) -> None:
        self.ctx = GpuContext(
            "bullet_hell_py", *settings.window, driver=settings.driver, vsync=settings.vsync
        )
        renderer = SDL3GPURenderer(self.ctx, render_scale=settings.render_scale)
        input = InputState(default_key_bindings(), default_pad_bindings())  # noqa: A001
        self.crt = CRTEffect()
        self.bloom = BloomEffect()
        # Blurs before bloom: the HUD is drawn into bloom's input, so it glows and goes through
        # the CRT like the rest of the picture but is never smeared (PLAN §6 Post chain).
        chain = [
            WarpBlurEffect(),
            HitBlurEffect(),
            ChromaticAberrationEffect(),
            self.bloom,
            TonemapEffect(),
            self.crt,
        ]
        data = settings.data_dir
        preferences = Preferences.load(data / "options.json" if data else None, EFFECT_OPTIONS)
        # The saved toggles, plus any switched off for this run on the command line.
        settings.effects_off = settings.effects_off | preferences.effects_off
        post = PostChain(chain)
        post.switch(settings.effects_off)  # switched-off effects stay in the chain, disabled
        self.services = Services(
            renderer=renderer,
            meshes=MeshLibrary(renderer),
            input=input,
            clock=FixedStepClock(),
            rng=np.random.default_rng(settings.seed),
            scenes=SceneManager(),
            post=post,
            settings=settings,
            scores=HighScores(data / "scores.json" if data else None),
            preferences=preferences,
            audio=open_audio(settings.mute),
            gamepads=Gamepads(input),
        )
        self.services.audio.set_volume(preferences.music, preferences.sound)
        self.events = EventPump(input, self.services.gamepads)
        self.overlay = DevOverlay(visible=settings.dev)
        self.watcher = None
        if settings.dev:
            from bullethell.assets.watcher import AssetWatcher

            self.watcher = AssetWatcher()
        self.stats = FrameStats(print_every_second=settings.dev)
        self.ticks_last_frame = 0
        print(renderer.describe())

    def start(self, scene_factory) -> None:
        """Push the first scene (a callable taking ``Services``)."""
        self.services.scenes.push(scene_factory(self.services))
        self.services.scenes.apply_pending()

    def _tick(self) -> None:
        s, input = self.services, self.services.input  # noqa: A001
        if input.pressed(Action.DEV_OVERLAY):
            self.overlay.visible = not self.overlay.visible
        if s.settings.dev:
            if input.pressed(Action.DEV_CRT):
                self.crt.enabled = not self.crt.enabled
            if input.pressed(Action.DEV_BLOOM):
                self.bloom.enabled = not self.bloom.enabled
            if input.pressed(Action.DEV_GLITCH):
                self.crt.trigger_glitch()
        s.audio.tick()
        s.scenes.update(input)
        input.end_tick()

    def run(self, *, frames: int = 0, capture: Path | None = None, on_frame=None) -> None:
        """Run until quit (or ``frames`` frames). ``on_frame(game, frame)`` is a test/dev hook."""
        s = self.services
        renderer, clock, scenes = s.renderer, s.clock, s.scenes
        capture_at = (frames - 1 if frames else 120) if capture else -1
        now = time.perf_counter
        last: float | None = None
        frame = 0
        while not s.quit_requested and scenes.top is not None:
            t_start = now()
            self.events.poll()
            if self.events.quit:
                break
            if self.watcher is not None:
                rebuilt = self.watcher.poll(t_start)
                if rebuilt.shaders:
                    renderer.reload_shaders(rebuilt.shaders)
                if rebuilt.meshes:
                    reloaded = s.meshes.reload(rebuilt.meshes)
                    print(f"mesh reload: {', '.join(reloaded) or 'none in use'}")
            t_events = now()

            real_dt = t_start - last if last is not None else 0.0
            ticks = clock.advance(real_dt)
            for _ in range(ticks):
                self._tick()
            self.ticks_last_frame = ticks
            t_update = now()

            if on_frame is not None:
                on_frame(self, frame)
            s.post.update(real_dt)
            if frame == capture_at:
                renderer.capture_next_frame(capture)
            wait = 0.0
            if renderer.begin_frame():
                s.post.signals.reset()  # scenes set what they need while rendering
                scenes.render(renderer, clock.alpha)
                renderer.post_process(s.post)
                self.overlay.draw(self, t_update)
                renderer.end_frame()
                wait = renderer.acquire_wait
            else:
                time.sleep(1 / 60)  # minimized: nothing to present, so no vsync to pace us
            t_render = now()

            # All columns describe this same frame (frame = its own start-to-end time; the gap to
            # the next frame's start is just this bookkeeping).
            self.stats.record(
                (t_render - t_start) * 1000.0,
                (t_events - t_start) * 1000.0,
                (t_update - t_events) * 1000.0,
                (t_render - t_update - wait) * 1000.0,
                wait * 1000.0,
            )
            last = t_start
            frame += 1
            if frames and frame >= frames:
                break

    def close(self) -> None:
        for scene in reversed(self.services.scenes.scenes):
            scene.exit()
        self.services.audio.close()
        if self.services.gamepads is not None:
            self.services.gamepads.close()
        size = self.services.renderer.size
        self.services.renderer.close()
        self.ctx.close()
        print(f"output size {size[0]}x{size[1]} px")
        print(self.stats.summary())
