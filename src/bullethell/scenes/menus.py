"""Menu screens: title, options and high scores (the pause and game-over overlays have their
own modules). Each is a ``Scene`` holding ``Widget``s; overlays draw over the scene below."""

from __future__ import annotations

from typing import TYPE_CHECKING

from bullethell.core.input import Action, InputState
from bullethell.core.preferences import VOLUME_STEPS
from bullethell.render.post.effect import EFFECT_OPTIONS
from bullethell.render.renderer import Renderer
from bullethell.render.text import BLOCK
from bullethell.scenes.backdrop import SkyBackdrop
from bullethell.scenes.scene import Scene
from bullethell.ui.widget import (
    TITLE,
    VALUE,
    Button,
    Canvas,
    Choice,
    Hint,
    Label,
    Menu,
    ScoreBoard,
    Widget,
)

if TYPE_CHECKING:
    from bullethell.game import Services

GAME_TITLE = "BULLET HELL"
TICK_SECONDS = 1.0 / 60.0
#: What a menu reported (``Menu.handle``) -> the sound it makes.
MENU_SOUNDS = {"move": "menu_move", "adjust": "menu_move", "select": "menu_select"}


def back_pressed(input: InputState) -> bool:  # noqa: A002
    """Backspace, Esc or X; a gamepad's B or Back. Its Start pauses but also confirms, so in a
    menu it selects instead."""
    if input.pressed(Action.CONFIRM):
        return False
    return any(input.pressed(a) for a in (Action.BACK, Action.PAUSE, Action.BOMB))


def to_title(services: Services) -> None:
    """Replace the top scene (the game, once its overlays are popped) with the title."""
    services.scenes.replace(TitleScene(services))


class MenuScene(Scene):
    """A scene of widgets with one menu: ``update`` feeds the menu while this scene is on top,
    ``render`` draws the widgets (over ``dim``, if set, darkening what is below). Covered by
    another screen (options opened from it), it keeps its dim but leaves the widgets to that."""

    dim = 0.0

    def __init__(self, services: Services) -> None:
        super().__init__(services)
        self.widgets: list[Widget] = []
        self.menu: Menu | None = None
        self.time = 0.0  # seconds this scene has been up (highlight pulses)

    def update(self, input: InputState) -> None:  # noqa: A002
        self.time += TICK_SECONDS
        if not self.is_top:
            return
        if back_pressed(input) and self.on_back():
            self.services.audio.play("menu_back")
            return
        if self.menu is not None:
            self.feedback(self.menu.handle(input))

    def feedback(self, result: str | None) -> None:
        """The sound for what a menu or field reported."""
        if result in MENU_SOUNDS:
            self.services.audio.play(MENU_SOUNDS[result])

    def on_back(self) -> bool:
        """Esc / Backspace / X: return True if handled (default: close this screen)."""
        self.services.scenes.pop()
        return True

    def render(self, renderer: Renderer, alpha: float) -> None:
        canvas = Canvas(renderer)
        if self.dim:
            canvas.dim(self.dim)
        if not self.is_top:
            return
        for widget in self.widgets:
            if widget.visible:
                widget.draw(canvas, self.time)


class TitleScene(MenuScene):
    def __init__(self, services: Services) -> None:
        super().__init__(services)
        self.backdrop = SkyBackdrop()
        self.title = Label(GAME_TITLE, y=46, scale=4, color=TITLE)
        self.menu = Menu(
            [
                Button("START", self._start),
                Button("HIGH SCORES", lambda: services.scenes.push(ScoresScene(services))),
                Button("OPTIONS", lambda: services.scenes.push(OptionsScene(services))),
                Button("QUIT", self._quit),
            ],
            y=116,
        )
        self.widgets = [
            self.title,
            Label(lambda: f"HI-SCORE {services.scores.best:09d}", y=92, color=VALUE),
            self.menu,
            Hint(services.input, "ARROWS MOVE    Z / ENTER SELECT", "D-PAD MOVE    {south} SELECT"),
        ]

    def _start(self) -> None:
        from bullethell.scenes.game import GameScene  # the game imports this module back

        self.services.scenes.replace(GameScene(self.services, "stage1"))

    def _quit(self) -> None:
        self.services.quit_requested = True

    def on_back(self) -> bool:
        return False  # the title is the bottom of the stack: Q or the menu quits

    def update(self, input: InputState) -> None:  # noqa: A002
        self.backdrop.tick()  # the sky drifts on under the options and scores screens
        self.services.audio.music("title")
        if self.is_top and input.pressed(Action.QUIT):
            self._quit()
            return
        super().update(input)

    def render(self, renderer: Renderer, alpha: float) -> None:
        self.backdrop.render(renderer, alpha)
        fits = Canvas(renderer).width >= len(GAME_TITLE) * 32 + 24
        self.title.scale = 4 if fits else 3
        super().render(renderer, alpha)


class OptionsScene(MenuScene):
    """Effect toggles and volumes; every change applies at once and is saved."""

    blocks_update = False  # the title's sky keeps drifting (a paused game stays paused)
    draws_below = True
    NAMES = {"bloom": "BLOOM", "blur": "MOTION BLUR", "aberration": "COLOUR SPLIT",
             "shake": "SCREEN SHAKE", "crt": "CRT SCREEN", "rumble": "RUMBLE"}  # fmt: skip

    def __init__(self, services: Services) -> None:
        super().__init__(services)
        rows: list[Button] = [self._effect_row(name) for name in EFFECT_OPTIONS]
        bars = [BLOCK * i + "-" * (VOLUME_STEPS - i) for i in range(VOLUME_STEPS + 1)]
        prefs = services.preferences
        rows.append(Choice("MUSIC", bars, lambda: prefs.music, self._set_music))
        rows.append(Choice("SOUND", bars, lambda: prefs.sound, self._set_sound))
        rows.append(Button("BACK", services.scenes.pop))
        self.menu = Menu(rows, y=62, spacing=13)
        self.widgets = [
            Label("OPTIONS", y=30, scale=2, color=TITLE),
            self.menu,
            Hint(services.input, "LEFT / RIGHT CHANGE    ESC BACK", "D-PAD CHANGE    {east} BACK"),
        ]

    def _effect_row(self, name: str) -> Choice:
        settings = self.services.settings

        def get() -> int:
            return 1 if name in settings.effects_off else 0

        def put(index: int) -> None:
            off = settings.effects_off
            self._set_effects(off | {name} if index else off - {name})

        return Choice(self.NAMES.get(name, name.upper()), ("ON", "OFF"), get, put)

    def _set_effects(self, off: frozenset[str]) -> None:
        s = self.services
        s.settings.effects_off = off
        s.post.switch(off)
        s.preferences.effects_off = off
        s.preferences.save()

    def _set_music(self, value: int) -> None:
        self.services.preferences.music = value
        self._volumes_changed()

    def _set_sound(self, value: int) -> None:
        self.services.preferences.sound = value
        self._volumes_changed()

    def _volumes_changed(self) -> None:
        prefs = self.services.preferences
        self.services.audio.set_volume(prefs.music, prefs.sound)
        prefs.save()


class ScoresScene(MenuScene):
    """The high score table; ``highlight`` marks a fresh entry."""

    blocks_update = False
    draws_below = True

    def __init__(self, services: Services, highlight: int | None = None) -> None:
        super().__init__(services)
        self.widgets = [
            Label("HIGH SCORES", y=24, scale=2, color=TITLE),
            ScoreBoard(lambda: services.scores.entries, y=52, highlight=highlight),
            Hint(services.input, "ENTER / ESC BACK", "{south} / {east} BACK"),
        ]

    def update(self, input: InputState) -> None:  # noqa: A002
        super().update(input)
        if self.is_top and (input.pressed(Action.CONFIRM) or input.pressed(Action.SHOOT)):
            self.services.audio.play("menu_back")
            self.services.scenes.pop()
