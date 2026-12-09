"""Pause overlay: freezes the scenes below it (they still draw, dimmed) until resumed."""

from __future__ import annotations

from typing import TYPE_CHECKING

from bullethell.core.input import Action, InputState
from bullethell.scenes.menus import MenuScene, OptionsScene, to_title
from bullethell.ui.widget import TITLE, Button, Hint, Label, Menu

if TYPE_CHECKING:
    from bullethell.game import Services


class PauseScene(MenuScene):
    blocks_update = True
    draws_below = True
    dim = 0.85  # strong: the bullets below glow far above white (HDR)

    def __init__(self, services: Services) -> None:
        super().__init__(services)
        self.menu = Menu(
            [
                Button("RESUME", services.scenes.pop),
                Button("OPTIONS", lambda: services.scenes.push(OptionsScene(services))),
                Button("QUIT TO TITLE", self._to_title),
            ],
            y=104,
        )
        self.widgets = [
            Label("PAUSED", y=62, scale=4, color=TITLE),
            self.menu,
            Hint(services.input, "ESC RESUME    Q QUIT GAME", "START / {east} RESUME"),
        ]

    def enter(self) -> None:
        self.services.audio.play("pause")
        self.services.audio.pause_music(True)

    def exit(self) -> None:
        self.services.audio.pause_music(False)

    def _to_title(self) -> None:
        self.services.scenes.pop()  # this overlay; then the game under it
        to_title(self.services)

    def update(self, input: InputState) -> None:  # noqa: A002
        if self.is_top and input.pressed(Action.QUIT):
            self.services.quit_requested = True
            return
        if self.is_top and input.pressed(Action.PAUSE):  # Esc, or a gamepad's Start, again
            self.services.audio.play("menu_back")
            self.services.scenes.pop()
            return
        super().update(input)  # X, Backspace, B resume too: MenuScene.on_back pops this overlay
