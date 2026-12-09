"""Game-over overlay: the run below stays on screen, frozen. A score good enough for the table
asks for a name first (arcade style); then retry, the high scores, or back to the title."""

from __future__ import annotations

from typing import TYPE_CHECKING

from bullethell.core.input import Action, InputState
from bullethell.scenes.menus import MenuScene, ScoresScene, to_title
from bullethell.ui.widget import (
    DANGER,
    HIGHLIGHT,
    LABEL,
    VALUE,
    Button,
    Hint,
    Label,
    Menu,
    NameField,
)

if TYPE_CHECKING:
    from bullethell.game import Services
    from bullethell.scenes.game import GameScene

#: The name offered for a new entry: the last one typed this session, else this.
DEFAULT_NAME = "AAA"


class GameOverScene(MenuScene):
    blocks_update = True
    draws_below = True
    dim = 0.85

    def __init__(self, services: Services, game: GameScene) -> None:
        super().__init__(services)
        self.game = game
        world = game.world
        self.score = world.score
        self.stage = f"{world.loop + 1}-{world.level + 1}"
        self.rank: int | None = None  # where the entry went, once named
        self.menu = Menu(
            [
                Button("RETRY", self._retry),
                Button("HIGH SCORES", self._scores),
                Button("TITLE", self._title),
            ],
            y=150,
        )
        self.name: NameField | None = None
        self.prompt = Label("NEW HIGH SCORE!  ENTER YOUR NAME", y=118, color=HIGHLIGHT, blink=True)
        self.placed = Label(self._placed_text, y=118, color=HIGHLIGHT)
        if services.scores.rank_of(self.score) is not None:
            self.name = NameField(services.settings.last_name or DEFAULT_NAME, y=136)
        self.widgets = [
            Label("GAME OVER", y=40, scale=4, color=DANGER),
            Label(f"SCORE {self.score:09d}", y=84, scale=2, color=VALUE),
            Label(f"STAGE {self.stage}", y=104, color=LABEL),
        ]
        self.hint = Hint(
            services.input,
            "ARROWS LETTER    Z NEXT    ENTER DONE",
            "D-PAD LETTER    {south} NEXT    START DONE",
        )
        self._layout()

    @property
    def naming(self) -> bool:
        return self.name is not None and not self.name.done

    def _placed_text(self) -> str:
        return f"RANK {self.rank + 1} IN THE HIGH SCORES" if self.rank is not None else ""

    def _layout(self) -> None:
        fixed = self.widgets[:3]
        if self.naming:
            assert self.name is not None
            self.widgets = [*fixed, self.prompt, self.name, self.hint]
        else:
            self.widgets = [*fixed, self.menu]
            if self.rank is not None:
                self.widgets.append(self.placed)

    def update(self, input: InputState) -> None:  # noqa: A002
        self.time += 1.0 / 60.0
        if not self.is_top:
            return
        if self.naming:
            assert self.name is not None
            self.feedback(self.name.handle(input))
            if self.name.done:
                name = self.name.name
                self.services.settings.last_name = name
                self.rank = self.services.scores.add(name, self.score, self.stage)
                self._layout()
            return
        if input.pressed(Action.QUIT):
            self.services.quit_requested = True
            return
        self.feedback(self.menu.handle(input))

    def enter(self) -> None:
        self.services.audio.music(None)
        self.services.audio.play("game_over")

    def _retry(self) -> None:
        self.game.restart()
        self.services.scenes.pop()

    def _scores(self) -> None:
        self.services.scenes.push(ScoresScene(self.services, highlight=self.rank))

    def _title(self) -> None:
        self.services.scenes.pop()
        to_title(self.services)
