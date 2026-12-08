"""Scenes (menu, gameplay, pause, ...) and the stack that runs them.

Cold path: a handful of scenes, a few method calls per tick/frame. Bulk data lives in pools.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bullethell.core.input import InputState
    from bullethell.game import Services
    from bullethell.render.renderer import Renderer


class Scene(ABC):
    """One screen of the game. ``update`` runs once per fixed tick, ``render`` once per frame."""

    #: Scenes below this one do not update while it is on the stack (e.g. pause).
    blocks_update: bool = True
    #: Render the scene below first, then this one on top (overlays such as pause).
    draws_below: bool = False

    def __init__(self, services: Services) -> None:
        self.services = services

    @property
    def is_top(self) -> bool:
        """On top of the stack: the scene the player is looking at (menus take input only then;
        a scene under a non-blocking overlay still updates, for its animation)."""
        return self.services.scenes.top is self

    def enter(self) -> None:  # noqa: B027 - optional hook
        """Called when the scene becomes part of the stack."""

    def exit(self) -> None:  # noqa: B027 - optional hook
        """Called when the scene leaves the stack."""

    def debug_counts(self) -> dict[str, int]:
        """Pool sizes etc. for the dev overlay (cold path: read a few times a second)."""
        return {}

    @abstractmethod
    def update(self, input: InputState) -> None:
        """Advance one fixed tick."""

    @abstractmethod
    def render(self, renderer: Renderer, alpha: float) -> None:
        """Queue draws for this frame; ``alpha`` interpolates between the last two ticks."""


class SceneManager:
    """A stack of scenes. Changes requested during an update are applied after it returns."""

    def __init__(self) -> None:
        self._stack: list[Scene] = []
        self._pending: list[Callable[[], None]] = []

    @property
    def top(self) -> Scene | None:
        return self._stack[-1] if self._stack else None

    @property
    def scenes(self) -> tuple[Scene, ...]:
        return tuple(self._stack)

    def push(self, scene: Scene) -> None:
        self._pending.append(lambda: self._push(scene))

    def pop(self) -> None:
        self._pending.append(self._pop)

    def replace(self, scene: Scene) -> None:
        def op() -> None:
            self._pop()
            self._push(scene)

        self._pending.append(op)

    def _push(self, scene: Scene) -> None:
        self._stack.append(scene)
        scene.enter()

    def _pop(self) -> None:
        if self._stack:
            self._stack.pop().exit()

    def apply_pending(self) -> None:
        while self._pending:
            self._pending.pop(0)()

    def update(self, input: InputState) -> None:
        """One tick: the top scene updates, and those below it until one blocks."""
        self.apply_pending()
        for scene in reversed(self._stack):
            scene.update(input)
            if scene.blocks_update:
                break
        self.apply_pending()

    def render(self, renderer: Renderer, alpha: float) -> None:
        first = len(self._stack) - 1
        while first > 0 and self._stack[first].draws_below:
            first -= 1
        for scene in self._stack[max(first, 0) :]:
            scene.render(renderer, alpha)
