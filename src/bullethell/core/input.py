"""Action-based input: keys map to actions; scenes read actions once per fixed tick.

Pure Python (no SDL import) so it can be unit-tested; ``default_key_bindings`` asks SDL for the
key codes lazily.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np


class Action(IntEnum):
    LEFT = 0
    RIGHT = 1
    UP = 2
    DOWN = 3
    SHOOT = 4
    FOCUS = 5
    BOMB = 6
    PAUSE = 7
    CONFIRM = 8
    BACK = 9
    DEV_OVERLAY = 10
    DEV_CRT = 11
    DEV_GLITCH = 12
    QUIT = 13
    DEV_BLOOM = 14


def default_key_bindings() -> dict[int, Action]:
    from bullethell.render.sdl3.sdl import sdl3

    keys = {
        sdl3.SDLK_LEFT: Action.LEFT,
        sdl3.SDLK_A: Action.LEFT,
        sdl3.SDLK_RIGHT: Action.RIGHT,
        sdl3.SDLK_D: Action.RIGHT,
        sdl3.SDLK_UP: Action.UP,
        sdl3.SDLK_W: Action.UP,
        sdl3.SDLK_DOWN: Action.DOWN,
        sdl3.SDLK_S: Action.DOWN,
        sdl3.SDLK_Z: Action.SHOOT,
        sdl3.SDLK_J: Action.SHOOT,
        sdl3.SDLK_SPACE: Action.SHOOT,
        sdl3.SDLK_LSHIFT: Action.FOCUS,
        sdl3.SDLK_RSHIFT: Action.FOCUS,
        sdl3.SDLK_X: Action.BOMB,
        sdl3.SDLK_K: Action.BOMB,
        sdl3.SDLK_ESCAPE: Action.PAUSE,
        sdl3.SDLK_P: Action.PAUSE,
        sdl3.SDLK_RETURN: Action.CONFIRM,
        sdl3.SDLK_BACKSPACE: Action.BACK,
        sdl3.SDLK_F3: Action.DEV_OVERLAY,
        sdl3.SDLK_F2: Action.DEV_CRT,
        sdl3.SDLK_F4: Action.DEV_GLITCH,
        sdl3.SDLK_F5: Action.DEV_BLOOM,
        sdl3.SDLK_Q: Action.QUIT,
    }
    return {int(k): a for k, a in keys.items()}


class InputState:
    """Held/pressed/released flags per action, fed by key events and consumed per tick.

    A press that happens between two ticks is reported as ``pressed`` by exactly one tick, even if
    the key is released before that tick runs or the frame runs several ticks.
    """

    def __init__(self, bindings: dict[int, Action]) -> None:
        self.bindings = bindings
        n = len(Action)
        self.held = np.zeros(n, dtype=bool)
        self._pressed = np.zeros(n, dtype=bool)
        self._released = np.zeros(n, dtype=bool)

    def key_event(self, key: int, down: bool, repeat: bool = False) -> None:
        action = self.bindings.get(key)
        if action is None or repeat:
            return
        if down and not self.held[action]:
            self._pressed[action] = True
        elif not down and self.held[action]:
            self._released[action] = True
        self.held[action] = down

    def pressed(self, action: Action) -> bool:
        return bool(self._pressed[action])

    def released(self, action: Action) -> bool:
        return bool(self._released[action])

    def is_held(self, action: Action) -> bool:
        return bool(self.held[action])

    def end_tick(self) -> None:
        """Call after each fixed tick: edges are seen by one tick only."""
        self._pressed[:] = False
        self._released[:] = False

    def movement(self) -> tuple[float, float]:
        """Unit-length direction from the four movement actions (x right, y up)."""
        x = float(self.held[Action.RIGHT]) - float(self.held[Action.LEFT])
        y = float(self.held[Action.UP]) - float(self.held[Action.DOWN])
        if x and y:
            x *= 0.7071067811865476
            y *= 0.7071067811865476
        return x, y

    def clear(self) -> None:
        """Forget everything (e.g. when the window loses focus)."""
        self.held[:] = False
        self.end_tick()
