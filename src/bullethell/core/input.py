"""Action-based input: keys and gamepad buttons map to actions; scenes read actions once per
fixed tick.

Pure Python (no SDL import) so it can be unit-tested; ``default_key_bindings`` and
``default_pad_bindings`` ask SDL for the key and button codes lazily. ``core.gamepads`` feeds
the gamepads' buttons, sticks and triggers in.

An action is held while any of its sources is down (a key, a button, a trigger or a stick
direction), so letting go of one never cancels another still held.
"""

from __future__ import annotations

import math
from collections.abc import Hashable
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


#: The triggers are axes; bindings name them with these (below every SDL button code).
LEFT_TRIGGER, RIGHT_TRIGGER = -1, -2
KEYBOARD, GAMEPAD = "keyboard", "gamepad"
STICK_DEADZONE = 0.3  # stick deflection (0..1) below which the ship does not move
STICK_PRESS, STICK_RELEASE = 0.6, 0.4  # a stick direction counts as a d-pad press (menus)
TRIGGER_PRESS, TRIGGER_RELEASE = 0.5, 0.3
#: Face button names (``{south}`` ...) for prompts until a gamepad says otherwise.
XBOX_FACES = {"south": "A", "east": "B", "west": "X", "north": "Y"}


def default_pad_bindings() -> dict[int, tuple[Action, ...]]:
    """Gamepad buttons by position (SDL maps every pad to the Xbox layout: south is A on Xbox,
    cross on PlayStation). Start pauses and also confirms (a name, a menu choice)."""
    from bullethell.render.sdl3.sdl import sdl3

    buttons = {
        sdl3.SDL_GAMEPAD_BUTTON_SOUTH: (Action.SHOOT,),
        RIGHT_TRIGGER: (Action.SHOOT,),
        sdl3.SDL_GAMEPAD_BUTTON_WEST: (Action.FOCUS,),
        sdl3.SDL_GAMEPAD_BUTTON_LEFT_SHOULDER: (Action.FOCUS,),
        sdl3.SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER: (Action.FOCUS,),
        LEFT_TRIGGER: (Action.FOCUS,),
        sdl3.SDL_GAMEPAD_BUTTON_EAST: (Action.BOMB,),
        sdl3.SDL_GAMEPAD_BUTTON_START: (Action.PAUSE, Action.CONFIRM),
        sdl3.SDL_GAMEPAD_BUTTON_BACK: (Action.BACK,),
        sdl3.SDL_GAMEPAD_BUTTON_DPAD_LEFT: (Action.LEFT,),
        sdl3.SDL_GAMEPAD_BUTTON_DPAD_RIGHT: (Action.RIGHT,),
        sdl3.SDL_GAMEPAD_BUTTON_DPAD_UP: (Action.UP,),
        sdl3.SDL_GAMEPAD_BUTTON_DPAD_DOWN: (Action.DOWN,),
    }
    return {int(b): a for b, a in buttons.items()}


class InputState:
    """Held/pressed/released flags per action, fed by key and gamepad events and consumed per
    tick, plus the analog stick for movement and the device last used (for prompts).

    A press that happens between two ticks is reported as ``pressed`` by exactly one tick, even if
    the key is released before that tick runs or the frame runs several ticks.
    """

    def __init__(
        self,
        bindings: dict[int, Action],
        pad_bindings: dict[int, tuple[Action, ...]] | None = None,
    ) -> None:
        self.bindings = bindings
        self.pad_bindings = pad_bindings or {}
        n = len(Action)
        self.held = np.zeros(n, dtype=bool)
        self._pressed = np.zeros(n, dtype=bool)
        self._released = np.zeros(n, dtype=bool)
        self._sources: list[set[Hashable]] = [set() for _ in range(n)]
        self._sticks: dict[int, tuple[float, float]] = {}  # per pad: x right, y up, -1..1
        self.device = KEYBOARD  # what the player touched last: prompts follow it
        self.faces = dict(XBOX_FACES)  # face button names of the gamepad in use

    def _set(self, source: Hashable, action: Action, down: bool) -> None:
        sources = self._sources[action]
        if down:
            sources.add(source)
        else:
            sources.discard(source)
        held = bool(sources)
        if held and not self.held[action]:
            self._pressed[action] = True
        elif not held and self.held[action]:
            self._released[action] = True
        self.held[action] = held

    def key_event(self, key: int, down: bool, repeat: bool = False) -> None:
        action = self.bindings.get(key)
        if action is None or repeat:
            return
        if down:
            self.device = KEYBOARD
        self._set(("key", key), action, down)

    def pad_button(self, pad: int, button: int, down: bool) -> None:
        """A gamepad button (or a trigger, ``LEFT_TRIGGER``/``RIGHT_TRIGGER``) went down/up."""
        actions = self.pad_bindings.get(button, ())
        if down and actions:
            self.device = GAMEPAD
        for action in actions:
            self._set(("button", pad, button), action, down)

    def pad_trigger(self, pad: int, trigger: int, value: float) -> None:
        """A trigger moved (0..1): a button press past ``TRIGGER_PRESS``, released under
        ``TRIGGER_RELEASE``."""
        actions = self.pad_bindings.get(trigger, ())
        down = bool(actions) and ("button", pad, trigger) in self._sources[actions[0]]
        if not down and value > TRIGGER_PRESS:
            self.pad_button(pad, trigger, True)
        elif down and value < TRIGGER_RELEASE:
            self.pad_button(pad, trigger, False)

    def pad_stick(self, pad: int, x: float, y: float) -> None:
        """The movement stick moved (x right, y up, -1..1). It steers the ship (``movement``)
        and, pushed far enough, presses the d-pad directions (menus)."""
        self._sticks[pad] = (x, y)
        for action, along in (
            (Action.RIGHT, x),
            (Action.LEFT, -x),
            (Action.UP, y),
            (Action.DOWN, -y),
        ):
            source = ("stick", pad, action)
            down = source in self._sources[action]
            if not down and along > STICK_PRESS:
                self.device = GAMEPAD
                self._set(source, action, True)
            elif down and along < STICK_RELEASE:
                self._set(source, action, False)

    def pad_removed(self, pad: int) -> None:
        """A gamepad was unplugged: everything it held is released."""
        self._sticks.pop(pad, None)
        for action, sources in enumerate(self._sources):
            for source in [s for s in sources if s[0] != "key" and s[1] == pad]:
                self._set(source, Action(action), False)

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
        """Unit-length direction (x right, y up): the stick's, wherever it points once past
        ``STICK_DEADZONE`` (full speed: the ship has only its normal and focused speeds), else
        from the four movement actions (keys, d-pad)."""
        best, bx, by = STICK_DEADZONE * STICK_DEADZONE, 0.0, 0.0
        for x, y in self._sticks.values():
            if x * x + y * y > best:
                best, bx, by = x * x + y * y, x, y
        if bx or by:
            r = math.sqrt(best)
            return bx / r, by / r
        x = float(self.held[Action.RIGHT]) - float(self.held[Action.LEFT])
        y = float(self.held[Action.UP]) - float(self.held[Action.DOWN])
        if x and y:
            x *= 0.7071067811865476
            y *= 0.7071067811865476
        return x, y

    def clear(self) -> None:
        """Forget everything (e.g. when the window loses focus)."""
        self.held[:] = False
        for sources in self._sources:
            sources.clear()
        self._sticks.clear()
        self.end_tick()
