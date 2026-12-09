"""Game controllers (SDL gamepads): opened as they connect, closed as they go. Their buttons,
triggers and movement stick go into ``InputState``; the pad in use names its face buttons for
the prompts and rumbles on request.

SDL maps every supported pad (Xbox, PlayStation, Switch, most others) to one positional layout,
so the bindings (``input.default_pad_bindings``) hold for all of them. Pads already plugged in
when the game starts arrive as connection events like any other.
"""

from __future__ import annotations

import time

from bullethell.core.input import (
    GAMEPAD,
    KEYBOARD,
    LEFT_TRIGGER,
    RIGHT_TRIGGER,
    STICK_PRESS,
    XBOX_FACES,
    InputState,
)
from bullethell.render.sdl3.sdl import sdl3

AXIS_SCALE = 1.0 / 32767.0


def _face_names() -> dict[int, str]:
    labels = {
        sdl3.SDL_GAMEPAD_BUTTON_LABEL_A: "A",
        sdl3.SDL_GAMEPAD_BUTTON_LABEL_B: "B",
        sdl3.SDL_GAMEPAD_BUTTON_LABEL_X: "X",
        sdl3.SDL_GAMEPAD_BUTTON_LABEL_Y: "Y",
        sdl3.SDL_GAMEPAD_BUTTON_LABEL_CROSS: "CROSS",
        sdl3.SDL_GAMEPAD_BUTTON_LABEL_CIRCLE: "CIRCLE",
        sdl3.SDL_GAMEPAD_BUTTON_LABEL_SQUARE: "SQUARE",
        sdl3.SDL_GAMEPAD_BUTTON_LABEL_TRIANGLE: "TRIANGLE",
    }
    return {int(k): v for k, v in labels.items()}


class Gamepads:
    """The connected gamepads, fed by ``EventPump``. If SDL's gamepad subsystem cannot start,
    there are simply none."""

    def __init__(self, input: InputState) -> None:  # noqa: A002
        self.input = input
        self.available = bool(sdl3.SDL_InitSubSystem(sdl3.SDL_INIT_GAMEPAD))
        if not self.available:
            print(f"gamepads unavailable: {sdl3.SDL_GetError().decode(errors='replace')}")
        self._open: dict[int, object] = {}  # instance id -> SDL_Gamepad*
        self._stick: dict[int, list[float]] = {}  # instance id -> [x, y] (SDL: y down)
        self._current: int | None = None  # the pad used last (prompts, rumble)
        self._rumble = (0.0, 0.0)  # strength and end (monotonic seconds) of the last rumble
        self._names = _face_names()
        self._positions = {
            "south": sdl3.SDL_GAMEPAD_BUTTON_SOUTH,
            "east": sdl3.SDL_GAMEPAD_BUTTON_EAST,
            "west": sdl3.SDL_GAMEPAD_BUTTON_WEST,
            "north": sdl3.SDL_GAMEPAD_BUTTON_NORTH,
        }
        self._axes = {
            int(sdl3.SDL_GAMEPAD_AXIS_LEFTX): 0,
            int(sdl3.SDL_GAMEPAD_AXIS_LEFTY): 1,
        }
        self._triggers = {
            int(sdl3.SDL_GAMEPAD_AXIS_LEFT_TRIGGER): LEFT_TRIGGER,
            int(sdl3.SDL_GAMEPAD_AXIS_RIGHT_TRIGGER): RIGHT_TRIGGER,
        }

    @property
    def count(self) -> int:
        return len(self._open)

    def added(self, pad: int) -> None:
        if pad in self._open:
            return
        handle = sdl3.SDL_OpenGamepad(pad)
        if not handle:
            return
        self._open[pad] = handle
        self._stick[pad] = [0.0, 0.0]
        name = sdl3.SDL_GetGamepadName(handle)
        print(f"gamepad connected: {name.decode(errors='replace') if name else 'unknown'}")
        if self._current is None:
            self._use(pad)

    def removed(self, pad: int) -> None:
        handle = self._open.pop(pad, None)
        self._stick.pop(pad, None)
        self.input.pad_removed(pad)
        if handle is not None:
            sdl3.SDL_CloseGamepad(handle)
        if self._current == pad:
            self._current = None
            if self._open:
                self._use(next(iter(self._open)))
            else:
                self.input.device = KEYBOARD  # the last pad is gone: prompts for keys again

    def button(self, pad: int, button: int, down: bool) -> None:
        if down:
            self._use(pad)
        self.input.pad_button(pad, button, down)

    def axis(self, pad: int, axis: int, value: int) -> None:
        v = max(-1.0, value * AXIS_SCALE)
        if axis in self._triggers:
            self.input.pad_trigger(pad, self._triggers[axis], v)
        elif axis in self._axes and pad in self._stick:
            stick = self._stick[pad]
            stick[self._axes[axis]] = v
            self.input.pad_stick(pad, stick[0], -stick[1])
        else:
            return
        if self.input.device == GAMEPAD and abs(v) > STICK_PRESS:
            self._use(pad)  # a second pad taking over

    def _use(self, pad: int) -> None:
        """Make ``pad`` the one in use: the prompts name its buttons."""
        if pad == self._current or pad not in self._open:
            return
        self._current = pad
        handle = self._open[pad]
        faces = {}
        for position, button in self._positions.items():
            label = sdl3.SDL_GetGamepadButtonLabel(handle, button)
            label = int(getattr(label, "value", label))  # an SDL enum: a ctypes value
            faces[position] = self._names.get(label, XBOX_FACES[position])
        self.input.faces = faces

    def rumble(self, low: float, high: float, ms: int) -> None:
        """Rumble the pad in use: ``low``/``high`` are the strengths (0..1) of the heavy and
        the light motor. A weaker rumble does not cut a stronger one short (SDL replaces the
        running one). Pads without motors ignore it."""
        if self._current is None:
            return
        now, strength = time.monotonic(), max(low, high)
        if strength < self._rumble[0] and now < self._rumble[1]:
            return
        self._rumble = (strength, now + ms / 1000.0)
        handle = self._open[self._current]
        lo = int(min(max(low, 0.0), 1.0) * 0xFFFF)
        hi = int(min(max(high, 0.0), 1.0) * 0xFFFF)
        sdl3.SDL_RumbleGamepad(handle, lo, hi, ms)

    def close(self) -> None:
        for handle in self._open.values():
            sdl3.SDL_CloseGamepad(handle)
        self._open.clear()
        if self.available:
            sdl3.SDL_QuitSubSystem(sdl3.SDL_INIT_GAMEPAD)
