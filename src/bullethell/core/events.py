"""OS event pump: SDL events → ``InputState`` + quit/focus flags. One call per frame."""

from __future__ import annotations

import ctypes

from bullethell.core.input import InputState
from bullethell.render.sdl3.sdl import sdl3


class EventPump:
    def __init__(self, input: InputState) -> None:  # noqa: A002
        self.input = input
        self.quit = False
        self._event = sdl3.SDL_Event()
        self._ref = ctypes.byref(self._event)  # built once, reused every poll

    def poll(self) -> None:
        """Drain the event queue. Sets ``quit`` when the window is closed (or Cmd+Q)."""
        event, input = self._event, self.input  # noqa: A001
        while sdl3.SDL_PollEvent(self._ref):
            kind = event.type
            if kind == sdl3.SDL_EVENT_KEY_DOWN or kind == sdl3.SDL_EVENT_KEY_UP:
                key = event.key
                input.key_event(int(key.key), kind == sdl3.SDL_EVENT_KEY_DOWN, bool(key.repeat))
            elif kind == sdl3.SDL_EVENT_QUIT:
                self.quit = True
            elif kind == sdl3.SDL_EVENT_WINDOW_FOCUS_LOST:
                input.clear()  # keys released while unfocused never send KEY_UP
