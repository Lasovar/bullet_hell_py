"""The audio service: ``play`` a sound effect by name, pick the music by name.

``Audio`` holds what every backend shares (volumes, throttling, which song is wanted); a
backend implements the few primitive operations (template methods). ``SDLMixerAudio`` plays
through SDL3_mixer; ``NullAudio`` is silent and records calls (tests, benchmarks, no device).
Cold path: a few calls per tick.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from bullethell.audio.sounds import SOUNDS
from bullethell.core.preferences import VOLUME_STEPS

MUSIC_FADE = 0.8  # seconds: songs cross-fade


def volume_gain(step: int) -> float:
    """A volume setting (0..``VOLUME_STEPS``) as a gain: squared, so the steps sound even."""
    return (max(0, min(step, VOLUME_STEPS)) / VOLUME_STEPS) ** 2


class Audio(ABC):
    def __init__(self) -> None:
        self.ticks = 0
        self.music_gain = volume_gain(7)
        self.sound_gain = volume_gain(8)
        self.song: str | None = None  # the song asked for (it may still be rendering)
        self.music_paused = False
        self._last_played: dict[str, int] = {}

    def tick(self) -> None:
        """Once per game tick (sound throttling counts ticks)."""
        self.ticks += 1

    def play(self, name: str, volume: float = 1.0) -> bool:
        """Start a sound effect, unless the same one started less than its ``gap`` ago.
        Returns whether it started."""
        sound = SOUNDS.get(name)
        if sound is None or self.sound_gain <= 0.0:
            return False
        last = self._last_played.get(name)
        if last is not None and self.ticks - last < sound.gap:
            return False
        self._last_played[name] = self.ticks
        self._start_sound(name, sound.volume * volume * self.sound_gain)
        return True

    def music(self, name: str | None) -> None:
        """Switch to the song ``name`` (cross-fading), or fade out with None. Asking for the
        song already playing does nothing, so scenes may ask every tick."""
        if name == self.song:
            return
        self.song = name
        self._switch_music(name)

    def pause_music(self, paused: bool) -> None:
        if paused != self.music_paused:
            self.music_paused = paused
            self._pause_music(paused)

    def set_volume(self, music: int, sound: int) -> None:
        """Volume settings (0..``VOLUME_STEPS``); music changes at once, sounds from the next."""
        self.music_gain, self.sound_gain = volume_gain(music), volume_gain(sound)
        self._apply_music_gain()

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release the device."""

    @abstractmethod
    def _start_sound(self, name: str, gain: float) -> None: ...

    @abstractmethod
    def _switch_music(self, name: str | None) -> None: ...

    @abstractmethod
    def _pause_music(self, paused: bool) -> None: ...

    @abstractmethod
    def _apply_music_gain(self) -> None: ...


class NullAudio(Audio):
    """Silent; remembers what was played (tests)."""

    def __init__(self) -> None:
        super().__init__()
        self.played: list[str] = []

    def _start_sound(self, name: str, gain: float) -> None:
        self.played.append(name)

    def _switch_music(self, name: str | None) -> None: ...
    def _pause_music(self, paused: bool) -> None: ...
    def _apply_music_gain(self) -> None: ...
