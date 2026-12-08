"""What the player chose in the options menu, kept between runs (``options.json``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from bullethell.core.storage import read_json, write_json

VOLUME_STEPS = 10


@dataclass(slots=True)
class Preferences:
    effects_off: frozenset[str] = frozenset()  # names from post.effect.EFFECT_OPTIONS
    music: int = 7  # volume, 0..VOLUME_STEPS
    sound: int = 8
    path: Path | None = field(default=None, compare=False)  # None: not saved

    @classmethod
    def load(cls, path: Path | None, known_effects: tuple[str, ...]) -> Preferences:
        """The saved choices; anything missing or unknown falls back to the default."""
        prefs = cls(path=path)
        data = read_json(path)
        if not isinstance(data, dict):
            return prefs
        off = data.get("effects_off", [])
        if isinstance(off, list):
            prefs.effects_off = frozenset(str(n) for n in off) & frozenset(known_effects)
        for name in ("music", "sound"):
            value = data.get(name)
            if isinstance(value, int) and 0 <= value <= VOLUME_STEPS:
                setattr(prefs, name, value)
        return prefs

    def save(self) -> bool:
        return write_json(
            self.path,
            {"effects_off": sorted(self.effects_off), "music": self.music, "sound": self.sound},
        )
