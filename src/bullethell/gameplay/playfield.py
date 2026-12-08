"""The playfield: the gameplay rectangle on the z = 0 plane, centred on the origin."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class Playfield:
    """World units. 40 x 52 is the classic vertical ~3:4 field (PLAN §3); the HUD goes beside it.
    Bullets and shots are removed once they are ``margin`` outside it."""

    half_width: float = 20.0
    half_height: float = 26.0
    margin: float = 4.0

    @property
    def rect(self) -> tuple[float, float, float, float]:
        return (-self.half_width, -self.half_height, self.half_width, self.half_height)

    @property
    def despawn_bounds(self) -> tuple[float, float, float, float]:
        m = self.margin
        return (
            -self.half_width - m,
            -self.half_height - m,
            self.half_width + m,
            self.half_height + m,
        )

    def contains(self, x: float, y: float) -> bool:
        return abs(x) <= self.half_width and abs(y) <= self.half_height
