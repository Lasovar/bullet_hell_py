"""The playfield: the gameplay rectangle on the z = 0 plane, centred on the origin."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class Playfield:
    """World units. 68 x 44: wide, filling a 16:9 screen under a one-line HUD strip (the tilted
    camera shows the far edge narrower). Bullets and shots are removed once they are ``margin``
    outside it."""

    half_width: float = 34.0
    half_height: float = 22.0
    margin: float = 2.0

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
