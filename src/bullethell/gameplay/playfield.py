"""The playfield: the gameplay rectangle on the z = 0 plane, centred on the origin."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class Playfield:
    """World units. The field (102 x 66) is where the player can fly; the camera fits it to the
    screen under a one-line HUD strip, with room around it. The tilted camera shows more of the
    plane than the field (a trapezoid, wider at the top): ``view`` covers what a 16:9 or 16:10
    screen shows. Bullets and enemies fly on past the field's edge and are removed ``margin``
    beyond the view, off screen; enemies can only be hit inside the view. Fixed numbers, not
    the live window, so a run plays the same at any window size."""

    half_width: float = 51.0
    half_height: float = 33.0
    view: tuple[float, float, float, float] = (-69.0, -38.0, 69.0, 46.0)  # xmin ymin xmax ymax
    margin: float = 3.0

    @property
    def rect(self) -> tuple[float, float, float, float]:
        return (-self.half_width, -self.half_height, self.half_width, self.half_height)

    @property
    def despawn_bounds(self) -> tuple[float, float, float, float]:
        m = self.margin
        x0, y0, x1, y1 = self.view
        return (x0 - m, y0 - m, x1 + m, y1 + m)

    @property
    def entry_y(self) -> float:
        """Where enemies appear from: just above the top of the screen."""
        return self.view[3] + 4.0

    def in_view(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.view
        return x0 <= x <= x1 and y0 <= y <= y1
