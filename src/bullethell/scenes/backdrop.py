"""The sky behind the menus: a level's backdrop drifting by at cruise speed, with no world."""

from __future__ import annotations

from bullethell.gameplay.playfield import Playfield
from bullethell.gameplay.world import World
from bullethell.render.camera import Camera
from bullethell.render.renderer import BackgroundParams, Renderer
from bullethell.scenes.skies import SKIES
from bullethell.scenes.world_view import CAMERA_BOTTOM, CAMERA_SIDE, TRAIL_EXPOSURE, camera_top


class SkyBackdrop:
    """Framed like the game (same camera), so going from a menu into a run keeps the sky."""

    def __init__(self, sky: str = "violet") -> None:
        self.camera = Camera()
        self.params = BackgroundParams(sky=SKIES[sky])
        self.ticks = 0
        self._aspect = 0.0

    def tick(self) -> None:
        self.ticks += 1

    def render(self, renderer: Renderer, alpha: float) -> None:
        width, height = renderer.size
        aspect = width / max(height, 1)
        if aspect != self._aspect:
            field = Playfield()
            self.camera.fit(
                field.half_width,
                field.half_height,
                aspect,
                top=camera_top(),
                bottom=CAMERA_BOTTOM,
                side=CAMERA_SIDE,
            )
            self._aspect = aspect
        t = (self.ticks + alpha) / 60.0
        p = self.params
        p.scroll, p.time = t * World.CRUISE, t
        p.trail, p.warp = World.CRUISE * TRAIL_EXPOSURE, 0.0
        renderer.set_camera(self.camera)
        renderer.draw_background(p)
