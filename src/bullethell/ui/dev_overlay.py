"""F3 dev overlay: frame timing, tick/render cost, GPU counters, pool counts.

The text is rebuilt four times a second (string formatting is not free); in between, the cached
string is queued as-is.
"""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING

from bullethell.render.text import GLYPH_PX, pixel_scale

if TYPE_CHECKING:
    from bullethell.game import Game

REFRESH_S = 0.25
COLOR = (0.75, 1.0, 0.8, 1.0)


class DevOverlay:
    def __init__(self, visible: bool = False) -> None:
        self.visible = visible
        self._text = ""
        self._next_refresh = 0.0

    def draw(self, game: Game, now: float) -> None:
        if not self.visible:
            return
        if now >= self._next_refresh:
            self._text = self.compose(game)
            self._next_refresh = now + REFRESH_S
        renderer = game.services.renderer
        size = GLYPH_PX * pixel_scale(renderer.size[1])
        renderer.draw_text(
            self._text, size * 0.75, size * 0.75, size=size, color=COLOR, overlay=True
        )

    @staticmethod
    def compose(game: Game) -> str:
        s = game.services
        r, g = game.stats.recent, s.renderer.stats
        clock = s.clock
        w, h = s.renderer.size
        keys = "F3 overlay" + ("  F2 crt  F4 glitch" if s.settings.dev else "")
        counts = {}
        for scene in s.scenes.scenes:
            counts.update(scene.debug_counts())
        lines = [
            f"bullet_hell_py{'  [dev]' if s.settings.dev else ''}   {keys}",
            *textwrap.wrap(s.renderer.describe(), 64),
            f"output {w}x{h}",
            "",
            f"fps {r.fps:6.1f}   frame {r.frame:5.2f} ms   max {r.frame_max:6.2f}"
            f"   long {r.long_frames * 100:4.1f}%",
            f"cpu  events {r.events:5.2f}  update {r.update:5.2f}  render {r.render:5.2f}"
            f"  wait {r.wait:5.2f}",
            f"ticks {game.ticks_last_frame}/frame   alpha {clock.alpha:4.2f}"
            f"   dropped {clock.dropped_time:5.2f} s",
            f"gpu  passes {g.render_passes}  draws {g.draw_calls}  instances {g.instances}"
            f"  particles {g.particles}"
            f"  upload {g.uploaded_bytes / 1024:6.1f} KB  glyphs {g.glyphs}",
            "  ".join(f"{k} {v}" for k, v in counts.items()),
        ]
        return "\n".join(lines)
