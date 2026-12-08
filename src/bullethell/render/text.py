"""Bitmap text: an 8x8 font atlas and vectorized layout into instance rows (one quad per glyph)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bullethell import paths

GLYPH_PX = 8
ATLAS_COLUMNS, ATLAS_ROWS = 16, 8  # 128 glyphs → 128 x 64 px atlas
#: Instance row: [x, y, size, glyph, r, g, b, a]; mirrors text.vert.hlsl.
TEXT_FLOATS = 8
FONT_PATH = paths.ASSETS / "fonts" / "font8x8_basic.bin"

#: Extra glyphs drawn into the font's empty slots (control codes and DEL): UI icons and the
#: pieces of bars and panels. Use them in strings like any character.
BLOCK = "\x7f"  # a solid cell: panels and full bar segments
ARROW = "\x01"  # menu cursor
SHIP = "\x02"  # a ship left (lives)
POWER = "\x03"  # power
#: Bar ends filled from the left by 1..7 of a cell's 8 columns (``BLOCK`` is all 8).
BAR_PARTS = tuple(chr(0x10 + i) for i in range(7))
EXTRA_GLYPHS: dict[int, tuple[int, ...]] = {  # 8 rows each, bit 0 = left column
    0x7F: (0xFF,) * 8,
    0x01: (0x02, 0x06, 0x0E, 0x1E, 0x0E, 0x06, 0x02, 0x00),
    0x02: (0x18, 0x18, 0x3C, 0x7E, 0xFF, 0xDB, 0x99, 0x18),
    0x03: (0x18, 0x3C, 0x7E, 0xFF, 0xFF, 0x7E, 0x3C, 0x18),
    **{0x10 + i: ((1 << (i + 1)) - 1,) * 8 for i in range(7)},
}


def load_font_atlas(path: Path = FONT_PATH) -> np.ndarray:
    """``(64, 128)`` uint8 coverage atlas (0 or 255) from 128 glyphs of 8 bytes (bit 0 = left),
    with ``EXTRA_GLYPHS`` in the empty slots."""
    glyphs = np.fromfile(path, dtype=np.uint8).reshape(128, GLYPH_PX).copy()
    for code, rows in EXTRA_GLYPHS.items():
        glyphs[code] = rows
    bits = np.unpackbits(glyphs, axis=1, bitorder="little").reshape(128, GLYPH_PX, GLYPH_PX)
    atlas = bits.reshape(ATLAS_ROWS, ATLAS_COLUMNS, GLYPH_PX, GLYPH_PX).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(
        atlas.reshape(ATLAS_ROWS * GLYPH_PX, ATLAS_COLUMNS * GLYPH_PX) * 255
    )


class TextBatch:
    """Glyph quads for one frame, laid out with NumPy (no per-character Python loop).

    Layouts are cached by their arguments: a HUD redraws mostly the same strings every frame, and
    a cache hit is one row copy instead of a dozen small NumPy calls.
    """

    CACHE_LIMIT = 512

    def __init__(self, capacity: int = 8192) -> None:
        self.array = np.zeros((capacity, TEXT_FLOATS), dtype=np.float32)
        self.count = 0
        self._cache: dict[tuple, np.ndarray] = {}

    def clear(self) -> None:
        self.count = 0

    def add(
        self,
        text: str,
        x: float,
        y: float,
        size: float,
        color: tuple[float, float, float, float],
        line_spacing: float = 1.25,
    ) -> None:
        """Lay out ``text`` (ASCII, ``\\n`` for new lines) with its top-left at pixel (x, y)."""
        key = (text, x, y, size, tuple(color), line_spacing)
        rows = self._cache.get(key)
        if rows is None:
            rows = self._layout(text, x, y, size, color, line_spacing)
            if len(self._cache) >= self.CACHE_LIMIT:
                self._cache.clear()
            self._cache[key] = rows
        n = min(len(rows), self.array.shape[0] - self.count)
        if n > 0:
            self.array[self.count : self.count + n] = rows[:n]
            self.count += n

    @staticmethod
    def _layout(
        text: str,
        x: float,
        y: float,
        size: float,
        color: tuple[float, float, float, float],
        line_spacing: float,
    ) -> np.ndarray:
        codes = np.frombuffer(text.encode("ascii", "replace"), dtype=np.uint8)
        newline = codes == 10
        index = np.arange(codes.size)
        line = np.cumsum(newline) - newline
        line_start = np.maximum.accumulate(np.where(newline, index + 1, 0)) if codes.size else index
        column = index - line_start
        visible = (codes != 32) & (codes != 10) & (codes != 0)  # extra glyphs in 1..31 too
        rows = np.empty((int(visible.sum()), TEXT_FLOATS), dtype=np.float32)
        rows[:, 0] = x + column[visible] * size
        rows[:, 1] = y + line[visible] * size * line_spacing
        rows[:, 2] = size
        rows[:, 3] = codes[visible]
        rows[:, 4:8] = color
        return rows

    def add_shadowed(
        self,
        text: str,
        x: float,
        y: float,
        size: float,
        color: tuple[float, float, float, float],
    ) -> None:
        """Text with a 1-texel dark drop shadow, readable over any background."""
        offset = size / GLYPH_PX
        self.add(text, x + offset, y + offset, size, (0.0, 0.0, 0.0, 0.85 * color[3]))
        self.add(text, x, y, size, color)


#: Game UI is laid out on a 240-line screen, matching the CRT signal: one UI pixel is one
#: scanline, so an 8 px glyph spans 8 scanlines and every font pixel lands on a line.
UI_LINES = 240


def ui_pixel(output_height: int) -> float:
    """Output pixels per UI pixel (one scanline of the 240-line UI screen)."""
    return output_height / UI_LINES


def pixel_scale(output_height: int) -> int:
    """Integer magnification for the 8 px font so UI text stays crisp and about 1/55 of the screen
    height (2x at ~900 px, 3x at 1440 px, 5x at 2160 px)."""
    return max(1, round(output_height / 450))
