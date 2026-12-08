from __future__ import annotations

import numpy as np

from bullethell.render.text import TextBatch, load_font_atlas


def test_atlas_places_glyphs_in_a_16_column_grid() -> None:
    atlas = load_font_atlas()
    assert atlas.shape == (64, 128) and atlas.dtype == np.uint8
    a = atlas[32:40, 8:16]  # 'A' = 0x41 → row 4, column 1
    assert a[0].tolist() == [0, 0, 255, 255, 0, 0, 0, 0]  # "..##...." top row
    assert atlas[0:8, 0:8].max() == 0  # NUL is blank


def test_layout_handles_newlines_spaces_and_capacity() -> None:
    batch = TextBatch(capacity=5)
    batch.add("AB C\nD", 10, 20, size=16, color=(1, 0, 0, 1))
    rows = batch.array[: batch.count]
    assert batch.count == 4  # space and newline produce no quads
    assert rows[:, 3].tolist() == [ord("A"), ord("B"), ord("C"), ord("D")]
    assert rows[:, 0].tolist() == [10, 26, 58, 10]  # column * size
    assert rows[:, 1].tolist() == [20, 20, 20, 40]  # second line at 1.25 * size
    batch.add("XYZ", 0, 0, 8, (1, 1, 1, 1))
    assert batch.count == 5  # clipped to capacity
