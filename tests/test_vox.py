from __future__ import annotations

import struct

import numpy as np
import pytest

from bullethell.tools.vox import EMISSION_SCALE, VoxError, read_vox, write_vox


def palette() -> np.ndarray:
    pal = np.zeros((256, 4), dtype=np.uint8)
    pal[1] = (255, 0, 0, 255)
    pal[2] = (0, 255, 0, 255)
    pal[255] = (1, 2, 3, 255)
    return pal


def test_round_trip_grid_palette_and_materials() -> None:
    grid = np.zeros((3, 4, 5), dtype=np.uint8)
    grid[0, 0, 0] = 1
    grid[2, 3, 4] = 2
    grid[1, 2, 3] = 255
    mats = {2: {"_type": "_emit", "_emit": "0.5", "_flux": "1"}}
    vox = read_vox(write_vox(grid, palette(), mats))
    assert vox.version == 150 and len(vox.models) == 1
    assert vox.models[0].size == (3, 4, 5)
    assert np.array_equal(vox.models[0].grid(), grid)
    assert np.array_equal(vox.palette, palette())  # index i -> entry i, incl. 255
    emission = vox.emission()
    assert emission[2] == pytest.approx(0.5 * 2.0 * EMISSION_SCALE)
    assert emission[1] == 0.0


def test_unknown_chunks_are_skipped() -> None:
    data = bytearray(write_vox(np.ones((1, 1, 1), np.uint8), palette()))
    extra = b"nTRN" + struct.pack("<ii", 4, 0) + b"\0\0\0\0"
    data[16:20] = struct.pack("<i", struct.unpack_from("<i", data, 16)[0] + len(extra))
    data[20:20] = extra  # first child of MAIN
    vox = read_vox(bytes(data))
    assert vox.models[0].grid().sum() == 1


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: b"NOPE" + d[4:],  # bad magic
        lambda d: d[:-30],  # truncated
        lambda d: d.replace(b"RGBA", b"XXXX"),  # no palette
    ],
)
def test_bad_files_raise(mutate) -> None:
    data = write_vox(np.ones((2, 2, 2), np.uint8), palette())
    with pytest.raises(VoxError):
        read_vox(mutate(data))
