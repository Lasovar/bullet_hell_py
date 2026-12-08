from __future__ import annotations

import numpy as np

from bullethell.render.mesh import AO, COLOR, EMISSION, NORMAL, POS
from bullethell.tools.mesher import AO_CURVE, mesh_voxels

PALETTE = np.zeros((256, 4), dtype=np.uint8)
PALETTE[1] = (255, 255, 255, 255)
PALETTE[2] = (255, 0, 0, 255)
EMISSION_TABLE = np.zeros(256, dtype=np.float32)
EMISSION_TABLE[2] = 3.0


def mesh(grid: np.ndarray, greedy: bool = True):
    return mesh_voxels(grid.astype(np.uint8), PALETTE, EMISSION_TABLE, greedy=greedy)


def winding_ok(m) -> bool:
    tris = m.indices.astype(np.int64).reshape(-1, 3)
    p = m.vertices[tris][:, :, POS]
    n = m.vertices[tris[:, 0], NORMAL]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return bool(np.all(np.einsum("ij,ij->i", cross, n) > 0))


def test_single_voxel_is_a_centred_unit_cube() -> None:
    m = mesh(np.ones((1, 1, 1)))
    assert m.quads == 6 and len(m.indices) == 36
    assert np.allclose(np.abs(m.vertices[:, POS]), 0.5)
    assert np.all(m.vertices[:, AO] == 1.0)  # nothing nearby occludes
    assert winding_ok(m)


def test_solid_block_merges_to_six_quads() -> None:
    m = mesh(np.ones((3, 4, 5)))
    assert m.quads == 6
    assert winding_ok(m)
    unmerged = mesh(np.ones((3, 4, 5)), greedy=False)
    assert unmerged.quads == 2 * (3 * 4 + 4 * 5 + 3 * 5)


def test_hidden_faces_are_culled_and_colours_do_not_merge() -> None:
    grid = np.zeros((2, 1, 1))
    grid[0, 0, 0], grid[1, 0, 0] = 1, 2
    m = mesh(grid)
    assert m.quads == 10  # 12 faces minus the shared pair; no merging across colours
    red = m.vertices[:, COLOR][:, 1] == 0.0
    assert np.all(m.vertices[red, EMISSION] == 3.0)
    assert np.all(m.vertices[~red, EMISSION] == 0.0)


def test_ao_darkens_corners_next_to_a_pillar() -> None:
    grid = np.zeros((3, 3, 2))
    grid[:, :, 0] = 1  # 3x3 floor
    grid[1, 1, 1] = 1  # pillar on the centre
    m = mesh(grid)
    assert winding_ok(m)
    top = (m.vertices[:, NORMAL][:, 2] == 1.0) & (m.vertices[:, POS][:, 2] == 0.0)
    levels = set(np.round(m.vertices[top, AO], 4).tolist())
    assert levels >= {float(AO_CURVE[2]), float(AO_CURVE[3])}  # darkened near the pillar
    assert min(levels) == float(np.round(AO_CURVE[2], 4))  # one side only: never below level 2
