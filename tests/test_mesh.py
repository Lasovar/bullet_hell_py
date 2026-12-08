from __future__ import annotations

import numpy as np

from bullethell.render.mesh import unit_cube


def test_unit_cube_faces_wind_counter_clockwise_outwards() -> None:
    vertices, indices = unit_cube()
    assert vertices.dtype == np.float32 and indices.dtype == np.uint16
    assert np.abs(vertices[:, :3]).max() == 0.5
    tris = vertices[indices.astype(np.int64).reshape(-1, 3), :3]
    normals = vertices[indices.astype(np.int64).reshape(-1, 3)[:, 0], 3:]
    winding = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    assert np.all(np.einsum("ij,ij->i", winding, normals) > 0)
