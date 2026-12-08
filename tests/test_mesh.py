from __future__ import annotations

import numpy as np

from bullethell.assets.meshes import load_mesh_arrays
from bullethell.render.mesh import AO, COLOR, NORMAL, POS, VERTEX_FLOATS, unit_cube


def test_unit_cube_faces_wind_counter_clockwise_outwards() -> None:
    vertices, indices = unit_cube()
    assert vertices.dtype == np.float32 and indices.dtype == np.uint16
    assert vertices.shape == (24, VERTEX_FLOATS)
    assert np.abs(vertices[:, POS]).max() == 0.5
    assert np.all(vertices[:, COLOR] == 1.0) and np.all(vertices[:, AO] == 1.0)
    tris = indices.astype(np.int64).reshape(-1, 3)
    p = vertices[tris][:, :, POS]
    normals = vertices[tris[:, 0], NORMAL]
    winding = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert np.all(np.einsum("ij,ij->i", winding, normals) > 0)


def test_committed_meshes_load() -> None:
    for name in ("player", "grunt", "orb"):
        mesh = load_mesh_arrays(name)
        assert mesh.vertices.shape[1] == VERTEX_FLOATS and mesh.vertices.dtype == np.float32
        assert mesh.indices.dtype == np.uint16 and mesh.indices.max() < len(mesh.vertices)
