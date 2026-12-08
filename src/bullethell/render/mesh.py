"""CPU-side mesh data (float32 vertices, uint16 indices) ready for GPU upload."""

from __future__ import annotations

import numpy as np

# (normal, u, v) with u x v = normal, so corners -u-v, +u-v, +u+v, -u+v wind counter-clockwise
# when seen from outside.
_FACES = (
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
)


def unit_cube() -> tuple[np.ndarray, np.ndarray]:
    """Cube of edge 1 centred on the origin with flat normals.

    Returns ``(vertices, indices)``: vertices are ``(24, 6)`` float32 ``[px, py, pz, nx, ny, nz]``,
    indices are ``(36,)`` uint16, counter-clockwise front faces.
    """
    vertices = np.empty((24, 6), dtype=np.float32)
    indices = np.empty(36, dtype=np.uint16)
    corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=np.float32) * 0.5
    for face, (n, u, v) in enumerate(_FACES):
        n, u, v = (np.array(a, dtype=np.float32) for a in (n, u, v))
        base = face * 4
        vertices[base : base + 4, :3] = 0.5 * n + corners[:, :1] * u + corners[:, 1:] * v
        vertices[base : base + 4, 3:] = n
        indices[face * 6 : face * 6 + 6] = base + np.array([0, 1, 2, 0, 2, 3])
    return vertices, indices
