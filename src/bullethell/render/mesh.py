"""CPU-side mesh data (float32 vertices, uint16 indices) ready for GPU upload.

Vertex layout (mirrors lit.vert.hlsl), 12 float32 = 48 bytes:
``[px, py, pz, nx, ny, nz, r, g, b, ao, emission, unused]``. Colours are linear RGB; ``ao`` is
the baked ambient-occlusion factor (1 = open); ``emission`` adds ``colour * emission`` unlit.
"""

from __future__ import annotations

import numpy as np

VERTEX_FLOATS = 12
POS, NORMAL, COLOR, AO, EMISSION = slice(0, 3), slice(3, 6), slice(6, 9), 9, 10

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
    """White cube of edge 1 centred on the origin with flat normals, no AO, no emission.

    Returns ``(vertices, indices)``: ``(24, VERTEX_FLOATS)`` float32 and ``(36,)`` uint16,
    counter-clockwise front faces.
    """
    vertices = np.zeros((24, VERTEX_FLOATS), dtype=np.float32)
    indices = np.empty(36, dtype=np.uint16)
    corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=np.float32) * 0.5
    for face, (n, u, v) in enumerate(_FACES):
        n, u, v = (np.array(a, dtype=np.float32) for a in (n, u, v))
        base = face * 4
        vertices[base : base + 4, POS] = 0.5 * n + corners[:, :1] * u + corners[:, 1:] * v
        vertices[base : base + 4, NORMAL] = n
        indices[face * 6 : face * 6 + 6] = base + np.array([0, 1, 2, 0, 2, 3])
    vertices[:, COLOR] = 1.0
    vertices[:, AO] = 1.0
    return vertices, indices
