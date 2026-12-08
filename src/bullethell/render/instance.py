"""The instance row shared by every lit mesh draw (mirrors lit.vert.hlsl).

12 float32 = 48 bytes: ``[x, y, z, scale, yaw, pitch, roll, flash, r, g, b, emission]``.

* position in world units; ``scale`` = world units per model unit (one voxel)
* rotation applied roll (about the model's forward +y), then pitch (about x), then yaw (about z),
  in radians; a model's nose points to +y at yaw 0
* ``flash`` 0-1 blends towards white (hit feedback)
* ``r, g, b`` multiply the mesh colours; ``emission`` adds an unlit glow of the tinted colour

Pools keep their instance arrays in this layout so they can be uploaded as they are.
"""

from __future__ import annotations

import numpy as np

INSTANCE_FLOATS = 12
X, Y, Z, SCALE, YAW, PITCH, ROLL, FLASH, R, G, B, EMISSION = range(INSTANCE_FLOATS)


def new_instances(count: int, scale: float = 1.0) -> np.ndarray:
    """A zeroed ``(count, INSTANCE_FLOATS)`` float32 array with unit scale and white tint."""
    rows = np.zeros((count, INSTANCE_FLOATS), dtype=np.float32)
    rows[:, SCALE] = scale
    rows[:, R : B + 1] = 1.0
    return rows
