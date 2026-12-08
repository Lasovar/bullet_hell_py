from __future__ import annotations

import numpy as np

from bullethell.spike import OrbitField


def test_orbit_update_writes_float32_instances_in_place() -> None:
    field = OrbitField(1000)
    buffer = field.instances
    pointer = buffer.ctypes.data
    field.update(12.5)
    assert field.instances is buffer and buffer.ctypes.data == pointer
    assert buffer.dtype == np.float32
    radius = np.hypot(buffer[:, 0], buffer[:, 1])
    assert np.allclose(radius, field.radius, rtol=1e-4)
    assert np.all(np.abs(buffer[:, 2] - field.z0) <= field.bob + 1e-6)
