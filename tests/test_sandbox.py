from __future__ import annotations

import numpy as np
import pytest

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action, InputState
from bullethell.scenes.sandbox import OrbitField, PlayerMarker


def test_orbit_tick_writes_float32_state_in_place() -> None:
    field = OrbitField(1000)
    buffers = (field.instances, field.prev, field.curr)
    pointers = [b.ctypes.data for b in buffers]
    field.reset(12.5)
    field.tick(12.5 + TICK_DT)
    field.write_instances(0.5)
    assert [b.ctypes.data for b in buffers] == pointers
    assert all(b.dtype == np.float32 for b in buffers)
    radius = np.hypot(field.curr[:, 0], field.curr[:, 1])
    assert np.allclose(radius, field.radius, rtol=1e-4)
    assert np.all(np.abs(field.curr[:, 2] - field.z0) <= field.bob + 1e-6)


def test_orbit_interpolation_endpoints() -> None:
    field = OrbitField(200)
    field.reset(1.0)
    field.tick(1.0 + TICK_DT)
    field.write_instances(0.0)
    assert np.allclose(field.instances[:, 0:3], field.prev[:, 0:3])
    assert np.allclose(field.instances[:, 7], field.prev[:, 3])
    field.write_instances(1.0)
    assert np.allclose(field.instances[:, 0:3], field.curr[:, 0:3])
    assert np.allclose(field.instances[:, 7], field.curr[:, 3])


def test_orbit_is_deterministic_for_a_seed() -> None:
    a, b = OrbitField(300, seed=7), OrbitField(300, seed=7)
    for field in (a, b):
        field.reset(0.0)
        for tick in range(1, 31):
            field.tick(tick * TICK_DT)
    assert np.array_equal(a.curr, b.curr)
    assert np.array_equal(a.instances, b.instances)


def test_player_moves_per_tick_and_focus_slows() -> None:
    keys = {1: Action.RIGHT, 2: Action.FOCUS}
    input = InputState(keys)  # noqa: A001
    player = PlayerMarker()
    input.key_event(1, True)
    player.tick(input)
    fast = float(player.pos[0])
    input.key_event(2, True)
    player.tick(input)
    assert fast == pytest.approx(PlayerMarker.SPEED * TICK_DT)
    assert float(player.pos[0]) - fast == pytest.approx(PlayerMarker.FOCUS_SPEED * TICK_DT)
