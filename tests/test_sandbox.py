from __future__ import annotations

import numpy as np
import pytest

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action, InputState
from bullethell.render.instance import FLASH, INSTANCE_FLOATS, PITCH, ROLL, YAW, X, Y, Z
from bullethell.scenes.sandbox import DroneSquad, OrbField, PlayerShip


def test_orb_tick_writes_float32_state_in_place() -> None:
    field = OrbField(1000)
    buffers = (field.instances, field.state.prev, field.state.curr)
    pointers = [b.ctypes.data for b in buffers]
    field.reset(12.5)
    field.tick(12.5 + TICK_DT)
    field.write_instances(0.5)
    assert [b.ctypes.data for b in buffers] == pointers
    assert all(b.dtype == np.float32 for b in buffers)
    assert field.instances.shape == (1000, INSTANCE_FLOATS)
    x, y, z = field.state.curr[:3]
    assert np.allclose(np.hypot(x, y), field.radius, rtol=1e-4)
    assert np.all(np.abs(z - field.z0) <= field.bob + 1e-6)


def test_interpolation_endpoints() -> None:
    field = OrbField(200)
    field.reset(1.0)
    field.tick(1.0 + TICK_DT)
    columns = [X, Y, Z, YAW, PITCH]
    field.write_instances(0.0)
    assert np.allclose(field.instances[:, columns], field.state.prev.T)
    field.write_instances(1.0)
    assert np.allclose(field.instances[:, columns], field.state.curr.T)


def test_orbs_are_deterministic_for_a_seed() -> None:
    a, b = OrbField(300, seed=7), OrbField(300, seed=7)
    for field in (a, b):
        field.reset(0.0)
        for tick in range(1, 31):
            field.tick(tick * TICK_DT)
    assert np.array_equal(a.state.curr, b.state.curr)
    assert np.array_equal(a.instances, b.instances)


def test_player_moves_per_tick_focus_slows_and_banks() -> None:
    input = InputState({1: Action.RIGHT, 2: Action.FOCUS})  # noqa: A001
    ship = PlayerShip()
    x0, _ = ship.position
    input.key_event(1, True)
    ship.tick(input)
    fast = ship.position[0] - x0
    input.key_event(2, True)
    ship.tick(input)
    assert fast == pytest.approx(PlayerShip.SPEED * TICK_DT)
    assert ship.position[0] - x0 - fast == pytest.approx(PlayerShip.FOCUS_SPEED * TICK_DT)
    ship.write_instances(1.0)
    assert ship.instances[0, ROLL] > 0.0  # banking right


def test_drones_face_down_and_flash_in_turn() -> None:
    squad = DroneSquad(count=3)
    squad.tick(0)
    assert np.allclose(squad.state.curr[2], np.pi, atol=0.3)  # yaw ~ pi: nose down the screen
    assert squad.instances[0, FLASH] == 1.0 and squad.instances[1:, FLASH].sum() == 0.0
    squad.tick(DroneSquad.FLASH_EVERY)
    assert squad.instances[1, FLASH] == 1.0
    squad.tick(DroneSquad.FLASH_EVERY + DroneSquad.FLASH_TICKS)
    assert squad.instances[:, FLASH].sum() == 0.0
