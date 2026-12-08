from __future__ import annotations

from bullethell.core.input import Action, InputState

LEFT_KEY, SHOOT_KEY, UP_KEY = 1, 2, 3


def make() -> InputState:
    return InputState({LEFT_KEY: Action.LEFT, SHOOT_KEY: Action.SHOOT, UP_KEY: Action.UP})


def test_press_is_seen_by_exactly_one_tick() -> None:
    state = make()
    state.key_event(SHOOT_KEY, True)
    state.key_event(SHOOT_KEY, False)  # tapped and released between ticks
    assert state.pressed(Action.SHOOT) and not state.is_held(Action.SHOOT)
    state.end_tick()
    assert not state.pressed(Action.SHOOT)


def test_repeat_and_unbound_keys_are_ignored() -> None:
    state = make()
    state.key_event(SHOOT_KEY, True)
    state.end_tick()
    state.key_event(SHOOT_KEY, True, repeat=True)
    assert not state.pressed(Action.SHOOT) and state.is_held(Action.SHOOT)
    state.key_event(999, True)  # unbound: no error


def test_diagonal_movement_is_normalized() -> None:
    state = make()
    state.key_event(LEFT_KEY, True)
    state.key_event(UP_KEY, True)
    x, y = state.movement()
    assert x < 0 < y and abs(x * x + y * y - 1.0) < 1e-9
    state.clear()
    assert state.movement() == (0.0, 0.0)
