from __future__ import annotations

from bullethell.core.input import GAMEPAD, KEYBOARD, RIGHT_TRIGGER, Action, InputState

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


# Gamepads (core.gamepads feeds these calls from SDL events).
SOUTH, START, DPAD_UP = 10, 11, 12
PAD = 7


def make_pad() -> InputState:
    return InputState(
        {SHOOT_KEY: Action.SHOOT, LEFT_KEY: Action.LEFT},
        {
            SOUTH: (Action.SHOOT,),
            RIGHT_TRIGGER: (Action.SHOOT,),
            START: (Action.PAUSE, Action.CONFIRM),
            DPAD_UP: (Action.UP,),
        },
    )


def test_a_pad_button_can_mean_several_actions_and_prompts_follow_the_device() -> None:
    state = make_pad()
    assert state.device == KEYBOARD
    state.pad_button(PAD, START, True)
    assert state.pressed(Action.PAUSE) and state.pressed(Action.CONFIRM)
    assert state.device == GAMEPAD
    state.key_event(SHOOT_KEY, True)
    assert state.device == KEYBOARD


def test_an_action_stays_held_while_any_of_its_sources_is() -> None:
    state = make_pad()
    state.key_event(SHOOT_KEY, True)
    state.pad_button(PAD, SOUTH, True)
    state.end_tick()
    state.key_event(SHOOT_KEY, False)
    assert state.is_held(Action.SHOOT) and not state.released(Action.SHOOT)
    state.pad_button(PAD, SOUTH, False)
    assert not state.is_held(Action.SHOOT) and state.released(Action.SHOOT)


def test_triggers_press_past_half_way_and_release_near_the_top() -> None:
    state = make_pad()
    state.pad_trigger(PAD, RIGHT_TRIGGER, 0.4)
    assert not state.is_held(Action.SHOOT)
    state.pad_trigger(PAD, RIGHT_TRIGGER, 0.7)
    assert state.pressed(Action.SHOOT) and state.is_held(Action.SHOOT)
    state.pad_trigger(PAD, RIGHT_TRIGGER, 0.4)  # between the thresholds: still held
    assert state.is_held(Action.SHOOT)
    state.pad_trigger(PAD, RIGHT_TRIGGER, 0.1)
    assert not state.is_held(Action.SHOOT)


def test_the_stick_steers_at_full_speed_past_its_dead_zone() -> None:
    state = make_pad()
    state.pad_stick(PAD, 0.1, 0.15)  # resting drift
    assert state.movement() == (0.0, 0.0)
    state.pad_stick(PAD, 0.3, 0.4)  # half tilt: full speed, its direction
    x, y = state.movement()
    assert abs(x - 0.6) < 1e-9 and abs(y - 0.8) < 1e-9
    state.key_event(LEFT_KEY, True)  # the stick wins while it is pushed
    assert state.movement()[0] > 0.0
    state.pad_stick(PAD, 0.0, 0.0)
    assert state.movement() == (-1.0, 0.0)


def test_the_stick_presses_directions_for_menus_with_hysteresis() -> None:
    state = make_pad()
    state.pad_stick(PAD, 0.0, 0.5)
    assert not state.is_held(Action.UP)
    state.pad_stick(PAD, 0.0, 0.9)
    assert state.pressed(Action.UP) and state.device == GAMEPAD
    state.end_tick()
    state.pad_stick(PAD, 0.0, 0.5)  # eased back a little: no second press
    assert state.is_held(Action.UP) and not state.pressed(Action.UP)
    state.pad_stick(PAD, 0.0, -0.9)
    assert not state.is_held(Action.UP) and state.pressed(Action.DOWN)


def test_unplugging_a_pad_releases_what_it_held() -> None:
    state = make_pad()
    state.key_event(LEFT_KEY, True)
    state.pad_button(PAD, SOUTH, True)
    state.pad_button(PAD, DPAD_UP, True)
    state.pad_stick(PAD, 1.0, 0.0)
    state.pad_removed(PAD)
    assert not state.is_held(Action.SHOOT) and not state.is_held(Action.UP)
    assert state.is_held(Action.LEFT)  # the keyboard's hold stays
    assert state.movement() == (-1.0, 0.0)


def test_losing_focus_forgets_pads_too() -> None:
    state = make_pad()
    state.pad_button(PAD, SOUTH, True)
    state.pad_stick(PAD, 1.0, 0.0)
    state.clear()
    assert not state.is_held(Action.SHOOT) and state.movement() == (0.0, 0.0)
    state.pad_button(PAD, SOUTH, False)  # the release after focus returns: nothing to undo
    state.pad_button(PAD, SOUTH, True)
    assert state.pressed(Action.SHOOT)
