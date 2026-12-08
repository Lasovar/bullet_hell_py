from __future__ import annotations

import pytest

from bullethell.core.clock import FixedStepClock


def test_ticks_accumulate_from_variable_frames() -> None:
    clock = FixedStepClock(tick_rate=60)
    frames = [1 / 144] * 144  # one second at 144 fps
    ticks = sum(clock.advance(dt) for dt in frames)
    assert ticks in (59, 60)  # float rounding may leave the last tick in the accumulator
    assert 0.0 <= clock.alpha < 1.0
    assert clock.time == pytest.approx(clock.tick / 60)


def test_alpha_reports_progress_between_ticks() -> None:
    clock = FixedStepClock(tick_rate=60)
    assert clock.advance(1.5 / 60) == 1
    assert clock.alpha == pytest.approx(0.5)


def test_backlog_is_capped() -> None:
    clock = FixedStepClock(tick_rate=60, max_ticks_per_frame=5)
    assert clock.advance(1.0) == 5
    assert clock.dropped_time == pytest.approx(55 / 60)
    assert clock.advance(0.0) == 0  # nothing hidden in the accumulator


def test_negative_dt_is_ignored() -> None:
    clock = FixedStepClock()
    assert clock.advance(-1.0) == 0 and clock.tick == 0
