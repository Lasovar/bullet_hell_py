from __future__ import annotations

import pytest

from bullethell.core.frame_stats import FrameStats


def test_summary_skips_warmup_and_reports_worst() -> None:
    stats = FrameStats(capacity=64, warmup=10)
    for i in range(100):  # wraps the ring buffer; summary covers the last 64 frames
        stats.record(10.0 if i != 95 else 50.0, 0.05, 0.1, 0.5, 9.0)
    text = stats.summary()
    assert "over 64 frames" in text
    assert "worst   50.000" in text
    assert "events" in text


def test_window_averages_refresh_every_second(capsys) -> None:
    stats = FrameStats(print_every_second=True)
    for _ in range(100):  # 100 x 10 ms = one window
        stats.record(10.0, 0.0, 1.0, 2.0, 7.0)
    assert stats.recent.fps == pytest.approx(100.0)
    assert stats.recent.update == pytest.approx(1.0)
    assert stats.recent.long_frames == 0.0
    assert "fps" in capsys.readouterr().out


def test_summary_with_too_few_frames() -> None:
    stats = FrameStats(warmup=10)
    stats.record(16.0, 0.0, 0.1, 0.5, 15.0)
    assert "only 1 frames" in stats.summary()
