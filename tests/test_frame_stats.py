from __future__ import annotations

from bullethell.core.frame_stats import FrameStats


def test_summary_skips_warmup_and_reports_worst(capsys) -> None:
    stats = FrameStats(capacity=64, warmup=10)
    for i in range(100):  # wraps the ring buffer; summary covers the last 64 frames
        stats.record(10.0 if i != 95 else 50.0, 0.1, 0.5, 9.0)
    text = stats.summary()
    assert "over 64 frames" in text
    assert "worst  50.000" in text
    assert "fps" in capsys.readouterr().out  # once-a-second console line was printed


def test_summary_with_too_few_frames() -> None:
    stats = FrameStats(warmup=10)
    stats.record(16.0, 0.1, 0.5, 15.0)
    assert "only 1 frames" in stats.summary()
