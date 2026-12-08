"""Per-frame timing: preallocated samples, per-second averages, a summary at exit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Columns of one sample, in milliseconds.
FRAME, EVENTS, UPDATE, RENDER, WAIT = range(5)
COLUMNS = 5


@dataclass(slots=True)
class WindowAverages:
    """Averages over the last completed one-second window (shown by the dev overlay)."""

    fps: float = 0.0
    frame: float = 0.0
    frame_max: float = 0.0
    events: float = 0.0
    update: float = 0.0
    render: float = 0.0
    wait: float = 0.0
    long_frames: float = 0.0  # share of frames longer than 1.5x the window's median


class FrameStats:
    """Records, per frame, in milliseconds:

    - ``frame``: wall time between frame starts
    - ``events``: polling OS events (also absorbs macOS live-resize/drag stalls)
    - ``update``: fixed-step gameplay ticks
    - ``render``: scene render + upload + encode + submit, excluding the swapchain wait
    - ``wait``: blocked acquiring the swapchain (vsync or GPU back-pressure)

    One Python call per frame. Every second the window's averages are refreshed (and printed if
    ``print_every_second``).
    """

    def __init__(
        self, capacity: int = 1 << 18, warmup: int = 120, print_every_second: bool = False
    ) -> None:
        self._samples = np.zeros((capacity, COLUMNS), dtype=np.float32)
        self._capacity = capacity
        self.count = 0
        self.warmup = warmup
        self.print_every_second = print_every_second
        self.recent = WindowAverages()
        self._window_start = 0  # first sample of the current one-second window
        self._window_time = 0.0

    def record(
        self, frame_ms: float, events_ms: float, update_ms: float, render_ms: float, wait_ms: float
    ) -> None:
        row = self._samples[self.count % self._capacity]
        row[FRAME], row[EVENTS], row[UPDATE] = frame_ms, events_ms, update_ms
        row[RENDER], row[WAIT] = render_ms, wait_ms
        self.count += 1
        self._window_time += frame_ms
        if self._window_time >= 1000.0:
            self._close_window()

    def _rows(self, start: int, stop: int) -> np.ndarray:
        start = max(start, stop - self._capacity)
        index = np.arange(start, stop) % self._capacity
        return self._samples[index]

    def _close_window(self) -> None:
        s = self._rows(self._window_start, self.count)
        frame = s[:, FRAME]
        mean = s.mean(axis=0)
        r = self.recent
        r.fps = len(s) / (frame.sum() / 1000.0)
        r.frame, r.frame_max = float(mean[FRAME]), float(frame.max())
        r.events, r.update = float(mean[EVENTS]), float(mean[UPDATE])
        r.render, r.wait = float(mean[RENDER]), float(mean[WAIT])
        r.long_frames = float((frame > 1.5 * np.median(frame)).mean())
        if self.print_every_second:
            print(
                f"{r.fps:6.1f} fps | frame avg {r.frame:6.2f} max {r.frame_max:6.2f} ms"
                f" | events {r.events:.3f} | update {r.update:.3f} | render cpu {r.render:.3f}"
                f" | wait {r.wait:.2f} ms",
                flush=True,
            )
        self._window_start, self._window_time = self.count, 0.0

    def summary(self) -> str:
        """Statistics over every frame after the warm-up frames."""
        if self.count <= self.warmup:
            return f"frame stats: only {self.count} frames (warm-up is {self.warmup})"
        s = self._rows(self.warmup, self.count).astype(np.float64)
        frame, wait = s[:, FRAME], s[:, WAIT]
        busy = frame - wait  # CPU time per frame not spent blocked on the swapchain
        p50, p99 = np.percentile(frame, [50, 99])
        long_share = (frame > 1.5 * p50).mean() * 100.0

        def line(label: str, col: np.ndarray, note: str) -> str:
            return f"  {label:<10} avg {col.mean():7.3f}  worst {col.max():8.3f} ms  ({note})"

        return "\n".join(
            [
                f"frame stats over {len(s)} frames (after {self.warmup} warm-up):",
                f"  frame      avg {frame.mean():7.3f}  p50 {p50:7.3f}  p99 {p99:7.3f}"
                f"  worst {frame.max():8.3f} ms  ({1000.0 / frame.mean():.1f} fps,"
                f" {long_share:.1f}% of frames > 1.5x p50)",
                line("events", s[:, EVENTS], "OS event polling, incl. resize/drag stalls"),
                line("update", s[:, UPDATE], "fixed-step gameplay ticks"),
                line("render cpu", s[:, RENDER], "draws + upload + encode + submit"),
                line("cpu busy", busy, "frame minus swapchain wait"),
                line("wait", wait, "vsync / GPU back-pressure"),
            ]
        )
