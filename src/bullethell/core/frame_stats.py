"""Per-frame timing: preallocated samples, a console line once a second, a summary at exit."""

from __future__ import annotations

import numpy as np

# Columns of one sample, in milliseconds.
FRAME, UPDATE, RENDER, WAIT = range(4)


class FrameStats:
    """Records ``frame`` (wall time between frame starts), ``update`` (simulation/instance array),
    ``render`` (upload + encode + submit, excluding the swapchain wait) and ``wait`` (blocked
    acquiring the swapchain, i.e. vsync or GPU back-pressure). One Python call per frame.
    """

    def __init__(self, capacity: int = 1 << 18, warmup: int = 120) -> None:
        self._samples = np.zeros((capacity, 4), dtype=np.float32)
        self._capacity = capacity
        self.count = 0
        self.warmup = warmup
        self._window_start = 0  # first sample of the current one-second console window
        self._window_time = 0.0

    def record(self, frame_ms: float, update_ms: float, render_ms: float, wait_ms: float) -> None:
        row = self._samples[self.count % self._capacity]
        row[FRAME], row[UPDATE], row[RENDER], row[WAIT] = frame_ms, update_ms, render_ms, wait_ms
        self.count += 1
        self._window_time += frame_ms
        if self._window_time >= 1000.0:
            print(self._window_line(), flush=True)
            self._window_start, self._window_time = self.count, 0.0

    def _rows(self, start: int, stop: int) -> np.ndarray:
        start = max(start, stop - self._capacity)
        index = np.arange(start, stop) % self._capacity
        return self._samples[index]

    def _window_line(self) -> str:
        s = self._rows(self._window_start, self.count)
        fps = len(s) / (s[:, FRAME].sum() / 1000.0)
        return (
            f"{fps:6.1f} fps | frame avg {s[:, FRAME].mean():6.2f} max {s[:, FRAME].max():6.2f} ms"
            f" | update {s[:, UPDATE].mean():.3f} | render cpu {s[:, RENDER].mean():.3f}"
            f" | wait {s[:, WAIT].mean():.2f} ms"
        )

    def summary(self) -> str:
        """Statistics over every frame after the warm-up frames."""
        if self.count <= self.warmup:
            return f"frame stats: only {self.count} frames (warm-up is {self.warmup})"
        s = self._rows(self.warmup, self.count).astype(np.float64)
        frame, update, render, wait = s[:, FRAME], s[:, UPDATE], s[:, RENDER], s[:, WAIT]
        busy = frame - wait  # CPU time per frame not spent blocked on the swapchain
        p50, p99 = np.percentile(frame, [50, 99])
        return "\n".join(
            [
                f"frame stats over {len(s)} frames (after {self.warmup} warm-up):",
                f"  frame      avg {frame.mean():7.3f}  p50 {p50:7.3f}  p99 {p99:7.3f}"
                f"  worst {frame.max():7.3f} ms  ({1000.0 / frame.mean():.1f} fps)",
                f"  update     avg {update.mean():7.3f}  worst {update.max():7.3f} ms"
                "  (NumPy instance array)",
                f"  render cpu avg {render.mean():7.3f}  worst {render.max():7.3f} ms"
                "  (upload + encode + submit)",
                f"  cpu busy   avg {busy.mean():7.3f}  worst {busy.max():7.3f} ms"
                "  (frame minus swapchain wait)",
                f"  wait       avg {wait.mean():7.3f}  worst {wait.max():7.3f} ms",
            ]
        )
