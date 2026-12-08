"""Render interpolation between the last two fixed ticks, vectorized and allocation-free."""

from __future__ import annotations

import numpy as np


def lerp_into(
    out: np.ndarray, prev: np.ndarray, curr: np.ndarray, alpha: float, scratch: np.ndarray
) -> None:
    """``out = prev + (curr - prev) * alpha`` using only in-place ufuncs.

    ``out`` may be a strided view (e.g. a column of an instance array); ``scratch`` is a
    preallocated array shaped like ``prev``.
    """
    np.subtract(curr, prev, out=scratch)
    scratch *= alpha
    np.add(prev, scratch, out=out)


class InterpolatedColumns:
    """Tick-rate values for some instance columns, blended into the instance array every frame.

    The simulation writes ``curr`` (one contiguous row per column, shape ``(k, N)``) once per tick,
    after ``begin_tick`` has saved the previous tick in ``prev``. ``write(alpha)`` lerps each row
    into its instance column with one long 1-D ufunc per column: about 9x faster than lerping
    ``(N, k)`` views, whose short inner loops are dominated by per-row overhead.
    Angles must be continuous (no wrapping to -pi..pi), or the lerp spins the long way round.
    """

    def __init__(self, instances: np.ndarray, columns: tuple[int, ...]) -> None:
        count = instances.shape[0]
        self.columns = columns
        self.prev = np.zeros((len(columns), count), dtype=np.float32)
        self.curr = np.zeros((len(columns), count), dtype=np.float32)
        self._scratch = np.empty(count, dtype=np.float32)
        self._targets = tuple(
            (instances[:, column], self.prev[row], self.curr[row])
            for row, column in enumerate(columns)
        )

    def begin_tick(self) -> None:
        np.copyto(self.prev, self.curr)

    def settle(self) -> None:
        """Make the current tick the previous one too (spawn/teleport: nothing to blend)."""
        np.copyto(self.prev, self.curr)

    def write(self, alpha: float) -> None:
        for out, prev, curr in self._targets:  # one call per column, not per entity
            lerp_into(out, prev, curr, alpha, self._scratch)
