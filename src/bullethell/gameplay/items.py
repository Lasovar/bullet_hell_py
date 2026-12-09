"""Items: what destroyed enemies drop, collected by flying into them (``ItemPool``).

Items pop up where the enemy died (and cannot be picked up for ``SETTLE`` ticks, so a drop
is seen), then fall down the screen. Within ``MAGNET`` of the ship,
or all of them while the ship is above the collection line, they fly to it; touching it
collects them. A pool like the bullets: arrays per slot, vectorized updates, one instanced
draw per item kind.
"""

from __future__ import annotations

import math

import numpy as np

from bullethell.core.clock import TICK_DT
from bullethell.core.interp import lerp_into
from bullethell.gameplay.pools import F32, Pool
from bullethell.render.instance import EMISSION, PITCH, SCALE, YAW, B, R, X, Y, Z, new_instances

POWER, BIG_POWER, POINT = 0, 1, 2
KINDS = 3
#: Per kind: mesh, scale, tint, emission. Matte (no glow at all), so items never look like
#: bullets: those glow white-hot.
LOOKS = (
    ("item_power", 0.26, (1.0, 1.0, 1.0), 0.0),
    ("item_big", 0.28, (1.0, 1.0, 1.0), 0.0),
    ("item_point", 0.26, (1.0, 1.0, 1.0), 0.0),
)
ITEM_Z = 0.5
TILT = 0.35  # radians, towards the camera: the marked top face shows


class ItemPool(Pool):
    GRAVITY = 32.0  # units/s², down the screen
    FALL = 9.0  # top falling speed, units/s
    MAGNET = 6.0  # items this close fly to the ship
    ATTRACT = 70.0  # ... at this speed (faster than the ship, so they always catch it)
    COLLECT = 2.2  # and are collected this close
    WOBBLE, WOBBLE_HZ = 0.35, 0.8  # radians, turns/s: a gentle rock (the mark stays readable)
    SETTLE = 20  # ticks after spawning before an item can be attracted or collected

    def __init__(self, capacity: int, bounds: tuple[float, float, float, float]) -> None:
        super().__init__(capacity)
        self.bounds = bounds
        self.state = np.zeros((2, capacity), dtype=F32)  # x, y
        self.prev = np.zeros((2, capacity), dtype=F32)
        self.x, self.y = self.state
        self.vx = np.zeros(capacity, dtype=F32)
        self.vy = np.zeros(capacity, dtype=F32)
        self.kind = np.zeros(capacity, dtype=np.uint8)
        self.age = np.zeros(capacity, dtype=np.int32)
        self.attracted = np.zeros(capacity, dtype=bool)  # flying to the ship (for good)
        self.instances = new_instances(capacity)
        self.kind_first = [0] * KINDS
        self.kind_count = [0] * KINDS
        self._tmp, self._tmp2, self._tmp3 = (np.empty(capacity, dtype=F32) for _ in range(3))
        self._d2 = np.empty(capacity, dtype=F32)
        self._mask = np.empty(capacity, dtype=bool)
        self._mask2 = np.empty(capacity, dtype=bool)
        # Render gather (once per tick, on demand): live slots by kind and their state.
        self._order = np.empty(capacity, dtype=np.intp)
        self._keys = np.empty(capacity, dtype=np.uint8)
        self._g_prev = np.empty((2, capacity), dtype=F32)
        self._g_curr = np.empty((2, capacity), dtype=F32)
        self._g_age_ticks = np.empty(capacity, dtype=np.int32)
        self._g_age = np.empty(capacity, dtype=F32)
        self._gathered = False

    def spawn(
        self,
        x: float,
        y: float,
        kind: int | np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
    ) -> int:
        """Items at (x, y), one per element of ``vx``/``vy`` (their starting velocities)."""
        slots = self.allocate(np.size(vx))
        k = slots.size
        if k:
            self.x[slots], self.y[slots] = x, y
            self.prev[:, slots] = self.state[:, slots]
            self.vx[slots], self.vy[slots] = vx[:k], vy[:k]
            self.kind[slots] = kind if np.ndim(kind) == 0 else np.asarray(kind)[:k]
            self.age[slots] = 0
            self.attracted[slots] = False
            self.refresh()
        return k

    def collected_kinds(self, slots: np.ndarray) -> np.ndarray:
        """How many of each kind ``slots`` (from ``collect``) were: an array of ``KINDS``."""
        return np.bincount(self.kind[slots], minlength=KINDS)

    def update(self, px: float = 0.0, py: float = 0.0, *, attract_all: bool = False) -> None:
        """One tick: fall (or fly to the ship at ``px, py``), drop off the bottom."""
        n = self.high
        if n == 0:
            return
        np.copyto(self.prev[:, :n], self.state[:, :n])
        x, y, vx, vy = self.x[:n], self.y[:n], self.vx[:n], self.vy[:n]
        self.age[:n] += 1
        dx, dy, d2, tmp = self._tmp[:n], self._tmp2[:n], self._d2[:n], self._tmp3[:n]
        np.subtract(px, x, out=dx)
        np.subtract(py, y, out=dy)
        np.multiply(dx, dx, out=d2)
        np.multiply(dy, dy, out=tmp)
        d2 += tmp
        attracted = self.attracted[:n]
        if attract_all:
            attracted[:] = True
        else:
            attracted |= np.less(d2, self.MAGNET * self.MAGNET, out=self._mask[:n])
        attracted &= self.alive[:n]
        attracted &= np.greater_equal(self.age[:n], self.SETTLE, out=self._mask2[:n])

        # Falling: gravity down to a top speed, sideways drift dying away.
        vy -= self.GRAVITY * TICK_DT
        np.maximum(vy, -self.FALL, out=vy)
        vx *= 0.96
        if attracted.any():  # flying straight at the ship instead
            dist = np.sqrt(d2, out=d2)
            np.maximum(dist, 1e-3, out=dist)
            np.divide(self.ATTRACT, dist, out=dist)  # speed per unit of distance
            dx *= dist
            dy *= dist
            np.copyto(vx, dx, where=attracted)
            np.copyto(vy, dy, where=attracted)
        np.multiply(vx, TICK_DT, out=tmp)
        x += tmp
        np.multiply(vy, TICK_DT, out=tmp)
        y += tmp

        gone = np.less(y, self.bounds[1], out=self._mask[:n])
        gone &= np.invert(attracted, out=self._mask2[:n])
        self.kill_where(gone)
        self.refresh()

    def collect(self, px: float, py: float) -> np.ndarray:
        """Remove the items touching the ship at ``px, py``; returns their slots (small: only
        this tick's pick-ups; read ``kind``/``y`` at them before the next spawn)."""
        n = self.high
        if n == 0:
            return self.live
        d2, tmp = self._d2[:n], self._tmp[:n]
        np.subtract(self.x[:n], px, out=tmp)
        np.multiply(tmp, tmp, out=d2)
        np.subtract(self.y[:n], py, out=tmp)
        tmp *= tmp
        d2 += tmp
        touching = np.less(d2, self.COLLECT * self.COLLECT, out=self._mask[:n])
        touching &= self.alive[:n]
        touching &= np.greater_equal(self.age[:n], self.SETTLE, out=self._mask2[:n])
        picked = np.flatnonzero(touching)
        if picked.size:
            self.release(picked)
            self.refresh()
        return picked

    def refresh(self) -> None:
        super().refresh()
        self._gathered = False

    def clear(self) -> None:
        super().clear()
        self._gathered = False

    def _gather(self) -> None:
        """Order the live items by kind and copy what drawing needs (once per tick)."""
        live = self.live
        n = live.size
        keys, is_kind, order = self._keys[:n], self._mask[:n], self._order[:n]
        np.take(self.kind, live, out=keys, mode="clip")
        first = 0
        for k in range(KINDS):  # per kind (3), not per item
            np.equal(keys, k, out=is_kind)
            picked = np.flatnonzero(is_kind)
            count = picked.size
            np.take(live, picked, out=order[first : first + count], mode="clip")
            self.kind_first[k], self.kind_count[k] = first, count
            _, scale, tint, emission = LOOKS[k]
            rows = self.instances[first : first + count]
            rows[:, Z], rows[:, SCALE], rows[:, PITCH] = ITEM_Z, scale, TILT
            rows[:, R : B + 1] = tint
            rows[:, EMISSION] = emission
            first += count
        for row in range(2):
            np.take(self.prev[row], order, out=self._g_prev[row, :n], mode="clip")
            np.take(self.state[row], order, out=self._g_curr[row, :n], mode="clip")
        np.take(self.age, order, out=self._g_age_ticks[:n], mode="clip")
        np.copyto(self._g_age[:n], self._g_age_ticks[:n])
        self._gathered = True

    def write_instances(self, alpha: float) -> int:
        """Fill ``instances`` with the live items grouped by kind (rows ``kind_first[k] :
        kind_first[k] + kind_count[k]``), ``alpha`` of the way from the last tick to this one.
        Returns the number of rows."""
        if not self._gathered:
            self._gather()
        n = self.live.size
        if n:
            rows, scratch = self.instances[:n], self._tmp[:n]
            lerp_into(rows[:, X], self._g_prev[0, :n], self._g_curr[0, :n], alpha, scratch)
            lerp_into(rows[:, Y], self._g_prev[1, :n], self._g_curr[1, :n], alpha, scratch)
            yaw = rows[:, YAW]
            np.add(self._g_age[:n], alpha - 1.0, out=yaw)
            yaw *= TICK_DT * 2.0 * math.pi * self.WOBBLE_HZ
            np.sin(yaw, out=yaw)
            yaw *= self.WOBBLE
        return n


def scatter(rng: np.random.Generator, n: int, pop: float) -> tuple[np.ndarray, np.ndarray]:
    """Starting velocities for ``n`` dropped items: up and out, ``pop`` units/s."""
    angle = rng.uniform(math.pi * 0.25, math.pi * 0.75, n)
    speed = rng.uniform(0.5, 1.0, n) * pop
    return (np.cos(angle) * speed).astype(F32), (np.sin(angle) * speed).astype(F32)
