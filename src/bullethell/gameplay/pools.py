"""Struct-of-arrays pools for bulk entities: bullets (gameplay) and particles (visual).

Hot path: every per-tick and per-frame operation is a handful of NumPy calls over whole arrays,
all into preallocated buffers. Nothing loops over bullets in Python and no bullet is an object.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from bullethell.core.clock import TICK_DT
from bullethell.core.interp import lerp_into
from bullethell.render import particles as P
from bullethell.render.instance import (
    EMISSION,
    PITCH,
    SCALE,
    YAW,
    B,
    R,
    X,
    Y,
    Z,
    new_instances,
)

F32 = np.float32
NO_CHANGE = -1  # ``change_at`` value: no scheduled change
FOREVER = np.iinfo(np.int32).max  # ``lifetime`` value: only the bounds remove the bullet
HALF_PI = math.pi / 2.0


class Pool(ABC):
    """Fixed-capacity slots shared by every array of a pool, with a free-slot stack.

    * ``alive[i]``: slot ``i`` is in use. Free slots sit on a stack; spawning pops, killing pushes.
    * ``high``: one past the highest slot that may be alive. Updates run over ``[:high]`` only;
      the stack hands out low slots first, so live slots stay packed near the start.
    * ``live``: indices of the alive slots, ascending, recomputed by ``refresh`` once per tick.

    Invariant: ``count == alive.sum() == capacity - free slots``.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.alive = np.zeros(capacity, dtype=bool)
        self.high = 0
        self._slots = np.arange(capacity, dtype=np.intp)
        self._free = self._slots[::-1].copy()  # stack, top at the end: slot 0 is popped first
        self._free_count = capacity
        self._taken = np.empty(capacity, dtype=np.intp)  # slots handed out by the last allocate
        self.live = self._slots[:0]

    @property
    def count(self) -> int:
        return self.capacity - self._free_count

    def allocate(self, n: int) -> np.ndarray:
        """Take up to ``n`` free slots and mark them alive. Returns their indices (fewer than
        ``n`` if the pool is full); the array is reused by the next call."""
        n = min(n, self._free_count)
        top = self._free_count
        slots = self._taken[:n]
        np.copyto(slots, self._free[top - n : top][::-1])
        self._free_count = top - n
        if n:
            self.alive[slots] = True
            self.high = max(self.high, int(slots.max()) + 1)
        return slots

    def release(self, slots: np.ndarray) -> None:
        """Free the given alive slots (unique indices)."""
        k = slots.size
        if k:
            self.alive[slots] = False
            top = self._free_count
            self._free[top : top + k] = slots[::-1]
            self._free_count = top + k

    def kill_where(self, mask: np.ndarray) -> int:
        """Free every alive slot where ``mask`` is set; ``mask`` covers the first ``len(mask)``
        slots and is modified (``&= alive``). Returns the number freed."""
        mask &= self.alive[: mask.size]
        dead = np.flatnonzero(mask)  # small: only what dies this tick
        self.release(dead)
        return dead.size

    def refresh(self) -> None:
        """Recompute ``live`` and ``high`` after spawns and kills (once per tick)."""
        # The one index array a pool makes per tick (PLAN §6): everything else reuses buffers.
        self.live = np.flatnonzero(self.alive[: self.high])
        self.high = int(self.live[-1]) + 1 if self.live.size else 0

    def clear(self) -> None:
        """Kill everything."""
        self.alive[:] = False
        np.copyto(self._free, self._slots[::-1])
        self._free_count = self.capacity
        self.high = 0
        self.live = self._slots[:0]

    @abstractmethod
    def update(self) -> None:
        """Advance every live entity by one fixed tick."""


@dataclass(slots=True, frozen=True)
class BulletStyle:
    """How a bullet looks and how big its hitbox is (shared by every bullet of a volley)."""

    mesh: str
    radius: float  # hitbox, world units (smaller than the visible bullet, as is customary)
    scale: float = 0.17  # world units per voxel
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)  # tint (linear, may exceed 1)
    emission: float = 0.4
    spin: float = 0.0  # tumble rate (rad/s) about the model's x axis; shows on round bullets
    #: Long bullets collide as a capsule: the hitbox circle swept this far either way along the
    #: heading. 0 for round bullets.
    half_length: float = 0.0
    z: float = 0.0  # height above the gameplay plane, so bullets draw over ships
    damage: float = 1.0


class BulletPool(Pool):
    """Bullets as parallel arrays, one slot per bullet.

    Per slot: position and heading rows ``state`` = (x, y, angle) plus last tick's ``prev`` for
    render interpolation; ``speed``, ``accel`` (units/s, units/s²; speed never goes below 0) and
    ``ang_vel`` (rad/s); ``radius`` and ``half_length`` (hitbox: a circle, or a capsule along the
    heading); ``age`` and ``lifetime`` in ticks; ``damage``;
    ``mesh`` (index into ``meshes``); ``kind``; ``grazed``.

    Scheduled change: on the tick a bullet's ``age`` reaches ``change_at`` its speed, accel and
    ang_vel become ``new_speed``/``new_accel``/``new_ang_vel``, and if ``aim`` is set it turns
    towards ``target`` (the player). That covers brake-and-aim, curving and accelerating patterns.

    ``kind`` selects an extra masked update (add a kind only when the parameters above cannot
    express a motion):

    * ``KIND_PLAIN``: none.
    * ``KIND_HOMING``: steers towards one of ``targets`` (x and y arrays, set every tick),
      turning at most ``turn`` rad/s. Targets outside the ``lane`` (x centre, half width: the
      straight shots' column) come first, those on the shot's own ``side`` of it before the
      others, and the lane's last; the nearest of the best rank wins. So homing shots go for
      what the straight shots cannot reach, and fall back on the enemy in front. Targets
      farther than ``HOMING_REACH`` are ignored (enemies off screen are parked far away).
      Vectorized as homing shots x targets; needs ``max_targets`` (scratch for that matrix).

    Rendering: ``write_instances`` fills ``instances`` (the GPU stream) with the live bullets
    grouped by mesh: rows ``mesh_first[m] : mesh_first[m] + mesh_count[m]`` use ``meshes[m]``.
    """

    KIND_PLAIN = 0
    KIND_HOMING = 1
    HOMING_REACH = 200.0  # world units
    HOMING_RANK = 1.0e6  # cost per rank down: more than any squared distance in the field

    def __init__(
        self, capacity: int, bounds: tuple[float, float, float, float], *, max_targets: int = 0
    ) -> None:
        super().__init__(capacity)
        self.bounds = bounds  # (xmin, ymin, xmax, ymax): bullets leaving it are removed
        self.target = (0.0, 0.0)  # what ``aim`` turns towards (set by the world every tick)
        self.spawned = 0  # running total (stats, tests)

        self.state = np.zeros((3, capacity), dtype=F32)
        self.prev = np.zeros((3, capacity), dtype=F32)
        self.x, self.y, self.angle = self.state
        self.speed = np.zeros(capacity, dtype=F32)
        self.accel = np.zeros(capacity, dtype=F32)
        self.ang_vel = np.zeros(capacity, dtype=F32)
        self.radius = np.zeros(capacity, dtype=F32)
        self.half_length = np.zeros(capacity, dtype=F32)
        self.damage = np.zeros(capacity, dtype=F32)
        self.age = np.zeros(capacity, dtype=np.int32)
        self.lifetime = np.full(capacity, FOREVER, dtype=np.int32)
        self.change_at = np.full(capacity, NO_CHANGE, dtype=np.int32)
        self.new_speed = np.zeros(capacity, dtype=F32)
        self.new_accel = np.zeros(capacity, dtype=F32)
        self.new_ang_vel = np.zeros(capacity, dtype=F32)
        self.aim = np.zeros(capacity, dtype=bool)
        self.kind = np.zeros(capacity, dtype=np.uint8)
        self.mesh = np.zeros(capacity, dtype=np.uint8)
        self.grazed = np.zeros(capacity, dtype=bool)
        self.turn = np.zeros(capacity, dtype=F32)  # homing: max turn rate, rad/s
        self.side = np.zeros(capacity, dtype=F32)  # homing: < 0 prefers the left, > 0 the right

        # Homing: what to steer towards, and scratch for the shots x targets matrix.
        self.targets: tuple[np.ndarray, np.ndarray] | None = None
        self.lane = (0.0, 0.0)  # x centre and half width (set by the world every tick)
        self.max_targets = max_targets
        self._homing = False  # any homing bullet spawned since the last clear
        if max_targets:
            km = capacity * max_targets
            self._h_dx, self._h_dy = np.empty(km, F32), np.empty(km, F32)
            self._h_d2, self._h_sq = np.empty(km, F32), np.empty(km, F32)
            self._h_rows = np.arange(capacity, dtype=np.intp)
            self._h_j, self._h_flat = np.empty(capacity, np.intp), np.empty(capacity, np.intp)
            self._h_v = np.empty((7, capacity), F32)
            self._h_near = np.empty(capacity, bool)
            self._h_rel = np.empty(max_targets, F32)
            self._h_outside = np.empty(max_targets, bool)

        #: Per-slot constant instance columns (z, scale, spin rate in PITCH, tint, emission).
        self.look = new_instances(capacity)
        #: GPU instance stream: live bullets, grouped by mesh (see ``write_instances``).
        self.instances = new_instances(capacity)
        self.meshes: list[str] = []
        self.mesh_first: list[int] = []
        self.mesh_count: list[int] = []
        self._mesh_ids: dict[str, int] = {}

        self._tmp = np.empty(capacity, dtype=F32)
        self._step = np.empty(capacity, dtype=F32)
        self._mask = np.empty(capacity, dtype=bool)
        self._mask2 = np.empty(capacity, dtype=bool)
        # Render gather (once per tick, on demand): live slots in draw order and their state.
        self._order = np.empty(capacity, dtype=np.intp)
        self._keys = np.empty(capacity, dtype=np.uint8)
        self._g_prev = np.empty((3, capacity), dtype=F32)
        self._g_curr = np.empty((3, capacity), dtype=F32)
        self._g_age_ticks = np.empty(capacity, dtype=np.int32)
        self._g_age = np.empty(capacity, dtype=F32)
        self._g_spin = np.empty(capacity, dtype=F32)
        self._gathered = False

    # -- spawning (per volley, never per bullet) -------------------------------------------------

    def mesh_id(self, name: str) -> int:
        mid = self._mesh_ids.get(name)
        if mid is None:
            mid = self._mesh_ids[name] = len(self.meshes)
            self.meshes.append(name)
            self.mesh_first.append(0)
            self.mesh_count.append(0)
        return mid

    def spawn(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
        angle: float | np.ndarray,
        speed: float | np.ndarray,
        style: BulletStyle,
        *,
        accel: float | np.ndarray = 0.0,
        ang_vel: float | np.ndarray = 0.0,
        lifetime: int | None = None,
        change_at: int = NO_CHANGE,
        new_speed: float = 0.0,
        new_accel: float = 0.0,
        new_ang_vel: float = 0.0,
        aim: bool = False,
        kind: int = KIND_PLAIN,
        turn: float = 0.0,
        side: float | np.ndarray = 0.0,
    ) -> int:
        """Spawn a volley: array arguments give one bullet per element (scalars broadcast).
        Returns how many were spawned (fewer if the pool is full)."""
        n = max(np.size(x), np.size(y), np.size(angle), np.size(speed))
        slots = self.allocate(n)
        k = slots.size
        if k == 0:
            return 0

        def fit(value: float | np.ndarray) -> float | np.ndarray:
            return value if np.ndim(value) == 0 else np.asarray(value)[:k]

        self.x[slots] = fit(x)
        self.y[slots] = fit(y)
        self.angle[slots] = fit(angle)
        self.prev[:, slots] = self.state[:, slots]  # nothing to interpolate from yet
        self.speed[slots] = fit(speed)
        self.accel[slots] = fit(accel)
        self.ang_vel[slots] = fit(ang_vel)
        self.radius[slots] = style.radius
        self.half_length[slots] = style.half_length
        self.damage[slots] = style.damage
        self.age[slots] = 0
        self.lifetime[slots] = FOREVER if lifetime is None else lifetime
        self.change_at[slots] = change_at
        self.new_speed[slots] = new_speed
        self.new_accel[slots] = new_accel
        self.new_ang_vel[slots] = new_ang_vel
        self.aim[slots] = aim
        self.kind[slots] = kind
        self.turn[slots] = turn
        self.side[slots] = fit(side)
        if kind == self.KIND_HOMING:
            self._homing = True
        self.mesh[slots] = self.mesh_id(style.mesh)
        self.grazed[slots] = False
        look = self.look
        look[slots, Z] = style.z
        look[slots, SCALE] = style.scale
        look[slots, PITCH] = style.spin
        look[slots, R : B + 1] = style.color
        look[slots, EMISSION] = style.emission
        self._gathered = False
        self.spawned += k
        return k

    def kill(self, slots: np.ndarray) -> None:
        """Remove specific bullets (e.g. shots that hit); ``slots`` must be unique and alive."""
        self.release(slots)
        self.refresh()

    def clear(self) -> None:
        super().clear()
        self._gathered = False
        self._homing = False

    # -- per tick --------------------------------------------------------------------------------

    def update(self) -> None:
        n = self.high
        if n == 0:
            return
        np.copyto(self.prev[:, :n], self.state[:, :n])
        x, y, angle, speed = self.x[:n], self.y[:n], self.angle[:n], self.speed[:n]
        tmp, step, due = self._tmp[:n], self._step[:n], self._mask[:n]
        age = self.age[:n]
        age += 1

        np.equal(age, self.change_at[:n], out=due)
        due &= self.alive[:n]
        if due.any():
            self._apply_changes(np.flatnonzero(due))  # small: only bullets changing this tick

        if self._homing and self.targets is not None:
            homing = self._mask2[:n]
            np.equal(self.kind[:n], self.KIND_HOMING, out=homing)
            homing &= self.alive[:n]
            if homing.any():
                self._steer(np.flatnonzero(homing))  # the homing shots: hundreds at most

        np.multiply(self.accel[:n], TICK_DT, out=tmp)
        speed += tmp
        np.maximum(speed, 0.0, out=speed)
        np.multiply(self.ang_vel[:n], TICK_DT, out=tmp)
        angle += tmp
        np.multiply(speed, TICK_DT, out=step)
        np.cos(angle, out=tmp)
        tmp *= step
        x += tmp
        np.sin(angle, out=tmp)
        tmp *= step
        y += tmp

        gone, test = self._mask[:n], self._mask2[:n]
        xmin, ymin, xmax, ymax = self.bounds
        np.less(x, xmin, out=gone)
        np.greater(x, xmax, out=test)
        gone |= test
        np.less(y, ymin, out=test)
        gone |= test
        np.greater(y, ymax, out=test)
        gone |= test
        np.greater_equal(age, self.lifetime[:n], out=test)
        gone |= test
        self.kill_where(gone)
        self.refresh()

    def refresh(self) -> None:
        super().refresh()
        self._gathered = False

    def _steer(self, sel: np.ndarray) -> None:
        """Turn the homing bullets ``sel`` towards their targets (ranked as in the class
        docstring), at most ``turn`` rad/s: one (k, m) cost matrix (squared distance, plus
        ``HOMING_RANK`` per rank down), an argmin per row, then gathers, all into scratch."""
        tx, ty = self.targets
        m = min(tx.size, self.max_targets)
        k = sel.size
        if m == 0:
            return
        hx, hy, ha, hs, near_d2, near_dx, near_dy = self._h_v[:, :k]
        np.take(self.x, sel, out=hx, mode="clip")
        np.take(self.y, sel, out=hy, mode="clip")
        np.take(self.angle, sel, out=ha, mode="clip")
        np.take(self.side, sel, out=hs, mode="clip")
        dx = self._h_dx[: k * m].reshape(k, m)
        dy = self._h_dy[: k * m].reshape(k, m)
        d2 = self._h_d2[: k * m].reshape(k, m)
        cost = self._h_sq[: k * m].reshape(k, m)
        np.subtract(tx[:m], hx[:, None], out=dx)
        np.subtract(ty[:m], hy[:, None], out=dy)
        np.multiply(dx, dx, out=d2)
        np.multiply(dy, dy, out=cost)
        d2 += cost
        # Rank: 0 outside the lane on the shot's side, 0.5 outside it for a shot with no side,
        # 1 outside it on the other side, 2 in the lane.
        lane_x, lane_w = self.lane
        rel = np.subtract(tx[:m], lane_x, out=self._h_rel[:m])
        np.multiply(hs[:, None], rel, out=cost)
        np.sign(cost, out=cost)  # own side 1, no side 0, other side -1
        cost += 3.0
        outside = np.greater(np.abs(rel, out=rel), lane_w, out=self._h_outside[:m])
        cost *= outside  # in the lane: 0
        cost *= -0.5 * self.HOMING_RANK
        cost += 2.0 * self.HOMING_RANK
        cost += d2
        j = np.argmin(cost, axis=1, out=self._h_j[:k])
        flat = np.multiply(self._h_rows[:k], m, out=self._h_flat[:k])
        flat += j
        np.take(self._h_d2, flat, out=near_d2, mode="clip")
        np.take(self._h_dx, flat, out=near_dx, mode="clip")
        np.take(self._h_dy, flat, out=near_dy, mode="clip")
        want = np.arctan2(near_dy, near_dx, out=near_dx)
        want -= ha  # the turn wanted, wrapped to the short way round
        want += math.pi
        np.mod(want, 2.0 * math.pi, out=want)
        want -= math.pi
        limit = np.take(self.turn, sel, out=near_dy, mode="clip")
        limit *= TICK_DT
        np.minimum(want, limit, out=want)
        np.negative(limit, out=limit)
        np.maximum(want, limit, out=want)
        near = np.less(near_d2, self.HOMING_REACH * self.HOMING_REACH, out=self._h_near[:k])
        want *= near
        ha += want
        self.angle[sel] = ha

    def _apply_changes(self, sel: np.ndarray) -> None:
        self.speed[sel] = self.new_speed[sel]
        self.accel[sel] = self.new_accel[sel]
        self.ang_vel[sel] = self.new_ang_vel[sel]
        aimed = sel[self.aim[sel]]
        if aimed.size:
            tx, ty = self.target
            want = np.arctan2(ty - self.y[aimed], tx - self.x[aimed])
            old = self.angle[aimed]
            # Turn the short way, keeping the angle continuous for interpolation.
            self.angle[aimed] = old + (want - old + math.pi) % (2.0 * math.pi) - math.pi

    # -- per frame -------------------------------------------------------------------------------

    def _gather(self) -> None:
        """Order the live slots by mesh and copy what rendering needs (once per tick).

        Every ``take`` reads a contiguous source into an ``out`` of the same dtype, with
        ``mode="clip"`` (the indices are valid anyway): otherwise NumPy makes temporary copies.
        """
        live = self.live
        n = live.size
        order, keys, is_mesh = self._order[:n], self._keys[:n], self._mask[:n]
        np.take(self.mesh, live, out=keys, mode="clip")
        first = 0
        for m in range(len(self.meshes)):  # per mesh type (a handful), not per bullet
            np.equal(keys, m, out=is_mesh)
            picked = np.flatnonzero(is_mesh)
            count = picked.size
            np.take(live, picked, out=order[first : first + count], mode="clip")
            self.mesh_first[m], self.mesh_count[m] = first, count
            first += count
        np.take(self.look, order, axis=0, out=self.instances[:n], mode="clip")
        for row in range(3):
            np.take(self.prev[row], order, out=self._g_prev[row, :n], mode="clip")
            np.take(self.state[row], order, out=self._g_curr[row, :n], mode="clip")
        np.take(self.age, order, out=self._g_age_ticks[:n], mode="clip")
        np.copyto(self._g_age[:n], self._g_age_ticks[:n])
        np.copyto(self._g_spin[:n], self.instances[:n, PITCH])  # gathered with ``look``
        self._gathered = True

    def write_instances(self, alpha: float) -> int:
        """Fill ``instances`` with the live bullets interpolated ``alpha`` of the way from the
        previous tick to the current one. Returns the number of rows written."""
        if not self._gathered:
            self._gather()
        n = self.live.size
        if n == 0:
            return 0
        rows, scratch = self.instances[:n], self._tmp[:n]
        prev, curr = self._g_prev[:, :n], self._g_curr[:, :n]
        lerp_into(rows[:, X], prev[0], curr[0], alpha, scratch)
        lerp_into(rows[:, Y], prev[1], curr[1], alpha, scratch)
        lerp_into(rows[:, YAW], prev[2], curr[2], alpha, scratch)
        rows[:, YAW] -= HALF_PI  # models point their nose along +y
        np.add(self._g_age[:n], alpha - 1.0, out=scratch)  # age at this frame, in ticks
        scratch *= TICK_DT
        np.multiply(scratch, self._g_spin[:n], out=rows[:, PITCH])
        return n


class ParticlePool(Pool):
    """Analytic particles: one spawn record per slot in ``rows`` (layout: ``render.particles``),
    which is also the GPU instance buffer, uploaded as it is. The vertex shader computes each
    particle's state from its record and the time, so a particle is written once, when spawned.

    ``tick`` is the pool's clock (``update`` advances it); records store their birth tick. Draw
    rows ``[:high]`` at time ``tick - 1 + alpha``: dead slots in that range are expired records
    (``life`` 0 after ``clear``), which the shader draws as nothing. Particles never need
    ``live``, so ``update`` only shrinks ``high``, without making an index array.
    """

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self.rows = np.zeros((capacity, P.PARTICLE_FLOATS), dtype=F32)
        self.tick = 0
        self._end = np.empty(capacity, dtype=F32)
        self._expired = np.empty(capacity, dtype=bool)

    def update(self) -> None:
        """Advance the clock one tick and free the particles whose life is over."""
        self.tick += 1
        n = self.high
        if not n:
            return
        end, expired = self._end[:n], self._expired[:n]
        np.add(self.rows[:n, P.BIRTH], self.rows[:n, P.LIFE], out=end)
        np.less_equal(end, self.tick, out=expired)
        if self.kill_where(expired):
            alive = self.alive[:n]
            last = n - 1 - int(np.argmax(alive[::-1]))  # highest alive slot (0 if none)
            self.high = last + 1 if alive[last] else 0

    def clear(self) -> None:
        super().clear()
        self.rows[:, P.LIFE] = 0.0  # nothing left for the shader to draw

    def spawn(
        self,
        n: int,
        *,
        x: np.ndarray | float,
        y: np.ndarray | float,
        z: np.ndarray | float = 0.0,
        vx: np.ndarray | float = 0.0,
        vy: np.ndarray | float = 0.0,
        vz: np.ndarray | float = 0.0,
        size: np.ndarray | float = 0.2,
        life: np.ndarray | float = 30.0,
        drag: np.ndarray | float = 0.0,
        accel: tuple[float, float, float] = (0.0, 0.0, 0.0),
        spin: np.ndarray | float = 0.0,
        stretch: float = 0.0,
        emission: np.ndarray | float = 0.0,
        color: np.ndarray | tuple[float, float, float] = (1.0, 1.0, 1.0),
        seed: np.ndarray | float = 0.0,
    ) -> int:
        """Spawn ``n`` particles born now. Each field is a scalar shared by all of them or an
        ``(n,)`` array (``color``: an rgb tuple or ``(n, 3)``). Returns how many were spawned
        (fewer when the pool is full: the newest are dropped)."""
        slots = self.allocate(n)
        k = slots.size
        if not k:
            return 0
        rows = self.rows
        columns = (
            (P.PX, x), (P.PY, y), (P.PZ, z), (P.SIZE, size),
            (P.VX, vx), (P.VY, vy), (P.VZ, vz), (P.DRAG, drag),
            (P.AX, accel[0]), (P.AY, accel[1]), (P.AZ, accel[2]), (P.SPIN, spin),
            (P.BIRTH, self.tick), (P.LIFE, life), (P.STRETCH, stretch), (P.GLOW, emission),
            (P.SEED, seed),
        )  # fmt: skip
        for column, value in columns:  # per field (20), not per particle
            rows[slots, column] = value if np.ndim(value) == 0 else value[:k]
        rows[slots, P.PR : P.PB + 1] = color if np.ndim(color) == 1 else color[:k]
        return k
