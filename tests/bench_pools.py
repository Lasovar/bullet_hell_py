"""Headless gameplay benchmark at the PLAN §7 reference load.

    uv run python tests/bench_pools.py [--ticks N]

Reference load: 5000 enemy bullets + 500 player shots + 50 enemies (the ``stress`` stage: 50
turrets, topped up with extra shots). Reports the per-tick cost of ``World.step`` and the
per-frame cost of building the bullet instance rows. Budget: < 6 ms per tick.

Particles (visual, separate): a heavy steady stream (a ship shattering and 30 shot hits every
tick) and the worst single tick (ten turrets shattering at once).
"""

from __future__ import annotations

import argparse
import math
import time
import tracemalloc

import numpy as np

from bullethell.assets.meshes import MeshLibrary
from bullethell.core.input import InputState
from bullethell.gameplay.levels import STAGES
from bullethell.gameplay.styles import PLAYER_SHOT
from bullethell.gameplay.world import World
from bullethell.render.instance import SCALE, X, Y, new_instances
from bullethell.render.renderer import InstanceStream, MeshHandle
from bullethell.scenes import effects as fx

SHOTS = 500


def top_up_shots(world: World, rng: np.random.Generator) -> None:
    """Keep about SHOTS player shots alive: a spread of slow shots climbing the lower field."""
    missing = SHOTS - world.shots.count
    if missing > 0:
        x = rng.uniform(-18.0, 18.0, missing)
        world.shots.spawn(x, -24.0, math.pi / 2, 18.0, PLAYER_SHOT)


class Headless:
    """Just enough renderer for ``Effects`` and ``MeshLibrary`` without a GPU."""

    def create_mesh(self, vertices: np.ndarray, indices: np.ndarray) -> MeshHandle:
        return MeshHandle(0)

    def create_particle_stream(self, array: np.ndarray) -> InstanceStream:
        return InstanceStream(0, array.shape[0])


def bench_particles(ticks: int) -> None:
    renderer = Headless()
    effects = fx.Effects(renderer, MeshLibrary(renderer))  # type: ignore[arg-type]
    rng = np.random.default_rng(1)
    pose = new_instances(1)[0]
    pose[SCALE] = 0.3
    hits = np.zeros((2, 30), np.float32)
    update_times, spawn_times, alive = [], [], []
    for tick in range(ticks):
        t0 = time.perf_counter()
        effects.pool.update()
        t1 = time.perf_counter()
        pose[X], pose[Y] = rng.uniform(-40.0, 40.0), rng.uniform(0.0, 30.0)
        effects.shatter("turret" if tick % 2 else "grunt", pose, (0.0, 0.0), fx.ENEMY_SHATTER)
        effects.burst(hits, fx.HIT_SPARKS, 0.3, direction=-math.pi / 2.0)
        t2 = time.perf_counter()
        update_times.append(t1 - t0)
        spawn_times.append(t2 - t1)
        alive.append(effects.pool.count)
    worst = time.perf_counter()
    for _ in range(10):
        effects.shatter("turret", pose, (0.0, 0.0), fx.ENEMY_SHATTER)
        effects.burst(hits[:, :1], fx.KILL_SPARKS, 0.5)
        effects.burst(hits[:, :1], fx.FIREBALL, 0.5)
    worst = time.perf_counter() - worst
    n = ticks // 2  # steady state
    print(
        f"particles      {np.mean(alive[n:]):.0f} alive (mean): update avg "
        f"{np.mean(update_times[n:]) * 1000:6.3f} ms, spawn (1 shatter + 30 hits) avg "
        f"{np.mean(spawn_times[n:]) * 1000:6.3f} ms per tick"
    )
    print(f"               ten turrets shattering in one tick: {worst * 1000:6.3f} ms")


def percentile(samples: list[float], q: float) -> float:
    return float(np.percentile(np.array(samples) * 1000.0, q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", type=int, default=1200)
    parser.add_argument("--warmup", type=int, default=900)
    args = parser.parse_args()

    world = World(1234, STAGES["stress"])
    idle = InputState({})
    rng = np.random.default_rng(0)
    for _ in range(args.warmup):  # let the turrets arrive and the bullet count settle
        top_up_shots(world, rng)
        world.step(idle)

    step_times, write_times, counts = [], [], []
    tick_peak = 0  # largest transient allocation within one tick (NumPy temporaries)
    tracemalloc.start()
    for _ in range(args.ticks):
        top_up_shots(world, rng)
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        t0 = time.perf_counter()
        world.step(idle)
        t1 = time.perf_counter()
        world.bullets.write_instances(0.5)  # first frame after the tick (gathers)
        world.shots.write_instances(0.5)
        t2 = time.perf_counter()
        tick_peak = max(tick_peak, tracemalloc.get_traced_memory()[1] - base)
        step_times.append(t1 - t0)
        write_times.append(t2 - t1)
        counts.append((world.bullets.count, world.shots.count, len(world.enemies)))
    tracemalloc.stop()

    bullets, shots, enemies = np.mean(counts, axis=0)
    print(f"load: {bullets:.0f} enemy bullets, {shots:.0f} shots, {enemies:.0f} enemies (mean)")
    step_avg, write_avg = np.mean(step_times) * 1000, np.mean(write_times) * 1000
    print(
        f"World.step     avg {step_avg:6.3f} ms   p50 {percentile(step_times, 50):6.3f}"
        f"   p99 {percentile(step_times, 99):6.3f}   max {max(step_times) * 1000:6.3f} ms"
    )
    print(
        f"instance rows  avg {write_avg:6.3f} ms   p99 {percentile(write_times, 99):6.3f} ms"
        "   (both pools, per tick)"
    )
    print(f"largest transient allocation in one tick: {tick_peak / 1024:.1f} KiB (freed in-tick)")
    print("budget: World.step < 6 ms per tick (PLAN §7)")
    bench_particles(args.ticks)


if __name__ == "__main__":
    main()
