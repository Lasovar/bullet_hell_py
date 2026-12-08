"""M0 spike: N instanced cubes orbiting on the gameplay plane, driven by vectorized NumPy."""

from __future__ import annotations

import argparse
import ctypes
import math
import time
from pathlib import Path

import numpy as np

from bullethell.core.frame_stats import FrameStats
from bullethell.render.camera import Camera
from bullethell.render.sdl3.context import GpuContext
from bullethell.render.sdl3.sdl import sdl3
from bullethell.render.sdl3.spike_renderer import INSTANCE_FLOATS, CRTSettings, SpikeRenderer

F32 = np.float32


def hsv_to_rgb(h: np.ndarray, s: float, v: float) -> np.ndarray:
    """Vectorized HSV → RGB for hue arrays in [0, 1). Returns (N, 3) float32."""
    k = (np.array([5.0, 3.0, 1.0], dtype=F32) + h[:, None] * 6.0) % 6.0
    return (v - v * s * np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)).astype(F32)


class OrbitField:
    """Struct-of-arrays orbit state for N cubes, written each frame into an (N, 8) instance array.

    ``update`` uses only in-place ufuncs on preallocated float32 arrays: no Python loop over cubes
    and no allocation per frame.
    """

    RINGS = 24

    def __init__(self, count: int, seed: int = 1234) -> None:
        rng = np.random.default_rng(seed)
        ring = rng.integers(0, self.RINGS, count)
        self.count = count
        self.radius = (3.0 + ring * 1.3 + rng.normal(0.0, 0.25, count)).astype(F32)
        self.phase = rng.uniform(0.0, 2.0 * math.pi, count).astype(F32)
        direction = np.where(ring % 2 == 0, 1.0, -1.0)
        self.omega = (direction * 3.0 / np.sqrt(self.radius)).astype(F32)  # Kepler-ish
        self.z0 = rng.normal(0.0, 0.5, count).astype(F32)
        self.bob = rng.uniform(0.2, 1.0, count).astype(F32)
        self.bob_rate = rng.uniform(0.5, 2.0, count).astype(F32)
        self.spin_rate = rng.uniform(-3.0, 3.0, count).astype(F32)

        self.instances = np.zeros((count, INSTANCE_FLOATS), dtype=F32)
        self.instances[:, 3] = rng.uniform(0.35, 0.75, count)
        color = hsv_to_rgb((ring / self.RINGS * 0.8 + 0.55) % 1.0, 0.65, 1.0)
        emissive = rng.random(count) < 0.04  # a few hot cubes to exercise the HDR target
        color[emissive] *= 4.0
        self.instances[:, 4:7] = color

        # Preallocated scratch + column views of the instance array (views made once).
        self._theta = np.empty(count, dtype=F32)
        self._tmp = np.empty(count, dtype=F32)
        self._x, self._y, self._z = (self.instances[:, i] for i in range(3))
        self._spin = self.instances[:, 7]

    def update(self, t: float) -> None:
        theta, tmp = self._theta, self._tmp
        np.multiply(self.omega, t, out=theta)
        theta += self.phase
        np.cos(theta, out=tmp)
        np.multiply(tmp, self.radius, out=self._x)
        np.sin(theta, out=tmp)
        np.multiply(tmp, self.radius, out=self._y)
        np.multiply(self.bob_rate, t, out=tmp)
        tmp += self.phase
        np.sin(tmp, out=tmp)
        tmp *= self.bob
        np.add(tmp, self.z0, out=self._z)
        np.multiply(self.spin_rate, t, out=self._spin)


def run_spike(args: argparse.Namespace) -> None:
    ctx = GpuContext(
        "bullet_hell_py - M0 spike", 1280, 720, driver=args.driver, vsync=not args.no_vsync
    )
    print(ctx.describe())
    field = OrbitField(args.count)
    renderer = SpikeRenderer(ctx, field.instances, Camera(), CRTSettings())
    print(
        f"{field.count} instanced cubes, depth {renderer.targets.depth_format_name}, "
        "scene RGBA16F -> CRT -> swapchain. Esc quits."
    )
    capture_at = (args.frames - 1 if args.frames else 120) if args.capture else -1
    stats = FrameStats()
    clock = time.perf_counter

    event = sdl3.SDL_Event()
    event_ref = ctypes.byref(event)
    frame, running = 0, True
    start = last = clock()
    while running:
        frame_start = clock()
        while sdl3.SDL_PollEvent(event_ref):
            if event.type == sdl3.SDL_EVENT_QUIT or (
                event.type == sdl3.SDL_EVENT_KEY_DOWN and event.key.key == sdl3.SDLK_ESCAPE
            ):
                running = False
        now = frame_start - start
        field.update(now)
        t_update = clock()
        if frame == capture_at:
            renderer.capture_next_frame(Path(args.capture))
        renderer.render(field.count, now)
        t_render = clock()

        wait = renderer.acquire_wait
        if frame > 0:  # frame time = start-to-start, so the first frame has none
            stats.record(
                (frame_start - last) * 1000.0,
                (t_update - frame_start) * 1000.0,
                (t_render - t_update - wait) * 1000.0,
                wait * 1000.0,
            )
        last = frame_start
        frame += 1
        if args.frames and frame >= args.frames:
            running = False
    renderer.close()
    ctx.close()
    if renderer.targets.width:
        print(f"render size {renderer.targets.width}x{renderer.targets.height} px")
    print(stats.summary())
