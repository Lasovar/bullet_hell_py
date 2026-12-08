"""CRT display emulation: the image becomes a ~240-line signal shown through an electron beam.

Passes:
1. ``signal``: box-filter the (tonemapped, sRGB) image down to ``lines`` scanlines, in linear light.
   The game still renders at native resolution; this is what a low-res tube would receive.
2. ``glow_h`` / ``glow_v``: separable blur of the signal at half its resolution (glass halation).
3. ``composite``: rebuild the picture at screen resolution: every signal line is a Gaussian beam
   that widens with brightness (dark areas show gaps, bright ones bloom over them), red/blue beams
   slightly misconverged, aperture-grille mask, glow, curvature, rounded glass, hum bar, flicker,
   and the glitches below.

Glitches are scheduled here on the CPU with their own RNG (visual only, so gameplay determinism is
untouched):
- a big band rolling top to bottom every ``glitch_every`` seconds (``trigger_glitch`` fires one now)
- quick irregular micro-glitches: a few scanlines jerk sideways for 1-6 frames
- an occasional horizontal-sync wobble that decays in under half a second
"""

from __future__ import annotations

import math

import numpy as np

from bullethell.render.post.effect import PostEffect, PostPass
from bullethell.render.uniforms import uniform_block

MICRO_SLOTS = 4  # mirrors crt.frag.hlsl


class CRTEffect(PostEffect):
    option = "crt"
    passes = (
        PostPass("signal", "crt_signal.frag"),
        PostPass("glow_h", "blur.frag", ("signal",)),
        PostPass("glow_v", "blur.frag", ("glow_h",)),
        PostPass("composite", "crt.frag", ("signal", "glow_v")),
    )

    def __init__(
        self,
        *,
        lines: int = 240,
        curvature: float = 0.1,
        corner_radius: float = 0.035,
        vignette: float = 0.22,
        hum: float = 0.03,
        beam_dark: float = 0.16,
        beam_bright: float = 0.32,
        brightness: float = 1.1,
        mask: float = 0.12,
        convergence: tuple[float, float] = (0.25, 0.6),
        glow: float = 0.35,
        flicker: float = 0.015,
        noise: float = 0.012,
        glitch_every: tuple[float, float] = (3.0, 7.0),
        glitch_duration: float = 0.45,
        glitch_height: float = 0.07,
        micro_rate: float = 1.4,
        wobble_every: tuple[float, float] = (7.0, 16.0),
        wobble_amplitude: float = 1.2,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.lines = lines
        self.curvature, self.corner_radius, self.vignette, self.hum = (
            curvature,
            corner_radius,
            vignette,
            hum,
        )
        self.beam_dark, self.beam_bright, self.brightness, self.mask = (
            beam_dark,
            beam_bright,
            brightness,
            mask,
        )
        self.convergence, self.glow, self.flicker, self.noise = convergence, glow, flicker, noise
        self.glitch_every, self.glitch_duration, self.glitch_height = (
            glitch_every,
            glitch_duration,
            glitch_height,
        )
        self.micro_rate = micro_rate
        self.wobble_every, self.wobble_amplitude = wobble_every, wobble_amplitude

        self._rng = np.random.default_rng(seed)
        self._until_glitch = float(self._rng.uniform(*glitch_every))
        self._progress = -1.0  # big band; < 0: none running
        self._intensity = 0.0
        self._band_seed = 0.0
        # Micro-glitch slots: [centre line, half-height in lines, shift in signal px, seed > 0].
        self._micro = np.zeros((MICRO_SLOTS, 4), dtype=np.float32)
        self._micro_left = np.zeros(MICRO_SLOTS, dtype=np.float32)  # seconds remaining
        self._until_micro = self._next_micro_gap()
        self._wobble_left = 0.0
        self._until_wobble = float(self._rng.uniform(*wobble_every))
        self._wobble_phase = 0.0

        self._scene = (1, 1)
        self._signal = (1, 1)
        self._glow = (1, 1)
        self._u_signal = uniform_block(("sizes", 4), ("params", 4))
        self._u_glow_h = uniform_block(("params", 4))
        self._u_glow_v = uniform_block(("params", 4))
        self._u_composite = uniform_block(
            ("screen", 4),
            ("signal", 4),
            ("shape", 4),
            ("beam", 4),
            ("color", 4),
            ("band", 4),
            ("wobble", 4),
            ("micro", 4 * MICRO_SLOTS),
        )

    # -- glitch scheduling (once per rendered frame) ----------------------------------------

    @property
    def glitch_active(self) -> bool:
        return self._progress >= 0.0

    @property
    def micro_active(self) -> int:
        return int(np.count_nonzero(self._micro_left > 0.0))

    def trigger_glitch(self, intensity: float = 1.0) -> None:
        self._progress = 0.0
        self._intensity = intensity
        self._band_seed = float(self._rng.integers(1, 1000))

    def trigger_wobble(self) -> None:
        self._wobble_left = 1.0
        self._wobble_phase = float(self._rng.uniform(0.0, 2.0 * math.pi))

    def _next_micro_gap(self) -> float:
        if self.micro_rate <= 0.0:
            return math.inf
        return float(self._rng.exponential(1.0 / self.micro_rate))

    def _spawn_micro(self) -> None:
        free = np.flatnonzero(self._micro_left <= 0.0)
        if free.size == 0:
            return
        rng = self._rng
        slot = free[0]
        self._micro[slot] = (
            rng.uniform(0.0, self._signal[1] if self._signal[1] > 1 else self.lines),
            rng.choice((0.0, 0.0, 1.0, 1.0, 2.0, 4.0)),  # 1 to 9 lines tall
            rng.choice((-1.0, 1.0)) * rng.uniform(0.8, 4.5),
            rng.uniform(1.0, 1000.0),
        )
        self._micro_left[slot] = rng.uniform(0.02, 0.1)

    def update(self, dt: float) -> None:
        if self._progress >= 0.0:
            self._progress += dt / self.glitch_duration
            if self._progress >= 1.0:
                self._progress = -1.0
        else:
            self._until_glitch -= dt
            if self._until_glitch <= 0.0:
                self.trigger_glitch(float(self._rng.uniform(0.6, 1.0)))
                self._until_glitch = float(self._rng.uniform(*self.glitch_every))

        self._micro_left -= dt
        self._micro[self._micro_left <= 0.0, 3] = 0.0
        self._until_micro -= dt
        while self._until_micro <= 0.0:  # bursts: several can land in one frame
            self._spawn_micro()
            if self._rng.random() < 0.3:
                self._spawn_micro()
            self._until_micro += self._next_micro_gap()

        if self._wobble_left > 0.0:
            self._wobble_left = max(0.0, self._wobble_left - dt / 0.45)
            self._wobble_phase += dt * 25.0
        else:
            self._until_wobble -= dt
            if self._until_wobble <= 0.0:
                self.trigger_wobble()
                self._until_wobble = float(self._rng.uniform(*self.wobble_every))

    def band_centre(self) -> float:
        """Big band centre in uv.y (0 = top); starts above the screen and leaves below it."""
        h = self.glitch_height
        return -h + (1.0 + 2.0 * h) * max(self._progress, 0.0)

    # -- passes -----------------------------------------------------------------------------

    def pass_size(
        self, name: str, scene: tuple[int, int], output: tuple[int, int]
    ) -> tuple[int, int]:
        if name == "signal":
            out_w, out_h = output
            lines = max(1, min(self.lines, out_h))  # never more lines than screen pixels
            self._scene = scene
            self._signal = (max(1, round(lines * out_w / max(out_h, 1))), lines)
            return self._signal
        self._glow = (max(1, self._signal[0] // 2), max(1, self._signal[1] // 2))
        return self._glow

    def uniforms(self, name: str, width: int, height: int, time: float) -> np.ndarray:
        if name == "signal":
            u = self._u_signal
            scene_w, scene_h = self._scene
            footprint = max(scene_w / width, scene_h / height)
            taps = min(8, max(1, math.ceil(footprint / 2.0)))  # bilinear taps cover 2x2 texels
            u["sizes"][:] = scene_w, scene_h, width, height
            u["params"][:] = taps, self.noise, time, 0.0
            return u
        if name == "glow_h":
            u = self._u_glow_h
            u["params"][:] = 1.5 / self._signal[0], 0.0, 2.0, 0.0
            return u
        if name == "glow_v":
            u = self._u_glow_v
            u["params"][:] = 0.0, 1.5 / self._glow[1], 2.0, 0.0
            return u
        return self._composite(width, height, time)

    def _composite(self, width: int, height: int, time: float) -> np.ndarray:
        u = self._u_composite
        sig_w, sig_h = self._signal
        u["screen"][:] = width, height, time, height / sig_h
        u["signal"][:] = sig_w, sig_h, 1.0 / sig_w, 1.0 / sig_h
        u["shape"][:] = self.curvature, self.corner_radius, self.vignette, self.hum
        u["beam"][:] = self.beam_dark, self.beam_bright, self.brightness, self.mask
        u["color"][:] = (*self.convergence, self.glow, self.flicker)
        if self.glitch_active:
            u["band"][:] = self.band_centre(), self.glitch_height, self._intensity, self._band_seed
        else:
            u["band"][2] = 0.0
        envelope = self._wobble_left * self._wobble_left
        u["wobble"][:] = self.wobble_amplitude * envelope, 37.0, self._wobble_phase, 0.0
        u["micro"][:] = self._micro
        return u
