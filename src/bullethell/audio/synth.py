"""Chip-style synthesis with NumPy: oscillators, sweeps, sample-and-hold noise, envelopes.

Every function works on whole arrays (a sound is a handful of vectorized operations), so all
the game's sounds and songs are made at start-up in well under a second, with no files.
Output is mono float32 in -1..1 at ``RATE``.
"""

from __future__ import annotations

import numpy as np

RATE = 44100  # samples per second


def samples(seconds: float) -> int:
    return max(int(round(seconds * RATE)), 1)


def sweep(start: float, end: float, n: int) -> np.ndarray:
    """A frequency gliding geometrically from ``start`` to ``end`` Hz over ``n`` samples."""
    return start * (end / start) ** np.linspace(0.0, 1.0, n, dtype=np.float64)


def phase(freq: np.ndarray | float, n: int) -> np.ndarray:
    """Cycles elapsed at each sample for a constant or per-sample frequency (continuous, so a
    changing pitch never clicks)."""
    if np.isscalar(freq):
        return np.arange(n, dtype=np.float64) * (float(freq) / RATE)
    return np.cumsum(np.asarray(freq, dtype=np.float64) / RATE) - float(freq[0]) / RATE


def _frac(ph: np.ndarray) -> np.ndarray:
    return ph - np.floor(ph)  # much faster than ``ph % 1.0`` on float arrays


def square(ph: np.ndarray, duty: float = 0.5) -> np.ndarray:
    return (_frac(ph) < duty) * 2.0 - 1.0


def triangle(ph: np.ndarray) -> np.ndarray:
    return 4.0 * np.abs(_frac(ph) - 0.5) - 1.0


def saw(ph: np.ndarray) -> np.ndarray:
    return 2.0 * _frac(ph) - 1.0


def sine(ph: np.ndarray) -> np.ndarray:
    return np.sin(2.0 * np.pi * ph)


def noise(ph: np.ndarray, seed: int = 1) -> np.ndarray:
    """Sample-and-hold noise: a new random level every cycle of ``ph``, so its 'frequency' sets
    the colour (high: hiss, low: rumble), like the noise channel of old sound chips."""
    levels = np.random.default_rng(seed).uniform(-1.0, 1.0, int(ph[-1]) + 2)
    return levels[ph.astype(np.int64)]


def decay(n: int, tau: float, *, attack: float = 0.002, release: float = 0.004) -> np.ndarray:
    """An envelope: a short attack, exponential decay with time constant ``tau`` seconds, and a
    fade over the last ``release`` seconds (no click at the end)."""
    t = np.arange(n, dtype=np.float64) / RATE
    env = np.exp(-t / tau)
    env *= np.minimum(t / max(attack, 1e-6), 1.0)
    env *= np.minimum((n - 1 - np.arange(n)) / max(release * RATE, 1.0), 1.0)
    return env


def ramp(n: int, start: float, end: float) -> np.ndarray:
    return np.linspace(start, end, n, dtype=np.float64)


def notes(freqs: list[float], step: float, wave=square, *, tau: float = 0.08) -> np.ndarray:
    """A quick run of notes, ``step`` seconds each (jingles: menus, pick-ups)."""
    n = samples(step)
    parts = [wave(phase(f, n)) * decay(n, tau) for f in freqs]
    return np.concatenate(parts)


def mix(*parts: tuple[np.ndarray, float]) -> np.ndarray:
    """Sum (signal, gain) pairs of any lengths (padded with silence)."""
    n = max(len(p) for p, _ in parts)
    out = np.zeros(n, dtype=np.float64)
    for signal, gain in parts:
        out[: len(signal)] += signal * gain
    return out


def finish(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    """Normalize to ``peak`` and convert for upload (float32)."""
    top = float(np.abs(x).max()) if x.size else 0.0
    if top > 0.0:
        x = x * (peak / top)
    return x.astype(np.float32)


def midi_freq(note: float) -> float:
    return 440.0 * 2.0 ** ((note - 69.0) / 12.0)
