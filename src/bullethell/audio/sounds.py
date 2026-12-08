"""The game's sound effects, each made by a small synthesis recipe (``synth``).

``Sound.volume`` balances them against each other; ``gap`` is the fewest ticks between two
plays of the same sound, so a burst of hits or grazes in one moment stays one sound.
A file ``assets/audio/<name>.wav`` (or ``.ogg``) replaces the synthesized sound.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from bullethell.audio.synth import (
    RATE,
    decay,
    finish,
    midi_freq,
    mix,
    noise,
    notes,
    phase,
    ramp,
    samples,
    saw,
    sine,
    square,
    sweep,
    triangle,
)


@dataclass(slots=True, frozen=True)
class Sound:
    make: Callable[[], np.ndarray]
    volume: float = 1.0
    gap: int = 0  # ticks


def _shot() -> np.ndarray:
    n = samples(0.05)
    return finish(square(phase(sweep(1500.0, 650.0, n), n), 0.25) * decay(n, 0.016))


def _hit() -> np.ndarray:
    n = samples(0.045)
    body = square(phase(sweep(2400.0, 1400.0, n), n), 0.5) * decay(n, 0.01)
    hiss = noise(phase(9000.0, n), seed=3) * decay(n, 0.015)
    return finish(mix((body, 0.5), (hiss, 0.6)))


def _graze() -> np.ndarray:
    n = samples(0.06)
    return finish(triangle(phase(sweep(2600.0, 3600.0, n), n)) * decay(n, 0.02))


def _explode(length: float, low: float, seed: int) -> np.ndarray:
    n = samples(length)
    rumble = noise(phase(sweep(5000.0, low, n), n), seed=seed) * decay(n, length * 0.28)
    thump = square(phase(sweep(180.0, 35.0, n), n)) * decay(n, 0.07)
    return finish(mix((rumble, 1.0), (thump, 0.5)))


def _death() -> np.ndarray:
    n = samples(1.3)
    crash = noise(phase(sweep(4000.0, 90.0, n), n), seed=9) * decay(n, 0.4)
    fall = saw(phase(sweep(900.0, 45.0, n), n)) * decay(n, 0.35)
    return finish(mix((crash, 1.0), (fall, 0.45)))


def _warp() -> np.ndarray:
    n = samples(1.7)
    rise = saw(phase(sweep(70.0, 1100.0, n), n)) * ramp(n, 0.2, 1.0) * decay(n, 10.0)
    wind = noise(phase(sweep(400.0, 9000.0, n), n), seed=5) * ramp(n, 0.1, 1.0) * decay(n, 10.0)
    fade = np.minimum((n - np.arange(n)) / (0.25 * RATE), 1.0)
    return finish(mix((rise, 0.55), (wind, 0.5)) * fade)


def _pickup() -> np.ndarray:
    return finish(notes([1568.0, 2093.0], 0.035, lambda p: square(p, 0.25), tau=0.03))


def _power_up() -> np.ndarray:
    run = [midi_freq(m) for m in (72, 76, 79, 84, 88)]
    return finish(notes(run, 0.06, lambda p: square(p, 0.25), tau=0.09))


def _menu_move() -> np.ndarray:
    n = samples(0.035)
    return finish(square(phase(990.0, n), 0.25) * decay(n, 0.02))


def _menu_select() -> np.ndarray:
    return finish(notes([988.0, 1480.0], 0.06, lambda p: square(p, 0.25), tau=0.05))


def _menu_back() -> np.ndarray:
    return finish(notes([740.0, 494.0], 0.06, lambda p: square(p, 0.25), tau=0.05))


def _pause() -> np.ndarray:
    return finish(notes([1319.0, 988.0, 1319.0], 0.05, triangle, tau=0.06))


def _alarm() -> np.ndarray:
    n = samples(1.6)
    t = np.arange(n) / RATE
    pitch = np.where((t * 4.0).astype(int) % 2 == 0, 620.0, 830.0)
    pulse = 0.55 + 0.45 * np.sign(np.sin(2.0 * np.pi * 4.0 * t + 0.3))
    return finish(square(phase(pitch, n), 0.5) * pulse * decay(n, 3.0, release=0.05) * 0.8)


def _game_over() -> np.ndarray:
    run = [midi_freq(m) for m in (69, 65, 62)]
    head = notes(run, 0.28, lambda p: 0.6 * triangle(p) + 0.4 * square(p, 0.5), tau=0.25)
    n = samples(1.0)
    tail = 0.6 * triangle(phase(midi_freq(57), n)) + 0.4 * sine(phase(midi_freq(45), n))
    return finish(np.concatenate([head, tail * decay(n, 0.45)]))


def _clear() -> np.ndarray:
    run = [midi_freq(m) for m in (72, 76, 79, 84, 79, 84)]
    lengths = (0.09, 0.09, 0.09, 0.18, 0.09, 0.5)
    parts = []
    for f, step in zip(run, lengths, strict=True):
        n = samples(step)
        parts.append((square(phase(f, n), 0.5) * 0.5 + triangle(phase(f / 2, n))) * decay(n, 0.2))
    return finish(np.concatenate(parts))


def _extend() -> np.ndarray:
    run = [midi_freq(m) for m in (79, 84, 88, 91)]
    return finish(notes(run, 0.07, lambda p: square(p, 0.5), tau=0.12))


SOUNDS: dict[str, Sound] = {
    "shot": Sound(_shot, 0.16, gap=4),
    "hit": Sound(_hit, 0.22, gap=3),
    "graze": Sound(_graze, 0.3, gap=3),
    "explode": Sound(lambda: _explode(0.55, 220.0, 7), 0.55, gap=2),
    "explode_big": Sound(lambda: _explode(1.1, 90.0, 8), 0.8, gap=4),
    "death": Sound(_death, 0.85, gap=10),
    "warp": Sound(_warp, 0.55, gap=30),
    "pickup": Sound(_pickup, 0.25, gap=3),
    "power_up": Sound(_power_up, 0.5, gap=10),
    "menu_move": Sound(_menu_move, 0.35),
    "menu_select": Sound(_menu_select, 0.45),
    "menu_back": Sound(_menu_back, 0.4),
    "pause": Sound(_pause, 0.45),
    "alarm": Sound(_alarm, 0.5, gap=60),
    "game_over": Sound(_game_over, 0.7),
    "clear": Sound(_clear, 0.6, gap=60),
    "extend": Sound(_extend, 0.6),
}
