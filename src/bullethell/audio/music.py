"""Music: a tiny tracker that renders looping chiptune songs with NumPy.

A ``Song`` is a tempo, a chord per bar, a lead melody and drum patterns; the bass and the
arpeggio are derived from the chords. Each voice is rendered in one go: its notes become
per-sample frequency and envelope arrays (``np.repeat`` over note lengths), then one oscillator
call, so a whole song takes a few milliseconds. Tails that run past the end wrap to the start,
so the loop is seamless.

Melody notation: whitespace-separated tokens, one per eighth note (``step`` sixteenths): a note
(``A4``, ``C#5``, ``Bb3``), ``-`` holds the previous note, ``.`` is a rest. Drum rows have one
character per sixteenth: ``x`` hit, ``.`` nothing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from bullethell.audio.synth import (
    RATE,
    finish,
    midi_freq,
    noise,
    phase,
    samples,
    sine,
    square,
    sweep,
    triangle,
)

NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITIES = {"m": (0, 3, 7), "": (0, 4, 7), "7": (0, 4, 10), "dim": (0, 3, 6)}


def note_number(token: str) -> int:
    """``C#5`` -> MIDI 73 (C4 = 60)."""
    pitch = NAMES[token[0].upper()]
    rest = token[1:]
    while rest and rest[0] in "#b":
        pitch += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return pitch + 12 * (int(rest) + 1)


def chord_tones(symbol: str) -> tuple[int, tuple[int, ...]]:
    """``F#m`` -> (pitch class of the root, intervals)."""
    root = NAMES[symbol[0]]
    rest = symbol[1:]
    if rest[:1] in ("#", "b"):
        root += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return root % 12, QUALITIES[rest]


@dataclass(slots=True, frozen=True)
class Voice:
    """How a line sounds: an oscillator, a level and a note envelope."""

    wave: Callable[[np.ndarray], np.ndarray]
    volume: float
    attack: float = 0.004  # seconds
    decay: float = 0.25  # seconds to fall towards ``sustain``
    sustain: float = 0.6
    release: float = 0.015  # fade at each note's end (no clicks)
    vibrato: float = 0.0  # pitch wobble (fraction), after the note has sounded a moment


def render_line(notes: list[tuple[int | None, int]], step_s: float, voice: Voice) -> np.ndarray:
    """``notes``: (MIDI number or None for a rest, length in sixteenths), back to back."""
    lengths = np.array([length for _, length in notes], dtype=np.float64)
    edges = np.round(np.concatenate([[0.0], np.cumsum(lengths)]) * step_s * RATE).astype(int)
    counts = np.diff(edges)
    total = int(edges[-1])
    pitches = np.array([midi_freq(m) if m is not None else 0.0 for m, _ in notes])
    sounding = np.array([m is not None for m, _ in notes])
    freq = np.repeat(pitches, counts)
    start = np.repeat(edges[:-1], counts)
    end = np.repeat(edges[1:], counts)
    index = np.arange(total)
    t = (index - start) / RATE
    env = voice.sustain + (1.0 - voice.sustain) * np.exp(-t / voice.decay)
    env *= np.minimum(t / voice.attack, 1.0)
    env *= np.minimum((end - index) / (voice.release * RATE), 1.0)
    env *= np.repeat(sounding, counts)
    if voice.vibrato:
        freq = freq * (1.0 + voice.vibrato * np.sin(2.0 * np.pi * 5.5 * t) * (t > 0.18))
    freq = np.where(freq > 0.0, freq, 1.0)
    return voice.wave(phase(freq, total)) * env * voice.volume


def parse_melody(text: str, step: int = 2) -> list[tuple[int | None, int]]:
    notes: list[tuple[int | None, int]] = []
    for token in text.split():
        if token == "-" and notes:
            note, length = notes[-1]
            notes[-1] = (note, length + step)
        elif token in ("-", "."):
            notes.append((None, step))
        else:
            notes.append((note_number(token), step))
    return notes


# -- drums -------------------------------------------------------------------------------------


def _kick() -> np.ndarray:
    n = samples(0.16)
    t = np.arange(n) / RATE
    return sine(phase(sweep(160.0, 42.0, n), n)) * np.exp(-t / 0.06)


def _snare() -> np.ndarray:
    n = samples(0.16)
    t = np.arange(n) / RATE
    return 0.75 * noise(phase(7000.0, n), seed=21) * np.exp(-t / 0.05) + 0.35 * triangle(
        phase(190.0, n)
    ) * np.exp(-t / 0.03)


def _hat() -> np.ndarray:
    n = samples(0.035)
    t = np.arange(n) / RATE
    return noise(phase(16000.0, n), seed=33) * np.exp(-t / 0.01)


DRUMS = {"kick": (_kick, 0.9), "snare": (_snare, 0.5), "hat": (_hat, 0.18)}


@dataclass(slots=True, frozen=True)
class Beat:
    """One bar of drums: a row of 16 per drum (``DRUMS`` keys)."""

    kick: str = "................"
    snare: str = "................"
    hat: str = "................"


# -- songs -------------------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class Song:
    bpm: float
    chords: tuple[str, ...]  # one per bar
    lead: str  # eighth-note tokens, 8 per bar
    beats: tuple[Beat, ...] = ()  # cycled per bar; the last one of every 8 bars may be a fill
    fill: Beat | None = None
    lead_voice: Voice = field(default_factory=lambda: LEAD)
    bass: str = "octaves"  # "octaves" (eighths), "pump" (sixteenths), "long" (whole bars)
    arp: str = "up"  # "up" (sixteenths), "slow" (eighths), "" (none)
    arp_octave: int = 4

    @property
    def step_s(self) -> float:
        return 60.0 / self.bpm / 4.0  # a sixteenth

    @property
    def bars(self) -> int:
        return len(self.chords)


LEAD = Voice(lambda p: square(p, 0.5), 0.2, decay=0.3, sustain=0.55, vibrato=0.006)
LEAD_THIN = Voice(lambda p: square(p, 0.25), 0.2, decay=0.25, sustain=0.5, vibrato=0.006)
LEAD_SOFT = Voice(triangle, 0.42, attack=0.02, decay=0.6, sustain=0.7, vibrato=0.008)
BASS = Voice(lambda p: 0.75 * triangle(p) + 0.25 * square(p, 0.5), 0.42, decay=0.12, sustain=0.7)
ARP = Voice(lambda p: square(p, 0.125), 0.07, decay=0.06, sustain=0.2)
ARP_SOFT = Voice(triangle, 0.12, attack=0.01, decay=0.3, sustain=0.3)


def _bass_line(song: Song) -> list[tuple[int | None, int]]:
    notes: list[tuple[int | None, int]] = []
    for symbol in song.chords:
        root, _ = chord_tones(symbol)
        low = 36 + root if root >= 4 else 48 + root  # E2..D#3: a bass register
        if song.bass == "long":
            notes.append((low, 16))
        elif song.bass == "pump":
            notes += [(low + (12 if i % 4 == 3 else 0), 1) for i in range(16)]
        else:
            notes += [(low + (12 if i % 2 else 0), 2) for i in range(8)]
    return notes


def _arp_line(song: Song) -> list[tuple[int | None, int]]:
    notes: list[tuple[int | None, int]] = []
    base = 12 * (song.arp_octave + 1)
    for symbol in song.chords:
        root, intervals = chord_tones(symbol)
        tones = [base + root + i for i in intervals] + [base + root + 12]
        if song.arp == "slow":
            order = [0, 1, 2, 3, 2, 1, 2, 1]
            notes += [(tones[i], 2) for i in order]
        else:
            order = [0, 1, 2, 3, 2, 1, 2, 3, 0, 1, 2, 3, 2, 1, 2, 3]
            notes += [(tones[i], 1) for i in order]
    return notes


def _drums(song: Song, total: int) -> np.ndarray:
    out = np.zeros(total, dtype=np.float64)
    if not song.beats:
        return out
    hits = {name: make() * gain for name, (make, gain) in DRUMS.items()}
    step = song.step_s * RATE
    for bar in range(song.bars):
        beat = song.beats[bar % len(song.beats)]
        if song.fill is not None and bar % 8 == 7:
            beat = song.fill
        for name, hit in hits.items():
            row = getattr(beat, name)
            for i, mark in enumerate(row):
                if mark != "x":
                    continue
                at = int(round((bar * 16 + i) * step))
                accent = 1.0 if name != "hat" or i % 4 == 0 else 0.6
                _add_wrapped(out, hit * accent, at)
    return out


def _add_wrapped(out: np.ndarray, signal: np.ndarray, at: int) -> None:
    """Add ``signal`` at ``at``; whatever runs past the end continues from the start."""
    n = len(out)
    head = min(len(signal), n - at)
    out[at : at + head] += signal[:head]
    if head < len(signal):
        out[: len(signal) - head] += signal[head:]


def render(song: Song) -> np.ndarray:
    """The whole song, one loop long, as float32 samples."""
    step = song.step_s
    total = int(round(song.bars * 16 * step * RATE))
    out = np.zeros(total, dtype=np.float64)
    lines = [(_bass_line(song), BASS), (parse_melody(song.lead), song.lead_voice)]
    if song.arp:
        lines.append((_arp_line(song), ARP_SOFT if song.arp == "slow" else ARP))
    for notes, voice in lines:
        signal = render_line(notes, step, voice)
        _add_wrapped(out, signal[:total], 0)
    out += _drums(song, total)
    return finish(np.tanh(out * 1.4) / np.tanh(1.4), peak=0.85)


# -- the game's songs ------------------------------------------------------------------------

ROCK = Beat(kick="x.......x.x.....", snare="....x.......x...", hat="x.x.x.x.x.x.x.x.")
ROCK_FILL = Beat(kick="x.......x.......", snare="....x...x.x.xxxx", hat="x.x.x.x.........")
DRIVE = Beat(kick="x...x...x...x...", snare="....x.......x..x", hat="xxxxxxxxxxxxxxxx")
DRIVE_FILL = Beat(kick="x...x...x...x...", snare="....x...x.xxxxxx", hat="xxxxxxxx........")
CALM = Beat(kick="x...............", hat="....x.......x...")

VIOLET = Song(
    bpm=148,
    chords=("Am", "F", "G", "Em", "Am", "F", "C", "G") * 2,
    lead="""
    A4 - C5 - E5 - D5 C5   C5 - A4 - F4 - A4 C5   B4 - D5 - G5 - F5 E5   E5 - - - B4 - - -
    A4 - C5 - E5 - A5 -    G5 F5 E5 - C5 - A4 -   G4 - C5 - E5 - G5 -    F5 E5 D5 - B4 - G4 -
    E5 - E5 A5 - G5 E5 -   F5 - E5 D5 - C5 A4 -   D5 - D5 G5 - F5 D5 -   E5 - - B4 - E5 G5 -
    A5 - G5 - E5 - C5 -    D5 - C5 - A4 - F4 -    E5 - G5 - C6 - B5 -    B5 - - - G5 - - -
    """,
    beats=(ROCK,),
    fill=ROCK_FILL,
)

EMBER = Song(
    bpm=156,
    chords=("Dm", "Bb", "C", "A", "Dm", "Bb", "Gm", "A") * 2,
    lead="""
    D5 - F5 - A5 - G5 F5   F5 - D5 - Bb4 - D5 F5  E5 - G5 - C6 - Bb5 A5  A5 - - - C#5 - E5 -
    D5 - - F5 A5 - D6 -    C6 Bb5 A5 - F5 - D5 -  Bb4 - D5 - G5 - Bb5 -  A5 G5 F5 - E5 - C#5 -
    A5 - A5 D6 - C6 A5 -   Bb5 - A5 G5 - F5 D5 -  G5 - G5 C6 - Bb5 G5 -  A5 - - E5 - A5 C#6 -
    D6 - C6 - A5 - F5 -    G5 - F5 - D5 - Bb4 -   D5 - G5 - Bb5 - D6 -   E6 - - - C#6 - - -
    """,
    beats=(ROCK,),
    fill=ROCK_FILL,
    lead_voice=LEAD_THIN,
)

AURORA = Song(
    bpm=162,
    chords=("Em", "C", "D", "B", "Em", "C", "Am", "B") * 2,
    lead="""
    E5 - G5 - B5 - A5 G5   G5 - E5 - C5 - E5 G5   F#5 - A5 - D6 - C6 B5  B5 - - - D#5 - F#5 -
    E5 - - G5 B5 - E6 -    D6 C6 B5 - G5 - E5 -   C5 - E5 - A5 - C6 -    B5 A5 G5 - F#5 - D#5 -
    B5 - B5 E6 - D6 B5 -   C6 - B5 A5 - G5 E5 -   A5 - A5 D6 - C6 A5 -   B5 - - F#5 - B5 D#6 -
    E6 - D6 - B5 - G5 -    A5 - G5 - E5 - C5 -    E5 - A5 - C6 - E6 -    F#6 - - - D#6 - - -
    """,
    beats=(DRIVE,),
    fill=DRIVE_FILL,
    arp_octave=4,
)

BOSS = Song(
    bpm=172,
    chords=("Cm", "Cm", "Ab", "Bb", "Cm", "Cm", "Fm", "G") * 2,
    lead="""
    C5 - - Eb5 - - G5 -    F5 Eb5 D5 - Eb5 - C5 -  Eb5 - - Ab5 - - C6 -  Bb5 Ab5 G5 - F5 - D5 -
    C5 - - Eb5 - - G5 -    C6 - B5 - G5 - Eb5 -    F5 - Ab5 - C6 - F6 -  D6 - B5 - G5 - F5 -
    G5 G5 . G5 . G5 Ab5 G5  Eb5 - - - C5 - Eb5 -   Ab5 Ab5 . Ab5 . Ab5 Bb5 Ab5  F5 - - - D5 - F5 -
    C6 - Bb5 - G5 - Eb5 -  F5 - Eb5 - D5 - C5 -    Ab5 - C6 - F6 - Eb6 - D6 - - - B5 - - -
    """,
    beats=(DRIVE,),
    fill=DRIVE_FILL,
    lead_voice=LEAD_THIN,
    bass="pump",
)

TITLE = Song(
    bpm=96,
    chords=("Am", "F", "C", "G", "Am", "F", "G", "E"),
    lead="""
    E5 - - - A5 - - -   G5 - - - F5 - E5 -   E5 - - - G5 - C6 -   B5 - - - - - - -
    A5 - - - C6 - - -   B5 - A5 - F5 - - -   G5 - - - D5 - G5 -   G#5 - - - - - - -
    """,
    beats=(CALM,),
    lead_voice=LEAD_SOFT,
    bass="long",
    arp="slow",
)

SONGS: dict[str, Song] = {
    "title": TITLE,
    "violet": VIOLET,
    "ember": EMBER,
    "aurora": AURORA,
    "boss": BOSS,
}
