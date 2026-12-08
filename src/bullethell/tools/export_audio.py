"""Write every synthesized sound and song as a WAV file, to listen to them or to start a
replacement from (a file in ``assets/audio/`` with the same name replaces the sound).

    uv run python -m bullethell.tools.export_audio [OUT_DIR]   (default: build/audio_preview)
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

from bullethell.audio.music import SONGS, render
from bullethell.audio.sounds import SOUNDS
from bullethell.audio.synth import RATE
from bullethell.paths import ROOT


def write_wav(path: Path, pcm: np.ndarray) -> None:
    data = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(data.tobytes())


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0]) if args else ROOT / "build" / "audio_preview"
    out.mkdir(parents=True, exist_ok=True)
    for name, sound in SOUNDS.items():
        write_wav(out / f"{name}.wav", sound.make() * sound.volume)
    for name, song in SONGS.items():
        write_wav(out / f"{name}.wav", render(song))
    print(f"{len(SOUNDS)} sounds and {len(SONGS)} songs written to {out}")


if __name__ == "__main__":
    main()
