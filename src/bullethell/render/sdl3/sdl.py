"""The single import point for PySDL3.

PySDL3 normally downloads the *latest* PySDL3-Build release on first import and dlopens every
library in it. That has two problems (see docs/PLAN.md, decisions log 2026-12-08):

* the SDL version is not pinned, only the Python wrapper is;
* on macOS, libSDL3_ttf links Homebrew's harfbuzz/freetype by absolute path, so the whole
  ``import sdl3`` crashes on a Mac without Homebrew.

So we fetch one pinned, hash-checked release ourselves into ``.sdl3-bin/`` (gitignored), keep only
the self-contained libraries we use, and point PySDL3 at that folder with its own env switches.
"""

from __future__ import annotations

import hashlib
import io
import os
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path

from bullethell.paths import ROOT

BINARIES_TAG = "v3.4.16"  # PySDL3-Build release matching pysdl3==0.9.12b1
_URL = "https://github.com/Aermoss/PySDL3-Build/releases/download/{tag}/{name}"
_SHA256 = {
    "Darwin-ARM64": "7afe02eebfd5687d3f90408f068d9e3befe1ec9fd84189f9f3d421c2af921697",
    "Darwin-AMD64": "321f16ad0e62fc2ddd5c7b454058ae2648cd8b8acfba7c7f147fd69986558950",
    "Linux-AMD64": "6a90738fb2c9c7399e420a8ad7944777f45b3428b3a277accfedbeb5350efe64",
    "Linux-ARM64": "1f3fba9318b0041a0e0d55fffb23690a1c923517d27afc89207a70d999226e73",
    "Windows-AMD64": "b0ec5feef039a7b7660f1da17e10c8fca19cbe43825c8f1f8c6c42ee7978485a",
    "Windows-ARM64": "04dab21abfe71c628907cca226d1fd81b704b0b4441cda1f1bf97c91caf972b0",
}
_MODULES = ("SDL3", "SDL3_image", "SDL3_mixer")  # ttf/net/rtf deliberately left out
_PATTERN = {"Darwin": "lib{}.dylib", "Linux": "lib{}.so", "Windows": "{}.dll"}


def _platform_key() -> tuple[str, str]:
    system = platform.system()
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64", "x64"):
        arch = "AMD64"
    elif machine in ("arm64", "aarch64"):
        arch = "ARM64"
    else:
        raise RuntimeError(f"Unsupported CPU architecture: {platform.machine()}")
    if system not in _PATTERN:
        raise RuntimeError(f"Unsupported OS: {system}")
    return system, arch


def ensure_binaries() -> Path:
    """Download and unpack the pinned SDL binaries once; return their folder."""
    system, arch = _platform_key()
    key = f"{system}-{arch}"
    folder = ROOT / ".sdl3-bin" / f"{BINARIES_TAG}-{key}"
    wanted = [_PATTERN[system].format(m) for m in _MODULES]
    if all((folder / name).is_file() for name in wanted):
        return folder

    name = f"{key}-{BINARIES_TAG}.zip"
    url = _URL.format(tag=BINARIES_TAG, name=name)
    print(f"Downloading SDL binaries {BINARIES_TAG} for {key} (one time)...", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != _SHA256[key]:
        raise RuntimeError(f"SDL binary archive hash mismatch for {name}: got {digest}")

    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in wanted:
            (folder / member).write_bytes(archive.read(member))
    return folder


def _configure_pysdl3(folder: Path) -> None:
    os.environ["SDL_DISABLE_METADATA"] = "1"  # load exactly what is in SDL_BINARY_PATH
    os.environ["SDL_BINARY_PATH"] = str(folder)
    os.environ["SDL_DOWNLOAD_BINARIES"] = "0"
    os.environ["SDL_FIND_BINARIES"] = "0"  # never pick up Homebrew/system SDL
    os.environ["SDL_CHECK_VERSION"] = "0"  # no PyPI request on every launch
    os.environ["SDL_DOC_GENERATOR"] = "0"  # no docs download/generation at import


if "sdl3" not in sys.modules:
    _configure_pysdl3(ensure_binaries())

import sdl3  # noqa: E402

__all__ = ["sdl3", "ensure_binaries", "BINARIES_TAG"]
