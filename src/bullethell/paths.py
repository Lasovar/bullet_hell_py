"""Repository paths. The project runs as an editable install, so paths are repo-relative."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
SHADER_SRC = ASSETS / "shaders"
SHADER_INCLUDE = SHADER_SRC / "include"
BUILD = ROOT / "build"
SHADER_OUT = BUILD / "shaders"
MANIFEST = BUILD / "manifest.json"
MODEL_SRC = ASSETS / "models"
MESH_OUT = BUILD / "meshes"

APP_NAME = "bullet_hell_py"


def user_data_dir() -> Path:
    """The player's own folder for high scores and options (outside the repo, per user):
    ``$BULLETHELL_DATA`` if set, else the platform's usual place."""
    override = os.environ.get("BULLETHELL_DATA")
    if override:
        return Path(override)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home())) / APP_NAME
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_NAME
