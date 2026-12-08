"""Repository paths. The project runs as an editable install, so paths are repo-relative."""

from __future__ import annotations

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
