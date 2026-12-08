"""Dev hot-reload: poll shader sources, rebuild what changed, report which shaders were rebuilt."""

from __future__ import annotations

from pathlib import Path

from bullethell import paths
from bullethell.tools.build_assets import (
    ShaderBuildError,
    ShaderCompileError,
    build_shaders,
    report,
)

SOURCE_SUFFIXES = {".hlsl", ".hlsli"}


class ShaderWatcher:
    """Checks modification times every ``interval`` seconds (a dozen ``stat`` calls), and on a
    change runs the normal incremental build. A shader that fails to compile is reported and
    skipped; the game keeps its previous pipeline."""

    def __init__(self, src_dir: Path = paths.SHADER_SRC, interval: float = 0.5, build=None):
        self.src_dir = src_dir
        self.interval = interval
        self._build = build or build_shaders
        self._snapshot = self._scan()
        self._next_check = 0.0

    def _scan(self) -> dict[Path, int]:
        return {
            p: p.stat().st_mtime_ns
            for p in self.src_dir.rglob("*")
            if p.suffix in SOURCE_SUFFIXES and p.is_file()
        }

    def poll(self, now: float) -> list[str]:
        """Names of shaders rebuilt since the last poll (usually empty)."""
        if now < self._next_check:
            return []
        self._next_check = now + self.interval
        snapshot = self._scan()
        if snapshot == self._snapshot:
            return []
        self._snapshot = snapshot
        print("shader change detected; rebuilding")
        try:
            result = self._build()
        except ShaderCompileError as exc:
            print(exc)
            return exc.result.built
        except ShaderBuildError as exc:
            print(exc)
            return []
        report(result)
        return result.built
