"""Dev hot-reload: poll asset sources, rebuild what changed, report what was rebuilt."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from bullethell import paths
from bullethell.tools.build_assets import (
    AssetBuildError,
    BuildResult,
    PartialBuildError,
    build_meshes,
    build_shaders,
    report,
)


@dataclass(slots=True)
class Rebuilt:
    shaders: list[str] = field(default_factory=list)
    meshes: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.shaders or self.meshes)


class _Source:
    """One watched folder: file suffixes, a build function and the last mtime snapshot."""

    def __init__(self, folder: Path, suffixes: set[str], build: Callable[[], BuildResult]):
        self.folder, self.suffixes, self.build = folder, suffixes, build
        self.snapshot = self.scan()

    def scan(self) -> dict[Path, int]:
        if not self.folder.exists():
            return {}
        return {
            p: p.stat().st_mtime_ns
            for p in self.folder.rglob("*")
            if p.suffix in self.suffixes and p.is_file()
        }

    def changed(self) -> bool:
        snapshot = self.scan()
        if snapshot == self.snapshot:
            return False
        self.snapshot = snapshot
        return True


def _run(build: Callable[[], BuildResult], kind: str) -> list[str]:
    print(f"{kind} change detected; rebuilding")
    try:
        result = build()
    except PartialBuildError as exc:
        print(exc)
        return exc.result.built
    except AssetBuildError as exc:
        print(exc)
        return []
    report(result, kind)
    return result.built


class AssetWatcher:
    """Checks modification times every ``interval`` seconds (a few dozen ``stat`` calls) and runs
    the normal incremental build for whatever changed. Assets that fail to build are reported and
    skipped; the game keeps their previous version."""

    def __init__(
        self,
        shader_dir: Path = paths.SHADER_SRC,
        model_dir: Path = paths.MODEL_SRC,
        interval: float = 0.5,
        shader_build: Callable[[], BuildResult] = build_shaders,
        mesh_build: Callable[[], BuildResult] = build_meshes,
    ) -> None:
        self.interval = interval
        self._shaders = _Source(shader_dir, {".hlsl", ".hlsli"}, shader_build)
        self._models = _Source(model_dir, {".vox"}, mesh_build)
        self._next_check = 0.0

    def poll(self, now: float) -> Rebuilt:
        rebuilt = Rebuilt()
        if now < self._next_check:
            return rebuilt
        self._next_check = now + self.interval
        if self._shaders.changed():
            rebuilt.shaders = _run(self._shaders.build, "shaders")
        if self._models.changed():
            rebuilt.meshes = _run(self._models.build, "meshes")
        return rebuilt
