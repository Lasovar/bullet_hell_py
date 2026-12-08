from __future__ import annotations

import os
from pathlib import Path

from bullethell.assets.watcher import AssetWatcher
from bullethell.tools.build_assets import BuildResult, PartialBuildError


def touch_later(path: Path) -> None:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


def make(tmp_path: Path, shader_build, mesh_build) -> AssetWatcher:
    (tmp_path / "shaders").mkdir()
    (tmp_path / "models").mkdir()
    return AssetWatcher(
        tmp_path / "shaders",
        tmp_path / "models",
        interval=0.5,
        shader_build=shader_build,
        mesh_build=mesh_build,
    )


def test_rebuilds_only_what_changed(tmp_path: Path) -> None:
    calls: list[str] = []

    def shaders() -> BuildResult:
        calls.append("shaders")
        return BuildResult(built=["a.frag"])

    def meshes() -> BuildResult:
        calls.append("meshes")
        return BuildResult(built=["ship"])

    watcher = make(tmp_path, shaders, meshes)
    assert not watcher.poll(0.0)  # nothing changed yet
    src = tmp_path / "shaders" / "a.frag.hlsl"
    src.write_text("x")
    assert not watcher.poll(0.2)  # inside the interval: not checked yet
    assert watcher.poll(0.6).shaders == ["a.frag"]  # a new file counts as a change
    touch_later(src)
    assert watcher.poll(1.2).shaders == ["a.frag"]
    (tmp_path / "models" / "ship.vox").write_bytes(b"VOX ")
    rebuilt = watcher.poll(1.8)
    assert rebuilt.meshes == ["ship"] and rebuilt.shaders == []
    assert calls == ["shaders", "shaders", "meshes"]


def test_failed_build_still_reports_what_built(tmp_path: Path, capsys) -> None:
    def shaders() -> BuildResult:
        raise PartialBuildError("b.frag: syntax error", BuildResult(built=["a.frag"]))

    watcher = make(tmp_path, shaders, BuildResult)
    (tmp_path / "shaders" / "b.frag.hlsl").write_text("broken")
    assert watcher.poll(1.0).shaders == ["a.frag"]
    assert "syntax error" in capsys.readouterr().out
