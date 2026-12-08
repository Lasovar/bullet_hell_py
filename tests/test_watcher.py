from __future__ import annotations

import os
from pathlib import Path

from bullethell.assets.watcher import ShaderWatcher
from bullethell.tools.build_assets import BuildResult, ShaderCompileError


def test_rebuilds_only_after_a_source_change(tmp_path: Path) -> None:
    src = tmp_path / "a.frag.hlsl"
    src.write_text("x")
    calls: list[int] = []

    def build() -> BuildResult:
        calls.append(1)
        return BuildResult(built=["a.frag"])

    watcher = ShaderWatcher(tmp_path, interval=0.5, build=build)
    assert watcher.poll(1.0) == []
    os.utime(src, ns=(src.stat().st_atime_ns, src.stat().st_mtime_ns + 10**9))
    assert watcher.poll(1.2) == []  # inside the interval: not checked yet
    assert watcher.poll(1.6) == ["a.frag"]
    assert watcher.poll(2.2) == []
    assert len(calls) == 1


def test_compile_error_still_reports_what_built(tmp_path: Path, capsys) -> None:
    (tmp_path / "a.frag.hlsl").write_text("x")

    def build() -> BuildResult:
        raise ShaderCompileError("b.frag: syntax error", BuildResult(built=["a.frag"]))

    watcher = ShaderWatcher(tmp_path, build=build)
    (tmp_path / "b.frag.hlsl").write_text("broken")
    assert watcher.poll(1.0) == ["a.frag"]
    assert "syntax error" in capsys.readouterr().out
