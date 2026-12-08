from __future__ import annotations

from pathlib import Path

from bullethell.assets.manifest import Manifest, digest_files


def test_digest_ignores_line_endings(tmp_path: Path) -> None:
    a = tmp_path / "a.hlsl"
    a.write_bytes(b"float4 x;\nfloat4 y;\n")
    lf = digest_files([a], tmp_path)
    a.write_bytes(b"float4 x;\r\nfloat4 y;\r\n")
    assert digest_files([a], tmp_path) == lf


def test_digest_depends_on_content_name_and_salt(tmp_path: Path) -> None:
    a, b = tmp_path / "a.hlsl", tmp_path / "b.hlsl"
    a.write_text("x")
    b.write_text("x")
    assert digest_files([a], tmp_path) != digest_files([b], tmp_path)
    assert digest_files([a], tmp_path, salt="1") != digest_files([a], tmp_path, salt="2")
    base = digest_files([a], tmp_path)
    a.write_text("y")
    assert digest_files([a], tmp_path) != base


def test_manifest_round_trip_and_dirty_rules(tmp_path: Path) -> None:
    out = tmp_path / "out.spv"
    out.write_text("compiled")
    m = Manifest(tmp_path)
    assert m.is_dirty("shaders", "s", "h1", [out])
    m.record("shaders", "s", "h1", [out])
    path = tmp_path / "manifest.json"
    m.save(path)

    loaded = Manifest.load(path, tmp_path)
    assert not loaded.is_dirty("shaders", "s", "h1", [out])
    assert loaded.is_dirty("shaders", "s", "h2", [out])  # inputs changed
    out.unlink()
    assert loaded.is_dirty("shaders", "s", "h1", [out])  # output missing


def test_corrupt_manifest_loads_empty(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{not json")
    assert Manifest.load(path, tmp_path).sections == {}
