from __future__ import annotations

from pathlib import Path

import pytest

from bullethell.tools.build_assets import (
    PartialBuildError,
    ShaderBuildError,
    ShaderJob,
    ToolsMissingError,
    build_shaders,
    shader_metadata,
)


class FakeCompiler:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, job: ShaderJob, out_dir: Path, include_dir: Path) -> None:
        self.calls.append(job.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        for path in job.outputs(out_dir):
            path.write_text(job.source.read_text())


def missing_tools(job: ShaderJob, out_dir: Path, include_dir: Path) -> None:
    raise ToolsMissingError("no dxc")


@pytest.fixture
def project(tmp_path: Path) -> dict[str, Path]:
    src = tmp_path / "assets" / "shaders"
    inc = src / "include"
    inc.mkdir(parents=True)
    (src / "a.vert.hlsl").write_text("a")
    (src / "b.frag.hlsl").write_text("b")
    return {
        "src_dir": src,
        "include_dir": inc,
        "out_dir": tmp_path / "build" / "shaders",
        "manifest_path": tmp_path / "build" / "manifest.json",
        "root": tmp_path,
    }


def test_incremental_rebuild(project: dict[str, Path]) -> None:
    fake = FakeCompiler()
    assert build_shaders(compiler=fake, **project).built == ["a.vert", "b.frag"]

    fake.calls.clear()
    result = build_shaders(compiler=fake, **project)
    assert fake.calls == [] and result.up_to_date == ["a.vert", "b.frag"]

    (project["src_dir"] / "b.frag.hlsl").write_text("b2")
    assert build_shaders(compiler=fake, **project).built == ["b.frag"]

    (project["out_dir"] / "a.vert.msl").unlink()
    assert build_shaders(compiler=fake, **project).built == ["a.vert"]

    (project["include_dir"] / "common.hlsli").write_text("shared")
    assert build_shaders(compiler=fake, **project).built == ["a.vert", "b.frag"]

    assert build_shaders(compiler=fake, force=True, **project).built == ["a.vert", "b.frag"]


def test_deleted_source_removes_outputs(project: dict[str, Path]) -> None:
    build_shaders(compiler=FakeCompiler(), **project)
    (project["src_dir"] / "a.vert.hlsl").unlink()
    result = build_shaders(compiler=FakeCompiler(), **project)
    assert result.removed == ["a.vert"]
    assert not (project["out_dir"] / "a.vert.spv").exists()


def test_missing_tools(project: dict[str, Path]) -> None:
    with pytest.raises(ToolsMissingError):
        build_shaders(compiler=missing_tools, **project)
    result = build_shaders(compiler=missing_tools, require_tools=False, **project)
    assert result.stale == ["a.vert", "b.frag"] and result.built == []


def test_bad_stage_name(project: dict[str, Path]) -> None:
    (project["src_dir"] / "oops.hlsl").write_text("x")
    with pytest.raises(ShaderBuildError):
        build_shaders(compiler=FakeCompiler(), **project)


def test_metadata_counts_sampler_pairs_and_ubos() -> None:
    reflection = {
        "separate_images": [{"set": 2, "binding": 0}],
        "separate_samplers": [{"set": 2, "binding": 0}],
        "ubos": [{"set": 3, "binding": 0}],
    }
    meta = shader_metadata(reflection, "frag")
    assert meta["num_samplers"] == 1
    assert meta["num_uniform_buffers"] == 1
    assert meta["num_storage_textures"] == 0 and meta["num_storage_buffers"] == 0


def test_incremental_mesh_build(tmp_path: Path) -> None:
    import numpy as np

    from bullethell.tools.build_assets import build_meshes
    from bullethell.tools.vox import write_vox

    models, out, manifest = tmp_path / "models", tmp_path / "meshes", tmp_path / "m.json"
    models.mkdir()
    code = tmp_path / "mesher_stub.py"
    code.write_text("v1")
    palette = np.full((256, 4), 255, dtype=np.uint8)
    (models / "box.vox").write_bytes(write_vox(np.ones((2, 2, 2), np.uint8), palette))

    def build(**kw):
        return build_meshes(
            src_dir=models, out_dir=out, manifest_path=manifest, root=tmp_path, code=[code], **kw
        )

    assert build().built == ["box"]
    with np.load(out / "box.npz") as mesh:
        assert mesh["vertices"].shape == (24, 12) and mesh["size"].tolist() == [2, 2, 2]
    assert build().up_to_date == ["box"]
    code.write_text("v2")  # mesher changed: rebuild everything
    assert build().built == ["box"]
    (models / "box.vox").unlink()
    assert build().removed == ["box"] and not (out / "box.npz").exists()
    (models / "bad.vox").write_bytes(b"not a vox file")
    with pytest.raises(PartialBuildError):
        build()
