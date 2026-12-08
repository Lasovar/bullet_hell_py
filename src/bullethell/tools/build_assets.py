"""Incremental asset build: ``uv run build-assets [--force]``.

Shaders: ``assets/shaders/<name>.<stage>.hlsl`` → ``build/shaders/<name>.<stage>.{spv,msl,json}``.

* HLSL → SPIR-V with DXC (``dxc -spirv``), SPIR-V → MSL with SPIRV-Cross. Both come with the
  LunarG Vulkan SDK and are only needed by developers. Outputs are committed, so players never
  compile anything.
* ``.json`` holds the resource counts and entry points ``SDL_CreateGPUShader`` needs, taken from
  ``spirv-cross --reflect``.
* MSL uses ``--msl-decoration-binding``: the binding index inside each SDL descriptor set becomes
  the Metal ``[[buffer/texture/sampler(n)]]`` index. That matches SDL's convention for uniform
  buffers and sampled textures. Storage buffers would collide with uniform buffers and need an
  explicit remap first.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from bullethell import paths
from bullethell.assets.manifest import Manifest, digest_files

# Bump when compiler flags or output formats change, so every shader rebuilds.
SHADER_BUILD_VERSION = "1"
STAGE_PROFILES = {"vert": "vs_6_0", "frag": "ps_6_0", "comp": "cs_6_0"}
OUTPUT_EXTENSIONS = (".spv", ".msl", ".json")
MSL_VERSION = "20100"  # MSL 2.1


class ShaderBuildError(RuntimeError):
    pass


class ShaderCompileError(ShaderBuildError):
    """Some shaders failed to compile; ``result`` still lists the ones that did build."""

    def __init__(self, message: str, result: BuildResult) -> None:
        super().__init__(message)
        self.result = result


class ToolsMissingError(ShaderBuildError):
    pass


@dataclass(slots=True, frozen=True)
class ShaderJob:
    source: Path
    name: str  # "<name>.<stage>"
    stage: str

    def outputs(self, out_dir: Path) -> list[Path]:
        return [out_dir / f"{self.name}{ext}" for ext in OUTPUT_EXTENSIONS]


@dataclass(slots=True)
class BuildResult:
    built: list[str] = field(default_factory=list)
    up_to_date: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)  # needed a rebuild but tools were missing
    failed: dict[str, str] = field(default_factory=dict)  # name -> compiler output


Compiler = Callable[[ShaderJob, Path, Path], None]


def discover_shaders(src_dir: Path) -> list[ShaderJob]:
    jobs = []
    for source in sorted(src_dir.glob("*.hlsl")):
        name = source.name.removesuffix(".hlsl")
        stage = name.rsplit(".", 1)[-1] if "." in name else ""
        if stage not in STAGE_PROFILES:
            raise ShaderBuildError(
                f"{source.name}: expected <name>.<stage>.hlsl with stage in {list(STAGE_PROFILES)}"
            )
        jobs.append(ShaderJob(source, name, stage))
    return jobs


def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found is None and (sdk := os.environ.get("VULKAN_SDK")):
        found = shutil.which(name, path=str(Path(sdk) / "bin"))
    return found


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise ShaderBuildError(f"{' '.join(cmd)}\n{proc.stdout}{proc.stderr}".rstrip())
    return proc.stdout


def shader_metadata(reflection: dict, stage: str) -> dict[str, object]:
    """SDL_GPUShaderCreateInfo counts from ``spirv-cross --reflect`` output."""
    combined = len(reflection.get("textures", []))
    sampled = min(
        len(reflection.get("separate_images", [])), len(reflection.get("separate_samplers", []))
    )
    unsampled_images = len(reflection.get("separate_images", [])) - sampled
    return {
        "stage": stage,
        "entry_spv": "main",
        "entry_msl": "main0",  # SPIRV-Cross renames `main`, which is reserved in MSL
        "num_samplers": combined + sampled,
        "num_storage_textures": len(reflection.get("images", [])) + unsampled_images,
        "num_storage_buffers": len(reflection.get("ssbos", [])),
        "num_uniform_buffers": len(reflection.get("ubos", [])),
    }


def compile_shader(job: ShaderJob, out_dir: Path, include_dir: Path) -> None:
    """Compile one HLSL shader to SPIR-V, MSL and metadata JSON with DXC + SPIRV-Cross."""
    dxc, spirv_cross = find_tool("dxc"), find_tool("spirv-cross")
    if dxc is None or spirv_cross is None:
        raise ToolsMissingError(
            "Shader compilers not found (need `dxc` and `spirv-cross` on PATH). "
            "Install the LunarG Vulkan SDK: https://vulkan.lunarg.com/sdk/home"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    spv, msl, meta = job.outputs(out_dir)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_spv = Path(tmp) / spv.name
        _run(
            [
                dxc,
                "-spirv",
                "-fspv-target-env=vulkan1.0",
                "-T",
                STAGE_PROFILES[job.stage],
                "-E",
                "main",
                "-HV",
                "2021",
                "-O3",
                "-I",
                str(include_dir),
                "-Fo",
                str(tmp_spv),
                str(job.source),
            ]
        )
        tmp_msl = Path(tmp) / msl.name
        _run(
            [
                spirv_cross,
                str(tmp_spv),
                "--msl",
                "--msl-version",
                MSL_VERSION,
                "--msl-decoration-binding",
                "--output",
                str(tmp_msl),
            ]
        )
        reflection = json.loads(_run([spirv_cross, str(tmp_spv), "--reflect"]))
        meta_text = json.dumps(shader_metadata(reflection, job.stage), indent=2) + "\n"
        # Only touch build/ once everything compiled.
        shutil.copyfile(tmp_spv, spv)
        shutil.copyfile(tmp_msl, msl)
        meta.write_text(meta_text)


def build_shaders(
    *,
    force: bool = False,
    src_dir: Path = paths.SHADER_SRC,
    include_dir: Path = paths.SHADER_INCLUDE,
    out_dir: Path = paths.SHADER_OUT,
    manifest_path: Path = paths.MANIFEST,
    root: Path = paths.ROOT,
    compiler: Compiler = compile_shader,
    require_tools: bool = True,
) -> BuildResult:
    """Rebuild shaders whose inputs changed or whose outputs are missing.

    With ``require_tools=False`` (used by ``game``), a missing compiler is not fatal: stale
    shaders are reported and the committed outputs are used as they are.
    """
    manifest = Manifest.load(manifest_path, root)
    result = BuildResult()
    jobs = discover_shaders(src_dir)
    includes = (
        sorted(p for p in include_dir.rglob("*") if p.is_file()) if include_dir.exists() else []
    )

    current = {job.name for job in jobs}
    for name in manifest.names("shaders"):
        if name not in current:
            for path in manifest.forget("shaders", name):
                path.unlink(missing_ok=True)
            result.removed.append(name)

    for job in jobs:
        # Every include is hashed into every shader: conservative, and includes are few.
        digest = digest_files([job.source, *includes], root, salt=SHADER_BUILD_VERSION)
        outputs = job.outputs(out_dir)
        if not force and not manifest.is_dirty("shaders", job.name, digest, outputs):
            result.up_to_date.append(job.name)
            continue
        try:
            compiler(job, out_dir, include_dir)
        except ToolsMissingError:
            if require_tools:
                raise
            result.stale.append(job.name)
            continue
        except ShaderBuildError as exc:
            result.failed[job.name] = str(exc)
            continue
        manifest.record("shaders", job.name, digest, outputs)
        result.built.append(job.name)

    manifest.save(manifest_path)  # keep what did build, even if something failed
    if result.failed:
        details = "\n\n".join(f"[{name}]\n{err}" for name, err in result.failed.items())
        raise ShaderCompileError(
            f"{len(result.failed)} shader(s) failed to compile:\n{details}", result
        )
    return result


def report(result: BuildResult) -> None:
    for name in result.built:
        print(f"  compiled  {name}")
    for name in result.removed:
        print(f"  removed   {name}")
    if result.stale:
        print(
            f"  WARNING: shader compilers missing; using committed outputs for "
            f"{', '.join(result.stale)}"
        )
    if not (result.built or result.removed or result.stale):
        print(f"  shaders up to date ({len(result.up_to_date)})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="build-assets", description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="rebuild everything")
    args = parser.parse_args(argv)
    print("build-assets:")
    try:
        result = build_shaders(force=args.force)
    except ShaderBuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    report(result)


if __name__ == "__main__":
    main()
