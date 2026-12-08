"""Load compiled shaders from ``build/shaders`` into SDL GPU shader objects."""

from __future__ import annotations

import ctypes
import json

from bullethell import paths
from bullethell.render.sdl3.context import GpuContext, check
from bullethell.render.sdl3.sdl import sdl3

_STAGES = {
    "vert": sdl3.SDL_GPU_SHADERSTAGE_VERTEX,
    "frag": sdl3.SDL_GPU_SHADERSTAGE_FRAGMENT,
}


def load_shader(ctx: GpuContext, name: str) -> ctypes._Pointer:
    """Create an SDL_GPUShader from ``build/shaders/<name>.{msl|spv}`` + ``<name>.json``.

    ``name`` is ``<shader>.<stage>``, e.g. ``"cube.vert"``. The caller releases the shader once the
    pipeline that uses it has been created.
    """
    meta = json.loads((paths.SHADER_OUT / f"{name}.json").read_text())
    if ctx.shader_format == sdl3.SDL_GPU_SHADERFORMAT_MSL:
        code_path, entry = paths.SHADER_OUT / f"{name}.msl", meta["entry_msl"]
    else:
        code_path, entry = paths.SHADER_OUT / f"{name}.spv", meta["entry_spv"]
    code = code_path.read_bytes()
    code_buf = (ctypes.c_uint8 * len(code)).from_buffer_copy(code)

    info = sdl3.SDL_GPUShaderCreateInfo(
        code_size=len(code),
        code=code_buf,
        entrypoint=entry.encode(),
        format=ctx.shader_format,
        stage=_STAGES[meta["stage"]],
        num_samplers=meta["num_samplers"],
        num_storage_textures=meta["num_storage_textures"],
        num_storage_buffers=meta["num_storage_buffers"],
        num_uniform_buffers=meta["num_uniform_buffers"],
    )
    shader = sdl3.SDL_CreateGPUShader(ctx.device, info)
    check(shader, f"SDL_CreateGPUShader({code_path.name})")
    return shader
