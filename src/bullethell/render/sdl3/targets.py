"""Size-tracking render targets (recreated when the swapchain size changes)."""

from __future__ import annotations

import ctypes

from bullethell.render.sdl3.context import GpuContext, check
from bullethell.render.sdl3.sdl import sdl3

_DEPTH_FORMATS = (
    ("D32_FLOAT", sdl3.SDL_GPU_TEXTUREFORMAT_D32_FLOAT),
    ("D24_UNORM", sdl3.SDL_GPU_TEXTUREFORMAT_D24_UNORM),
    ("D16_UNORM", sdl3.SDL_GPU_TEXTUREFORMAT_D16_UNORM),
)


def pick_depth_format(ctx: GpuContext) -> tuple[str, int]:
    for name, fmt in _DEPTH_FORMATS:
        if sdl3.SDL_GPUTextureSupportsFormat(
            ctx.device,
            fmt,
            sdl3.SDL_GPU_TEXTURETYPE_2D,
            sdl3.SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET,
        ):
            return name, fmt
    raise RuntimeError("no supported depth format")


SCENE_FORMAT = sdl3.SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT
_SCENE_USAGE = sdl3.SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | sdl3.SDL_GPU_TEXTUREUSAGE_SAMPLER


class RenderTargets:
    """HDR scene colour (RGBA16F) + depth at the scene resolution (swapchain size x render
    scale), plus RGBA16F post-pass targets created on demand at whatever size a pass asks for."""

    def __init__(self, ctx: GpuContext) -> None:
        self._device = ctx.device
        if not sdl3.SDL_GPUTextureSupportsFormat(
            ctx.device, SCENE_FORMAT, sdl3.SDL_GPU_TEXTURETYPE_2D, _SCENE_USAGE
        ):
            raise RuntimeError("GPU does not support RGBA16F render targets")
        self.color_format = SCENE_FORMAT
        self.depth_format_name, self.depth_format = pick_depth_format(ctx)
        self.width = self.height = 0
        self.color: ctypes._Pointer | None = None
        self.depth: ctypes._Pointer | None = None
        self._post: dict[object, tuple[ctypes._Pointer, int, int]] = {}

    def _texture(self, fmt: int, usage: int, width: int, height: int) -> ctypes._Pointer:
        info = sdl3.SDL_GPUTextureCreateInfo(
            type=sdl3.SDL_GPU_TEXTURETYPE_2D,
            format=fmt,
            usage=usage,
            width=width,
            height=height,
            layer_count_or_depth=1,
            num_levels=1,
            sample_count=sdl3.SDL_GPU_SAMPLECOUNT_1,
        )
        texture = sdl3.SDL_CreateGPUTexture(self._device, info)
        check(texture, "SDL_CreateGPUTexture")
        return texture

    def ensure(self, width: int, height: int) -> bool:
        """(Re)create targets if the size changed. Returns True when they were recreated."""
        if (width, height) == (self.width, self.height):
            return False
        self.release()
        self.width, self.height = width, height
        self.color = self._texture(SCENE_FORMAT, _SCENE_USAGE, width, height)
        self.depth = self._texture(
            self.depth_format, sdl3.SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET, width, height
        )
        return True

    def post_texture(self, key: object, width: int, height: int) -> ctypes._Pointer:
        """The RGBA16F target for one post pass (``key``), (re)created when its size changes."""
        entry = self._post.get(key)
        if entry is not None and entry[1] == width and entry[2] == height:
            return entry[0]
        if entry is not None:
            sdl3.SDL_ReleaseGPUTexture(self._device, entry[0])
        texture = self._texture(SCENE_FORMAT, _SCENE_USAGE, width, height)
        self._post[key] = (texture, width, height)
        return texture

    def release(self) -> None:
        for texture in (self.color, self.depth, *(entry[0] for entry in self._post.values())):
            if texture:
                sdl3.SDL_ReleaseGPUTexture(self._device, texture)
        self.color = self.depth = None
        self._post.clear()
