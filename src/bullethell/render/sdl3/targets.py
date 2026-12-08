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
    """HDR scene colour (RGBA16F) + depth + two RGBA16F post ping-pong targets, all at the scene
    resolution (swapchain size x render scale)."""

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
        self.post: list[ctypes._Pointer] = []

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
        self.post = [self._texture(SCENE_FORMAT, _SCENE_USAGE, width, height) for _ in range(2)]
        self.depth = self._texture(
            self.depth_format, sdl3.SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET, width, height
        )
        return True

    def release(self) -> None:
        for texture in (self.color, self.depth, *self.post):
            if texture:
                sdl3.SDL_ReleaseGPUTexture(self._device, texture)
        self.color = self.depth = None
        self.post = []
