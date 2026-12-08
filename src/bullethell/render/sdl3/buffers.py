"""GPU buffers fed from NumPy arrays: one-off static uploads and per-frame instance streams."""

from __future__ import annotations

import ctypes

import numpy as np

from bullethell.render.sdl3.context import GpuContext, check
from bullethell.render.sdl3.sdl import sdl3


def upload_static(ctx: GpuContext, usage: int, array: np.ndarray) -> ctypes._Pointer:
    """Create a GPU buffer holding ``array`` (blocking one-off upload; for load time only)."""
    data = np.ascontiguousarray(array)
    dev = ctx.device
    buffer = sdl3.SDL_CreateGPUBuffer(
        dev, sdl3.SDL_GPUBufferCreateInfo(usage=usage, size=data.nbytes)
    )
    check(buffer, "SDL_CreateGPUBuffer")
    transfer = sdl3.SDL_CreateGPUTransferBuffer(
        dev,
        sdl3.SDL_GPUTransferBufferCreateInfo(
            usage=sdl3.SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, size=data.nbytes
        ),
    )
    check(transfer, "SDL_CreateGPUTransferBuffer")
    ctypes.memmove(
        sdl3.SDL_MapGPUTransferBuffer(dev, transfer, False), data.ctypes.data, data.nbytes
    )
    sdl3.SDL_UnmapGPUTransferBuffer(dev, transfer)

    cmd = sdl3.SDL_AcquireGPUCommandBuffer(dev)
    copy = sdl3.SDL_BeginGPUCopyPass(cmd)
    sdl3.SDL_UploadToGPUBuffer(
        copy,
        sdl3.SDL_GPUTransferBufferLocation(transfer, 0),
        sdl3.SDL_GPUBufferRegion(buffer, 0, data.nbytes),
        False,
    )
    sdl3.SDL_EndGPUCopyPass(copy)
    check(sdl3.SDL_SubmitGPUCommandBuffer(cmd), "SDL_SubmitGPUCommandBuffer")
    sdl3.SDL_ReleaseGPUTransferBuffer(dev, transfer)
    return buffer


class InstanceBuffer:
    """A GPU vertex buffer that mirrors a preallocated float32 array, one row per instance.

    The array is the source of truth (a pool's instance view). Each frame ``stage`` copies its first
    ``count`` rows with a single memmove and ``record`` adds one command to the frame's copy pass.
    Both the transfer buffer and the GPU buffer are cycled, so frames in flight never stall.
    """

    def __init__(self, ctx: GpuContext, array: np.ndarray) -> None:
        if array.dtype != np.float32 or not array.flags.c_contiguous or array.ndim != 2:
            raise ValueError("instance array must be a C-contiguous 2-D float32 array")
        self._device = ctx.device
        self._array = array  # keep alive: we hold its raw pointer
        self._src_ptr = array.ctypes.data
        self.row_bytes = array.strides[0]
        self.capacity = array.shape[0]
        self.buffer = sdl3.SDL_CreateGPUBuffer(
            self._device,
            sdl3.SDL_GPUBufferCreateInfo(usage=sdl3.SDL_GPU_BUFFERUSAGE_VERTEX, size=array.nbytes),
        )
        check(self.buffer, "SDL_CreateGPUBuffer(instances)")
        self._transfer = sdl3.SDL_CreateGPUTransferBuffer(
            self._device,
            sdl3.SDL_GPUTransferBufferCreateInfo(
                usage=sdl3.SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, size=array.nbytes
            ),
        )
        check(self._transfer, "SDL_CreateGPUTransferBuffer(instances)")
        self._src = sdl3.SDL_GPUTransferBufferLocation(self._transfer, 0)
        self._region = sdl3.SDL_GPUBufferRegion(self.buffer, 0, array.nbytes)
        self._src_ref = ctypes.byref(self._src)
        self._region_ref = ctypes.byref(self._region)

    def stage(self, count: int) -> int:
        """Copy the first ``count`` rows into the (cycled) transfer buffer; returns bytes staged."""
        nbytes = min(count, self.capacity) * self.row_bytes
        if nbytes:
            dst = sdl3.SDL_MapGPUTransferBuffer(self._device, self._transfer, True)
            ctypes.memmove(dst, self._src_ptr, nbytes)
            sdl3.SDL_UnmapGPUTransferBuffer(self._device, self._transfer)
        self._region.size = nbytes
        return nbytes

    def record(self, copy_pass: ctypes._Pointer) -> None:
        """Record the GPU-side copy of what ``stage`` put in the transfer buffer."""
        if self._region.size:
            sdl3.SDL_UploadToGPUBuffer(copy_pass, self._src_ref, self._region_ref, True)

    def release(self) -> None:
        sdl3.SDL_ReleaseGPUTransferBuffer(self._device, self._transfer)
        sdl3.SDL_ReleaseGPUBuffer(self._device, self.buffer)


def upload_texture_r8(ctx: GpuContext, image: np.ndarray) -> ctypes._Pointer:
    """Create a sampled R8_UNORM texture from an ``(H, W)`` uint8 array (load time only)."""
    data = np.ascontiguousarray(image, dtype=np.uint8)
    height, width = data.shape
    dev = ctx.device
    texture = sdl3.SDL_CreateGPUTexture(
        dev,
        sdl3.SDL_GPUTextureCreateInfo(
            type=sdl3.SDL_GPU_TEXTURETYPE_2D,
            format=sdl3.SDL_GPU_TEXTUREFORMAT_R8_UNORM,
            usage=sdl3.SDL_GPU_TEXTUREUSAGE_SAMPLER,
            width=width,
            height=height,
            layer_count_or_depth=1,
            num_levels=1,
        ),
    )
    check(texture, "SDL_CreateGPUTexture(R8)")
    transfer = sdl3.SDL_CreateGPUTransferBuffer(
        dev,
        sdl3.SDL_GPUTransferBufferCreateInfo(
            usage=sdl3.SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, size=data.nbytes
        ),
    )
    check(transfer, "SDL_CreateGPUTransferBuffer(texture)")
    ctypes.memmove(
        sdl3.SDL_MapGPUTransferBuffer(dev, transfer, False), data.ctypes.data, data.nbytes
    )
    sdl3.SDL_UnmapGPUTransferBuffer(dev, transfer)
    cmd = sdl3.SDL_AcquireGPUCommandBuffer(dev)
    copy = sdl3.SDL_BeginGPUCopyPass(cmd)
    sdl3.SDL_UploadToGPUTexture(
        copy,
        sdl3.SDL_GPUTextureTransferInfo(transfer_buffer=transfer, pixels_per_row=width),
        sdl3.SDL_GPUTextureRegion(texture=texture, w=width, h=height, d=1),
        False,
    )
    sdl3.SDL_EndGPUCopyPass(copy)
    check(sdl3.SDL_SubmitGPUCommandBuffer(cmd), "SDL_SubmitGPUCommandBuffer")
    sdl3.SDL_ReleaseGPUTransferBuffer(dev, transfer)
    return texture
