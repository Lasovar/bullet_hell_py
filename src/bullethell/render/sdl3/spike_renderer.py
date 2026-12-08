"""M0 spike renderer: instanced cubes into an HDR target, then one CRT pass to the swapchain.

All SDL GPU calls of the frame live here; the spike loop only hands over an instance array.
M1 turns this into the ``Renderer`` ABC + ``SDL3GPURenderer`` (+ ``PostEffect`` for the CRT).
"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bullethell.render.camera import Camera
from bullethell.render.mesh import unit_cube
from bullethell.render.sdl3.buffers import InstanceBuffer, upload_static
from bullethell.render.sdl3.context import GpuContext, check, null_texture
from bullethell.render.sdl3.sdl import sdl3
from bullethell.render.sdl3.shaders import load_shader
from bullethell.render.sdl3.targets import RenderTargets

CLEAR_COLOR = (0.002, 0.0025, 0.006, 1.0)  # linear HDR; lifted by tonemap + gamma
INSTANCE_FLOATS = 8  # [x, y, z, scale, r, g, b, spin]; mirrors cube.vert.hlsl slot 1


@dataclass(slots=True)
class CRTSettings:
    curvature: float = 0.06
    scanline_strength: float = 0.30
    vignette_strength: float = 0.25
    exposure: float = 1.0
    scanlines: float = 270.0  # visible lines over the screen height, independent of DPI


class SpikeRenderer:
    def __init__(
        self, ctx: GpuContext, instances: np.ndarray, camera: Camera, crt: CRTSettings
    ) -> None:
        if instances.shape[1] != INSTANCE_FLOATS:
            raise ValueError(f"instance rows must have {INSTANCE_FLOATS} floats")
        self.ctx = ctx
        self.camera = camera
        dev = ctx.device

        vertices, indices = unit_cube()
        self.index_count = len(indices)
        self.vertex_buffer = upload_static(ctx, sdl3.SDL_GPU_BUFFERUSAGE_VERTEX, vertices)
        self.index_buffer = upload_static(ctx, sdl3.SDL_GPU_BUFFERUSAGE_INDEX, indices)
        self.instances = InstanceBuffer(ctx, instances)
        self.targets = RenderTargets(ctx)
        self.cube_pipeline = self._create_cube_pipeline()
        self.crt_pipeline = self._create_post_pipeline("crt.frag", ctx.swapchain_format)
        self.sampler = sdl3.SDL_CreateGPUSampler(
            dev,
            sdl3.SDL_GPUSamplerCreateInfo(
                min_filter=sdl3.SDL_GPU_FILTER_LINEAR,
                mag_filter=sdl3.SDL_GPU_FILTER_LINEAR,
                mipmap_mode=sdl3.SDL_GPU_SAMPLERMIPMAPMODE_NEAREST,
                address_mode_u=sdl3.SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
                address_mode_v=sdl3.SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
                address_mode_w=sdl3.SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
            ),
        )
        check(self.sampler, "SDL_CreateGPUSampler")

        # cube.vert cbuffer Frame: row_major float4x4 view_proj; float4 light (xyz dir, w ambient)
        self.frame_uniforms = np.zeros(20, dtype=np.float32)
        light = np.array([0.35, -0.55, 0.75], dtype=np.float32)
        self.frame_uniforms[16:19] = light / np.linalg.norm(light)
        self.frame_uniforms[19] = 0.22
        # crt.frag cbuffer CRT: float4 screen (w, h, time, scanlines); float4 params
        self.crt_uniforms = np.zeros(8, dtype=np.float32)
        self.crt_uniforms[3] = crt.scanlines
        self.crt_uniforms[4:8] = (
            crt.curvature,
            crt.scanline_strength,
            crt.vignette_strength,
            crt.exposure,
        )

        # Per-frame structs are built once; only texture pointers change (hot-path rule 7).
        self._swap = null_texture()
        self._swap_ref = ctypes.byref(self._swap)
        self._width, self._height = ctypes.c_uint32(), ctypes.c_uint32()
        self._size_refs = (ctypes.byref(self._width), ctypes.byref(self._height))
        self._scene_target = sdl3.SDL_GPUColorTargetInfo(
            clear_color=sdl3.SDL_FColor(*CLEAR_COLOR),
            load_op=sdl3.SDL_GPU_LOADOP_CLEAR,
            store_op=sdl3.SDL_GPU_STOREOP_STORE,
            cycle=True,
        )
        self._depth_target = sdl3.SDL_GPUDepthStencilTargetInfo(
            clear_depth=1.0,
            load_op=sdl3.SDL_GPU_LOADOP_CLEAR,
            store_op=sdl3.SDL_GPU_STOREOP_DONT_CARE,
            stencil_load_op=sdl3.SDL_GPU_LOADOP_DONT_CARE,
            stencil_store_op=sdl3.SDL_GPU_STOREOP_DONT_CARE,
            cycle=True,
        )
        self._post_target = sdl3.SDL_GPUColorTargetInfo(
            load_op=sdl3.SDL_GPU_LOADOP_DONT_CARE,  # the full-screen triangle covers every pixel
            store_op=sdl3.SDL_GPU_STOREOP_STORE,
        )
        self._vertex_bindings = (sdl3.SDL_GPUBufferBinding * 2)(
            sdl3.SDL_GPUBufferBinding(self.vertex_buffer, 0),
            sdl3.SDL_GPUBufferBinding(self.instances.buffer, 0),
        )
        self._index_binding = sdl3.SDL_GPUBufferBinding(self.index_buffer, 0)
        self._scene_sampler = sdl3.SDL_GPUTextureSamplerBinding(sampler=self.sampler)
        # byref wrappers and raw uniform pointers, made once instead of every frame
        self._scene_target_ref = ctypes.byref(self._scene_target)
        self._depth_target_ref = ctypes.byref(self._depth_target)
        self._post_target_ref = ctypes.byref(self._post_target)
        self._scene_sampler_ref = ctypes.byref(self._scene_sampler)
        self._frame_uniforms_ptr = self.frame_uniforms.ctypes.data
        self._crt_uniforms_ptr = self.crt_uniforms.ctypes.data
        self._capture_path: Path | None = None
        self.acquire_wait = 0.0  # seconds blocked in swapchain acquisition (vsync) last frame

    # -- pipelines ---------------------------------------------------------------------------

    def _pipeline(self, info: sdl3.SDL_GPUGraphicsPipelineCreateInfo, what: str) -> ctypes._Pointer:
        pipeline = sdl3.SDL_CreateGPUGraphicsPipeline(self.ctx.device, info)
        sdl3.SDL_ReleaseGPUShader(self.ctx.device, info.vertex_shader)
        sdl3.SDL_ReleaseGPUShader(self.ctx.device, info.fragment_shader)
        check(pipeline, f"SDL_CreateGPUGraphicsPipeline({what})")
        return pipeline

    def _create_cube_pipeline(self) -> ctypes._Pointer:
        buffers = (sdl3.SDL_GPUVertexBufferDescription * 2)(
            sdl3.SDL_GPUVertexBufferDescription(
                slot=0, pitch=6 * 4, input_rate=sdl3.SDL_GPU_VERTEXINPUTRATE_VERTEX
            ),
            sdl3.SDL_GPUVertexBufferDescription(
                slot=1, pitch=INSTANCE_FLOATS * 4, input_rate=sdl3.SDL_GPU_VERTEXINPUTRATE_INSTANCE
            ),
        )
        f3, f4 = sdl3.SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, sdl3.SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4
        attributes = (sdl3.SDL_GPUVertexAttribute * 4)(
            sdl3.SDL_GPUVertexAttribute(location=0, buffer_slot=0, format=f3, offset=0),
            sdl3.SDL_GPUVertexAttribute(location=1, buffer_slot=0, format=f3, offset=12),
            sdl3.SDL_GPUVertexAttribute(location=2, buffer_slot=1, format=f4, offset=0),
            sdl3.SDL_GPUVertexAttribute(location=3, buffer_slot=1, format=f4, offset=16),
        )
        color = (sdl3.SDL_GPUColorTargetDescription * 1)(
            sdl3.SDL_GPUColorTargetDescription(format=self.targets.color_format)
        )
        info = sdl3.SDL_GPUGraphicsPipelineCreateInfo(
            vertex_shader=load_shader(self.ctx, "cube.vert"),
            fragment_shader=load_shader(self.ctx, "cube.frag"),
            vertex_input_state=sdl3.SDL_GPUVertexInputState(buffers, 2, attributes, 4),
            primitive_type=sdl3.SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
            rasterizer_state=sdl3.SDL_GPURasterizerState(
                fill_mode=sdl3.SDL_GPU_FILLMODE_FILL,
                cull_mode=sdl3.SDL_GPU_CULLMODE_BACK,
                front_face=sdl3.SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE,
            ),
            depth_stencil_state=sdl3.SDL_GPUDepthStencilState(
                compare_op=sdl3.SDL_GPU_COMPAREOP_LESS,
                enable_depth_test=True,
                enable_depth_write=True,
            ),
            target_info=sdl3.SDL_GPUGraphicsPipelineTargetInfo(
                color_target_descriptions=color,
                num_color_targets=1,
                depth_stencil_format=self.targets.depth_format,
                has_depth_stencil_target=True,
            ),
        )
        return self._pipeline(info, "cube")

    def _create_post_pipeline(self, fragment: str, color_format: int) -> ctypes._Pointer:
        color = (sdl3.SDL_GPUColorTargetDescription * 1)(
            sdl3.SDL_GPUColorTargetDescription(format=color_format)
        )
        info = sdl3.SDL_GPUGraphicsPipelineCreateInfo(
            vertex_shader=load_shader(self.ctx, "fullscreen.vert"),
            fragment_shader=load_shader(self.ctx, fragment),
            primitive_type=sdl3.SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
            rasterizer_state=sdl3.SDL_GPURasterizerState(cull_mode=sdl3.SDL_GPU_CULLMODE_NONE),
            target_info=sdl3.SDL_GPUGraphicsPipelineTargetInfo(
                color_target_descriptions=color, num_color_targets=1
            ),
        )
        return self._pipeline(info, fragment)

    # -- frame -------------------------------------------------------------------------------

    def _on_resize(self, width: int, height: int) -> None:
        self.frame_uniforms[:16] = self.camera.view_proj(width / height).ravel()
        self.crt_uniforms[0:2] = (width, height)
        self._scene_target.texture = self.targets.color
        self._depth_target.texture = self.targets.depth
        self._scene_sampler.texture = self.targets.color

    def render(self, count: int, seconds: float) -> None:
        """Upload ``count`` instance rows, draw them with one instanced call, post-process."""
        ctx = self.ctx
        cmd = sdl3.SDL_AcquireGPUCommandBuffer(ctx.device)
        check(cmd, "SDL_AcquireGPUCommandBuffer")
        self.instances.upload(cmd, count)

        t0 = time.perf_counter()
        ok = sdl3.SDL_WaitAndAcquireGPUSwapchainTexture(
            cmd, ctx.window, self._swap_ref, *self._size_refs
        )
        self.acquire_wait = time.perf_counter() - t0
        check(ok, "SDL_WaitAndAcquireGPUSwapchainTexture")
        if not self._swap:  # minimized or occluded: nothing to draw into this frame
            sdl3.SDL_SubmitGPUCommandBuffer(cmd)
            return
        if self.targets.ensure(self._width.value, self._height.value):
            self._on_resize(self._width.value, self._height.value)

        # Pass 1: cubes into the HDR scene target.
        scene = sdl3.SDL_BeginGPURenderPass(cmd, self._scene_target_ref, 1, self._depth_target_ref)
        sdl3.SDL_BindGPUGraphicsPipeline(scene, self.cube_pipeline)
        sdl3.SDL_BindGPUVertexBuffers(scene, 0, self._vertex_bindings, 2)
        sdl3.SDL_BindGPUIndexBuffer(scene, self._index_binding, sdl3.SDL_GPU_INDEXELEMENTSIZE_16BIT)
        sdl3.SDL_PushGPUVertexUniformData(
            cmd, 0, self._frame_uniforms_ptr, self.frame_uniforms.nbytes
        )
        sdl3.SDL_DrawGPUIndexedPrimitives(scene, self.index_count, count, 0, 0, 0)
        sdl3.SDL_EndGPURenderPass(scene)

        # Pass 2: CRT post to the swapchain.
        self.crt_uniforms[2] = seconds
        self._post_pass(cmd, self._swap)

        if self._capture_path is not None:
            self._capture(cmd, self._capture_path)
            self._capture_path = None
        else:
            check(sdl3.SDL_SubmitGPUCommandBuffer(cmd), "SDL_SubmitGPUCommandBuffer")

    def _post_pass(self, cmd: ctypes._Pointer, target: ctypes._Pointer) -> None:
        self._post_target.texture = target
        post = sdl3.SDL_BeginGPURenderPass(cmd, self._post_target_ref, 1, None)
        sdl3.SDL_BindGPUGraphicsPipeline(post, self.crt_pipeline)
        sdl3.SDL_BindGPUFragmentSamplers(post, 0, self._scene_sampler_ref, 1)
        sdl3.SDL_PushGPUFragmentUniformData(
            cmd, 0, self._crt_uniforms_ptr, self.crt_uniforms.nbytes
        )
        sdl3.SDL_DrawGPUPrimitives(post, 3, 1, 0, 0)
        sdl3.SDL_EndGPURenderPass(post)

    # -- dev: frame capture ------------------------------------------------------------------

    def capture_next_frame(self, path: Path) -> None:
        """Save the next presented frame (after post) as a PNG. Dev aid, not a hot path."""
        self._capture_path = path

    def _capture(self, cmd: ctypes._Pointer, path: Path) -> None:
        from bullethell.tools.png import write_png

        dev, fmt = self.ctx.device, self.ctx.swapchain_format
        w, h = self.targets.width, self.targets.height
        texture = sdl3.SDL_CreateGPUTexture(
            dev,
            sdl3.SDL_GPUTextureCreateInfo(
                type=sdl3.SDL_GPU_TEXTURETYPE_2D,
                format=fmt,
                usage=sdl3.SDL_GPU_TEXTUREUSAGE_COLOR_TARGET,
                width=w,
                height=h,
                layer_count_or_depth=1,
                num_levels=1,
            ),
        )
        check(texture, "SDL_CreateGPUTexture(capture)")
        download = sdl3.SDL_CreateGPUTransferBuffer(
            dev,
            sdl3.SDL_GPUTransferBufferCreateInfo(
                usage=sdl3.SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD, size=w * h * 4
            ),
        )
        check(download, "SDL_CreateGPUTransferBuffer(capture)")
        self._post_pass(cmd, texture)  # same post pass, into a texture we can read back
        copy = sdl3.SDL_BeginGPUCopyPass(cmd)
        sdl3.SDL_DownloadFromGPUTexture(
            copy,
            sdl3.SDL_GPUTextureRegion(texture=texture, w=w, h=h, d=1),
            sdl3.SDL_GPUTextureTransferInfo(transfer_buffer=download),
        )
        sdl3.SDL_EndGPUCopyPass(copy)
        fence = sdl3.SDL_SubmitGPUCommandBufferAndAcquireFence(cmd)
        check(fence, "SDL_SubmitGPUCommandBufferAndAcquireFence")
        fences = (ctypes.POINTER(sdl3.SDL_GPUFence) * 1)(fence)
        check(sdl3.SDL_WaitForGPUFences(dev, True, fences, 1), "SDL_WaitForGPUFences")
        sdl3.SDL_ReleaseGPUFence(dev, fence)

        ptr = sdl3.SDL_MapGPUTransferBuffer(dev, download, False)
        pixels = np.ctypeslib.as_array(
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint8)), shape=(h, w, 4)
        ).copy()
        sdl3.SDL_UnmapGPUTransferBuffer(dev, download)
        sdl3.SDL_ReleaseGPUTransferBuffer(dev, download)
        sdl3.SDL_ReleaseGPUTexture(dev, texture)

        bgra = fmt in (
            sdl3.SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM,
            sdl3.SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB,
        )
        rgb = pixels[:, :, 2::-1] if bgra else pixels[:, :, :3]
        write_png(path, np.ascontiguousarray(rgb))
        print(f"captured {w}x{h} frame to {path}")

    def close(self) -> None:
        dev = self.ctx.device
        sdl3.SDL_WaitForGPUIdle(dev)
        self.targets.release()
        self.instances.release()
        sdl3.SDL_ReleaseGPUBuffer(dev, self.vertex_buffer)
        sdl3.SDL_ReleaseGPUBuffer(dev, self.index_buffer)
        sdl3.SDL_ReleaseGPUSampler(dev, self.sampler)
        sdl3.SDL_ReleaseGPUGraphicsPipeline(dev, self.cube_pipeline)
        sdl3.SDL_ReleaseGPUGraphicsPipeline(dev, self.crt_pipeline)
