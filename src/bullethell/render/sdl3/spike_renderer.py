"""M0 spike renderer: one instanced draw of N cubes.

All SDL GPU calls of the frame live here; the spike loop only hands over an instance array.
M1 turns this into the ``Renderer`` ABC + ``SDL3GPURenderer``.
"""

from __future__ import annotations

import ctypes
import time

import numpy as np

from bullethell.render.camera import Camera
from bullethell.render.mesh import unit_cube
from bullethell.render.sdl3.buffers import InstanceBuffer, upload_static
from bullethell.render.sdl3.context import GpuContext, check, null_texture
from bullethell.render.sdl3.sdl import sdl3
from bullethell.render.sdl3.shaders import load_shader
from bullethell.render.sdl3.targets import RenderTargets

CLEAR_COLOR = (0.010, 0.012, 0.030, 1.0)
INSTANCE_FLOATS = 8  # [x, y, z, scale, r, g, b, spin]; mirrors cube.vert.hlsl slot 1


class SpikeRenderer:
    def __init__(self, ctx: GpuContext, instances: np.ndarray, camera: Camera) -> None:
        if instances.shape[1] != INSTANCE_FLOATS:
            raise ValueError(f"instance rows must have {INSTANCE_FLOATS} floats")
        self.ctx = ctx
        self.camera = camera

        vertices, indices = unit_cube()
        self.index_count = len(indices)
        self.vertex_buffer = upload_static(ctx, sdl3.SDL_GPU_BUFFERUSAGE_VERTEX, vertices)
        self.index_buffer = upload_static(ctx, sdl3.SDL_GPU_BUFFERUSAGE_INDEX, indices)
        self.instances = InstanceBuffer(ctx, instances)
        self.targets = RenderTargets(ctx)
        self.cube_pipeline = self._create_cube_pipeline(ctx.swapchain_format)

        # cube.vert cbuffer Frame: row_major float4x4 view_proj; float4 light (xyz dir, w ambient)
        self.frame_uniforms = np.zeros(20, dtype=np.float32)
        light = np.array([0.35, -0.55, 0.75], dtype=np.float32)
        self.frame_uniforms[16:19] = light / np.linalg.norm(light)
        self.frame_uniforms[19] = 0.22

        # Per-frame structs are built once; only texture pointers change (hot-path rule 7).
        self._swap = null_texture()
        self._swap_ref = ctypes.byref(self._swap)
        self._width, self._height = ctypes.c_uint32(), ctypes.c_uint32()
        self._size_refs = (ctypes.byref(self._width), ctypes.byref(self._height))
        self._scene_target = sdl3.SDL_GPUColorTargetInfo(
            clear_color=sdl3.SDL_FColor(*CLEAR_COLOR),
            load_op=sdl3.SDL_GPU_LOADOP_CLEAR,
            store_op=sdl3.SDL_GPU_STOREOP_STORE,
        )
        self._depth_target = sdl3.SDL_GPUDepthStencilTargetInfo(
            clear_depth=1.0,
            load_op=sdl3.SDL_GPU_LOADOP_CLEAR,
            store_op=sdl3.SDL_GPU_STOREOP_DONT_CARE,
            stencil_load_op=sdl3.SDL_GPU_LOADOP_DONT_CARE,
            stencil_store_op=sdl3.SDL_GPU_STOREOP_DONT_CARE,
            cycle=True,
        )
        self._vertex_bindings = (sdl3.SDL_GPUBufferBinding * 2)(
            sdl3.SDL_GPUBufferBinding(self.vertex_buffer, 0),
            sdl3.SDL_GPUBufferBinding(self.instances.buffer, 0),
        )
        self._index_binding = sdl3.SDL_GPUBufferBinding(self.index_buffer, 0)
        self.acquire_wait = 0.0  # seconds blocked in swapchain acquisition (vsync) last frame

    def _create_cube_pipeline(self, color_format: int) -> ctypes._Pointer:
        vs, fs = load_shader(self.ctx, "cube.vert"), load_shader(self.ctx, "cube.frag")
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
            sdl3.SDL_GPUColorTargetDescription(format=color_format)
        )
        info = sdl3.SDL_GPUGraphicsPipelineCreateInfo(
            vertex_shader=vs,
            fragment_shader=fs,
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
        pipeline = sdl3.SDL_CreateGPUGraphicsPipeline(self.ctx.device, info)
        sdl3.SDL_ReleaseGPUShader(self.ctx.device, vs)
        sdl3.SDL_ReleaseGPUShader(self.ctx.device, fs)
        check(pipeline, "SDL_CreateGPUGraphicsPipeline(cube)")
        return pipeline

    def _on_resize(self, width: int, height: int) -> None:
        self.frame_uniforms[:16] = self.camera.view_proj(width / height).ravel()
        self._depth_target.texture = self.targets.depth

    def render(self, count: int) -> None:
        """Upload ``count`` instance rows and draw them all with one instanced call."""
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

        self._scene_target.texture = self._swap
        render_pass = sdl3.SDL_BeginGPURenderPass(
            cmd, ctypes.byref(self._scene_target), 1, ctypes.byref(self._depth_target)
        )
        sdl3.SDL_BindGPUGraphicsPipeline(render_pass, self.cube_pipeline)
        sdl3.SDL_BindGPUVertexBuffers(render_pass, 0, self._vertex_bindings, 2)
        sdl3.SDL_BindGPUIndexBuffer(
            render_pass, self._index_binding, sdl3.SDL_GPU_INDEXELEMENTSIZE_16BIT
        )
        sdl3.SDL_PushGPUVertexUniformData(
            cmd, 0, self.frame_uniforms.ctypes.data, self.frame_uniforms.nbytes
        )
        sdl3.SDL_DrawGPUIndexedPrimitives(render_pass, self.index_count, count, 0, 0, 0)
        sdl3.SDL_EndGPURenderPass(render_pass)
        check(sdl3.SDL_SubmitGPUCommandBuffer(cmd), "SDL_SubmitGPUCommandBuffer")

    def close(self) -> None:
        dev = self.ctx.device
        sdl3.SDL_WaitForGPUIdle(dev)
        self.targets.release()
        self.instances.release()
        sdl3.SDL_ReleaseGPUBuffer(dev, self.vertex_buffer)
        sdl3.SDL_ReleaseGPUBuffer(dev, self.index_buffer)
        sdl3.SDL_ReleaseGPUGraphicsPipeline(dev, self.cube_pipeline)
