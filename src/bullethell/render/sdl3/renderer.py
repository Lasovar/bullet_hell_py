"""SDL GPU implementation of ``Renderer`` (Metal on macOS, Vulkan elsewhere).

Draw calls during the frame only queue work; ``end_frame`` encodes everything into one command
buffer: one copy pass (every instance stream drawn + UI text), the scene pass into the HDR target
(procedural sky, then the lit meshes), game UI text into the scene, the post chain (ping-pong,
last effect to the screen), then the dev overlay text on top.
"""

from __future__ import annotations

import ctypes
import math
import time
from pathlib import Path

import numpy as np

from bullethell.render.camera import Camera
from bullethell.render.instance import INSTANCE_FLOATS
from bullethell.render.mesh import VERTEX_FLOATS
from bullethell.render.particles import PARTICLE_FLOATS
from bullethell.render.post.effect import SOURCE, PostChain
from bullethell.render.renderer import (
    BackgroundParams,
    InstanceStream,
    Lighting,
    MeshHandle,
    Renderer,
    RenderStats,
    Sky,
)
from bullethell.render.sdl3.buffers import InstanceBuffer, upload_static, upload_texture_r8
from bullethell.render.sdl3.context import GpuContext, check, null_texture
from bullethell.render.sdl3.pipelines import PipelineLibrary
from bullethell.render.sdl3.sdl import sdl3
from bullethell.render.sdl3.targets import SCENE_FORMAT, RenderTargets
from bullethell.render.text import TEXT_FLOATS, UI_LINES, TextBatch, load_font_atlas
from bullethell.render.uniforms import uniform_block

_F2 = sdl3.SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2
_F3 = sdl3.SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3
MAX_POST_INPUTS = 4  # textures one post pass may sample
HUD_GAIN = 1.35  # game UI text is lifted a little so the tonemap shoulder leaves it at full colour
NEBULA_DIVISOR = 4  # the sky's nebula renders at 1/4 of the scene size per axis
OUTLINE_TINT = 0.012  # outlines are near black, with a trace of the outlined thing's colour
_F4 = sdl3.SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4


def _color_targets(fmt: int, blend: sdl3.SDL_GPUColorTargetBlendState | None = None):
    desc = sdl3.SDL_GPUColorTargetDescription(format=fmt)
    if blend is not None:
        desc.blend_state = blend
    return (sdl3.SDL_GPUColorTargetDescription * 1)(desc)


class SDL3GPURenderer(Renderer):
    def __init__(self, ctx: GpuContext, *, render_scale: float = 1.0) -> None:
        self.ctx = ctx
        self.stats = RenderStats()
        self.render_scale = min(max(render_scale, 0.25), 1.0)

        self.targets = RenderTargets(ctx)
        self.pipelines = PipelineLibrary(ctx)
        self.linear_sampler = self._sampler(sdl3.SDL_GPU_FILTER_LINEAR)
        self.nearest_sampler = self._sampler(sdl3.SDL_GPU_FILTER_NEAREST)
        self.font_texture = upload_texture_r8(ctx, load_font_atlas())
        self._text = TextBatch()  # overlay: after the post chain (dev tools)
        self._text_buffer = InstanceBuffer(ctx, self._text.array)
        self._hud_text = TextBatch(4096)  # game UI: drawn into the scene, then post-processed
        self._hud_text_buffer = InstanceBuffer(ctx, self._hud_text.array)

        self._meshes: list[list] = []  # [vertex buffer, index buffer, index count]
        self._streams: list[InstanceBuffer | None] = []
        #: (mesh, stream, first, count, clip) per queued draw
        self._draws: list[tuple[MeshHandle, InstanceStream, int, int, bool]] = []
        #: (mesh, stream, count, time) per queued particle draw
        self._particle_draws: list[tuple[MeshHandle, InstanceStream, int, float]] = []
        self._outline_draws: list[tuple[MeshHandle, InstanceStream, int, int, float]] = []
        # outline.vert cbuffer Outline: width (world units), share of the tint in the rim
        self._outline = np.array([0.0, OUTLINE_TINT, 0.0, 0.0], dtype=np.float32)
        self._particle_clock = np.zeros(4, dtype=np.float32)  # particle.vert cbuffer Particles
        self._chain: PostChain | None = None
        self._camera: Camera | None = None
        self._camera_key: tuple | None = None
        self._clear = Sky().space
        self._background = False  # draw_background called this frame
        self._start = time.perf_counter()
        self._capture_path: Path | None = None
        self.acquire_wait = 0.0  # seconds blocked acquiring the swapchain last frame
        self.output_size = (0, 0)

        self._frame_uniforms = uniform_block(("view_proj", 16))  # lit.vert cbuffer Frame
        self._lighting = uniform_block(  # lit.frag cbuffer Lighting
            ("sun_dir", 4),
            ("sun_color", 4),
            ("sky", 4),
            ("ground", 4),
            ("eye", 4),
            ("rim_color", 4),
            ("lights", 32),
            ("counts", 4),
        )
        self.set_lighting(Lighting())
        self._sky = uniform_block(  # background.frag cbuffer Background
            ("inv_view_proj", 16),
            ("eye", 4),
            ("motion", 4),
            ("space", 4),
            ("nebula_a", 4),
            ("nebula_b", 4),
            ("nebula_c", 4),
            ("galaxy", 4),
            ("stars", 4),
        )
        # lit.frag cbuffer Clip: world-space rect; min > max means "no clipping".
        self._clip_off = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
        self._clip_rect = self._clip_off.copy()
        self._screen_uniforms = np.zeros(4, dtype=np.float32)  # text.vert cbuffer Screen

        self.pipelines.add("lit_instanced", "lit.vert", "lit.frag", self._describe_lit)
        self.pipelines.add(
            "particles",
            "particle.vert",
            "lit.frag",
            lambda vs, fs: self._describe_lit(vs, fs, instance_floats=PARTICLE_FLOATS),
        )
        self.pipelines.add(
            "outline",
            "outline.vert",
            "outline.frag",
            lambda vs, fs: self._describe_lit(vs, fs, cull=sdl3.SDL_GPU_CULLMODE_FRONT),
        )
        self.pipelines.add(
            "background", "fullscreen.vert", "background.frag", self._describe_background
        )
        self.pipelines.add(
            "text",
            "text.vert",
            "text.frag",
            lambda vs, fs: self._describe_text(vs, fs, self.ctx.swapchain_format),
        )
        self.pipelines.add(
            "text_scene",
            "text.vert",
            "text.frag",
            lambda vs, fs: self._describe_text(vs, fs, SCENE_FORMAT),
        )

        # Per-frame structs: built once, only pointers/fields change (hot-path rule 7).
        self._swap = null_texture()
        self._swap_ref = ctypes.byref(self._swap)
        self._sw, self._sh = ctypes.c_uint32(), ctypes.c_uint32()
        self._size_refs = (ctypes.byref(self._sw), ctypes.byref(self._sh))
        self._scene_target = sdl3.SDL_GPUColorTargetInfo(
            load_op=sdl3.SDL_GPU_LOADOP_CLEAR, store_op=sdl3.SDL_GPU_STOREOP_STORE, cycle=True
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
            load_op=sdl3.SDL_GPU_LOADOP_DONT_CARE, store_op=sdl3.SDL_GPU_STOREOP_STORE
        )
        self._ui_target = sdl3.SDL_GPUColorTargetInfo(
            load_op=sdl3.SDL_GPU_LOADOP_LOAD, store_op=sdl3.SDL_GPU_STOREOP_STORE
        )
        self._hud_target = sdl3.SDL_GPUColorTargetInfo(  # the scene image, kept (no cycling)
            load_op=sdl3.SDL_GPU_LOADOP_LOAD, store_op=sdl3.SDL_GPU_STOREOP_STORE
        )
        self._nebula_target = sdl3.SDL_GPUColorTargetInfo(
            load_op=sdl3.SDL_GPU_LOADOP_DONT_CARE, store_op=sdl3.SDL_GPU_STOREOP_STORE, cycle=True
        )
        self._nebula_sampler = sdl3.SDL_GPUTextureSamplerBinding(sampler=self.linear_sampler)
        self._post_samplers = (sdl3.SDL_GPUTextureSamplerBinding * MAX_POST_INPUTS)(
            *(
                sdl3.SDL_GPUTextureSamplerBinding(sampler=self.linear_sampler)
                for _ in range(MAX_POST_INPUTS)
            )
        )
        self._font_sampler = sdl3.SDL_GPUTextureSamplerBinding(
            texture=self.font_texture, sampler=self.nearest_sampler
        )
        self._mesh_bindings = (sdl3.SDL_GPUBufferBinding * 2)()
        self._index_binding = sdl3.SDL_GPUBufferBinding()
        self._text_binding = sdl3.SDL_GPUBufferBinding(self._text_buffer.buffer, 0)
        self._hud_text_binding = sdl3.SDL_GPUBufferBinding(self._hud_text_buffer.buffer, 0)
        self._blit = sdl3.SDL_GPUBlitInfo(
            load_op=sdl3.SDL_GPU_LOADOP_DONT_CARE, filter=sdl3.SDL_GPU_FILTER_LINEAR
        )
        self._refs = {
            name: ctypes.byref(getattr(self, name))
            for name in (
                "_scene_target",
                "_depth_target",
                "_post_target",
                "_ui_target",
                "_hud_target",
                "_nebula_target",
                "_nebula_sampler",
                "_font_sampler",
                "_index_binding",
                "_text_binding",
                "_hud_text_binding",
                "_blit",
            )
        }
        self._frame_uniforms_ptr = self._frame_uniforms.ctypes.data
        self._lighting_ptr = self._lighting.ctypes.data
        self._sky_ptr = self._sky.ctypes.data
        self._clip_ptrs = (self._clip_off.ctypes.data, self._clip_rect.ctypes.data)
        self._screen_uniforms_ptr = self._screen_uniforms.ctypes.data
        self._particle_clock_ptr = self._particle_clock.ctypes.data
        self._outline_ptr = self._outline.ctypes.data

    # -- setup helpers ---------------------------------------------------------------------

    def _sampler(self, filt: int) -> ctypes._Pointer:
        clamp = sdl3.SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
        sampler = sdl3.SDL_CreateGPUSampler(
            self.ctx.device,
            sdl3.SDL_GPUSamplerCreateInfo(
                min_filter=filt,
                mag_filter=filt,
                mipmap_mode=sdl3.SDL_GPU_SAMPLERMIPMAPMODE_NEAREST,
                address_mode_u=clamp,
                address_mode_v=clamp,
                address_mode_w=clamp,
            ),
        )
        check(sampler, "SDL_CreateGPUSampler")
        return sampler

    def _describe_lit(
        self, vs, fs, *, instance_floats: int = INSTANCE_FLOATS, cull: int | None = None
    ) -> sdl3.SDL_GPUGraphicsPipelineCreateInfo:
        """Instanced voxel meshes: the lit pipeline, the outline pipeline (front faces culled:
        only the inside of the pushed-out hull shows) and, with particle records as instances,
        the particle pipeline."""
        buffers = (sdl3.SDL_GPUVertexBufferDescription * 2)(
            sdl3.SDL_GPUVertexBufferDescription(
                slot=0, pitch=VERTEX_FLOATS * 4, input_rate=sdl3.SDL_GPU_VERTEXINPUTRATE_VERTEX
            ),
            sdl3.SDL_GPUVertexBufferDescription(
                slot=1, pitch=instance_floats * 4, input_rate=sdl3.SDL_GPU_VERTEXINPUTRATE_INSTANCE
            ),
        )
        # Vertex: pos, normal, (colour, ao), (emission, unused). Instance: float4 rows.
        layout = ((0, _F3, 0), (0, _F3, 12), (0, _F4, 24), (0, _F2, 40))
        layout += tuple((1, _F4, 16 * row) for row in range(instance_floats // 4))
        attributes = (sdl3.SDL_GPUVertexAttribute * len(layout))(
            *(
                sdl3.SDL_GPUVertexAttribute(location=i, buffer_slot=slot, format=fmt, offset=off)
                for i, (slot, fmt, off) in enumerate(layout)
            )
        )
        return sdl3.SDL_GPUGraphicsPipelineCreateInfo(
            vertex_shader=vs,
            fragment_shader=fs,
            vertex_input_state=sdl3.SDL_GPUVertexInputState(buffers, 2, attributes, len(layout)),
            primitive_type=sdl3.SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
            rasterizer_state=sdl3.SDL_GPURasterizerState(
                fill_mode=sdl3.SDL_GPU_FILLMODE_FILL,
                cull_mode=sdl3.SDL_GPU_CULLMODE_BACK if cull is None else cull,
                front_face=sdl3.SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE,
            ),
            depth_stencil_state=sdl3.SDL_GPUDepthStencilState(
                compare_op=sdl3.SDL_GPU_COMPAREOP_LESS,
                enable_depth_test=True,
                enable_depth_write=True,
            ),
            target_info=sdl3.SDL_GPUGraphicsPipelineTargetInfo(
                color_target_descriptions=_color_targets(SCENE_FORMAT),
                num_color_targets=1,
                depth_stencil_format=self.targets.depth_format,
                has_depth_stencil_target=True,
            ),
        )

    def _describe_background(self, vs, fs) -> sdl3.SDL_GPUGraphicsPipelineCreateInfo:
        # Full-screen triangle in the scene pass: behind everything, no depth test or write.
        return sdl3.SDL_GPUGraphicsPipelineCreateInfo(
            vertex_shader=vs,
            fragment_shader=fs,
            primitive_type=sdl3.SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
            rasterizer_state=sdl3.SDL_GPURasterizerState(cull_mode=sdl3.SDL_GPU_CULLMODE_NONE),
            depth_stencil_state=sdl3.SDL_GPUDepthStencilState(
                enable_depth_test=False, enable_depth_write=False
            ),
            target_info=sdl3.SDL_GPUGraphicsPipelineTargetInfo(
                color_target_descriptions=_color_targets(SCENE_FORMAT),
                num_color_targets=1,
                depth_stencil_format=self.targets.depth_format,
                has_depth_stencil_target=True,
            ),
        )

    def _describe_text(self, vs, fs, fmt: int) -> sdl3.SDL_GPUGraphicsPipelineCreateInfo:
        buffers = (sdl3.SDL_GPUVertexBufferDescription * 1)(
            sdl3.SDL_GPUVertexBufferDescription(
                slot=0, pitch=TEXT_FLOATS * 4, input_rate=sdl3.SDL_GPU_VERTEXINPUTRATE_INSTANCE
            )
        )
        attributes = (sdl3.SDL_GPUVertexAttribute * 2)(
            sdl3.SDL_GPUVertexAttribute(location=0, buffer_slot=0, format=_F4, offset=0),
            sdl3.SDL_GPUVertexAttribute(location=1, buffer_slot=0, format=_F4, offset=16),
        )
        premultiplied = sdl3.SDL_GPUColorTargetBlendState(
            src_color_blendfactor=sdl3.SDL_GPU_BLENDFACTOR_ONE,
            dst_color_blendfactor=sdl3.SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA,
            color_blend_op=sdl3.SDL_GPU_BLENDOP_ADD,
            src_alpha_blendfactor=sdl3.SDL_GPU_BLENDFACTOR_ONE,
            dst_alpha_blendfactor=sdl3.SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA,
            alpha_blend_op=sdl3.SDL_GPU_BLENDOP_ADD,
            enable_blend=True,
        )
        return sdl3.SDL_GPUGraphicsPipelineCreateInfo(
            vertex_shader=vs,
            fragment_shader=fs,
            vertex_input_state=sdl3.SDL_GPUVertexInputState(buffers, 1, attributes, 2),
            primitive_type=sdl3.SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
            rasterizer_state=sdl3.SDL_GPURasterizerState(cull_mode=sdl3.SDL_GPU_CULLMODE_NONE),
            target_info=sdl3.SDL_GPUGraphicsPipelineTargetInfo(
                color_target_descriptions=_color_targets(fmt, premultiplied),
                num_color_targets=1,
            ),
        )

    def _post_pipeline(self, shader: str, fmt: int) -> ctypes._Pointer:
        name = f"post:{shader}:{fmt}"
        pipeline = self.pipelines.get(name)
        if pipeline is None:

            def describe(vs, fs) -> sdl3.SDL_GPUGraphicsPipelineCreateInfo:
                return sdl3.SDL_GPUGraphicsPipelineCreateInfo(
                    vertex_shader=vs,
                    fragment_shader=fs,
                    primitive_type=sdl3.SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
                    rasterizer_state=sdl3.SDL_GPURasterizerState(
                        cull_mode=sdl3.SDL_GPU_CULLMODE_NONE
                    ),
                    target_info=sdl3.SDL_GPUGraphicsPipelineTargetInfo(
                        color_target_descriptions=_color_targets(fmt), num_color_targets=1
                    ),
                )

            pipeline = self.pipelines.add(name, "fullscreen.vert", shader, describe)
        return pipeline

    # -- resources -------------------------------------------------------------------------

    def _upload_mesh(self, vertices: np.ndarray, indices: np.ndarray) -> list:
        if vertices.ndim != 2 or vertices.shape[1] != VERTEX_FLOATS or len(indices) == 0:
            raise ValueError(f"meshes are (V, {VERTEX_FLOATS}) vertices + non-empty indices")
        usage = sdl3.SDL_GPU_BUFFERUSAGE_VERTEX
        vb = upload_static(self.ctx, usage, vertices.astype(np.float32))
        ib = upload_static(self.ctx, sdl3.SDL_GPU_BUFFERUSAGE_INDEX, indices.astype(np.uint16))
        return [vb, ib, len(indices)]

    def create_mesh(self, vertices: np.ndarray, indices: np.ndarray) -> MeshHandle:
        self._meshes.append(self._upload_mesh(vertices, indices))
        return MeshHandle(len(self._meshes) - 1)

    def update_mesh(self, mesh: MeshHandle, vertices: np.ndarray, indices: np.ndarray) -> None:
        new = self._upload_mesh(vertices, indices)
        old = self._meshes[mesh.id]
        sdl3.SDL_ReleaseGPUBuffer(self.ctx.device, old[0])  # freed once frames in flight end
        sdl3.SDL_ReleaseGPUBuffer(self.ctx.device, old[1])
        self._meshes[mesh.id] = new

    def create_instance_stream(self, array: np.ndarray) -> InstanceStream:
        if array.ndim != 2 or array.shape[1] != INSTANCE_FLOATS:
            raise ValueError(f"instance streams are (N, {INSTANCE_FLOATS}) float32 arrays")
        self._streams.append(InstanceBuffer(self.ctx, array))
        return InstanceStream(len(self._streams) - 1, array.shape[0])

    def create_particle_stream(self, array: np.ndarray) -> InstanceStream:
        if array.ndim != 2 or array.shape[1] != PARTICLE_FLOATS:
            raise ValueError(f"particle streams are (N, {PARTICLE_FLOATS}) float32 arrays")
        self._streams.append(InstanceBuffer(self.ctx, array))
        return InstanceStream(len(self._streams) - 1, array.shape[0])

    def release_instance_stream(self, stream: InstanceStream) -> None:
        # SDL defers the actual release until frames in flight are done with the buffers.
        buffer = self._streams[stream.id]
        if buffer is not None:
            buffer.release()
            self._streams[stream.id] = None

    # -- frame -----------------------------------------------------------------------------

    def begin_frame(self) -> bool:
        self._draws.clear()
        self._particle_draws.clear()
        self._outline_draws.clear()
        self._clip_rect[:] = self._clip_off
        self._text.clear()
        self._hud_text.clear()
        self._chain = None
        self._background = False
        return not (sdl3.SDL_GetWindowFlags(self.ctx.window) & sdl3.SDL_WINDOW_MINIMIZED)

    def set_camera(self, camera: Camera) -> None:
        self._camera = camera

    def draw_background(self, params: BackgroundParams) -> None:
        sky, block = params.sky, self._sky
        self._clear = sky.space
        self._background = True
        block["eye"][3] = params.time
        block["motion"][:3] = params.scroll, params.trail, params.warp
        block["space"] = (*sky.space, sky.star_brightness)
        (a, b, c) = sky.nebula
        block["nebula_a"] = (*a, sky.nebula_strength)
        block["nebula_b"] = (*b, sky.nebula_scale)
        block["nebula_c"] = (*c, sky.seed)
        block["galaxy"] = (*sky.galaxy_tint, sky.galaxy_chance)
        block["stars"] = (*sky.star_tint, sky.star_tint_amount)

    def set_lighting(self, lighting: Lighting) -> None:
        block = self._lighting
        sun = np.asarray(lighting.sun_direction, dtype=np.float32)
        block["sun_dir"][:3] = sun / max(float(np.linalg.norm(sun)), 1e-6)
        block["sun_color"][:3] = lighting.sun_color
        block["sky"][:3] = lighting.sky
        block["ground"][:3] = lighting.ground
        block["eye"][3] = lighting.rim_strength
        block["rim_color"][:3] = lighting.rim_color
        count = min(lighting.point_count, len(lighting.point_lights))
        block["lights"].reshape(-1, 8)[:count] = lighting.point_lights[:count]
        block["counts"][0] = count

    def set_clip_rect(self, rect: tuple[float, float, float, float] | None) -> None:
        self._clip_rect[:] = self._clip_off if rect is None else rect

    def draw_instances(
        self,
        mesh: MeshHandle,
        stream: InstanceStream,
        count: int,
        *,
        first: int = 0,
        clip: bool = True,
        outline: float = 0.0,
    ) -> None:
        count = min(count, stream.capacity - first)
        if count > 0:
            self._draws.append((mesh, stream, first, count, clip))
            if outline > 0.0:
                self._outline_draws.append((mesh, stream, first, count, outline))

    def draw_particles(
        self, mesh: MeshHandle, stream: InstanceStream, count: int, time: float
    ) -> None:
        count = min(count, stream.capacity)
        if count > 0:
            self._particle_draws.append((mesh, stream, count, time))

    def post_process(self, chain: PostChain) -> None:
        self._chain = chain

    def draw_text(
        self,
        text: str,
        x: float,
        y: float,
        *,
        size: float = 16.0,
        color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        overlay: bool = False,
    ) -> None:
        if overlay:
            self._text.add_shadowed(text, x, y, size, color)
        else:  # into the linear HDR scene: decode the display colour, lift it over the shoulder
            r, g, b, a = color
            linear = (r**2.2 * HUD_GAIN, g**2.2 * HUD_GAIN, b**2.2 * HUD_GAIN, a)
            self._hud_text.add_shadowed(text, x, y, size, linear)

    def _update_camera(self, aspect: float) -> None:
        cam = self._camera
        if cam is None:
            return
        key = (cam.distance, cam.tilt_deg, cam.fov_deg, *cam.target.tolist(), aspect)
        if key != self._camera_key:
            view_proj = cam.view_proj(aspect)
            self._frame_uniforms["view_proj"][:] = view_proj.reshape(4, 4)
            self._lighting["eye"][:3] = cam.eye
            sky = self._sky
            sky["inv_view_proj"][:] = np.linalg.inv(view_proj.astype(np.float64))
            sky["eye"][:3] = cam.eye
            sky["motion"][3] = 2.0 * math.tan(math.radians(cam.fov_deg) / 2.0) / UI_LINES
            self._camera_key = key

    def end_frame(self) -> None:
        dev, stats = self.ctx.device, self.stats
        stats.reset()  # counts this frame; readers during the next frame see a full frame
        cmd = sdl3.SDL_AcquireGPUCommandBuffer(dev)
        check(cmd, "SDL_AcquireGPUCommandBuffer")

        # 1. Uploads: each drawn stream once (up to its last drawn row), plus UI text, in one
        # copy pass.
        upload_counts: dict[int, int] = {}
        for _, stream, first, count, _ in self._draws:
            upload_counts[stream.id] = max(upload_counts.get(stream.id, 0), first + count)
        for _, stream, count, _ in self._particle_draws:
            upload_counts[stream.id] = max(upload_counts.get(stream.id, 0), count)
        staged = [(self._streams[sid], n) for sid, n in upload_counts.items()]
        if self._text.count:
            staged.append((self._text_buffer, self._text.count))
        if self._hud_text.count:
            staged.append((self._hud_text_buffer, self._hud_text.count))
        if staged:
            for buffer, n in staged:
                stats.uploaded_bytes += buffer.stage(n)
            copy = sdl3.SDL_BeginGPUCopyPass(cmd)
            for buffer, _ in staged:
                buffer.record(copy)
            sdl3.SDL_EndGPUCopyPass(copy)

        # 2. Swapchain (blocks for vsync / frames in flight).
        t0 = time.perf_counter()
        ok = sdl3.SDL_WaitAndAcquireGPUSwapchainTexture(
            cmd, self.ctx.window, self._swap_ref, *self._size_refs
        )
        self.acquire_wait = time.perf_counter() - t0
        check(ok, "SDL_WaitAndAcquireGPUSwapchainTexture")
        if not self._swap:
            sdl3.SDL_SubmitGPUCommandBuffer(cmd)
            return
        out_w, out_h = self._sw.value, self._sh.value
        self.output_size = (out_w, out_h)
        scene_w = max(1, round(out_w * self.render_scale))
        scene_h = max(1, round(out_h * self.render_scale))
        if self.targets.ensure(scene_w, scene_h):
            self._scene_target.texture = self.targets.color
            self._depth_target.texture = self.targets.depth
        self._update_camera(out_w / out_h)

        capture = self._begin_capture(out_w, out_h) if self._capture_path else None
        final = capture if capture is not None else self._swap

        # 3a. Sky pass 1: the nebula at low resolution (sampled by the sky in the scene pass).
        sky = self._background and self._camera is not None
        if sky:
            self._draw_nebula(cmd, scene_w, scene_h)

        # 3. Scene pass: the sky (or a plain clear), then one instanced draw per (mesh, stream).
        clear = self._scene_target.clear_color
        clear.r, clear.g, clear.b, clear.a = (*self._clear, 1.0)
        scene = sdl3.SDL_BeginGPURenderPass(
            cmd, self._refs["_scene_target"], 1, self._refs["_depth_target"]
        )
        stats.render_passes += 1
        if sky:
            sdl3.SDL_BindGPUGraphicsPipeline(scene, self.pipelines.get("background"))
            sdl3.SDL_BindGPUFragmentSamplers(scene, 0, self._refs["_nebula_sampler"], 1)
            sdl3.SDL_PushGPUFragmentUniformData(cmd, 0, self._sky_ptr, self._sky.nbytes)
            sdl3.SDL_DrawGPUPrimitives(scene, 3, 1, 0, 0)
            stats.draw_calls += 1
        if self._outline_draws:
            self._draw_outline_queue(cmd, scene)
        if self._draws:
            sdl3.SDL_BindGPUGraphicsPipeline(scene, self.pipelines.get("lit_instanced"))
            sdl3.SDL_PushGPUVertexUniformData(
                cmd, 0, self._frame_uniforms_ptr, self._frame_uniforms.nbytes
            )
            sdl3.SDL_PushGPUFragmentUniformData(cmd, 0, self._lighting_ptr, self._lighting.nbytes)
            clip_state = None
            for mesh, stream, first, count, clip in self._draws:
                if clip != clip_state:  # the clip block changes rarely: push it only then
                    sdl3.SDL_PushGPUFragmentUniformData(cmd, 1, self._clip_ptrs[clip], 16)
                    clip_state = clip
                index_count = self._bind_instances(scene, mesh, stream, first)
                sdl3.SDL_DrawGPUIndexedPrimitives(scene, index_count, count, 0, 0, 0)
                stats.draw_calls += 1
                stats.instances += count
        if self._particle_draws:
            self._draw_particle_queue(cmd, scene)
        sdl3.SDL_EndGPURenderPass(scene)

        # 4. Post chain; the last pass of the last effect writes `final`. Game UI text goes
        # into the image entering the first `ui_layer` effect (so the tonemap and CRT treat it
        # like the rest of the screen, but motion blurs do not smear it), else into the scene.
        effects = self._chain.active() if self._chain else []
        ui_at = next((i for i, e in enumerate(effects) if e.ui_layer), -1)
        if ui_at < 0:
            self._draw_hud_text(cmd, self.targets.color, out_w, out_h)
        self._post_chain(cmd, final, (scene_w, scene_h), (out_w, out_h), effects, ui_at)

        # 5. UI text on top of the final image.
        if self._text.count:
            self._screen_uniforms[0], self._screen_uniforms[1] = out_w, out_h
            self._ui_target.texture = final
            ui = sdl3.SDL_BeginGPURenderPass(cmd, self._refs["_ui_target"], 1, None)
            sdl3.SDL_BindGPUGraphicsPipeline(ui, self.pipelines.get("text"))
            sdl3.SDL_BindGPUVertexBuffers(ui, 0, self._refs["_text_binding"], 1)
            sdl3.SDL_BindGPUFragmentSamplers(ui, 0, self._refs["_font_sampler"], 1)
            sdl3.SDL_PushGPUVertexUniformData(
                cmd, 0, self._screen_uniforms_ptr, self._screen_uniforms.nbytes
            )
            sdl3.SDL_DrawGPUPrimitives(ui, 6, self._text.count, 0, 0)
            sdl3.SDL_EndGPURenderPass(ui)
            stats.render_passes += 1
            stats.draw_calls += 1
        stats.glyphs = self._text.count + self._hud_text.count

        # 6. Submit (or finish the capture, which also presents).
        if capture is not None:
            self._finish_capture(cmd, capture, out_w, out_h)
        else:
            check(sdl3.SDL_SubmitGPUCommandBuffer(cmd), "SDL_SubmitGPUCommandBuffer")

    def _bind_instances(self, scene, mesh: MeshHandle, stream: InstanceStream, first: int) -> int:
        """Bind a mesh and an instance stream from row ``first``; returns the index count."""
        vb, ib, index_count = self._meshes[mesh.id]
        self._mesh_bindings[0].buffer = vb
        self._mesh_bindings[1].buffer = self._streams[stream.id].buffer
        self._mesh_bindings[1].offset = first * INSTANCE_FLOATS * 4
        self._index_binding.buffer = ib
        sdl3.SDL_BindGPUVertexBuffers(scene, 0, self._mesh_bindings, 2)
        sdl3.SDL_BindGPUIndexBuffer(
            scene, self._refs["_index_binding"], sdl3.SDL_GPU_INDEXELEMENTSIZE_16BIT
        )
        return index_count

    def _draw_outline_queue(self, cmd, scene) -> None:
        """Outline hulls, before the meshes they surround (depth-tested: each mesh then covers
        its own hull, and only the rim around it is left)."""
        sdl3.SDL_BindGPUGraphicsPipeline(scene, self.pipelines.get("outline"))
        sdl3.SDL_PushGPUVertexUniformData(
            cmd, 0, self._frame_uniforms_ptr, self._frame_uniforms.nbytes
        )
        params, width = self._outline, None
        for mesh, stream, first, count, outline in self._outline_draws:
            if outline != width:
                params[0] = width = outline
                sdl3.SDL_PushGPUVertexUniformData(cmd, 1, self._outline_ptr, params.nbytes)
            index_count = self._bind_instances(scene, mesh, stream, first)
            sdl3.SDL_DrawGPUIndexedPrimitives(scene, index_count, count, 0, 0, 0)
            self.stats.draw_calls += 1

    def _draw_particle_queue(self, cmd, scene) -> None:
        """Particle draws, after the opaque meshes in the scene pass: cubes, depth-tested, lit
        like every voxel; the vertex shader places each one from its record and the time."""
        sdl3.SDL_BindGPUGraphicsPipeline(scene, self.pipelines.get("particles"))
        sdl3.SDL_PushGPUVertexUniformData(
            cmd, 0, self._frame_uniforms_ptr, self._frame_uniforms.nbytes
        )
        sdl3.SDL_PushGPUFragmentUniformData(cmd, 0, self._lighting_ptr, self._lighting.nbytes)
        sdl3.SDL_PushGPUFragmentUniformData(cmd, 1, self._clip_ptrs[False], 16)
        clock = self._particle_clock
        for mesh, stream, count, now in self._particle_draws:
            clock[0] = now
            sdl3.SDL_PushGPUVertexUniformData(cmd, 1, self._particle_clock_ptr, clock.nbytes)
            vb, ib, index_count = self._meshes[mesh.id]
            self._mesh_bindings[0].buffer = vb
            self._mesh_bindings[1].buffer = self._streams[stream.id].buffer
            self._mesh_bindings[1].offset = 0
            self._index_binding.buffer = ib
            sdl3.SDL_BindGPUVertexBuffers(scene, 0, self._mesh_bindings, 2)
            sdl3.SDL_BindGPUIndexBuffer(
                scene, self._refs["_index_binding"], sdl3.SDL_GPU_INDEXELEMENTSIZE_16BIT
            )
            sdl3.SDL_DrawGPUIndexedPrimitives(scene, index_count, count, 0, 0, 0)
            self.stats.draw_calls += 1
            self.stats.particles += count

    def _draw_nebula(self, cmd, scene_w: int, scene_h: int) -> None:
        width = max(1, -(-scene_w // NEBULA_DIVISOR))
        height = max(1, -(-scene_h // NEBULA_DIVISOR))
        texture = self.targets.post_texture("sky:nebula", width, height)
        self._nebula_target.texture = self._nebula_sampler.texture = texture
        rp = sdl3.SDL_BeginGPURenderPass(cmd, self._refs["_nebula_target"], 1, None)
        sdl3.SDL_BindGPUGraphicsPipeline(rp, self._post_pipeline("nebula.frag", SCENE_FORMAT))
        sdl3.SDL_PushGPUFragmentUniformData(cmd, 0, self._sky_ptr, self._sky.nbytes)
        sdl3.SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0)
        sdl3.SDL_EndGPURenderPass(rp)
        self.stats.render_passes += 1
        self.stats.draw_calls += 1

    def _draw_hud_text(self, cmd, texture, out_w: int, out_h: int) -> None:
        """Game UI text into an HDR image (``texture``, kept: loaded and stored)."""
        if not self._hud_text.count:
            return
        self._screen_uniforms[0], self._screen_uniforms[1] = out_w, out_h
        self._hud_target.texture = texture
        hud = sdl3.SDL_BeginGPURenderPass(cmd, self._refs["_hud_target"], 1, None)
        sdl3.SDL_BindGPUGraphicsPipeline(hud, self.pipelines.get("text_scene"))
        sdl3.SDL_BindGPUVertexBuffers(hud, 0, self._refs["_hud_text_binding"], 1)
        sdl3.SDL_BindGPUFragmentSamplers(hud, 0, self._refs["_font_sampler"], 1)
        sdl3.SDL_PushGPUVertexUniformData(
            cmd, 0, self._screen_uniforms_ptr, self._screen_uniforms.nbytes
        )
        sdl3.SDL_DrawGPUPrimitives(hud, 6, self._hud_text.count, 0, 0)
        sdl3.SDL_EndGPURenderPass(hud)
        self.stats.render_passes += 1
        self.stats.draw_calls += 1

    def _post_chain(
        self, cmd, final, scene: tuple[int, int], output: tuple[int, int], effects, ui_at: int
    ) -> None:
        """Run every pass of every active effect. Each pass renders into its own cached target
        (sized by the effect); the effect's last pass feeds the next effect. Game UI text is
        drawn into the image entering effect ``ui_at``."""
        if not effects:
            self._blit_texture(cmd, self.targets.color, *scene, final, *output)
            return
        stats = self.stats
        seconds = time.perf_counter() - self._start
        source = self.targets.color
        last_effect = effects[-1]
        for index, effect in enumerate(effects):
            if index == ui_at:
                self._draw_hud_text(cmd, source, *output)
            outputs: dict[str, ctypes._Pointer] = {}
            last_pass = effect.passes[-1]
            for p in effect.passes:
                to_screen = p is last_pass and effect is last_effect
                if to_screen:
                    size, dest = output, final
                else:
                    size = scene if p is last_pass else effect.pass_size(p.name, scene, output)
                    dest = self.targets.post_texture((id(effect), p.name), *size)
                for slot, name in enumerate(p.inputs):
                    self._post_samplers[slot].texture = source if name == SOURCE else outputs[name]
                self._post_target.texture = dest
                self._post_target.cycle = not to_screen
                fmt = self.ctx.swapchain_format if to_screen else SCENE_FORMAT
                uniforms = effect.uniforms(p.name, size[0], size[1], seconds)
                rp = sdl3.SDL_BeginGPURenderPass(cmd, self._refs["_post_target"], 1, None)
                sdl3.SDL_BindGPUGraphicsPipeline(rp, self._post_pipeline(p.shader, fmt))
                sdl3.SDL_BindGPUFragmentSamplers(rp, 0, self._post_samplers, len(p.inputs))
                sdl3.SDL_PushGPUFragmentUniformData(cmd, 0, uniforms.ctypes.data, uniforms.nbytes)
                sdl3.SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0)
                sdl3.SDL_EndGPURenderPass(rp)
                stats.render_passes += 1
                stats.draw_calls += 1
                outputs[p.name] = dest
            source = outputs[last_pass.name]

    def _blit_texture(self, cmd, src, sw: int, sh: int, dst, dw: int, dh: int) -> None:
        blit = self._blit
        blit.source.texture, blit.source.w, blit.source.h = src, sw, sh
        blit.destination.texture, blit.destination.w, blit.destination.h = dst, dw, dh
        sdl3.SDL_BlitGPUTexture(cmd, self._refs["_blit"])

    # -- info / dev ------------------------------------------------------------------------

    @property
    def size(self) -> tuple[int, int]:
        if self.output_size[0]:
            return self.output_size
        w, h = ctypes.c_int(), ctypes.c_int()  # before the first frame: ask the window
        sdl3.SDL_GetWindowSizeInPixels(self.ctx.window, ctypes.byref(w), ctypes.byref(h))
        return max(w.value, 1), max(h.value, 1)

    def describe(self) -> str:
        name, hz, density = self.ctx.display_info()
        return (
            f"{self.ctx.describe()}, depth {self.targets.depth_format_name}, "
            f"display '{name}' {hz:.0f} Hz x{density:g}, render scale {self.render_scale:g}"
        )

    def reload_shaders(self, names: list[str]) -> None:
        rebuilt = self.pipelines.reload(set(names))
        if rebuilt:
            print(f"shader reload: rebuilt {', '.join(rebuilt)}")

    def capture_next_frame(self, path: Path) -> None:
        self._capture_path = path

    def _begin_capture(self, w: int, h: int) -> ctypes._Pointer:
        texture = sdl3.SDL_CreateGPUTexture(
            self.ctx.device,
            sdl3.SDL_GPUTextureCreateInfo(
                type=sdl3.SDL_GPU_TEXTURETYPE_2D,
                format=self.ctx.swapchain_format,
                usage=sdl3.SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | sdl3.SDL_GPU_TEXTUREUSAGE_SAMPLER,
                width=w,
                height=h,
                layer_count_or_depth=1,
                num_levels=1,
            ),
        )
        check(texture, "SDL_CreateGPUTexture(capture)")
        return texture

    def _finish_capture(self, cmd, texture, w: int, h: int) -> None:
        from bullethell.tools.png import write_png

        dev, fmt = self.ctx.device, self.ctx.swapchain_format
        path, self._capture_path = self._capture_path, None
        self._blit_texture(cmd, texture, w, h, self._swap, w, h)  # still show the frame
        download = sdl3.SDL_CreateGPUTransferBuffer(
            dev,
            sdl3.SDL_GPUTransferBufferCreateInfo(
                usage=sdl3.SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD, size=w * h * 4
            ),
        )
        check(download, "SDL_CreateGPUTransferBuffer(capture)")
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
        for stream in self._streams:
            if stream is not None:
                stream.release()
        self._text_buffer.release()
        self._hud_text_buffer.release()
        for vb, ib, _ in self._meshes:
            sdl3.SDL_ReleaseGPUBuffer(dev, vb)
            sdl3.SDL_ReleaseGPUBuffer(dev, ib)
        sdl3.SDL_ReleaseGPUTexture(dev, self.font_texture)
        sdl3.SDL_ReleaseGPUSampler(dev, self.linear_sampler)
        sdl3.SDL_ReleaseGPUSampler(dev, self.nearest_sampler)
        self.pipelines.release_all()
