"""M0 spike: window + GPU device bring-up."""

from __future__ import annotations

import argparse
import ctypes

from bullethell.render.sdl3.context import GpuContext, check, null_texture
from bullethell.render.sdl3.sdl import sdl3


def run_spike(args: argparse.Namespace) -> None:
    ctx = GpuContext(
        "bullet_hell_py - M0 spike", 1280, 720, driver=args.driver, vsync=not args.no_vsync
    )
    print(ctx.describe())
    event = sdl3.SDL_Event()
    swap = null_texture()
    target = sdl3.SDL_GPUColorTargetInfo(
        clear_color=sdl3.SDL_FColor(0.02, 0.03, 0.08, 1.0),
        load_op=sdl3.SDL_GPU_LOADOP_CLEAR,
        store_op=sdl3.SDL_GPU_STOREOP_STORE,
    )
    frame, running = 0, True
    while running:
        while sdl3.SDL_PollEvent(ctypes.byref(event)):
            if event.type == sdl3.SDL_EVENT_QUIT or (
                event.type == sdl3.SDL_EVENT_KEY_DOWN and event.key.key == sdl3.SDLK_ESCAPE
            ):
                running = False
        cmd = sdl3.SDL_AcquireGPUCommandBuffer(ctx.device)
        check(cmd, "SDL_AcquireGPUCommandBuffer")
        check(
            sdl3.SDL_WaitAndAcquireGPUSwapchainTexture(
                cmd, ctx.window, ctypes.byref(swap), None, None
            ),
            "AcquireSwapchain",
        )
        if swap:
            target.texture = swap
            render_pass = sdl3.SDL_BeginGPURenderPass(cmd, ctypes.byref(target), 1, None)
            sdl3.SDL_EndGPURenderPass(render_pass)
        sdl3.SDL_SubmitGPUCommandBuffer(cmd)
        frame += 1
        if args.frames and frame >= args.frames:
            running = False
    ctx.close()
    print(f"ran {frame} frames")
