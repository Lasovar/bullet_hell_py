"""SDL window + GPU device: Vulkan or Metal only (SPIR-V / MSL shader formats)."""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

from bullethell.render.sdl3.sdl import sdl3

SHADER_FORMATS = sdl3.SDL_GPU_SHADERFORMAT_SPIRV | sdl3.SDL_GPU_SHADERFORMAT_MSL


class SDLError(RuntimeError):
    pass


def check(result: object, what: str) -> None:
    """Raise with SDL's error message if an SDL call returned false/NULL."""
    if not result:
        raise SDLError(f"{what} failed: {sdl3.SDL_GetError().decode()}")


class GpuContext:
    """Owns the SDL video subsystem, the window and the GPU device claimed for it."""

    def __init__(
        self,
        title: str,
        width: int,
        height: int,
        *,
        driver: str | None = None,
        vsync: bool = True,
        debug: bool = False,
    ) -> None:
        check(sdl3.SDL_Init(sdl3.SDL_INIT_VIDEO | sdl3.SDL_INIT_EVENTS), "SDL_Init")
        flags = sdl3.SDL_WINDOW_RESIZABLE | sdl3.SDL_WINDOW_HIGH_PIXEL_DENSITY
        self.window = sdl3.SDL_CreateWindow(title.encode(), width, height, flags)
        check(self.window, "SDL_CreateWindow")

        if platform.system() == "Darwin":
            if driver is None:
                driver = "metal"  # the Vulkan SDK/MoltenVK may be installed; Metal is the target
            elif driver == "vulkan":
                _point_sdl_at_vulkan_sdk()
        self.device = sdl3.SDL_CreateGPUDevice(
            SHADER_FORMATS, debug, driver.encode() if driver else None
        )
        check(self.device, f"SDL_CreateGPUDevice(SPIRV|MSL, driver={driver})")
        check(sdl3.SDL_ClaimWindowForGPUDevice(self.device, self.window), "ClaimWindow")

        self.driver: str = sdl3.SDL_GetGPUDeviceDriver(self.device).decode()
        supported = sdl3.SDL_GetGPUShaderFormats(self.device)
        if supported & sdl3.SDL_GPU_SHADERFORMAT_MSL:
            self.shader_format = sdl3.SDL_GPU_SHADERFORMAT_MSL
        elif supported & sdl3.SDL_GPU_SHADERFORMAT_SPIRV:
            self.shader_format = sdl3.SDL_GPU_SHADERFORMAT_SPIRV
        else:
            raise SDLError(f"GPU driver {self.driver} supports neither SPIR-V nor MSL")

        self.present_mode_name = self.set_vsync(vsync)
        self.swapchain_format = sdl3.SDL_GetGPUSwapchainTextureFormat(self.device, self.window)

    def set_vsync(self, vsync: bool) -> str:
        """VSYNC, or the best uncapped mode the window supports. Returns the mode's name."""
        candidates = [("vsync", sdl3.SDL_GPU_PRESENTMODE_VSYNC)]
        if not vsync:
            candidates[:0] = [
                ("immediate", sdl3.SDL_GPU_PRESENTMODE_IMMEDIATE),
                ("mailbox", sdl3.SDL_GPU_PRESENTMODE_MAILBOX),
            ]
        for name, mode in candidates:
            if sdl3.SDL_WindowSupportsGPUPresentMode(self.device, self.window, mode):
                check(
                    sdl3.SDL_SetGPUSwapchainParameters(
                        self.device, self.window, sdl3.SDL_GPU_SWAPCHAINCOMPOSITION_SDR, mode
                    ),
                    "SDL_SetGPUSwapchainParameters",
                )
                return name
        raise SDLError("no supported present mode")

    def describe(self) -> str:
        fmt = "MSL" if self.shader_format == sdl3.SDL_GPU_SHADERFORMAT_MSL else "SPIR-V"
        v = sdl3.SDL_GetVersion()
        version = f"{v // 1000000}.{v // 1000 % 1000}.{v % 1000}"
        mode = self.present_mode_name
        return f"SDL {version}, GPU driver {self.driver}, shaders {fmt}, present {mode}"

    def display_info(self) -> tuple[str, float, float]:
        """(display name, refresh rate in Hz, pixel density) for the display showing the window."""
        display = sdl3.SDL_GetDisplayForWindow(self.window)
        mode = sdl3.SDL_GetCurrentDisplayMode(display)
        name = sdl3.SDL_GetDisplayName(display)
        refresh = float(mode.contents.refresh_rate) if mode else 0.0
        density = float(sdl3.SDL_GetWindowPixelDensity(self.window))
        return (name.decode() if name else "?"), refresh, density

    def close(self) -> None:
        sdl3.SDL_WaitForGPUIdle(self.device)
        sdl3.SDL_ReleaseWindowFromGPUDevice(self.device, self.window)
        sdl3.SDL_DestroyGPUDevice(self.device)
        sdl3.SDL_DestroyWindow(self.window)
        sdl3.SDL_Quit()


def _point_sdl_at_vulkan_sdk() -> None:
    """Dev-only (``--driver vulkan`` on macOS, via MoltenVK): SDL's default loader lookup does not
    search the Vulkan SDK's install location, so name the loader explicitly."""
    if os.environ.get("SDL_VULKAN_LIBRARY"):
        return
    candidates = [
        Path(os.environ.get("VULKAN_SDK", "/nonexistent")) / "lib/libvulkan.1.dylib",
        Path("/usr/local/lib/libvulkan.1.dylib"),
    ]
    for path in candidates:
        if path.is_file():
            sdl3.SDL_SetHint(sdl3.SDL_HINT_VULKAN_LIBRARY, str(path).encode())
            return


def null_texture() -> ctypes._Pointer:
    """A writable SDL_GPUTexture* slot (for swapchain acquisition).

    PySDL3's ``LP_SDL_GPUTexture`` alias only exists when its doc generator runs, so build the
    pointer type directly.
    """
    return ctypes.POINTER(sdl3.SDL_GPUTexture)()
