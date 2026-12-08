"""Graphics pipelines keyed by name, rebuildable when their shaders change (dev hot-reload)."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from dataclasses import dataclass

from bullethell.render.sdl3.context import GpuContext, SDLError, check
from bullethell.render.sdl3.sdl import sdl3
from bullethell.render.sdl3.shaders import load_shader

#: Builds the create-info for a pipeline from its two freshly loaded shaders.
Describe = Callable[[ctypes._Pointer, ctypes._Pointer], sdl3.SDL_GPUGraphicsPipelineCreateInfo]


@dataclass(slots=True)
class _Entry:
    vertex: str
    fragment: str
    describe: Describe
    pipeline: ctypes._Pointer


class PipelineLibrary:
    def __init__(self, ctx: GpuContext) -> None:
        self._ctx = ctx
        self._entries: dict[str, _Entry] = {}

    def _create(self, name: str, vertex: str, fragment: str, describe: Describe) -> ctypes._Pointer:
        dev = self._ctx.device
        vs = load_shader(self._ctx, vertex)
        try:
            fs = load_shader(self._ctx, fragment)
        except Exception:
            sdl3.SDL_ReleaseGPUShader(dev, vs)
            raise
        pipeline = sdl3.SDL_CreateGPUGraphicsPipeline(dev, describe(vs, fs))
        sdl3.SDL_ReleaseGPUShader(dev, vs)
        sdl3.SDL_ReleaseGPUShader(dev, fs)
        check(pipeline, f"SDL_CreateGPUGraphicsPipeline({name})")
        return pipeline

    def add(self, name: str, vertex: str, fragment: str, describe: Describe) -> ctypes._Pointer:
        pipeline = self._create(name, vertex, fragment, describe)
        self._entries[name] = _Entry(vertex, fragment, describe, pipeline)
        return pipeline

    def get(self, name: str) -> ctypes._Pointer | None:
        entry = self._entries.get(name)
        return entry.pipeline if entry else None

    def reload(self, shaders: set[str]) -> list[str]:
        """Rebuild every pipeline using one of ``shaders``. A pipeline that fails keeps its old
        version (the error is printed), so a typo in a shader never takes the game down."""
        rebuilt = []
        for name, entry in self._entries.items():
            if entry.vertex not in shaders and entry.fragment not in shaders:
                continue
            try:
                new = self._create(name, entry.vertex, entry.fragment, entry.describe)
            except (SDLError, OSError, ValueError, KeyError) as exc:
                print(f"shader reload: {name} kept its previous version: {exc}")
                continue
            sdl3.SDL_ReleaseGPUGraphicsPipeline(self._ctx.device, entry.pipeline)
            entry.pipeline = new
            rebuilt.append(name)
        return rebuilt

    def release_all(self) -> None:
        for entry in self._entries.values():
            sdl3.SDL_ReleaseGPUGraphicsPipeline(self._ctx.device, entry.pipeline)
        self._entries.clear()
