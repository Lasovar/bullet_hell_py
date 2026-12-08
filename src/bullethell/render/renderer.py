"""The ``Renderer`` interface: everything gameplay and scenes may ask of the GPU.

Gameplay never calls SDL directly (CLAUDE.md rule 5). Bulk data is registered once as an instance
stream (a pool's preallocated float32 array); each frame the renderer uploads the first ``count``
rows of every stream that is drawn, once, and issues one instanced draw per mesh.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from bullethell.render.camera import Camera
    from bullethell.render.post.effect import PostChain

#: Standard instance row for lit instanced meshes: [x, y, z, scale, r, g, b, spin].
INSTANCE_FLOATS = 8


@dataclass(slots=True, frozen=True)
class MeshHandle:
    id: int
    index_count: int


@dataclass(slots=True, frozen=True)
class InstanceStream:
    id: int
    capacity: int


@dataclass(slots=True)
class BackgroundParams:
    """M1: a clear colour (linear HDR). M4 adds the procedural starfield/nebula parameters."""

    clear_color: tuple[float, float, float] = (0.002, 0.0025, 0.006)


@dataclass(slots=True)
class RenderStats:
    """Per-frame counters for the dev overlay."""

    draw_calls: int = 0
    render_passes: int = 0
    instances: int = 0
    uploaded_bytes: int = 0
    glyphs: int = 0

    def reset(self) -> None:
        self.draw_calls = self.render_passes = self.instances = 0
        self.uploaded_bytes = self.glyphs = 0


class Renderer(ABC):
    """Frame: ``begin_frame`` → draws → ``post_process`` → ``draw_text`` → ``end_frame``."""

    stats: RenderStats

    # -- resources (load time) ---------------------------------------------------------------

    @abstractmethod
    def create_mesh(self, vertices: np.ndarray, indices: np.ndarray) -> MeshHandle:
        """Upload a static mesh: ``(V, 6)`` float32 [pos, normal], ``(I,)`` uint16 indices."""

    @abstractmethod
    def create_instance_stream(self, array: np.ndarray) -> InstanceStream:
        """Register a preallocated ``(N, INSTANCE_FLOATS)`` float32 array as a GPU stream."""

    # -- frame -------------------------------------------------------------------------------

    @abstractmethod
    def begin_frame(self) -> bool:
        """Start a frame. False means there is nothing to draw into (e.g. minimized)."""

    @abstractmethod
    def set_camera(self, camera: Camera) -> None: ...

    @abstractmethod
    def draw_background(self, params: BackgroundParams) -> None: ...

    @abstractmethod
    def draw_instances(self, mesh: MeshHandle, stream: InstanceStream, count: int) -> None:
        """Draw the first ``count`` rows of ``stream`` as instances of ``mesh``."""

    @abstractmethod
    def draw_particles(self, pool: object) -> None:
        """Analytic GPU particles (M6)."""

    @abstractmethod
    def post_process(self, chain: PostChain) -> None:
        """Run the post chain over the scene image (last effect writes to the screen)."""

    @abstractmethod
    def draw_text(
        self,
        text: str,
        x: float,
        y: float,
        *,
        size: float = 16.0,
        color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> None:
        """UI layer, drawn after post-processing. Position in pixels from the top-left."""

    @abstractmethod
    def end_frame(self) -> None:
        """Upload, encode every pass, submit and present."""

    # -- info / dev --------------------------------------------------------------------------

    @property
    @abstractmethod
    def size(self) -> tuple[int, int]:
        """Output size in pixels."""

    @abstractmethod
    def describe(self) -> str: ...

    @abstractmethod
    def reload_shaders(self, names: list[str]) -> None:
        """Recreate pipelines that use the given shaders (dev hot-reload)."""

    @abstractmethod
    def capture_next_frame(self, path: Path) -> None:
        """Save the next presented frame as a PNG (dev aid)."""

    @abstractmethod
    def close(self) -> None: ...
