"""The ``Renderer`` interface: everything gameplay and scenes may ask of the GPU.

Gameplay never calls SDL directly (CLAUDE.md rule 5). Bulk data is registered once as an instance
stream (a pool's preallocated float32 array); each frame the renderer uploads the first ``count``
rows of every stream that is drawn, once, and issues one instanced draw per mesh.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from bullethell.render.camera import Camera
    from bullethell.render.post.effect import PostChain

MAX_POINT_LIGHTS = 4
POINT_LIGHT_FLOATS = 8  # [x, y, z, radius, r, g, b, intensity]


@dataclass(slots=True, frozen=True)
class MeshHandle:
    id: int


@dataclass(slots=True, frozen=True)
class InstanceStream:
    id: int
    capacity: int


@dataclass(slots=True)
class BackgroundParams:
    """M1: a clear colour (linear HDR). M4 adds the procedural starfield/nebula parameters."""

    clear_color: tuple[float, float, float] = (0.002, 0.0025, 0.006)


@dataclass(slots=True)
class Lighting:
    """Scene lighting for lit meshes: sun + sky/ground ambient + rim + a few point lights."""

    sun_direction: tuple[float, float, float] = (0.35, -0.55, 0.75)  # towards the sun
    sun_color: tuple[float, float, float] = (1.0, 0.94, 0.86)
    sky: tuple[float, float, float] = (0.16, 0.18, 0.32)  # ambient from above
    ground: tuple[float, float, float] = (0.05, 0.02, 0.07)  # ambient from below
    rim_color: tuple[float, float, float] = (0.35, 0.45, 1.0)  # silhouettes against space
    rim_strength: float = 0.5
    #: Rows ``[x, y, z, radius, r, g, b, intensity]``; the first ``point_count`` are used.
    point_lights: np.ndarray = field(
        default_factory=lambda: np.zeros((MAX_POINT_LIGHTS, POINT_LIGHT_FLOATS), np.float32)
    )
    point_count: int = 0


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
        """Upload a static mesh: ``(V, VERTEX_FLOATS)`` float32 (see ``render.mesh``) and
        ``(I,)`` uint16 indices."""

    @abstractmethod
    def update_mesh(self, mesh: MeshHandle, vertices: np.ndarray, indices: np.ndarray) -> None:
        """Replace a mesh's data in place (dev hot-reload); handles stay valid."""

    @abstractmethod
    def create_instance_stream(self, array: np.ndarray) -> InstanceStream:
        """Register a preallocated ``(N, INSTANCE_FLOATS)`` float32 array as a GPU stream."""

    @abstractmethod
    def release_instance_stream(self, stream: InstanceStream) -> None:
        """Free a stream's GPU buffers (e.g. when a scene ends); the handle is then invalid."""

    # -- frame -------------------------------------------------------------------------------

    @abstractmethod
    def begin_frame(self) -> bool:
        """Start a frame. False means there is nothing to draw into (e.g. minimized)."""

    @abstractmethod
    def set_camera(self, camera: Camera) -> None: ...

    @abstractmethod
    def draw_background(self, params: BackgroundParams) -> None: ...

    @abstractmethod
    def set_lighting(self, lighting: Lighting) -> None: ...

    @abstractmethod
    def set_clip_rect(self, rect: tuple[float, float, float, float] | None) -> None:
        """World-space ``(xmin, ymin, xmax, ymax)`` on the gameplay plane: clipped draws discard
        everything outside it (the playfield edge). Reset to ``None`` every frame."""

    @abstractmethod
    def draw_instances(
        self,
        mesh: MeshHandle,
        stream: InstanceStream,
        count: int,
        *,
        first: int = 0,
        clip: bool = True,
    ) -> None:
        """Draw rows ``first .. first + count`` of ``stream`` as instances of ``mesh``; ``clip``
        applies the clip rect, if one is set."""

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
        overlay: bool = False,
    ) -> None:
        """Text at pixel (x, y) from the top-left. Game UI (the default) is drawn into the scene
        before post-processing, so it looks like part of the screen; ``overlay`` text (dev
        tools) goes on top of the finished frame, crisp."""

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
