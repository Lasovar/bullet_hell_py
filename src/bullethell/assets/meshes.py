"""Meshes by name: built ``build/meshes/<name>.npz`` files plus built-ins, uploaded once and
replaceable in place (dev hot-reload)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bullethell import paths
from bullethell.render.mesh import unit_cube
from bullethell.render.renderer import MeshHandle, Renderer

#: Meshes made in code rather than built from a model.
BUILTIN: dict[str, Callable[[], tuple[np.ndarray, np.ndarray]]] = {"cube": unit_cube}


#: The one voxel of a built-in mesh: centred, white, no emission (``tools.mesher`` row layout).
ONE_VOXEL = np.array([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]], dtype=np.float32)


@dataclass(slots=True, frozen=True)
class MeshArrays:
    vertices: np.ndarray
    indices: np.ndarray
    size: tuple[int, int, int]  # voxel grid size (model units)
    voxels: np.ndarray  # (K, 7) surface voxels: centre, linear rgb, emission


def load_mesh_arrays(name: str, mesh_dir: Path = paths.MESH_OUT) -> MeshArrays:
    if name in BUILTIN:
        vertices, indices = BUILTIN[name]()
        return MeshArrays(vertices, indices, (1, 1, 1), ONE_VOXEL)
    with np.load(mesh_dir / f"{name}.npz") as data:
        size = tuple(int(s) for s in data["size"])
        return MeshArrays(data["vertices"], data["indices"], size, data["voxels"])  # type: ignore[arg-type]


class MeshLibrary:
    """Name → ``MeshHandle``. Loaded on first ``get``; ``reload`` re-uploads changed meshes."""

    def __init__(self, renderer: Renderer, mesh_dir: Path = paths.MESH_OUT) -> None:
        self.renderer = renderer
        self.mesh_dir = mesh_dir
        self._handles: dict[str, MeshHandle] = {}
        self._sizes: dict[str, tuple[int, int, int]] = {}
        self._voxels: dict[str, np.ndarray] = {}

    def get(self, name: str) -> MeshHandle:
        handle = self._handles.get(name)
        if handle is None:
            mesh = load_mesh_arrays(name, self.mesh_dir)
            handle = self.renderer.create_mesh(mesh.vertices, mesh.indices)
            self._handles[name], self._sizes[name] = handle, mesh.size
            self._voxels[name] = mesh.voxels
        return handle

    def size(self, name: str) -> tuple[int, int, int]:
        self.get(name)
        return self._sizes[name]

    def voxels(self, name: str) -> np.ndarray:
        """The model's surface voxels, ``(K, 7)``: centre (model units), linear rgb, emission."""
        self.get(name)
        return self._voxels[name]

    def reload(self, names: list[str]) -> list[str]:
        """Re-upload the given meshes that are in use; returns those reloaded."""
        reloaded = []
        for name in names:
            if name in self._handles:
                mesh = load_mesh_arrays(name, self.mesh_dir)
                self.renderer.update_mesh(self._handles[name], mesh.vertices, mesh.indices)
                self._sizes[name], self._voxels[name] = mesh.size, mesh.voxels
                reloaded.append(name)
        return reloaded
