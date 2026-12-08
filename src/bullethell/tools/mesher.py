"""Voxel grid → triangle mesh: hidden-face culling, baked ambient occlusion, greedy merging.

Build-time only (``build-assets``), so the greedy merge may loop in Python; culling and AO are
vectorized over the whole grid.

* A face is visible when the neighbouring voxel across it is empty.
* AO per face corner uses the three voxels around that corner in the layer outside the face
  (two sides and the diagonal): 3 = open ... 0 = fully occluded ("Ambient occlusion for
  Minecraft-like worlds", 0fps.net).
* Greedy merging joins coplanar faces of the same colour into rectangles, but only faces whose
  four corners share one AO level: merging faces with AO gradients would stretch them.
* Each quad is split along its brighter diagonal, so occlusion stays in the corner it belongs to
  instead of smearing along a triangle edge.

Model space: one voxel = one unit, centred on the grid's bounding box; x right, y forward, z up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bullethell.render.mesh import AO, COLOR, EMISSION, NORMAL, POS, VERTEX_FLOATS

#: Brightness for AO levels 0 (fully occluded) .. 3 (open).
AO_CURVE = np.array([0.45, 0.65, 0.82, 1.0], dtype=np.float32)
_CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))  # counter-clockwise in (u, v)


class MeshError(ValueError):
    pass


#: Surface voxel row (``MeshData.voxels``): centre in model space, linear colour, emission.
VOXEL_FLOATS = 7


@dataclass(slots=True)
class MeshData:
    vertices: np.ndarray  # (V, VERTEX_FLOATS) float32
    indices: np.ndarray  # (I,) uint16
    size: tuple[int, int, int]  # grid size in voxels
    voxels: np.ndarray  # (K, VOXEL_FLOATS) float32: the visible voxels (what a shatter throws)

    @property
    def quads(self) -> int:
        return len(self.vertices) // 4


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _shifted(padded: np.ndarray, offset: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """View of the 1-padded occupancy at every voxel + ``offset`` (each component -1..1)."""
    sx, sy, sz = (1 + int(o) for o in offset)
    return padded[sx : sx + shape[0], sy : sy + shape[1], sz : sz + shape[2]]


def _face_axes(axis: int, sign: int) -> tuple[int, int]:
    """Tangent axes (u, v) with e_u x e_v = sign * e_axis, so (u, v) corners wind CCW."""
    u, v = (axis + 1) % 3, (axis + 2) % 3
    return (u, v) if sign > 0 else (v, u)


def _greedy_rects(keys: list[list[int]]) -> list[tuple[int, int, int, int]]:
    """Rectangles ``(u, v, width_u, height_v)`` covering equal positive keys; negative keys are
    single cells that never merge; 0 is empty."""
    rows, cols = len(keys), len(keys[0])
    done = [[False] * cols for _ in range(rows)]
    rects = []
    for u in range(rows):
        row = keys[u]
        for v in range(cols):
            key = row[v]
            if key == 0 or done[u][v]:
                continue
            h = 1
            if key > 0:
                while v + h < cols and row[v + h] == key and not done[u][v + h]:
                    h += 1
            w = 1
            if key > 0:
                while u + w < rows and all(
                    keys[u + w][v + j] == key and not done[u + w][v + j] for j in range(h)
                ):
                    w += 1
            for du in range(w):
                done[u + du][v : v + h] = [True] * h
            rects.append((u, v, w, h))
    return rects


def mesh_voxels(
    grid: np.ndarray, palette: np.ndarray, emission: np.ndarray, *, greedy: bool = True
) -> MeshData:
    """Mesh a ``(X, Y, Z)`` grid of colour indices (0 = empty) with a ``(256, 4)`` uint8 palette
    and ``(256,)`` emission strengths."""
    shape = grid.shape
    occupied = grid > 0
    padded = np.pad(occupied, 1)
    colors = srgb_to_linear(palette[:, :3].astype(np.float32) / 255.0)
    pivot = np.array(shape, dtype=np.float32) / 2.0

    quad_pos: list[np.ndarray] = []  # (4, 3) corner positions per quad
    quad_normal: list[np.ndarray] = []
    quad_ao: list[np.ndarray] = []  # (4,) AO levels per quad
    quad_color: list[int] = []

    for axis in range(3):
        for sign in (1, -1):
            u_axis, v_axis = _face_axes(axis, sign)
            normal = np.zeros(3, dtype=np.int64)
            normal[axis] = sign
            visible = occupied & ~_shifted(padded, normal, shape)
            if not visible.any():
                continue
            e_u, e_v = np.eye(3, dtype=np.int64)[u_axis], np.eye(3, dtype=np.int64)[v_axis]
            ao = np.empty((4, *shape), dtype=np.int64)
            for i, (du, dv) in enumerate(_CORNERS):
                side1 = _shifted(padded, normal + du * e_u, shape)
                side2 = _shifted(padded, normal + dv * e_v, shape)
                corner = _shifted(padded, normal + du * e_u + dv * e_v, shape)
                ao[i] = np.where(side1 & side2, 0, 3 - (side1.astype(np.int64) + side2 + corner))

            # Merge key per face: colour and AO level if the face's AO is uniform; otherwise a
            # unique negative id (never merged).
            uniform = (ao == ao[0]).all(axis=0)
            keys = np.where(uniform, grid.astype(np.int64) * 4 + ao[0] + 1, 0)
            lone = visible & ~uniform if greedy else visible
            keys[lone] = -(np.arange(np.count_nonzero(lone)) + 1)
            keys[~visible] = 0

            order = (axis, u_axis, v_axis)
            keys_t = keys.transpose(order)
            grid_t = grid.transpose(order)
            ao_t = ao.transpose(0, *(o + 1 for o in order))
            plane_offset = 1 if sign > 0 else 0
            for layer in range(shape[axis]):
                layer_keys = keys_t[layer]
                if not layer_keys.any():
                    continue
                for u, v, w, h in _greedy_rects(layer_keys.tolist()):
                    corners_uv = ((u, v), (u + w, v), (u + w, v + h), (u, v + h))
                    pos = np.empty((4, 3), dtype=np.float32)
                    pos[:, axis] = layer + plane_offset
                    pos[:, u_axis] = [c[0] for c in corners_uv]
                    pos[:, v_axis] = [c[1] for c in corners_uv]
                    quad_pos.append(pos - pivot)
                    quad_normal.append(normal)
                    quad_ao.append(ao_t[:, layer, u, v])
                    quad_color.append(int(grid_t[layer, u, v]))

    n = len(quad_pos)
    if n * 4 > 65535:
        raise MeshError(f"{n * 4} vertices: too many for 16-bit indices")
    vertices = np.zeros((n * 4, VERTEX_FLOATS), dtype=np.float32)
    indices = np.empty(n * 6, dtype=np.uint16)
    if n:
        ao_levels = np.array(quad_ao)  # (n, 4)
        color_index = np.array(quad_color)
        vertices[:, POS] = np.concatenate(quad_pos)
        vertices[:, NORMAL] = np.repeat(np.array(quad_normal, dtype=np.float32), 4, axis=0)
        vertices[:, COLOR] = np.repeat(colors[color_index], 4, axis=0)
        vertices[:, AO] = AO_CURVE[ao_levels.ravel()]
        vertices[:, EMISSION] = np.repeat(emission[color_index], 4, axis=0)
        # Split along the brighter diagonal: 0-2 → (0,1,2)(0,2,3); 1-3 → (1,2,3)(1,3,0).
        diag02 = ao_levels[:, 0] + ao_levels[:, 2] >= ao_levels[:, 1] + ao_levels[:, 3]
        pattern = np.where(diag02[:, None], [0, 1, 2, 0, 2, 3], [1, 2, 3, 1, 3, 0])
        indices[:] = (pattern + 4 * np.arange(n)[:, None]).ravel()
    return MeshData(vertices, indices, shape, surface_voxels(grid, colors, emission))


def surface_voxels(grid: np.ndarray, colors: np.ndarray, emission: np.ndarray) -> np.ndarray:
    """``(K, VOXEL_FLOATS)`` rows for every voxel with at least one visible face: its centre in
    model space (same pivot as the mesh), linear colour and emission. Hidden inner voxels are
    left out: a shatter only throws what could be seen."""
    occupied = grid > 0
    padded = np.pad(occupied, 1)
    shape = grid.shape
    inner = occupied.copy()
    for offset in np.concatenate([np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)]):
        inner &= _shifted(padded, offset, shape)
    index = np.argwhere(occupied & ~inner)  # (K, 3), C order: deterministic
    palette_index = grid[tuple(index.T)]
    voxels = np.empty((len(index), VOXEL_FLOATS), dtype=np.float32)
    voxels[:, :3] = index + 0.5 - np.array(shape, dtype=np.float32) / 2.0
    voxels[:, 3:6] = colors[palette_index]
    voxels[:, 6] = emission[palette_index]
    return voxels
