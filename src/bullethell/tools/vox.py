"""MagicaVoxel ``.vox`` reader, plus a minimal writer (tests and placeholder models).

Format (little-endian): ``"VOX "`` + int32 version, then a ``MAIN`` chunk whose children are a
flat list of chunks. Each chunk is ``id[4]``, int32 content size, int32 children size, content.
We read ``SIZE``/``XYZI`` pairs (one per model), ``RGBA`` (palette) and ``MATL`` (materials);
everything else (scene graph, layers, cameras, notes, palette display order) is skipped.

Colour index ``i`` (1-255) in ``XYZI`` is palette entry ``i``; the ``RGBA`` chunk stores entries
1-255 first, then one unused entry. MagicaVoxel's axes are kept: x right, y forward (the model's
nose points to +y), z up.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC = b"VOX "
WRITE_VERSION = 150
#: Emission of an ``_emit`` material: ``_emit`` (0-1) x 2^``_flux`` (MagicaVoxel "power", 0-4)
#: x this scale. 2.0 makes a full-strength emitter twice as bright as a fully lit white surface.
EMISSION_SCALE = 2.0


class VoxError(ValueError):
    pass


@dataclass(slots=True)
class VoxModel:
    size: tuple[int, int, int]
    voxels: np.ndarray  # (N, 4) uint8: x, y, z, colour index

    def grid(self) -> np.ndarray:
        """Dense ``(X, Y, Z)`` uint8 grid of colour indices (0 = empty)."""
        grid = np.zeros(self.size, dtype=np.uint8)
        x, y, z, index = self.voxels.T
        grid[x, y, z] = index
        return grid


@dataclass(slots=True)
class VoxFile:
    version: int
    models: list[VoxModel]
    palette: np.ndarray  # (256, 4) uint8 RGBA, indexed by colour index (entry 0 unused)
    materials: dict[int, dict[str, str]] = field(default_factory=dict)

    def emission(self) -> np.ndarray:
        """``(256,)`` float32 emission strength per colour index (0 for non-emissive)."""
        out = np.zeros(256, dtype=np.float32)
        for index, props in self.materials.items():
            if 0 < index < 256 and props.get("_type") == "_emit":
                emit = float(props.get("_emit", "0"))
                flux = float(props.get("_flux", "0"))
                out[index] = emit * 2.0**flux * EMISSION_SCALE
        return out


def _read_string(data: bytes, pos: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<i", data, pos)
    pos += 4
    if n < 0 or pos + n > len(data):
        raise VoxError("bad string in dictionary")
    return data[pos : pos + n].decode("utf-8", "replace"), pos + n


def _read_dict(data: bytes, pos: int) -> tuple[dict[str, str], int]:
    (count,) = struct.unpack_from("<i", data, pos)
    pos += 4
    out = {}
    for _ in range(count):
        key, pos = _read_string(data, pos)
        value, pos = _read_string(data, pos)
        out[key] = value
    return out, pos


def read_vox(data: bytes) -> VoxFile:
    if len(data) < 20 or data[:4] != MAGIC:
        raise VoxError("not a MagicaVoxel file")
    (version,) = struct.unpack_from("<i", data, 4)
    if data[8:12] != b"MAIN":
        raise VoxError("missing MAIN chunk")
    main_content, main_children = struct.unpack_from("<ii", data, 12)
    pos = 20 + main_content
    end = pos + main_children
    if end > len(data):
        raise VoxError("truncated file")

    sizes: list[tuple[int, int, int]] = []
    models: list[VoxModel] = []
    palette: np.ndarray | None = None
    materials: dict[int, dict[str, str]] = {}
    try:
        while pos < end:
            chunk_id = data[pos : pos + 4]
            content, children = struct.unpack_from("<ii", data, pos + 4)
            body = data[pos + 12 : pos + 12 + content]
            if len(body) != content:
                raise VoxError(f"truncated {chunk_id!r} chunk")
            pos += 12 + content + children
            if chunk_id == b"SIZE":
                sizes.append(struct.unpack_from("<3i", body))
            elif chunk_id == b"XYZI":
                (n,) = struct.unpack_from("<i", body)
                if not sizes or len(body) < 4 + 4 * n:
                    raise VoxError("XYZI without SIZE, or truncated")
                voxels = np.frombuffer(body, np.uint8, 4 * n, 4).reshape(n, 4).copy()
                size = sizes[-1]
                if n and np.any(voxels[:, :3] >= np.array(size)):
                    raise VoxError("voxel outside its model's SIZE")
                models.append(VoxModel(size, voxels))
            elif chunk_id == b"RGBA":
                rgba = np.frombuffer(body, np.uint8, 1024).reshape(256, 4)
                palette = np.zeros((256, 4), dtype=np.uint8)
                palette[1:] = rgba[:255]
            elif chunk_id == b"MATL":
                (material,) = struct.unpack_from("<i", body)
                materials[material], _ = _read_dict(body, 4)
    except struct.error as exc:
        raise VoxError(f"truncated chunk: {exc}") from exc
    if not models:
        raise VoxError("no models in file")
    if palette is None:
        raise VoxError("no RGBA palette chunk (re-save the file in MagicaVoxel)")
    return VoxFile(version, models, palette, materials)


def load_vox(path: Path) -> VoxFile:
    try:
        return read_vox(path.read_bytes())
    except VoxError as exc:
        raise VoxError(f"{path.name}: {exc}") from exc


def _chunk(chunk_id: bytes, content: bytes, children: bytes = b"") -> bytes:
    return chunk_id + struct.pack("<ii", len(content), len(children)) + content + children


def _string(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<i", len(raw)) + raw


def write_vox(
    grid: np.ndarray,
    palette: np.ndarray,
    materials: dict[int, dict[str, str]] | None = None,
) -> bytes:
    """Encode one model. ``grid`` is ``(X, Y, Z)`` colour indices, ``palette`` ``(256, 4)``."""
    if grid.ndim != 3 or max(grid.shape) > 256:
        raise VoxError("grid must be 3-D with every side <= 256")
    x, y, z = np.nonzero(grid)
    voxels = np.stack([x, y, z, grid[x, y, z]], axis=1).astype(np.uint8)
    rgba = np.concatenate([palette[1:], palette[:1]]).astype(np.uint8)
    children = _chunk(b"SIZE", struct.pack("<3i", *grid.shape))
    children += _chunk(b"XYZI", struct.pack("<i", len(voxels)) + voxels.tobytes())
    children += _chunk(b"RGBA", rgba.tobytes())
    for index, props in sorted((materials or {}).items()):
        body = struct.pack("<ii", index, len(props))
        body += b"".join(_string(k) + _string(v) for k, v in props.items())
        children += _chunk(b"MATL", body)
    return MAGIC + struct.pack("<i", WRITE_VERSION) + _chunk(b"MAIN", b"", children)
