"""Hash-based build manifest (``build/manifest.json``) for incremental asset builds.

Every buildable asset is identified by ``(section, name)``, e.g. ``("shaders", "cube.vert")``.
An entry stores the digest of all its inputs and the outputs it produced. An asset is rebuilt when
its digest changes or one of its outputs is missing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

MANIFEST_VERSION = 1


def normalized_bytes(path: Path) -> bytes:
    """File contents with CRLF folded to LF, so a Windows checkout hashes like a Mac one."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def digest_files(files: Iterable[Path], root: Path, salt: str = "") -> str:
    """SHA-256 over ``salt`` plus each file's root-relative path and normalized contents."""
    h = hashlib.sha256(salt.encode())
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        h.update(b"\0" + path.relative_to(root).as_posix().encode() + b"\0")
        h.update(normalized_bytes(path))
    return h.hexdigest()


class Manifest:
    """In-memory view of the manifest file; call ``save`` after a build."""

    def __init__(self, root: Path, sections: dict[str, dict[str, dict]] | None = None) -> None:
        self.root = root
        self.sections: dict[str, dict[str, dict]] = sections or {}

    @classmethod
    def load(cls, path: Path, root: Path) -> Manifest:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return cls(root)
        if not isinstance(data, dict) or data.get("version") != MANIFEST_VERSION:
            return cls(root)
        sections = {k: v for k, v in data.items() if k != "version" and isinstance(v, dict)}
        return cls(root, sections)

    def save(self, path: Path) -> None:
        data: dict[str, object] = {"version": MANIFEST_VERSION}
        for section in sorted(self.sections):
            data[section] = dict(sorted(self.sections[section].items()))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")

    def is_dirty(self, section: str, name: str, digest: str, outputs: Iterable[Path]) -> bool:
        entry = self.sections.get(section, {}).get(name)
        if entry is None or entry.get("hash") != digest:
            return True
        return not all(p.is_file() for p in outputs)

    def record(self, section: str, name: str, digest: str, outputs: Iterable[Path]) -> None:
        self.sections.setdefault(section, {})[name] = {
            "hash": digest,
            "outputs": [p.relative_to(self.root).as_posix() for p in outputs],
        }

    def names(self, section: str) -> list[str]:
        return list(self.sections.get(section, {}))

    def forget(self, section: str, name: str) -> list[Path]:
        """Drop an entry and return the output paths it owned."""
        entry = self.sections.get(section, {}).pop(name, None) or {}
        return [self.root / p for p in entry.get("outputs", [])]
