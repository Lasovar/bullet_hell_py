"""Small JSON files in the player's data folder, written atomically and read forgivingly: a
missing or damaged file means "start from the defaults", never a crash."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def read_json(path: Path | None) -> Any:
    """The parsed file, or None if there is no path, no file, or it does not parse."""
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path | None, data: Any) -> bool:
    """Write next to the target, then rename over it (a crash never leaves half a file).
    Returns False if it could not be written (read-only folder etc.): the game plays on."""
    if path is None:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        return False
    return True
