"""Local high scores: the best ten runs, kept in the player's data folder (``scores.json``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from bullethell.core.storage import read_json, write_json

NAME_LENGTH = 3  # arcade style: three letters
NAME_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .-!"


@dataclass(slots=True, frozen=True)
class ScoreEntry:
    name: str
    score: int
    stage: str  # how far the run got: "loop-level"


#: A fresh table is not empty: there is always something to beat.
DEFAULT_SCORES = tuple(
    ScoreEntry(name, score, "1-1")
    for name, score in (
        ("VOX", 50000), ("ACE", 40000), ("ZAP", 30000), ("ION", 25000), ("ORB", 20000),
        ("NEO", 15000), ("RAY", 10000), ("SKY", 7500), ("HEX", 5000), ("BIT", 2500),
    )
)  # fmt: skip


class HighScores:
    """The table, best first. ``path`` None keeps it in memory only (tests, benchmarks)."""

    SIZE = 10

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.entries: list[ScoreEntry] = self._load()

    def _load(self) -> list[ScoreEntry]:
        data = read_json(self.path)
        try:
            entries = [
                ScoreEntry(str(e["name"])[:NAME_LENGTH], int(e["score"]), str(e["stage"]))
                for e in data["scores"]
            ]
        except (TypeError, KeyError, ValueError):
            return list(DEFAULT_SCORES)
        entries.sort(key=lambda e: -e.score)
        return entries[: self.SIZE] or list(DEFAULT_SCORES)

    @property
    def best(self) -> int:
        return self.entries[0].score if self.entries else 0

    def rank_of(self, score: int) -> int | None:
        """Where ``score`` would enter the table (0 = top), or None if it would not. Ties go
        below the scores already there."""
        if score <= 0:
            return None
        for rank, entry in enumerate(self.entries):
            if score > entry.score:
                return rank
        return len(self.entries) if len(self.entries) < self.SIZE else None

    def add(self, name: str, score: int, stage: str) -> int | None:
        """Enter a run (and save the table). Returns its rank, or None if it did not make it."""
        rank = self.rank_of(score)
        if rank is not None:
            self.entries.insert(rank, ScoreEntry(name[:NAME_LENGTH], score, stage))
            del self.entries[self.SIZE :]
            self.save()
        return rank

    def save(self) -> bool:
        scores = [{"name": e.name, "score": e.score, "stage": e.stage} for e in self.entries]
        return write_json(self.path, {"version": 1, "scores": scores})
