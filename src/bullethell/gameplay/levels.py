"""Levels and the campaign that strings them together with warps.

A ``Level`` is gameplay data: its script and the name of its sky (the view looks the sky up, so
gameplay stays free of render types). ``STAGES`` are the top-level scripts a run can start with
(``--stage``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from bullethell.gameplay.emitters import Script, until, wait
from bullethell.gameplay.waves import level_one, level_three, level_two, no_enemies, stress

if TYPE_CHECKING:
    from bullethell.gameplay.world import Stage, World

CLEAR_BONUS = 5000


@dataclass(slots=True, frozen=True)
class Level:
    name: str
    sky: str  # key of the view's sky table (``scenes.skies.SKIES``)
    script: Callable[[World], Script]
    music: str  # key of the song table (``audio.music.SONGS``)


LEVELS: tuple[Level, ...] = (
    Level("Violet Reach", "violet", level_one, "violet"),
    Level("Ember Drift", "ember", level_two, "ember"),
    Level("Aurora Shoal", "aurora", level_three, "aurora"),
)


def campaign(w: World, start: int = 0) -> Script:
    """Every level in turn from ``start``, warping between them; after the last one the
    campaign loops round to the first (``w.loop`` counts the loops)."""
    index = w.level = start
    while True:
        w.show_banner(f"STAGE {w.loop + 1}-{index + 1}", 120)
        yield wait(60)
        yield from LEVELS[index].script(w)
        yield until(no_enemies(w))
        w.show_banner("STAGE CLEAR", 120)
        w.score += CLEAR_BONUS
        yield wait(150)
        index = (index + 1) % len(LEVELS)
        yield from w.warp_to(index, w.loop + 1 if index == 0 else w.loop)


def warp_loop(w: World) -> Script:
    """Visual test and benchmark: warp from level to level every few seconds, no enemies."""
    w.player.immortal = True
    while True:
        yield wait(150)
        yield from w.warp_to((w.level + 1) % len(LEVELS))


STAGES: dict[str, Stage] = {
    "stage1": campaign,
    "stage2": lambda w: campaign(w, 1),
    "stage3": lambda w: campaign(w, 2),
    "stress": stress,
    "warp": warp_loop,
}
