"""Post-processing effects: one or more full-screen passes each, driven by small uniform blocks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, TypeVar

import numpy as np

E = TypeVar("E", bound="PostEffect")

#: Input name meaning "the image entering this effect" (scene, or the previous effect's output).
SOURCE = "source"


@dataclass(slots=True, frozen=True)
class PostPass:
    """One full-screen draw: ``shader`` (paired with fullscreen.vert) samples ``inputs`` in order
    (``SOURCE`` or the name of an earlier pass of the same effect) into its own target."""

    name: str
    shader: str
    inputs: tuple[str, ...] = (SOURCE,)


class PostEffect(ABC):
    """A post-processing step made of one or more passes.

    The renderer runs ``passes`` in order. Each pass renders into its own target, sized by
    ``pass_size``; the effect's last pass writes the effect's output (scene resolution, or the
    screen if this is the last active effect). Uniform blocks are preallocated structured arrays
    (see ``uniform_block``) that ``uniforms`` fills in place every frame.
    """

    passes: ClassVar[tuple[PostPass, ...]]

    def __init__(self) -> None:
        self.enabled = True

    def update(self, dt: float) -> None:  # noqa: B027 - optional hook
        """Advance time-based animation (called once per rendered frame)."""

    def pass_size(
        self, name: str, scene: tuple[int, int], output: tuple[int, int]
    ) -> tuple[int, int]:
        """Target size of an intermediate pass (not the effect's last one). Default: scene size."""
        return scene

    @abstractmethod
    def uniforms(self, name: str, width: int, height: int, time: float) -> np.ndarray:
        """Fill and return the uniform block of pass ``name`` rendering ``width`` x ``height``."""


class PostChain:
    """Ordered effects; disabled ones are skipped. The renderer runs the active ones in order."""

    def __init__(self, effects: list[PostEffect]) -> None:
        self.effects = effects

    def active(self) -> list[PostEffect]:
        return [e for e in self.effects if e.enabled]

    def update(self, dt: float) -> None:
        for effect in self.effects:
            effect.update(dt)

    def get(self, kind: type[E]) -> E:
        for effect in self.effects:
            if isinstance(effect, kind):
                return effect
        raise KeyError(kind.__name__)
