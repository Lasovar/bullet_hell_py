"""Post-processing effects: each is one full-screen pass driven by a small uniform block."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, TypeVar

import numpy as np

E = TypeVar("E", bound="PostEffect")


class PostEffect(ABC):
    """One full-screen pass. Subclasses name their fragment shader and fill a uniform block.

    The uniform block is a preallocated float32 array (a multiple of 4 floats = 16 bytes) that
    mirrors the shader's cbuffer; ``uniforms`` updates it in place every frame.
    """

    #: Fragment shader in build/shaders, e.g. "crt.frag" (paired with fullscreen.vert).
    shader: ClassVar[str]

    def __init__(self, uniform_floats: int) -> None:
        if uniform_floats % 4:
            raise ValueError("uniform blocks must be a multiple of 16 bytes")
        self.enabled = True
        self._uniforms = np.zeros(uniform_floats, dtype=np.float32)

    def update(self, dt: float) -> None:  # noqa: B027 - optional hook
        """Advance time-based animation (called once per rendered frame)."""

    @abstractmethod
    def uniforms(self, width: int, height: int, time: float) -> np.ndarray:
        """Fill and return the uniform block for an output of ``width`` x ``height`` pixels."""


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
