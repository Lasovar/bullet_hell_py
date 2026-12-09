"""Post-processing effects: one or more full-screen passes each, driven by small uniform blocks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, TypeVar

import numpy as np

E = TypeVar("E", bound="PostEffect")

#: Input name meaning "the image entering this effect" (scene, or the previous effect's output).
SOURCE = "source"

#: Effects the player can switch off (``--no``, the options menu). "shake" is the camera
#: shake (``render.shake``), "rumble" the gamepad's (``core.gamepads``), the rest name
#: ``PostEffect.option``s.
EFFECT_OPTIONS = ("bloom", "blur", "aberration", "shake", "crt", "rumble")


@dataclass(slots=True)
class PostSignals:
    """What the game tells the post chain each frame (the scene sets these before rendering;
    ``Game`` resets them every frame). Effects only read them."""

    warp: float = 0.0  # 0..1 warp amount (directional blur, aberration, bloom boost)
    flash: float = 0.0  # 0..1 white flash (tonemap)
    hit: float = 0.0  # 0..1 impact pulse (radial blur, aberration)
    focus: tuple[float, float] = (0.5, 0.5)  # player's screen uv: blur centre, kept sharp

    def reset(self) -> None:
        self.warp = self.flash = self.hit = 0.0
        self.focus = (0.5, 0.5)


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
    #: Game UI text is drawn into the image entering the first active effect that sets this,
    #: so effects from there on (bloom, tonemap, CRT) apply to it and earlier ones (blurs) do
    #: not.
    ui_layer: ClassVar[bool] = False
    #: The ``EFFECT_OPTIONS`` name that switches this effect off; None: always on.
    option: ClassVar[str | None] = None

    def __init__(self) -> None:
        self.enabled = True
        self.signals = PostSignals()  # replaced by the chain's shared signals

    def idle(self) -> bool:
        """True when the effect would not change the image this frame (skipped: no passes)."""
        return False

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
    """Ordered effects sharing one ``PostSignals``; disabled and idle ones are skipped. The
    renderer runs the active ones in order."""

    def __init__(self, effects: list[PostEffect]) -> None:
        self.effects = effects
        self.signals = PostSignals()
        for effect in effects:
            effect.signals = self.signals

    def switch(self, off: frozenset[str]) -> None:
        """Enable every effect except those whose ``option`` is in ``off`` (the player's
        toggles); effects without an option are always on."""
        for effect in self.effects:
            effect.enabled = effect.option is None or effect.option not in off

    def active(self) -> list[PostEffect]:
        return [e for e in self.effects if e.enabled and not e.idle()]

    def update(self, dt: float) -> None:
        for effect in self.effects:
            effect.update(dt)

    def get(self, kind: type[E]) -> E:
        for effect in self.effects:
            if isinstance(effect, kind):
                return effect
        raise KeyError(kind.__name__)
