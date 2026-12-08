from __future__ import annotations

import numpy as np
import pytest

from bullethell.render.post.crt import CRTEffect
from bullethell.render.post.effect import PostChain
from bullethell.render.post.tonemap import TonemapEffect


def test_crt_glitch_rolls_top_to_bottom_and_ends() -> None:
    crt = CRTEffect(glitch_every=(1.0, 1.0), glitch_duration=0.5, seed=7)
    crt.update(0.9)
    assert not crt.glitch_active
    crt.update(0.2)  # passes the 1 s mark
    assert crt.glitch_active
    centres = []
    for _ in range(4):
        crt.update(0.1)
        centres.append(crt.uniforms(800, 600, 0.0)[8])
    assert centres == sorted(centres)  # moving down the screen
    crt.update(0.2)
    assert not crt.glitch_active
    assert crt.uniforms(800, 600, 0.0)[10] == 0.0  # intensity off


def test_trigger_glitch_and_uniform_layout() -> None:
    crt = CRTEffect(seed=1)
    crt.trigger_glitch(0.5)
    u = crt.uniforms(1280, 720, 3.0)
    assert u.dtype == np.float32 and u.shape == (12,)
    assert tuple(u[:3]) == (1280, 720, 3.0) and u[10] == pytest.approx(0.5)
    assert crt.uniforms(1280, 720, 3.0) is u  # preallocated, updated in place


def test_chain_skips_disabled_effects() -> None:
    tonemap, crt = TonemapEffect(), CRTEffect()
    chain = PostChain([tonemap, crt])
    crt.enabled = False
    assert chain.active() == [tonemap]
    assert chain.get(CRTEffect) is crt
