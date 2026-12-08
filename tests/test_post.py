from __future__ import annotations

import numpy as np
import pytest

from bullethell.render.post.crt import MICRO_SLOTS, CRTEffect
from bullethell.render.post.effect import SOURCE, PostChain
from bullethell.render.post.tonemap import TonemapEffect
from bullethell.render.uniforms import uniform_block

SCENE = OUTPUT = (1280, 720)


def run_passes(crt: CRTEffect, output=OUTPUT) -> dict[str, np.ndarray]:
    """Mimic the renderer: sizes for intermediate passes, then uniforms for each pass."""
    blocks = {}
    for p in crt.passes:
        size = output if p is crt.passes[-1] else crt.pass_size(p.name, SCENE, output)
        blocks[p.name] = crt.uniforms(p.name, *size, 1.0)
    return blocks


def test_uniform_block_layout_matches_float4_rows() -> None:
    block = uniform_block(("screen", 4), ("micro", 16))
    assert block.nbytes == 80 and block.nbytes % 16 == 0
    assert block["micro"].shape == (4, 4)
    block["screen"][:] = 1, 2, 3, 4  # field views write into the block
    assert np.frombuffer(block.tobytes(), dtype=np.float32)[:4].tolist() == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        uniform_block(("bad", 3))


def test_passes_only_read_source_or_earlier_passes() -> None:
    for effect in (TonemapEffect(), CRTEffect()):
        seen = {SOURCE}
        for p in effect.passes:
            assert set(p.inputs) <= seen
            seen.add(p.name)


def test_crt_signal_size_follows_lines_and_aspect() -> None:
    crt = CRTEffect(lines=240)
    assert crt.pass_size("signal", SCENE, (1280, 720)) == (427, 240)
    assert crt.pass_size("glow_h", SCENE, (1280, 720)) == (213, 120)
    assert crt.pass_size("signal", SCENE, (182, 163)) == (182, 163)  # never above screen px
    u = run_passes(crt)
    assert u["signal"]["params"][0] == 2  # 3x footprint -> 2x2 bilinear taps
    assert u["composite"]["screen"][3] == pytest.approx(720 / 240)


def test_big_glitch_rolls_top_to_bottom_and_ends() -> None:
    crt = CRTEffect(glitch_every=(1.0, 1.0), glitch_duration=0.5, micro_rate=0.0, seed=7)
    crt.update(0.9)
    assert not crt.glitch_active
    crt.update(0.2)  # passes the 1 s mark
    assert crt.glitch_active
    centres = []
    for _ in range(4):
        crt.update(0.1)
        centres.append(float(run_passes(crt)["composite"]["band"][0]))
    assert centres == sorted(centres)  # moving down the screen
    crt.update(0.2)
    assert not crt.glitch_active
    assert run_passes(crt)["composite"]["band"][2] == 0.0  # intensity off


def test_micro_glitches_are_short_and_reuse_slots() -> None:
    crt = CRTEffect(micro_rate=50.0, glitch_every=(99.0, 99.0), seed=3)
    live_rows = []
    for _ in range(30):
        crt.update(1 / 60)
        assert crt.micro_active <= MICRO_SLOTS
        micro = run_passes(crt)["composite"]["micro"]
        live_rows.append(micro[micro[:, 3] > 0.0].copy())
    live = np.concatenate(live_rows)
    assert len(live) > 0
    assert np.all((live[:, 0] >= 0) & (live[:, 0] <= 240))
    assert np.all((np.abs(live[:, 2]) >= 0.8) & (np.abs(live[:, 2]) <= 4.5))
    crt.micro_rate = 0.0
    crt._until_micro = float("inf")
    crt.update(0.2)  # longer than any micro-glitch lasts
    assert crt.micro_active == 0
    assert np.all(run_passes(crt)["composite"]["micro"][:, 3] == 0.0)


def test_glitch_schedule_is_reproducible_with_a_seed() -> None:
    a, b = CRTEffect(seed=11), CRTEffect(seed=11)
    for crt in (a, b):
        for _ in range(600):
            crt.update(1 / 60)
    assert run_passes(a)["composite"].tobytes() == run_passes(b)["composite"].tobytes()


def test_chain_skips_disabled_effects() -> None:
    tonemap, crt = TonemapEffect(), CRTEffect()
    chain = PostChain([tonemap, crt])
    crt.enabled = False
    assert chain.active() == [tonemap]
    assert chain.get(CRTEffect) is crt
