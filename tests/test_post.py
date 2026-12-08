from __future__ import annotations

import math

import numpy as np
import pytest

from bullethell.main import effects_off
from bullethell.render.post.aberration import ChromaticAberrationEffect
from bullethell.render.post.bloom import LEVELS, BloomEffect
from bullethell.render.post.crt import MICRO_SLOTS, CRTEffect
from bullethell.render.post.effect import EFFECT_OPTIONS, SOURCE, PostChain
from bullethell.render.post.motion import HitBlurEffect, WarpBlurEffect
from bullethell.render.post.tonemap import TonemapEffect
from bullethell.render.shake import ScreenShake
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


def all_effects():
    """The game's chain, in order."""
    return [
        WarpBlurEffect(),
        HitBlurEffect(),
        ChromaticAberrationEffect(),
        BloomEffect(),
        TonemapEffect(),
        CRTEffect(),
    ]


def test_passes_only_read_source_or_earlier_passes() -> None:
    for effect in all_effects():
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


def test_chain_shares_signals_and_skips_idle_effects() -> None:
    warp, hit, aberration, bloom, tonemap, crt = effects = all_effects()
    chain = PostChain(effects)
    assert all(e.signals is chain.signals for e in effects)
    assert chain.active() == [bloom, tonemap, crt]  # nothing to blur or split at rest
    chain.signals.warp = 0.5
    assert chain.active() == [warp, aberration, bloom, tonemap, crt]
    chain.signals.reset()
    chain.signals.hit = 1.0
    assert chain.active() == [hit, aberration, bloom, tonemap, crt]
    hit.enabled = False
    assert hit not in chain.active()
    # The HUD enters at bloom, or at the tonemap when bloom is off.
    assert [e.ui_layer for e in effects] == [False, False, False, True, True, False]


def test_every_switchable_effect_names_a_known_option() -> None:
    options = {e.option for e in all_effects()} - {None}
    assert options <= set(EFFECT_OPTIONS) and "shake" in EFFECT_OPTIONS
    assert TonemapEffect.option is None  # the tonemap is not optional
    assert effects_off(" Bloom, crt,") == {"bloom", "crt"} and effects_off("") == frozenset()
    with pytest.raises(SystemExit):
        effects_off("bloom,sparkles")


def test_bloom_halves_level_by_level_and_ends_at_scene_size() -> None:
    bloom = BloomEffect()
    names = [p.name for p in bloom.passes]
    assert names[0] == "b1" and names[LEVELS - 1] == f"b{LEVELS}" and names[-1] == "composite"
    assert bloom.passes[-1].inputs == (SOURCE, "u1")
    hd = (1920, 1080)
    assert bloom.pass_size("b1", hd, OUTPUT) == (960, 540)
    assert bloom.pass_size("b5", hd, OUTPUT) == (60, 34)  # rounded up, never 0
    assert bloom.pass_size("u4", hd, OUTPUT) == bloom.pass_size("b4", hd, OUTPUT)
    assert bloom.pass_size("b5", (7, 3), OUTPUT) == (1, 1)
    calm = float(bloom.uniforms("b1", 960, 540, 0.0)["params"][2])
    bloom.signals.warp = 1.0
    assert bloom.uniforms("b1", 960, 540, 0.0)["params"][2] > calm  # the warp boosts it


def test_blurs_centre_on_the_player_and_scale_with_their_signal() -> None:
    warp, hit = WarpBlurEffect(), HitBlurEffect()
    chain = PostChain([warp, hit])
    chain.signals.focus = (0.4, 0.8)
    chain.signals.warp, chain.signals.hit = 1.0, 0.5
    w = warp.uniforms("warp_blur", 1280, 720, 0.0)
    assert w["params"][0] == pytest.approx(warp.length)
    assert w["focus"][:2].tolist() == pytest.approx([0.4, 0.8])
    h = hit.uniforms("hit_blur", 1280, 720, 0.0)
    assert h["params"][:3].tolist() == pytest.approx([hit.strength * 0.5, 0.4, 0.8])


def test_a_punch_snaps_the_view_and_springs_back() -> None:
    from bullethell.render.shake import PUNCH_LIFE

    shake = ScreenShake()
    shake.punch(0.5, 2.0)
    assert math.hypot(*shake.offset(2.0)) == pytest.approx(0.5)  # always the full size at once
    swing = [shake.offset(2.0 + t / 240) for t in range(1, 24)]
    assert min(x * shake.offset(2.0)[0] for x, _ in swing) < 0.0  # springs back past centre
    assert shake.offset(2.0 + PUNCH_LIFE + 1e-6) == (0.0, 0.0)
    shake.punch(1.0, 3.0)
    shake.punch(0.3, 3.01)  # weaker than what is left of the first: ignored
    assert math.hypot(*shake.offset(3.0)) == pytest.approx(1.0)
    off = ScreenShake(enabled=False)
    off.punch(1.0, 0.0)
    assert off.offset(0.0) == (0.0, 0.0)


def test_shake_decays_and_holds_a_rumble() -> None:
    shake = ScreenShake(max_offset=2.0, decay=2.0)
    assert shake.offset(0.3) == (0.0, 0.0)
    shake.add(0.6)
    shake.add(0.6)
    assert shake.trauma == 1.0  # capped
    offsets = [shake.offset(t / 60) for t in range(60)]
    assert max(max(abs(x), abs(y)) for x, y in offsets) <= 2.0
    assert len(set(offsets)) > 30  # it moves
    for _ in range(31):
        shake.tick(1 / 60)
    assert shake.trauma == 0.0 and shake.offset(1.0) == (0.0, 0.0)
    shake.hold(0.5)
    assert shake.offset(1.0) != (0.0, 0.0)
    shake.hold(0.0)
    assert shake.offset(1.0) == (0.0, 0.0)
    shake.kick(0.4)
    shake.kick(0.4)
    assert shake.trauma == 0.4  # kicks raise the shake, they do not add up
    shake.add(0.3)
    assert shake.trauma == pytest.approx(0.7)
    shake.kick(0.4)
    assert shake.trauma == pytest.approx(0.7)
    off = ScreenShake(enabled=False)
    off.kick(1.0)
    off.add(1.0)
    off.hold(1.0)
    assert off.offset(0.5) == (0.0, 0.0)
