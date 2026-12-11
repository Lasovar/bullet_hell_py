from __future__ import annotations

import numpy as np
import pytest

from bullethell.audio import music
from bullethell.audio.audio import NullAudio, volume_gain
from bullethell.audio.sounds import SOUNDS
from bullethell.audio.synth import RATE
from bullethell.core.input import Action, InputState
from bullethell.scenes.game import GameScene
from bullethell.scenes.menus import OptionsScene, TitleScene
from bullethell.scenes.pause import PauseScene
from test_game_scene import FakeRenderer, make_services
from test_menus import press


def test_a_sound_is_throttled_by_its_gap_and_silent_at_zero_volume() -> None:
    audio = NullAudio()
    gap = SOUNDS["hit"].gap
    assert audio.play("hit") and not audio.play("hit")
    for _ in range(gap):
        audio.tick()
    assert audio.play("hit") and audio.played == ["hit", "hit"]
    assert not audio.play("no such sound")
    audio.set_volume(5, 0)
    assert audio.sound_gain == 0.0 and audio.music_gain == volume_gain(5) == 0.25
    audio.tick()
    assert not audio.play("menu_move")


def test_every_sound_is_short_normalized_float32() -> None:
    for name, sound in SOUNDS.items():
        pcm = sound.make()
        assert pcm.dtype == np.float32 and pcm.ndim == 1, name
        assert np.isfinite(pcm).all() and 0.5 < np.abs(pcm).max() <= 0.9 + 1e-6, name
        assert len(pcm) < 2.0 * RATE, name
        assert abs(float(pcm[-1])) < 0.05, name  # faded out: no click at the end


def test_note_names_and_melodies() -> None:
    assert music.note_number("C4") == 60 and music.note_number("A4") == 69
    assert music.note_number("C#5") == 73 and music.note_number("Bb3") == 58
    assert music.parse_melody("A4 - . C5", step=2) == [(69, 4), (None, 2), (72, 2)]
    assert music.chord_tones("F#m") == (6, (0, 3, 7))


@pytest.mark.parametrize("name", sorted(music.SONGS))
def test_songs_fill_their_bars_and_render_one_loop(name: str) -> None:
    song = music.SONGS[name]
    steps = sum(length for _, length in music.parse_melody(song.lead))
    assert steps == song.bars * 16  # the lead fills every bar exactly
    pcm = music.render(song)
    assert len(pcm) == round(song.bars * 16 * song.step_s * RATE)
    assert pcm.dtype == np.float32 and np.isfinite(pcm).all()
    assert np.abs(pcm).max() <= 0.85 + 1e-6 and np.sqrt(np.mean(pcm**2)) > 0.1


def test_the_game_sounds_its_events_and_plays_the_level_song() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stage1")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    audio = services.audio
    scene.world.player.immortal = True
    shoot = InputState({1: Action.SHOOT})
    shoot.key_event(1, True)
    for _ in range(1200):
        audio.tick()
        services.scenes.update(shoot)
        if scene.world.kills:
            break
    assert audio.song == "violet"
    assert {"shot", "hit", "explode"} <= set(audio.played)
    scene.world.score = scene.world.EXTENDS[0]
    services.scenes.update(shoot)
    assert "extend" in audio.played
    services.scenes.update(press(Action.PAUSE))
    assert isinstance(services.scenes.top, PauseScene) and audio.music_paused
    assert audio.played[-1] == "pause"
    services.scenes.update(press(Action.PAUSE))
    assert not audio.music_paused and audio.played[-1] == "menu_back"


def test_menus_click_and_the_volume_applies_at_once() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    services.scenes.push(TitleScene(services))
    services.scenes.apply_pending()
    audio = services.audio
    services.scenes.update(press(Action.DOWN))
    assert audio.song == "title" and audio.played == ["menu_move"]
    services.scenes.push(OptionsScene(services))
    services.scenes.apply_pending()
    music_row = len(services.scenes.top.menu.buttons) - 3
    for _ in range(music_row):
        services.scenes.update(press(Action.DOWN))
    services.scenes.update(press(Action.LEFT))
    assert services.preferences.music == 6 and audio.music_gain == volume_gain(6)
