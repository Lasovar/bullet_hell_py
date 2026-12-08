"""``Audio`` through SDL3_mixer: sounds on a pool of tracks, songs cross-fading on two.

Sounds are synthesized at start-up (a few ms); songs render on a background thread (large
NumPy operations release the GIL) and are handed to the mixer on the main thread as they
finish, so the first frame is not held up. A file ``assets/audio/<name>.wav`` or ``.ogg``
replaces the sound or song of that name.
"""

from __future__ import annotations

import ctypes
import queue
import threading
from pathlib import Path

import numpy as np

from bullethell.audio.audio import MUSIC_FADE, Audio
from bullethell.audio.music import SONGS, render
from bullethell.audio.sounds import SOUNDS
from bullethell.audio.synth import RATE
from bullethell.paths import ASSETS
from bullethell.render.sdl3.sdl import sdl3

AUDIO_DIR = ASSETS / "audio"
SOUND_TRACKS = 16  # sounds playing at once


class AudioUnavailable(RuntimeError):
    pass


def _override(name: str) -> Path | None:
    for suffix in (".ogg", ".wav"):
        path = AUDIO_DIR / f"{name}{suffix}"
        if path.is_file():
            return path
    return None


class SDLMixerAudio(Audio):
    def __init__(self) -> None:
        super().__init__()
        if not sdl3.SDL_InitSubSystem(sdl3.SDL_INIT_AUDIO):
            raise AudioUnavailable(f"SDL audio: {sdl3.SDL_GetError().decode()}")
        if not sdl3.MIX_Init():
            sdl3.SDL_QuitSubSystem(sdl3.SDL_INIT_AUDIO)
            raise AudioUnavailable(f"SDL_mixer: {sdl3.SDL_GetError().decode()}")
        mixer = sdl3.MIX_CreateMixerDevice(sdl3.SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, None)
        if not mixer:
            sdl3.MIX_Quit()
            sdl3.SDL_QuitSubSystem(sdl3.SDL_INIT_AUDIO)
            raise AudioUnavailable(f"no audio device: {sdl3.SDL_GetError().decode()}")
        self.mixer = mixer
        self._spec = sdl3.SDL_AudioSpec(sdl3.SDL_AUDIO_F32, 1, RATE)
        self._keep: list[np.ndarray] = []  # PCM handed to the mixer stays alive
        self.sounds = {name: self._load(name, sound.make) for name, sound in SOUNDS.items()}
        self.tracks = [sdl3.MIX_CreateTrack(mixer) for _ in range(SOUND_TRACKS)]
        self._next_track = 0
        self.songs: dict[str, object] = {}
        self.music_tracks = [sdl3.MIX_CreateTrack(mixer) for _ in range(2)]
        self._music_index = 0  # the track the current song is on
        self._playing: str | None = None  # the song actually started
        self._loop_props = sdl3.SDL_CreateProperties()
        sdl3.SDL_SetNumberProperty(self._loop_props, sdl3.MIX_PROP_PLAY_LOOPS_NUMBER, -1)
        sdl3.SDL_SetNumberProperty(
            self._loop_props,
            sdl3.MIX_PROP_PLAY_FADE_IN_MILLISECONDS_NUMBER,
            int(MUSIC_FADE * 1000),
        )
        self._rendered: queue.Queue[tuple[str, np.ndarray | Path]] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._render_songs, name="songs", daemon=True)
        self._thread.start()

    # -- loading -------------------------------------------------------------------------------

    def _load(self, name: str, make) -> object:
        path = _override(name)
        if path is not None:
            audio = sdl3.MIX_LoadAudio(self.mixer, str(path).encode(), True)
            if audio:
                return audio
            print(f"audio: could not load {path}: {sdl3.SDL_GetError().decode()}")
        return self._load_pcm(make())

    def _load_pcm(self, pcm: np.ndarray) -> object:
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        self._keep.append(pcm)
        return sdl3.MIX_LoadRawAudio(
            self.mixer, pcm.ctypes.data, pcm.nbytes, ctypes.byref(self._spec)
        )

    def _render_songs(self) -> None:
        """Background thread: render every song (the title first), queue them for the mixer."""
        order = ["title", *[n for n in SONGS if n != "title"]]
        for name in order:
            if self._stop.is_set():
                return
            path = _override(name)
            self._rendered.put((name, path if path is not None else render(SONGS[name])))

    def tick(self) -> None:
        super().tick()
        while True:
            try:
                name, data = self._rendered.get_nowait()
            except queue.Empty:
                break
            if isinstance(data, Path):
                self.songs[name] = sdl3.MIX_LoadAudio(self.mixer, str(data).encode(), True)
            else:
                self.songs[name] = self._load_pcm(data)
            if name == self.song and self._playing != name:
                self._switch_music(name)

    # -- the template's primitives ------------------------------------------------------------

    def _start_sound(self, name: str, gain: float) -> None:
        audio = self.sounds.get(name)
        if not audio:
            return
        n = len(self.tracks)
        track = self.tracks[self._next_track]
        for i in range(n):  # a free track if there is one, else the oldest is cut
            candidate = self.tracks[(self._next_track + i) % n]
            if not sdl3.MIX_TrackPlaying(candidate):
                track = candidate
                self._next_track = (self._next_track + i + 1) % n
                break
        else:
            self._next_track = (self._next_track + 1) % n
        sdl3.MIX_SetTrackAudio(track, audio)
        sdl3.MIX_SetTrackGain(track, gain)
        sdl3.MIX_PlayTrack(track, 0)

    def _switch_music(self, name: str | None) -> None:
        old = self.music_tracks[self._music_index]
        if self._playing is not None:
            sdl3.MIX_StopTrack(old, sdl3.MIX_TrackMSToFrames(old, int(MUSIC_FADE * 1000)))
            self._playing = None
        if name is None or name not in self.songs:
            return  # silence, or the song starts once it has rendered (``tick``)
        self._music_index = 1 - self._music_index
        track = self.music_tracks[self._music_index]
        sdl3.MIX_SetTrackAudio(track, self.songs[name])
        sdl3.MIX_SetTrackGain(track, self.music_gain)
        sdl3.MIX_PlayTrack(track, self._loop_props)
        if self.music_paused:
            sdl3.MIX_PauseTrack(track)
        self._playing = name

    def _pause_music(self, paused: bool) -> None:
        track = self.music_tracks[self._music_index]
        if paused:
            sdl3.MIX_PauseTrack(track)
        else:
            sdl3.MIX_ResumeTrack(track)

    def _apply_music_gain(self) -> None:
        sdl3.MIX_SetTrackGain(self.music_tracks[self._music_index], self.music_gain)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        sdl3.MIX_StopAllTracks(self.mixer, 0)
        sdl3.SDL_DestroyProperties(self._loop_props)
        sdl3.MIX_DestroyMixer(self.mixer)  # frees its tracks and audio
        sdl3.MIX_Quit()
        sdl3.SDL_QuitSubSystem(sdl3.SDL_INIT_AUDIO)
