# Audio overrides

Every sound and song in the game is synthesized at start-up (`src/bullethell/audio/`).
To replace one, drop a file here named after it: `<name>.ogg` or `<name>.wav`.

- Sounds: see `SOUNDS` in `src/bullethell/audio/sounds.py` (`shot`, `hit`, `explode`, ...).
- Songs: see `SONGS` in `src/bullethell/audio/music.py` (`title`, `violet`, `ember`, `aurora`, `boss`). Songs loop.

`uv run python -m bullethell.tools.export_audio` writes the synthesized versions to
`build/audio_preview/` to listen to.
