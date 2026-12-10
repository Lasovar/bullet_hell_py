# bullet_hell_py

Top-down space bullet hell in Python. Voxel-art 3D models on a 2D gameplay plane, heavy GPU shader effects. First-semester Python course final project, built to a higher bar than the course requires.

**Read `docs/PLAN.md` before starting any milestone.** It holds every design decision and the reasoning behind it. Do not reopen a decision there without asking.

## Stack
- Python 3.13+ (`requires-python = ">=3.13"`; also runs on 3.14), managed by **uv** (`pyproject.toml` + `uv.lock`). Never use pip directly.
- **PySDL3** (pinned exact version): window, input, audio (SDL3_mixer), SDL GPU API for rendering. SDL binaries are pinned and fetched by `render/sdl3/sdl.py`; always import SDL through that module, never `import sdl3` directly.
- **SDL GPU backends: Vulkan and Metal only.** No D3D12/DXIL/DXBC anywhere. Create the device with `SPIRV | MSL` formats only; Windows runs on Vulkan.
- **NumPy** for all bulk data (bullets, particles, instance buffers, matrices).
- Shaders: **HLSL** source in `assets/shaders/`, compiled by DXC (→ `.spv`) and SPIRV-Cross (→ `.msl` + reflection `.json`) into `build/shaders/` (committed). Both tools come with the LunarG Vulkan SDK; only shader authors need it. PySDL3 ships no shadercross.
- Models: **MagicaVoxel `.vox`** in `assets/models/`, meshed offline into `build/meshes/` (committed).
- Fallback renderer if PySDL3 is rejected by the lecturer: pygame-ce + ModernGL (GLSL, OpenGL 4.1 max on macOS, so no compute shaders).

## Commands
- `./run.sh` / `run.bat`: install uv if missing, then `uv run game`
- `uv run game`: incremental asset build, then launch (title screen; `--stage NAME` skips it, `--mute` silences audio)
- `uv run game --dev`: shader and model (`.vox`) hot-reload + dev overlay (F3 overlay, F2 CRT on/off, F4 glitch, F5 bloom on/off)
- `uv run game --no bloom,blur,aberration,shake,crt,rumble`: switch effects off (any subset)
- `uv run python -m bullethell.tools.placeholders`: regenerate the placeholder `.vox` models
- `uv run python -m bullethell.tools.export_audio [DIR]`: write the synthesized sounds and songs as WAVs (default `build/audio_preview/`); a file named after one in `assets/audio/` replaces it
- `uv run game --frames N [--no-vsync] [--size WxH] [--stage stress|warp|stage2|stage3] [--capture out.png]`: benchmark run with a frame-stats summary (muted, no saved options or scores); `--stage stress` is the PLAN §7 reference load (50 turrets, ~5000 bullets, full power autofire, player cannot be hit); `--stage warp` warps between the levels every few seconds (no enemies); `--stage stage2`/`stage3` start the campaign at level 2/3; `--size` sets the window (e.g. 1920x1080); `--capture` saves a frame via GPU readback (screen capture is not permitted on the dev Mac)
- `uv run game --sandbox [--count N]`: the M2 model sandbox (N orbiting orbs)
- `uv run python -m bullethell.tools.playtest [--level N] [--seeds N] [--skill expert|player|novice] [--boss] [--power P]`: headless dodging bot plays a level and reports hits, trapped hits, peak bullets, time under its target and boss phase durations (balancing)
- `uv run python tests/bench_pools.py`: headless gameplay benchmark at the reference load (tick time, instance-row time, per-tick allocation) plus particle update/spawn cost
- `uv run build-assets [--force]`: rebuild shaders/meshes only
- `uv run pytest`: tests
- `tools/gen_uml.sh`: class diagram via `pyreverse -o mmd` into `docs/uml/`

## Hard rules
1. **No per-bullet or per-particle Python objects.** Bullets, particles and other bulk entities live in NumPy struct-of-arrays pools. Update with vectorized operations only; never loop over them in Python.
2. **No Python loops or method calls in per-frame hot paths that scale with entity count.** Python-level logic runs per pattern, per enemy (dozens) or per frame, never per bullet.
3. **Pools are the GPU instance buffers.** Upload the arrays directly; never pack Python objects into a buffer.
4. **Fixed timestep** gameplay at 60 Hz; rendering interpolates. Gameplay must be deterministic given a seed.
5. **All rendering goes through the `Renderer` ABC** in `render/`. Gameplay code never calls SDL GPU directly.
6. **Course requirements are mandatory** (see PLAN.md: OOP, inheritance, abstract classes, UML). Use them where they fit naturally (cold paths), never in hot paths.
7. Mac (Metal) is the primary dev platform. Every shader must compile to both SPIR-V and MSL before a change is done.
8. The game must run from a fresh clone with one command. Never add a dependency that needs a manual install step to *play* the game.

## Code style
- Type hints everywhere; `from __future__ import annotations`.
- `@dataclass(slots=True)` for small value types; ABCs via `abc.ABC`.
- NumPy arrays: explicit `dtype` (float32 for anything uploaded to the GPU), preallocated, never resized in the frame loop.
- Modules small and single-purpose. No global mutable state except the service objects passed through the `Game` context.
- Ruff for lint/format.

## Workflow
- Work milestone by milestone (PLAN.md §Milestones). Finish and verify one before starting the next.
- When a milestone touches rendering, run the game on Mac and report frame time.
- Keep PLAN.md's "Decisions log" updated when something is decided or changed.
- Project skills in `.claude/skills/` cover recurring tasks: adding shaders, bullet patterns, enemies, hot-path review and course deliverables.
