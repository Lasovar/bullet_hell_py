# bullet_hell_py: Design Plan

## 1. Vision
A top-down vertical space shooter (bullet hell). Gameplay is simple and readable; the presentation is not. Voxel-art ships, enemies and bullets rendered as real 3D meshes on a tilted camera; a procedural space background with nebulas, galaxies and twinkling stars; a heavy post-processing chain (bloom, CRT, chromatic aberration, hit blur, warp). 8-bit style audio.

Python sets the CPU budget, so the design pushes everything bulk or visual to NumPy (CPU, vectorized) and the GPU (shaders, instancing).

## 2. Course requirements (mandatory)
This is a Python course final project. The following must be visibly present and are checked at the end of every milestone:

- [x] Object-oriented design throughout (classes with clear responsibilities, encapsulation)
- [x] Inheritance hierarchies (at least the ones in §6)
- [x] Abstract base classes with polymorphic use (`Renderer`, `PostEffect`, `Scene`, `Pattern`, `Enemy`, `Widget`)
- [x] UML class diagram generated from the code (`tools/gen_uml.sh`, Mermaid output); the tidy-up in draw.io is the author's
- [x] Short design write-up explaining "objects for logic, arrays for bulk data" (`docs/report/design.md`)

OOP lives in cold paths (dozens of objects, per-frame or rarer). Hot paths are NumPy. These two never conflict.

Status after M8: ABC hierarchies in code are:
- `Renderer` (`SDL3GPURenderer`).
- `PostEffect` (`WarpBlurEffect`, `HitBlurEffect`, `ChromaticAberrationEffect`, `BloomEffect`, `TonemapEffect`, `CRTEffect`). The renderer runs them only through the base type.
- `Scene`: `SandboxScene`, `GameScene`, and `MenuScene`, which adds a second level: `TitleScene`, `OptionsScene`, `ScoresScene`, `PauseScene`, `GameOverScene`.
- `Pool` (`BulletPool`, `ParticlePool`, `ItemPool`).
- `Pattern` (`Ring`, `Spiral`, `AimedBurst`, `Converge`, `Petals`, `Wave`).
- `Enemy` (`Grunt`, `Turret`, `Boss`). `Enemy.step` is a template method around the abstract `update`, and `Boss` holds `Phase`s.
- `Movement` (`Hover`, `Patrol`, `Still`).
- `Widget`: `Label` (then `Hint`), `Button` (then `Choice`), `Menu`, `ScoreBoard`, `HealthBar`, `NameField`, and the HUD's `BossBar`, `PowerLevel`, `StageLabel`, `Banner`.
- `Audio` (`SDLMixerAudio`, `NullAudio`). Its `play`/`music`/`set_volume` are template methods around abstract backend primitives.

`tools/gen_uml.sh` generates `docs/uml/*.mmd` (the draw.io tidy is still to do). The write-up is `docs/report/design.md`: the objects/arrays split, the hierarchies (a Mermaid diagram of the main ones), and the evidence: `tests/bench_objects.py` (the same bullet work as objects and as arrays) and `tests/bench_pools.py`. `README.md` covers playing, controls, options, screenshots and the developer commands.

## 3. Tech stack and decisions

| Area | Decision | Why |
|---|---|---|
| Env/packaging | uv, `pyproject.toml`, `uv.lock`, Python 3.13 or newer (`.python-version` and `requires-python` say `>=3.13`) | One command; uv downloads Python itself |
| Platform layer | PySDL3 0.9.12b1 (pinned) + SDL 3.4.16 binaries from PySDL3-Build v3.4.16, fetched once into `.sdl3-bin/` by `render/sdl3/sdl.py` (SHA-256 checked; SDL3, image, mixer only) | ctypes wrapper for Win/Mac/Linux x64+arm64. Its own downloader is unpinned and its macOS SDL_ttf needs Homebrew, so we pin and filter the binaries (M0) |
| GPU API | SDL GPU, **Vulkan + Metal only** | No DXC/DXIL dependency. Windows uses Vulkan |
| Shader source | HLSL → DXC → `.spv`; SPIRV-Cross → `.msl` + reflection `.json` | Write once. PySDL3 ships no shadercross; DXC + SPIRV-Cross come with the LunarG Vulkan SDK (dev-only, outputs committed) |
| Bulk data | NumPy struct-of-arrays pools | C-speed updates; arrays double as instance buffers |
| ECS | **None.** Pools + plain classes | Python ECS libs store Python objects; no cache benefit |
| Bullet behaviour | Parametric per-bullet data + Python coroutine emitters | Per-pattern Python, per-bullet data |
| Art | MagicaVoxel `.vox` → meshes at build time, rendered as instanced 3D | Free rotation/banking, dynamic lighting, voxel shatter |
| Camera | Perspective, tilted ~20–30° from top-down; gameplay on a flat plane | Shows voxel sides; collisions stay 2D |
| Resolution | Native, with a render-scale setting (0.5–1.0) | Pixel count is GPU cost, not Python cost |
| Gameplay tick | Fixed 60 Hz, render interpolation | Determinism, consistent patterns |
| Audio | SDL3_mixer; 8-bit style SFX and chiptune music, synthesized with NumPy at start-up as placeholders; a WAV/OGG in `assets/audio/` replaces any of them | Bundled with PySDL3 |
| Fallback | pygame-ce + ModernGL renderer behind the same `Renderer` ABC | If lecturer rejects PySDL3 |

### Open questions
- Lecturer approval: PySDL3 vs pygame-ce + ModernGL. Build behind `Renderer` ABC so the answer changes one module.
- ~~Does PySDL3's bundled shadercross compile HLSL on macOS?~~ Resolved in M0: PySDL3 ships no shadercross binary at all. `build-assets` uses DXC (HLSL → SPIR-V) and SPIRV-Cross (SPIR-V → MSL) from the Vulkan SDK; players never need a compiler.
- ~~UI text: PySDL3's macOS SDL_ttf is unusable without Homebrew, so SDL_ttf is not loaded. The 8x8 bitmap font covers the dev overlay and the M3 HUD (drawn into the scene, through the post chain); decide whether menus need more (SDF atlas, self-contained SDL_ttf) in M7.~~ Resolved in M7: menus and HUD use the 8x8 bitmap font too (see Decisions log).
- ~~Playfield shape: default is a vertical playfield (~3:4) centered, HUD panels on the sides (classic layout). Revisit after M3 playtest.~~ Resolved after the M3 playtest: a wide 68 x 44 field filling a 16:9 screen under a one-line HUD strip (see Decisions log).

## 4. Running and building
- `run.sh` / `run.bat`: install uv if missing (official installer), then `uv run game`.
- `[project.scripts]`: `game = "bullethell.main:main"`, `build-assets = "bullethell.tools.build_assets:main"`.
- `game` calls the asset build first. The build is **incremental**: it hashes every source file (shader + includes, `.vox`) into `build/manifest.json` and only rebuilds what changed.
- Build outputs in `build/` are **committed**, so a fresh clone runs even without a shader compiler. Only shader authors need the LunarG Vulkan SDK (`dxc`, `spirv-cross` on PATH or under `$VULKAN_SDK/bin`); `game` only warns if they are missing.
- Dev mode (`uv run game --dev`): shader hot-reload on file change, debug overlay (frame time, pool counts, draw calls).

## 5. Repository layout
```
run.sh, run.bat
pyproject.toml, uv.lock, .python-version
CLAUDE.md
src/bullethell/
  main.py              # entry point: build assets, create Game, run
  game.py              # Game: owns services + SceneManager, main loop
  core/                # clock (fixed step), input, events, gamepads, matrices; scores, preferences (JSON)
  render/
    renderer.py        # Renderer ABC
    particles.py       # particle record layout (mirrored by particle.vert.hlsl)
    sdl3/              # SDL3GPURenderer, pipelines, buffers, render targets
    post/              # PostEffect ABC + effects, PostChain
    mesh.py            # mesh data, GPU upload
    camera.py
    shake.py           # screen shake (a camera offset)
  assets/              # loaders: shaders, meshes, audio, fonts; manifest
  gameplay/
    pools.py           # BulletPool (+ homing kind), ParticlePool (NumPy SoA)
    items.py           # ItemPool: power and score items
    power.py           # shot levels, volleys, homing shot style
    bosses.py          # the bosses' phases, boss_fight script
    emitters.py        # Emitter, scheduler, wait()
    turns.py           # Turns: a group of enemies takes turns to fire
    patterns/          # Pattern ABC + concrete patterns
    enemies/           # Enemy ABC + Grunt, Turret, Boss (+ Phase)
    player.py
    collision.py       # vectorized circle tests
    waves.py           # level/wave scripts
    levels.py          # Level (sky, script, song), campaign, STAGES
  scenes/              # Scene ABC, SceneManager; game, menus (title/options/scores), pause, game over
    effects.py         # Effects: sparks, glints and shatters from the world's tick events
  ui/                  # Widget ABC + widgets, the HUD, the dev overlay
  audio/               # Audio ABC, SDL3_mixer backend, synthesis, sounds, songs (tracker)
  tools/
    build_assets.py
    vox.py             # .vox parser
    mesher.py          # face culling, greedy meshing, baked AO
    playtest.py        # headless dodging bot: balancing report
assets/
  shaders/             # .hlsl (+ shared includes)
  models/              # .vox
  audio/               # optional .wav/.ogg overrides of the synthesized sounds and songs
  fonts/
build/                 # compiled .spv/.msl, meshes (.npz), manifest.json  (committed)
tools/gen_uml.sh
docs/PLAN.md, docs/uml/, docs/report/
tests/
```

## 6. Architecture

### Frame
```
poll input → fixed-step update (0..n ticks) → render(alpha)
update: scene.update(dt) → emitters resume → pools.update → collisions → spawn/despawn
render: background → opaque voxel instances → emissive/bullets → particles → post chain → UI → present
```

### Class hierarchies (course showcase, cold paths)
- `Renderer(ABC)` → `SDL3GPURenderer`, (fallback) `ModernGLRenderer`
  - interface: `begin_frame()`, `draw_background(params)`, `draw_instances(mesh, stream, count, first=, outline=)`, `draw_particles(mesh, stream, count, time)`, `post_process(chain)`, `draw_ui(...)`, `end_frame()`
- `PostEffect(ABC)` → `BloomEffect`, `WarpBlurEffect`, `HitBlurEffect`, `ChromaticAberrationEffect`, `CRTEffect`; `PostChain` composes them
- `Scene(ABC)` → `GameScene`, `SandboxScene`, `MenuScene` → `TitleScene`, `OptionsScene`, `ScoresScene`, `PauseScene`, `GameOverScene`; `SceneManager` is a stack
- `Enemy(ABC)` → `Grunt`, `Turret`, `Boss` (`Boss` has `list[Phase]`; each `Phase` has a `Movement(ABC)` → `Hover`, `Patrol`, `Still`)
- `Pattern(ABC)` → `Ring`, `Spiral`, `AimedBurst`, ... each produces an emitter coroutine
- `Widget(ABC)` → `Label` → `Hint`, `Button` → `Choice`, `Menu`, `ScoreBoard`, `HealthBar`, `NameField`, HUD `BossBar`/`PowerLevel`/`StageLabel`/`Banner`
- `Pool` base → `BulletPool`, `ParticlePool`, `ItemPool` (encapsulates arrays; `spawn`, `update`, `kill`, `instance_view`)
- `Audio(ABC)` → `SDLMixerAudio`, `NullAudio` (template methods: throttling and volumes in the base, mixer calls in the backend)

### Bullet pools (hot path)
Struct-of-arrays, fixed capacity (e.g. 8192 enemy bullets, 1024 player bullets), float32:
`pos(N,2) angle speed accel ang_vel radius age lifetime damage mesh_id color(N,4) emissive alive(bool) kind(uint8)`
plus an optional scheduled change: `change_at`, `new_speed`, `new_ang_vel`, `aim_flag`.

- update: vectorized `ang += ang_vel*dt; speed += accel*dt; pos += speed*[cos,sin]*dt; age += dt`, then masked application of scheduled changes, then masked kind-specific updates (homing, bounce).
- spawn: free-slot index stack; spawning a ring of 64 = one slice write.
- despawn: masked `alive=False` (out of bounds, lifetime, hit) and push slots back.
- render: build instance data from alive slots with NumPy (`np.flatnonzero(alive)` + fancy indexing) into a preallocated float32 buffer, upload once per pool per frame.

### Emitters and patterns
Patterns are Python generator coroutines run by a scheduler once per tick:
```python
def spiral(e: Emitter):
    angle = 0.0
    for _ in range(120):
        e.ring(count=6, speed=90, angle=angle, ang_vel=0.4)
        angle += 0.25
        yield wait(3)  # ticks
```
Emitter helpers (`ring`, `fan`, `aimed`, `line`) write directly into the pool. Coroutines can `yield wait(n)`, `yield until(cond)`, and spawn child emitters.

### Collision
- Player vs enemy bullets: one vectorized distance test per tick. Long bullets (needles) are capsules along their heading. The player's hitbox is the fuselage, drawn as a glowing core, so what you see is what collides.
- Player bullets vs enemies: N×M broadcast (M is small). Add a uniform grid only if profiling demands it.
- Graze detection for free from the same distance array.

### Voxel pipeline
- `.vox` parser (chunk format) → dense voxel grid + palette.
- Mesher: cull hidden faces, greedy-merge coplanar same-colour faces, bake per-vertex ambient occlusion.
- Vertex: position, normal, color, AO, emissive flag. Palette entries flagged emissive (by MagicaVoxel material or a naming convention) render >1.0 for bloom.
- Saved as `.npz` in `build/meshes/`.
- Shader: one lit pipeline (directional + ambient + AO), instanced. Up to a handful of dynamic point lights (bullets/explosions nearby) as uniforms.
- **Shatter**: on enemy death, spawn one particle per surface voxel (position + colour from the voxel grid) with outward random velocity; rendered as instanced cubes. As built (M6): the mesher exports each model's surface voxels into its `.npz`, and the player's ship shatters too; see the Decisions log.

### Background (procedural, full-screen shader)
- 3–4 hashed star layers with parallax by `distance * layer_speed`; per-star twinkle `sin(time*freq + hash)` on brightness/size.
- Stars drawn as short segments along scroll direction with length ∝ `speed * layer_depth` (trails for free, streaks during warp).
- Nebula: fbm noise, slow drift, per-level palette.
- Occasional distant galaxy (procedural spiral or texture) drifting past.
- Optional mid layer of voxel asteroids/debris at parallax speed.
- As built (M4): every layer is a plane below the play plane, hit by each pixel's view ray, so parallax and perspective come from depth and the tilted camera; see the Decisions log.

### Warp transition
One `warp` scalar 0→1→0 on an easing curve drives: scroll speed, star streak length, directional motion blur (excluding player), chromatic aberration, bloom intensity, white flash at peak (hides level/palette switch). Gameplay: clear bullets, player invulnerable, ease player to center. M4 built the scalar, scroll speed, streaks and flash; M5 added the blur, aberration, bloom boost and a camera rumble.

### Post chain (order)
1. Scene into RGBA16F HDR target at render scale
2. Warp directional blur
3. Hit blur / chromatic aberration pulses (driven by events)
4. Game UI text is drawn here, so bloom, tonemap and CRT apply to the HUD but the blurs never smear it (the dev overlay is drawn after the chain, crisp)
5. Bloom: threshold → downsample chain with blur → additive upsample
6. Tonemap
7. CRT last: low-res signal → brightness-dependent beams, misconvergence, aperture grille, halation, curvature, glitches; toggleable in options
Screen shake: camera offset with decaying noise, not a post pass. Effects with nothing to do this frame (no warp, no recent hit) are skipped.

### Player power (M7, user request)
Touhou 6 / Chicken Invaders style progression:
- The main shot starts small. Destroyed enemies drop power items that drift down; flying into one collects it and raises the shot's power level (more streams, wider, more damage). Losing a ship drops some power.
- Part of the weapon homes (Touhou's blue shots): homing shots steer, rate-limited, and hit for less, so a cornered player still deals damage, while the most damage still comes from sitting right under an enemy with the straight shots. (M8, user playtest: they go for enemies the straight shots cannot reach first, not the nearest; see below.)
- Hot path: items are another NumPy pool (`ItemPool(Pool)`); homing is vectorized over the shot pool (nearest enemy from a shots x enemies distance matrix: hundreds x dozens), never a loop per shot.
- As built (M7): `gameplay/power.py` holds the levels and volleys.
  - Power runs 0–80, with shot levels at 8, 24, 48 and 80.
  - Level 0 is two thin streams. Level 1 adds two homing shots, level 2 makes it four streams, level 3 four homing shots, level 4 six streams.
  - Focus narrows the straight streams; homing shots ignore it.
  - Homing shots (`BulletPool.KIND_HOMING`) fly at 85 u/s, turn at most 9 rad/s, and hit for 0.8 against 1.0 for the straight shots (M7: 7 rad/s and 0.4).
  - Targets (M8): first the nearest enemy outside the straight shots' column (`HOMING_LANE`, 6 units either side of the ship) on the shot's own side, then the nearest outside it on the other side, then the one in front. Homing shots launch up and outwards (1.0 rad off vertical; 0.8 and 1.4 at four shots), towards where they are wanted.
  - Drops: a grunt drops one power item, plus a score item 35% of the time. A turret drops 2 power, 1 big power (+8) and 4 score items. A boss drops 4, 3 and 16.
  - Items pop up and settle for 20 ticks, then fall. They fly to the ship within 6 units, or all of them while the ship is above 35% of the field's half height (or warping).
  - Score items are worth 100–500, by the ship's height. At full power, power items give 50 points per power point.
  - Extra ships (extends) at 30,000, 80,000 and 150,000 points, then every 100,000; at most 8 ships (2026-12-10, see Decisions log).
  - Losing a ship costs 16 power and throws 5 items back.

### Particles
Start with analytic GPU particles: position = f(spawn params, t) computed in the vertex shader, CPU only appends spawn records. Compute-shader particles (SDL GPU supports compute on Vulkan and Metal) are a stretch goal.
As built (M6): `ParticlePool` rows are the spawn records (`render/particles.py`) and the instance buffer; `particle.vert.hlsl` evaluates drag, acceleration, shrink, cooling glow and tumble or velocity-aligned stretch, and reuses `lit.frag`. `scenes/effects.py` spawns hit sparks, graze glints, kill sparks with a fireball, and shatters, from `World.events`.

## 7. Performance budget
- Target 60 fps on a mid-range laptop at 1080p, render scale 1.0.
- Python update budget per tick: < 6 ms with 5k enemy bullets + 500 player bullets + 50 enemies.
- Draw calls: one per mesh type per pass (instanced). Target < 50 per frame.
- The debug overlay shows tick time, render time, pool counts and draw calls; every milestone reports these.

## 8. Milestones
Each ends with: runs on Mac via `./run.sh`, frame-time numbers reported, course checklist reviewed, Decisions log updated.

- **M0 Spike (decision gate):** uv project + run scripts; SDL window on Mac; GPU device with SPIRV|MSL; compile one HLSL shader through PySDL3 shadercross (record whether HLSL works on macOS); draw 5,000 instanced cubes from a NumPy array; one full-screen post pass (simple CRT). Report frame time. **Stop and report before M1.**
- **M1 Core:** `Game`, fixed-step clock, input mapping, `SceneManager` + `Scene` ABC, `Renderer` ABC + SDL3 implementation skeleton, incremental asset build with manifest, dev overlay, shader hot-reload.
- **M2 Voxel pipeline:** `.vox` parser, mesher (cull + greedy + AO), mesh upload, lit instanced pipeline, emissive, tilted camera. Test with 2–3 placeholder models.
- **M3 Gameplay core:** player movement/focus mode/shooting, `BulletPool`, emitter scheduler + 4 patterns, collision, 2 enemy types, one wave script, lives/score.
- **M4 Background + warp:** starfield, nebula, galaxy, parallax, warp transition between two levels.
- **M5 Post chain:** HDR target, bloom, hit blur, chromatic aberration, CRT, screen shake, options toggles.
- **M6 Particles + shatter:** analytic particles, hit sparks, voxel shatter on death.
- **M7 Content + UI + audio:** menus, HUD, scoreboard (local high scores in JSON), boss with phases, 2–3 levels, SFX and music, player power (item drops, shot levels, homing shots; §6).
- **M8 Polish + deliverables:** balancing, UML generation, design write-up, README with screenshots, final cross-platform check (Mac + Linux/Windows on Vulkan).

## 9. Testing
- Unit tests for: `.vox` parser, mesher (face counts on known shapes), pool spawn/kill/free-list invariants, collision math, emitter scheduler timing, asset manifest incremental logic.
- Headless pool/pattern benchmark (`tests/bench_pools.py`) to track update cost per tick.

## 10. Decisions log
- 2026-12-08: PySDL3 + SDL GPU chosen; Vulkan + Metal only (no D3D12).
- 2026-12-08: No ECS; NumPy pools for bulk entities, plain classes for the rest.
- 2026-12-08: Bullets are parametric data; patterns are Python coroutines; gameplay bullets stay on CPU, particles go GPU.
- 2026-12-08: Voxel art authored in MagicaVoxel, rendered as real instanced meshes; pre-rendered sprites only as a pure-pygame fallback.
- 2026-12-08: uv for one-command setup; compiled assets committed.
- 2026-12-08: Smooth (not pixel-snapped) procedural background; native resolution with render scale.
- 2026-12-08 (M0): PySDL3 ships no SDL_shadercross (PySDL3-Build has no build step for it). Shaders compile HLSL → DXC → SPIR-V → SPIRV-Cross → MSL with the LunarG Vulkan SDK, dev-only; MSL uses SPIR-V binding decorations as Metal indices (matches SDL for uniform buffers + sampled textures; storage buffers need a remap first).
- 2026-12-08 (M0): PySDL3's own binary download is unpinned, and on macOS its libSDL3_ttf links Homebrew harfbuzz/freetype, so `import sdl3` crashes without Homebrew. We fetch PySDL3-Build v3.4.16 ourselves (SHA-256 pinned) into `.sdl3-bin/` and load only SDL3, SDL3_image, SDL3_mixer. All code imports SDL via `bullethell.render.sdl3.sdl`.
- 2026-12-08 (M1): `Renderer` takes bulk data as registered instance streams: `create_instance_stream(array)` once, `draw_instances(mesh, stream, count)` per frame. The renderer uploads each drawn stream once per frame (one memmove + one copy command) and encodes everything into one command buffer in `end_frame`.
- 2026-12-08 (M1): Interpolated state is stored as component rows `(k, N)` (x, y, z, ...), lerped per component into the instance columns. That is about 9x faster than lerping `(N, 3)` views, whose 3-element inner loops are dominated by per-row overhead. M3 pools follow this layout.
- 2026-12-08 (M1): Colours stay saturated (user request). `TonemapEffect` (exposure, saturation 1.2, hue-preserving highlight shoulder, sRGB encode) is separate from `CRTEffect`. The CRT keeps brightness constant across scanlines and adds a slow hum bar and an occasional glitch band rolling top to bottom every 6–14 s. Glitches are scheduled on the CPU with their own RNG (visual only, outside gameplay determinism); gameplay can call `trigger_glitch()`.
- 2026-12-08 (M1): Dev/UI text is a public-domain 8x8 bitmap font (font8x8) drawn as instanced quads after the post chain, so it is crisp and not CRT-warped. It may also cover the M7 HUD; the open question stays open until then.
- 2026-12-08 (M1): Scenes count their own ticks (gameplay time = ticks x 1/60), so pause freezes them and runs replay identically for a seed.
- 2026-12-08 (M1): Frame pacing on the dev Mac's 144 Hz external display tracks GPU load (light scenes miss vsync, likely GPU clock scaling). CPU busy is under 1.6 ms. Frame stats now time event polling separately (macOS live resize blocks inside it). Re-check pacing once M4/M5 add real GPU load.
- 2026-12-08 (M1, user feedback): The CRT emulates a low-res tube instead of overlaying lines. The scene still renders at native resolution; `CRTEffect` box-filters it into a `lines`-tall signal (default 240, never more than the screen's pixel rows). It then rebuilds the picture with Gaussian beams whose width grows with brightness (unit energy, so average brightness is kept), red/blue misconvergence, an aperture grille, glass halation from a half-res blur, rounded glass and curvature. Glitches: a big rolling band every 3–7 s, quick irregular micro-glitches (about 1.4/s, 1–9 lines, 1–6 frames) and an occasional sync wobble. F2 still shows the sharp native image. `PostEffect` is now multi-pass (`PostPass` list, per-pass sizes and cached targets, structured-dtype uniform blocks), which M5 bloom reuses.
- 2026-12-08 (M2): `.vox` import reads `SIZE`/`XYZI`/`RGBA`/`MATL` and uses the file's first model (multi-model scenes are not merged). Model convention: nose towards +y, z up, one voxel = one model unit, centred on its bounding box; world size comes from the instance `scale` (ships use 0.3 world units per voxel). Emission comes from MagicaVoxel `_emit` materials: `_emit x 2^_flux x 2`.
- 2026-12-08 (M2): The mesher culls hidden faces and bakes 0fps-style vertex AO (4 levels) with NumPy. Its greedy merge joins same-colour faces only when all four corners share one AO level, so AO gradients never stretch. Quads split along their brighter diagonal. Output is `build/meshes/<name>.npz` with 12-float vertices `[pos, normal, linear rgb, ao, emission, -]` and uint16 indices. Placeholder models: player 376 triangles, drone 414, orb 172. The mesh digest includes the parser/mesher source, so mesher changes rebuild every mesh; output is byte-for-byte deterministic.
- 2026-12-08 (M2): Instance rows are 12 floats `[x, y, z, scale, yaw, pitch, roll, flash, r, g, b, emission]` (`render/instance.py`), shared by every lit mesh and by the M3 pools. Rotation is applied roll, then pitch, then yaw, in the vertex shader. One `lit` pipeline handles every mesh: sun with AO, sky/ground hemisphere ambient x AO, rim light, up to 4 point lights (`Renderer.set_lighting`), emission and hit flash.
- 2026-12-08 (M2): Meshes are looked up by name through `MeshLibrary` (`Services.meshes`). `--dev` hot-reloads models as well as shaders: saving a `.vox` re-meshes it and swaps the GPU buffers in place (`Renderer.update_mesh`). Placeholder models are generated by `python -m bullethell.tools.placeholders` and are meant to be replaced with real MagicaVoxel art.
- 2026-12-08 (M3): `BulletPool` follows §6: one 1-D float32 array per field (x, y, angle rows plus their previous tick for interpolation), a free-slot stack that hands out low slots first, a high-water mark so updates run over `[:high]`, and `live = np.flatnonzero(alive)` once per tick. Ages, lifetimes and `change_at` are integer ticks; speed never drops below 0, so "brake, then aim" needs no special kind. Each tick the pool gathers its live bullets, grouped by mesh, into its own instance array (the GPU stream); one upload per pool and one draw per mesh via `draw_instances(..., first=)` offsets. Measured at the reference load (5000 bullets, 500 shots, 50 enemies): `World.step` 0.31 ms/tick (p99 0.41), instance rows 0.21 ms; the only per-tick temporaries are NumPy index arrays (at most ~110 KiB, freed in the tick).
- 2026-12-08 (M3): Scripts (patterns, enemy fire loops, stage scripts) are generators run by one `Scheduler`: `start` runs the first step at once, `wait(n)` resumes exactly n ticks later, `until(cond)` is checked from the next tick, and tasks run in start order (deterministic). Every task has an owner; an enemy's tasks are cancelled the tick it is destroyed or leaves. Bullets it already fired keep flying.
- 2026-12-08 (M3): Playfield 40 x 52 world units (the §3 vertical ~3:4 default), centred, HUD text in the side panels. `Camera.fit` frames it in closed form for any aspect. The field of view went from 45° to 30°: same tilt, much less keystone (45° made the top edge 30% narrower than the bottom). Lit draws are clipped to the field in world space (`Renderer.set_clip_rect`, a second fragment uniform block), so enemies slide in from behind the frame. Enemy bullets fly at z = 1 above the ships, level with the player's focus-mode hitbox dot, so what overlaps on screen is what collides.
- 2026-12-08 (M3): Rules: 3 ships; a hit costs a ship, clears every enemy bullet, gives 2.5 s of blinking invulnerability and fires the CRT glitch. Hitbox radius 0.22 (bullets 0.2–0.3, smaller than they look); bullets passing within 1.6 graze once each for 20 points. Grunt 100, turret 1000, stage clear 5000. Enemies cannot be hit outside the field. The bomb (`Action.BOMB`) is not part of M3 and stays unbound to gameplay.
- 2026-12-08 (M3): `TextBatch` caches glyph layouts by their arguments: the HUD cost 0.18 ms/frame re-laying the same strings and now costs 8 µs. `Renderer.release_instance_stream` frees a stream (a restarted run creates new pools).
- 2026-12-08 (M3, user playtest): Game UI text goes through the post chain (reverses the M1 entry for the HUD only): `draw_text` writes linear colour into the HDR scene after the 3D draws, so bloom, tonemap and CRT treat it like the rest of the picture. `draw_text(..., overlay=True)` keeps the dev overlay after the chain, crisp. UI is laid out in UI pixels of a 240-line screen (`render.text.UI_LINES`), so one glyph row spans 8 scanlines at any resolution.
- 2026-12-08 (M3, user playtest): Playfield 68 x 44 (was 40 x 52, "not a mobile game"): it fills a 16:9 screen under a one-line HUD strip. `Camera.fit` takes per-edge margins (closed form when height-bound, bisection when width-bound).
- 2026-12-08 (M3, user playtest): Hitboxes match what is drawn (the 0.22 hitbox was invisible and confusing). Player hitbox 0.75, the fuselage, drawn as a glowing red core level with the enemy bullets (brighter in focus mode); a thin ring was tried first and vanished against the hull at 240 lines. Orbs collide at their visible radius (0.45); needles are capsules (radius 0.24, half-length 0.36) along their heading. Graze radius 2.1. Bullets 1.6–2x faster (15–24 u/s, fewer per volley) so they fall behind the player instead of drifting with it; player shots 90 u/s. `World.step` at the reference load: 0.45 ms/tick (was 0.31, the capsule test).
- 2026-12-08 (M3, user playtest): The ship's body shows its motion: it banks and yaws into sideways movement, pitches nose-down/up when moving forward/back, and its two engine flames (point light included) grow when flying forward and shrink when braking. Pose eases towards its target each tick and is interpolated for rendering.
- 2026-12-08 (M3, user playtest): The CRT curvature is a real lens on the whole picture, now visible because the field reaches the screen edges: curvature 0.1 (was 0.07) bows the field's bottom edge by ~2% of the screen height between centre and corners (11 px at 720p before, 15.5 now), in step with the curved glass, while the centre stays undistorted so controls still map directly.
- 2026-12-08 (M4): The sky is two full-screen passes (`Renderer.draw_background(BackgroundParams)`), all procedural. Each pixel's view ray (inverse view-projection) hits planes below the play plane: four star layers at 25/70/160/360 units, a galaxy plane at 560 and a nebula plane at 700. Every plane scrolls by the same distance flown, so parallax and the tilted perspective come from depth alone, matching the 3D world. Stars: at most one per hashed cell, density clustered by a coarse noise, sizes in UI pixels (about one CRT scanline), twinkle, trails behind them of length speed x 1/30 s (a bright head, the trail dimmer as it lengthens). Nebula: twice domain-warped value-noise fbm in three palette colours. Galaxies: a procedural two-arm spiral with a warm core in some slots of 450 units of scroll. A level's look is a `Sky` (colours, strengths, seed); levels name theirs (`scenes/skies.py`), so gameplay holds no render types.
- 2026-12-08 (M4): The nebula renders at 1/4 of the scene size per axis into its own target, sampled bilinearly by the stars/galaxy pass. Full resolution it cost 1.2 ms of GPU per frame at 1080p on the M5 Pro (measured by additive overdraw, since Apple's tile-based GPU drops covered opaque overdraw); now the whole sky costs about 0.14 ms. CPU per frame: `draw_background` 1 µs.
- 2026-12-08 (M4): The warp is gameplay state (`gameplay/warp.py`), a pure function of the tick so it is deterministic and smooth at any frame rate: 3.5 s, eased 0→1→0, speed up to 61x cruise (8 u/s) as amount³, level and campaign loop switch on the peak tick under a white flash (`TonemapEffect.flash`, added before the shoulder). `World.warp_to(level)` clears bullets and shots; the player cannot shoot or be hit and glides back to its spawn point with full thrust. The campaign (`levels.py`) runs `LEVELS` in turn with a warp between each and loops; level 2 ("Ember Drift") is new. HUD shows `STAGE loop-level`. `--stage warp` is a no-enemy warp loop for captures/benchmarks; `--size WxH` sets the window. The voxel debris layer stays optional (not built).
- 2026-12-08 (M4): Measured at 1080p (M5 Pro, 144 Hz): stress stage CPU busy 1.9 ms/frame (update 0.45, render CPU 1.3), uncapped 270 fps; stage 1 CPU busy 1.0 ms; warp stage 1.0 ms. `World.step` at the reference load 0.45 ms (unchanged). fps still tracks GPU clocks (see the M1 entry), so CPU columns are the comparable numbers.
- 2026-12-08 (M4, user playtest): Everything was too big and too close. The playfield grew 1.5x to 102 x 66 world units while ships, bullets and bullet speeds kept their world sizes, so on screen everything is two-thirds the size, enemies sit further from the player and bullets take 1.5x longer to cross (they read as a pattern before they arrive). The sky's planes, cells and cruise speed (12 u/s) scaled with the camera distance (84 → 126), so it looks the same. Player 42 / 17 u/s (focus), shots 120 u/s. Enemies enter over 75 ticks.
- 2026-12-08 (M4, user playtest): Nothing is clipped at the field's edge any more (supersedes the M3 clip-rect entry): the field only holds the player in, and is drawn as faint dotted lines with corner brackets. Bullets and enemies fly on off the screen. `Playfield.view` (fixed world numbers, so runs stay deterministic at any window size) covers what a 16:9 or 16:10 screen shows; things despawn 3 units beyond it, enemies enter from above it and can only be hit inside it. On 4:3 or 21:9 screens bullets vanish just inside the edge. The stress stage's turrets rest 42 ticks (was 20) to keep the reference load at ~5200 bullets.
- 2026-12-08 (M4, user playtest): Player hitbox radius 0.5 (was 0.75), 1.1 units behind the ship's centre (the core shows it), graze radius 2.0 around it; aimed bullets aim at it. Orbs radius 0.4 (scale 0.18), needles radius 0.21 / half-length 0.33 (scale 0.155). Headless reference load: `World.step` 0.35 ms, instance rows 0.22 ms.
- 2026-12-08 (M5): The post chain runs warp blur → hit blur → chromatic aberration → bloom → tonemap → CRT (the §6 order had bloom first). The game UI is drawn into bloom's input (`PostEffect.ui_layer`; the tonemap's when bloom is off), which keeps the M3 decision that bloom, tonemap and CRT treat the HUD like the picture, while the blurs and the colour split never smear the score.
- 2026-12-08 (M5): Gameplay drives the post effects through one `PostSignals` (warp, flash, hit pulse, player's screen position) that the chain shares with every effect; `Game` resets it each frame and `GameScene` fills it while rendering. The warp's flash moved there from `TonemapEffect`. An effect whose signal is ~0 is `idle()` and skipped, so the blurs and aberration cost nothing outside warps and hits.
- 2026-12-08 (M5): Bloom is a 5-level chain at 1/2 … 1/32 of the scene: soft-knee threshold (0.9) with Karis weighting on the first downsample (no flicker from small bright bullets), 13-tap downsamples, tent upsamples blended level by level (scatter 0.7), added at 0.45, up to 2.2x at full warp. Warp blur: 16 taps along the stars' fan, 0.09 uv x warp², fading out near the ship. Hit blur: radial zoom on the ship, 5% of the distance x pulse; the pulse decays as exp(-ticks/10) from the hit. Aberration: radial colour split of 2.2% x pulse + 2% x warp at the screen edge.
- 2026-12-08 (M5): Screen shake is a trauma model (`render/shake.py`): offset = trauma² x 2.2 world units x smooth value noise at 20 Hz, trauma decays 1.6/s. A hit adds 0.7, a kill 0.1 + points/2500 (at most 0.5), and the warp holds a rumble of 0.35 x amount. It moves the camera target only, with its own RNG, so gameplay stays deterministic.
- 2026-12-08 (M5): Effect toggles: `Settings.effects_off` with names from `EFFECT_OPTIONS` (bloom, blur, aberration, shake, crt), set by `--no a,b`; each effect class names its `option`, so `Game` switches them without knowing the types. The tonemap is always on. Dev keys: F5 bloom (F2 CRT as before). The options menu that sets these comes with the M7 widgets.
- 2026-12-08 (M5): Measured at 1080p on the M5 Pro. GPU cost per effect, from the slope of frame time with K stacked copies (K = 8…24, beyond the compositor's ~4 ms floor): bloom 0.6 ms (always on), warp blur 0.65 ms (warps only), hit blur 0.4 ms and aberration 0.27 ms (about 0.5 s after a hit). CPU: bloom's 10 passes add 0.19 ms of render CPU at the stress load (1.10 → 1.29 ms); stress CPU busy 1.5 ms, uncapped 250 fps; `World.step` 0.35 ms (unchanged). At 4K the GPU costs scale about 4x; `--render-scale` is the lever if a slower GPU needs it.
- 2026-12-08 (M5, user playtest): Bloom threshold 0.25 and knee 0.25 (were 0.9 / 0.5), intensity 0.7 (was 0.45), so the whole picture glows a little, as if the screen emits light. A lower threshold alone barely changed anything (the mid-tones are dim); the intensity is what lifts them. Bullets stay crisp.
- 2026-12-08 (M5, user playtest): Kills now visibly jolt the camera: a kill raises trauma to 0.36 + points/6000 (max 0.5) with `ScreenShake.kick`, which does not stack, so a burst of kills stays slight (about 1 CRT line for a grunt, 2 for a turret at 1080p; before, trauma² made it under a pixel). The last ship's hit adds full trauma (35 px at 1080p).
- 2026-12-08 (M5, user playtest): Losing the last ship no longer freezes the world on that tick (the shake and impact never played): `World` plays on for `DEATH_DELAY` = 60 ticks, then `game_over` turns true and the game-over screen appears. The delay is in world ticks, so pausing holds it. While paused or on the game-over screen the picture is still: no shake offset, no impact pulse (it had stayed at full strength behind the game-over screen).
- 2026-12-08 (M6): Particles are analytic. A record is 20 float32 (80 B, five float4 rows: spawn position + size, velocity + drag, acceleration + spin, birth + life + stretch + glow, linear rgb + seed; `render/particles.py`). `particle.vert.hlsl` computes each particle's state from its record and the time: position p0 + v0(1 − e^(−kt))/k + at²/2, size x (1 − f²) over its life f, glow x (1 − f)². Sparks (stretch > 0) point along their velocity and lengthen with speed; everything else tumbles about an axis hashed from its seed. The pipeline is `particle.vert` + `lit.frag`, so particles are lit, AO'd and glow like any voxel, drawn as the built-in cube after the lit draws.
- 2026-12-08 (M6): `ParticlePool(Pool)` holds the records in one `(capacity, 20)` array that is also the GPU instance stream (uploaded as it is, one draw for every particle). The CPU writes a record once, at spawn (vectorized, per field), and `update` only advances the pool's tick, frees expired slots and shrinks `high`, without an index array. Expired rows inside `[:high]` draw as nothing in the shader. `Renderer.draw_particles(mesh, stream, count, time)` replaces the §6 `draw_particles(pool)`: the renderer sees a stream like any other, plus the pool's clock (`tick - 1 + alpha`, interpolated like the rest of the frame).
- 2026-12-08 (M6): Effects are visual only. `World.events` reports where shots hit (`hits`, `(2, k)`), where bullets grazed (`graze_points`), which enemies died (`destroyed`) and the ship's pose on the tick it was hit (`player_pose`, taken before it respawns); the point arrays are views into preallocated buffers. `Effects` (`scenes/effects.py`, owned by `WorldView`) turns them into particles with its own RNG, so gameplay stays deterministic. Presets are frozen dataclasses: `Burst` (hit sparks sprayed back down in the shot's colour, graze glints, kill and death sparks, a fireball of big hot cubes that flares through the bloom) and `Shatter`.
- 2026-12-08 (M6): A shatter throws one cube per *surface* voxel (hidden ones never show): the mesher exports `[centre, linear rgb, emission]` per surface voxel into each mesh's `.npz` (`MeshLibrary.voxels`), and `Effects.shatter` poses them with the ship's last instance row (scale, yaw/pitch/roll, position, tint), flying outward plus the ship's own velocity, popping towards the camera, glowing hot, tumbling and sinking away (grunt 133 cubes, turret 362, player 161). The player's ship shatters too when it loses a ship. `rotation()` moved to `render/instance.py` (shared by the view and the shatter).
- 2026-12-08 (M6): Measured on the M5 Pro. Headless (`tests/bench_pools.py`): 17,124 particles alive (1 shatter + 30 hits a tick), `update` 0.025 ms and spawning 0.075 ms per tick; ten turrets shattering in one tick 1.0 ms (a one-tick spike, inside the 6 ms budget). `World.step` at the reference load 0.35 ms (unchanged). A full pool (32,768) at 3456 x 2112 keeps the frame on the compositor's ~4 ms floor; render CPU 0.26 → 0.31 ms. Spawns allocate small temporaries per event (a burst over a tick's hits, a shatter per ship), never per particle. Metal and Vulkan (MoltenVK) captures match.
- 2026-12-08 (M6, user playtest): Readability has a hierarchy: enemy bullets, then enemies, then the player's own shots, then the sky. Enemy bullets blended into the nebula (same hues, similar brightness, softened by the CRT), so glow now turns white-hot: in `lit.frag`, emission past 1.2 runs towards white (up to 85%) on the faces turned to the camera, while faces turned away keep the colour. A bullet reads as a white core in a coloured ring, which no coloured backdrop matches. Bullet emission 1.6 (orbs) / 1.8 (needles), was 0.5 / 0.6; the needle model shows its core along its top. Sparks, flames and hot debris burn white at the centre by the same rule. The player's hitbox core keeps its red through an HDR colour, below the threshold.
- 2026-12-08 (M6, user playtest): The player's shots were the brightest thing on screen; now they are dim, thin and cool: colour (0.13, 0.26, 0.5), scale 0.15 (was 0.2), no instance emission, the shot model's glow 0.5 (was 1.0), and the rim light skips glowing surfaces (it turned thin glowing things pale). Hit sparks are dim and blue (emission 1.1, below white-hot). The shot hitbox is unchanged.
- 2026-12-08 (M6, user playtest): Enemies are outlined: `Renderer.draw_instances(..., outline=w)` also draws an inverted hull, the mesh pushed out from its centre by `w` world units with front faces culled (`outline.vert/.frag`, before the lit draws, near-black with a trace of the tint). Enemies get 0.4 (about 1.4 CRT lines). Bullets were tried too, but under the CRT the rim barely showed once they were white-hot, and it doubled their vertex work, so they get none. Placeholder enemies now have light armour on top (grunt plates pale pink, turret ivory, were mid pink and violet like the sky), so they are lighter than any backdrop; rim light 0.9 (was 0.5), whiter. Real MagicaVoxel art should keep the rule: light upper surfaces, dark undersides, a hot emissive eye.
- 2026-12-08 (M6, user playtest): Kills jolt the view: `ScreenShake.punch(amount, t)` snaps the camera `amount` world units in a random direction and springs back (decay 0.07 s, 9 Hz, gone after 0.4 s). Unlike trauma noise, which can sit near zero just then, it is always seen. A kill punches 0.5 + points/2000 (grunt 0.55, about 2 CRT lines; turret 1.0), replacing the trauma kick; a hit adds a 1.2 punch to its trauma, and the last ship 1.8. Each explosion also lights the ships around it for 16 ticks (a point light, newest three, after the engine light).
- 2026-12-08 (M6, user playtest): A wave is over only when it is shot down. Grunts that reach the end of their curve (off the screen) turn round and fly it back 50 ticks later, again and again, until destroyed (`Grunt.passes` limits it; tests use 1). Turrets hold their position until destroyed (`hold` now defaults to `None`; a set hold still withdraws). The stage scripts' "until no enemies" therefore waits for real kills. Grunts take 4 hits (was 10).
- 2026-12-08 (M6, user playtest): Movement was already normalized (diagonals x 1/√2). Measured on screen at 1080p, every direction moves 510–725 px/s depending on where the ship is (vertical a little slower: the tilt foreshortens it), diagonals never faster. Flying up feels faster because the stars stream down past the ship (12 u/s of scroll against 42 u/s of ship), so no change.
- 2026-12-08 (M6, user playtest): Measured: `World.step` at the reference load 0.35 ms (unchanged); stress stage render CPU 0.33 ms (0.32 before), frame still on the ~4 ms compositor floor. Metal and Vulkan captures match.
- 2026-12-09 (M7): Menus and HUD use the 8x8 bitmap font: it suits the CRT look, needs no dependency, and every glyph pixel lands on a scanline (layout in UI pixels of the 240-line screen). Extra glyphs fill the font's empty slots: a solid block (panels, bars), partial bars, the menu arrow, a ship and a diamond. Translucent panels are block glyphs with premultiplied alpha. Overlays (pause, game over) dim what is below by 85%: the bullets glow far above white in HDR, so a lighter dim left them bright.
- 2026-12-09 (M7): The game opens on a title screen over the drifting sky (START, HIGH SCORES, OPTIONS, QUIT); `--stage` skips it.
  - Options switch the effects (bloom, motion blur, colour split, screen shake, CRT) and the music and sound volumes, live. They are saved in `options.json`; the command line's `--no` adds to them for that run.
  - High scores keep the best ten in `scores.json`. The table starts with defaults to beat (50,000 down to 2,500), and ties rank below.
  - A run that makes the table asks for a three-letter arcade name at game over. The last name typed is offered again.
  - Pause offers RESUME / OPTIONS / QUIT TO TITLE; game over offers RETRY / HIGH SCORES / TITLE.
  - Both files live in the user's data folder (`~/Library/Application Support/bullet_hell_py` on macOS, `%APPDATA%` on Windows, `$XDG_DATA_HOME` on Linux; `$BULLETHELL_DATA` overrides). They are written atomically and read forgivingly: a damaged file means defaults.
  - Benchmark runs (`--frames`) read and write neither.
- 2026-12-09 (M7): There were no audio files, so every sound and song is synthesized with NumPy at start-up as a placeholder, the way the voxel models are; a `.wav`/`.ogg` named after it in `assets/audio/` replaces it (`python -m bullethell.tools.export_audio` writes the synthesized versions as WAVs to listen to).
  - Sounds: 17 chip effects (square, triangle and saw oscillators, sample-and-hold noise, pitch sweeps), about 18 ms for all of them. Each has a gap in ticks, so a burst of hits stays one sound.
  - Songs: a small vectorized tracker renders five loops: title, one per level, boss. Each song is chords, a lead melody and drum rows; the bass and arpeggio come from the chords. Each voice is rendered by `np.repeat` over its note lengths, then one oscillator call, and tails wrap round so the loop is seamless.
  - The songs take about 40 ms each on a background thread (large NumPy operations release the GIL) and reach the mixer on the main thread as they finish. Songs cross-fade over 0.8 s on two tracks; sounds use a pool of 16 tracks.
  - Volumes are squared (even steps).
  - Audio costs about 0.03 ms per tick. Benchmarks (`--frames`) and `--mute` use the silent `NullAudio`.
- 2026-12-09 (M7, user request): The player power system (§6, numbers there). Items are matte, outlined tiles marked P or with a star (the glyph is lit, not glowing): glowing items read as bullets.
  - Homing costs about 0.08 ms per tick at the reference load. `World.step` is 0.44 ms, against 0.36 at power 0 (the M6 figure); the steering matrix and gathers use preallocated scratch.
  - The stress stage runs at full power.
- 2026-12-09 (M7): Bosses end every level: WARDEN (3 phases), FURNACE (4) and LEVIATHAN (4). Two new patterns, `Petals` and `Wave`.
  - Each `Phase` has hit points, patterns fired in turn, a `Movement` and a bonus.
  - A boss glides in untouchable after a WARNING banner and alarm, and its song plays.
  - Breaking a phase cancels its patterns, wipes the enemy bullets (`World.clear_bullets`, which also runs when a ship is lost) into glints, scores the bonus and jolts the view. The next phase starts after a 90-tick untouchable pause.
  - Balance, headless, with a bot staying under the boss: phases last 10–29 s at shot levels 2–3, and peak bullet counts are 400–1100.
  - Bosses have no hit flash: they are hit every few ticks, and the flash turned them white. Hit sparks are capped at the first 4 hits per tick, so a boss soaking a full volley is not lost in a haze.
- 2026-12-09 (M7): Level 3, "Aurora Shoal": deep teal and sea-green sky, crossing swoops under weaving turrets, a line of petal turrets, then the Leviathan. No cyan bullets in it, so they never melt into the sky. `--stage stage3` starts there.
- 2026-12-09 (M7): The HUD is widgets in two rows above the field. Row 1: score, stage, hi-score. Row 2: ships left as icons, grazes, the power gauge with its level (pulsing MAX when full).
  - One row could not hold them at 16:9, so the strip grows from 16 to 26 UI pixels. The field is drawn about 4% smaller, and the playfield's view grows to (-73, -38, 73, 49) to cover what the screen now shows.
  - While a boss is up, a bar inside the top of the field shows its name, a diamond per phase to come, its health and the phase's name.
- 2026-12-09 (M7): Measured on the M5 Pro:
  - Headless reference load: `World.step` 0.44 ms (homing included), instance rows 0.22 ms. Particles are unchanged.
  - Stress stage at 3456 x 2112, uncapped: render CPU 0.34 ms (0.33 at M6), CPU busy 0.40 ms, frame on the ~4 ms compositor floor.
  - Metal and Vulkan (MoltenVK) captures of level 3 match.
- 2026-12-09 (M8, user playtest: "too hard"): A headless playtest bot measures fairness (`tools/playtest.py`, `uv run python -m bullethell.tools.playtest`). Each tick it tries 17 inputs (8 directions at full and focus speed, or still), predicts its hitbox and the nearby bullets over 30 ticks, and keeps the input with the most room, preferring to sit under its target.
  - Skill levels: `expert` sees and predicts everything exactly. `player` notices a bullet after 12 ticks, decides every 5, reads bullets as straight lines and keeps 0.4 units extra room. `novice` uses 18 ticks, every 8, and 0.8 units.
  - It reports hits per stretch of a level (what was on the field), hits with no safe input at the last decision ("trapped"), peak bullets, the share of time spent under its target, and boss phase durations. The player has 99 ships, so a run goes to the end.
  - Before this pass (player bot, 3 seeds a level): no level was cleared within 8 minutes. Every hit was a trapped hit in a swaying-needle phase: WARDEN NEEDLE WEAVE (30 hits), FURNACE BELLOWS (61), LEVIATHAN TIDE (32). Curving bullets piled up: 1,400 on screen in PETAL STORM, 7,800 in SOLAR FLARE. The bot was under the boss 1–15% of the time.
  - After: every level is cleared by the player and novice bots with at most one hit per run, peaks are 150–530, and the bot is under the Warden 35–42% of phases 1 and 3.
- 2026-12-09 (M8, user playtest): Fairness rules, now in the code.
  - Groups take turns: turrets sharing a `Turns` fire one pattern at a time each, in the order they asked, with a gap between turns (`Turns(at_once, gap)`; level 3's petal line fires two at once). One enemy's attack is readable; two at once easily left no way out.
  - Curving bullets straighten: `Petals` (default 45 ticks) and `Spiral` take a `bend`, after which a scheduled change stops the turn. Bullets turning for good circled on screen for many seconds.
  - Swaying streams (`Wave`): far from the emitter a stream sweeps sideways at about distance x amplitude x 2π / period. At M7 that was up to about 100 units/s, more than twice the ship's top speed, through needles 1.7 units apart, so the lanes between mirrored streams closed on the player. Now the period is 200–260 ticks and the amplitude 0.45–0.55, so the sweep is under 30 units/s. Mirrored streams are crossable (12–13 ticks between needles: about 3 units apart). The Warden uses one unmirrored fan, whose lanes never close.
  - No counter-rotating spirals in level 1. Later bosses keep them, slower and straightened.
- 2026-12-09 (M8, user playtest): Numbers.
  - Level 1 is the gentlest (most players are still finding the controls): bullets at 10–15 units/s (were 14–22), grunts fire one aimed fan of three (were two rows), the turret pair alternates a single spiral and slow rings. Grunts fire per level from `GRUNT_SHOTS`.
  - Later levels are about 10% slower than at M7.
  - Turret hit points 80 (were 120). Grunts keep 4.
  - Bosses have more hit points, since the patterns now let a player sit under them and homing hits twice as hard: WARDEN 1100/1300/1500 (were 700/800/900), FURNACE 1400/1400/1700/2000, LEVIATHAN 1300/1700/1900/2400. With the player bot at power 40, Warden phases take 24–39 s and the fight about 95 s.
  - The HUD shows more than 5 ships as an icon and a count (playtest runs).
  - `World.step` at the reference load is 0.48 ms (0.44 at M7): the homing ranking adds a few operations on the shots x enemies matrix, with no new allocation.
- 2026-12-09 (M8): Deliverables.
  - The design write-up (`docs/report/design.md`, for the course) argues the objects/arrays split from `tests/bench_objects.py`. That benchmark does the same per-tick work both ways: moving bullets, culling them, testing them against the hitbox and packing GPU rows.
    - 5,000 bullets: objects 1.82 ms, arrays 0.15 ms per tick (12x).
    - 500 shots x 50 enemies, every pair: 2.21 ms against 0.03 ms (71x).
    - Objects would spend about 4 ms of the 6 ms tick budget on these two jobs alone; the whole array tick is 0.48 ms.
    - The array side even does more: it writes 12 interpolated columns against 5.
  - `README.md` with four screenshots (`docs/screenshots/*.jpg`, 1280 wide, about 250 KB each). They were captured by GPU readback with the playtest bot flying.
  - Cross-platform: Metal and Vulkan (MoltenVK) on the Mac both run and render level 1 alike at 120 Hz. The SDL binaries are pinned for macOS, Linux and Windows on x64 and arm64. Windows (`run.bat`, Vulkan) and Linux were not run: there is no such machine here, and they need a check on real hardware.
- 2026-12-09 (M8, user playtest 2): Zoomed out again, the same way as at M4, so the screen holds more and bullets can be read before they arrive.
  - The field grew 1.4x to 143 x 92 world units (view (-102.2, -53.2, 102.2, 68.6)). Ships, bullets and bullet speeds keep their world sizes, so on screen everything is 71% the size and bullets take 1.4x longer to cross the screen. Level layouts are fractions of the field, so they spread out with it.
  - Ship speed, shot speed, homing speed and the speed items fly to the ship grew with the field (59, 168, 119 and 70 units/s), so the ship still crosses the screen as fast and items still catch it. Focus is 20 units/s (was 17): gaps between bullets keep their world size, so threading them stays as precise.
  - The sky's planes, star cells, galaxies, nebula feature size and the cruise speed (16.8 units/s) grew with the camera distance (126 → 176), so the sky looks the same. So did the screen shake and the field's border dots.
  - The homing ranking's step is 1e6 (was 1e5): it must exceed any squared distance on the screen.
  - The stress stage's turrets rest 60 ticks (was 42), so the reference load stays at about 5200 bullets: `World.step` 0.46 ms, instance rows 0.22 ms, render CPU 0.33 ms per frame.
  - Grunts have 2 hit points (were 4): one volley of the starting shot destroys one.
  - A boss phase can fire `under` patterns: each repeats on its own for the whole phase, beside the phase's rotation. The Warden's NEEDLE WEAVE adds slow violet rings under its swaying stream (16 orbs at 10 units/s, a pair every 75 ticks).
  - Player and novice bots, 3 seeds per level: no hits on any level. NEEDLE WEAVE takes 47–51 s (was 38).
- 2026-12-09 (M8, user request): Gamepad support (`core/gamepads.py`), through SDL's gamepad API, so every pad SDL knows (Xbox, PlayStation, Switch, most others) uses one positional layout.
  - Buttons map to the same actions as keys: south (A, cross) shoots, the right trigger too; west (X, square), either shoulder and the left trigger focus; east (B, circle) is back in menus (the unused bomb action); Start pauses and confirms (menus, the name entry); Back/Select is back; the d-pad moves like the arrow keys.
  - The left stick steers the ship at full speed in the direction it points, past a 0.3 dead zone. A half tilt does not give a half speed: the ship keeps its two balanced speeds, normal and focus, as on the keyboard. Pushed past 0.6, the stick also presses the d-pad directions (menus), released under 0.4. Triggers press past 0.5 and release under 0.3.
  - An action is held while any of its sources is (a key, a button, a trigger, a stick direction), so releasing one never cancels another. Unplugging a pad releases what it held; pads connect and disconnect at any time.
  - The controls line on every screen (`Hint`) follows the device used last and names the pad's own face buttons (A/B, CROSS/CIRCLE), from SDL's button labels.
  - Rumble on the pad in use: a light buzz per kill, more for big kills and phase breaks, most for a hit, the last ship or a boss. A weaker rumble never cuts a stronger one short. The options menu and `--no rumble` switch it off.
  - Checked end to end with an SDL virtual gamepad driving the real game (title, steering, trigger fire, pause, unplugging); no physical pad was available.
- 2026-12-09 (M8, user playtest: "too fast, hard to dodge"): The ship has momentum. It takes `Player.ACCEL_TIME` (0.15 s, 9 ticks) to reach full speed from standing still and `DECEL_TIME` (0.10 s, 6 ticks) to stop from it; a time of 0 makes that direction instant, as before.
  - `steer()` moves the velocity towards the one the input asks for. Along that direction it gains at the acceleration rate; braking (including before turning back), the old motion of a turn and slowing from full to focus speed use the deceleration rate. The rates are full speed over those times, so focus speed (lower) is reached and lost sooner, which keeps focus precise: 4 ticks to reach it, 3 to stop.
  - A tap moves the ship less than before (one tick: 0.11 units, was 0.98); from full speed it slides about 2.5 units to a stop.
  - The field's edge stops the ship dead, so it pulls away at once. A hit stops it. The warp's glide home sets the speed directly (it eases in on its own).
  - The bank, lean, pitch and engine flames follow the velocity, not the input, so they show the ship speeding up and slowing down.
  - The playtest bot predicts its own path with the same `steer()`, from its current velocity. Player and novice bots, 3 seeds per level: still no hits on any level.
- 2026-12-10 (M8, Linux test): Python is no longer pinned to 3.13. `requires-python` and `.python-version` say `>=3.13`, so uv uses any installed 3.13+ (Fedora's RPM uv ships with `python-downloads = "manual"` and only had 3.14, so the exact pin failed). Checked on Fedora with Python 3.14: tests pass, the stress stage holds 180 fps on Vulkan.
- 2026-12-10 (M8, user request): Score earns extra ships. `World.EXTENDS` = 30,000, 80,000, 150,000, then one every `EXTEND_EVERY` = 100,000; `Player.MAX_LIVES` = 8.
  - Placed from bot runs of the campaign (player skill, no hits, so the top of what a run scores): 10k when the level 1 boss arrives, 40k / 100k / 180k at the three stage clears, about 185k a loop after that. So a clean run earns its extends at the level 1 boss kill and during the level 2 and 3 boss fights; a weaker run gets them later. The campaign loops without end, so after the table the step is wide (about two a loop) and the ships stop at 8.
  - Checked once a tick after every point source (kills, phase and clear bonuses, items, grazes); a big bonus can pass several at once. A score passed at 8 ships is spent, not banked, and none brings back a lost last ship.
  - Feedback: the existing `extend` jingle, and `EXTEND` flashing for 3 s in place of the HUD's stage label (`StageLabel`). Not the banner, which `STAGE CLEAR` overwrites right after a boss kill; not the middle of the second row, which the POWER label reaches on a 4:3 window.
