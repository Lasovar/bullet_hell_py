# bullet_hell_py: onboarding

A technical tour of the project for whoever has to work on it or explain it. It covers:
- how the game runs, frame by frame and tick by tick;
- where every part lives, and how the parts fit;
- what changed from the original plan, and why;
- the traps worth knowing about;
- step-by-step recipes for models, sounds, shaders, bullet patterns, enemies, bosses and levels.

Other documents, and when to read them:
- [`PLAN.md`](PLAN.md): the design plan (§1–9) and the decisions log (§10), every decision with its reason, in order. This document summarises it; the log is the source of truth.
- [`report/design.md`](report/design.md): the course write-up (objects for logic, arrays for bulk data, with the benchmarks).
- [`../README.md`](../README.md): for players.
- [`../CLAUDE.md`](../CLAUDE.md): the hard rules and every command.

---

## 1. The project in one page

A top-down space shooter of the bullet-hell kind, in Python 3.13+. Ships are voxel models drawn as real 3D meshes under a tilted camera; gameplay happens on a flat 2D plane. A procedural sky scrolls underneath, and the picture goes through a chain of GPU post effects ending in a CRT emulation. Three levels, each ending with a boss fought in phases; a power-up system; menus, high scores, options, sound, music and gamepad support.

Size: about 11,500 lines of Python in 100 modules, 21 shaders, 190 tests.

**The one idea behind the design.** Python runs a plain loop about a hundred times slower than C. A bullet hell has thousands of bullets, 60 times a second. So the code is split in two:

| | Logic | Bulk data |
|---|---|---|
| What | player, enemies, bosses, patterns, scenes, menus, effects, audio | enemy bullets, player shots, items, particles |
| How many | one to dozens | hundreds to tens of thousands |
| Written as | classes, inheritance, abstract base classes | NumPy arrays, one per field ("struct of arrays") |

No bullet is ever a Python object, and nothing loops over bullets in Python. A ring of 24 bullets is one `np.arange` and one write per array. The arrays are also what the GPU draws, uploaded once per frame. The course's OOP requirements live on the logic side, where there are only dozens of objects. Measured: 5,000 bullets as objects cost 1.81 ms per tick, as arrays 0.16 ms; a whole gameplay tick at the reference load (5,200 bullets, 500 shots, 50 enemies) takes 0.46 ms of a 6 ms budget.

**The hard rules** ([`CLAUDE.md`](../CLAUDE.md)), in short:
1. No per-bullet or per-particle Python objects; pools of NumPy arrays only.
2. No Python loop or method call in a per-frame path that grows with the number of bullets.
3. The pools are the GPU instance buffers.
4. Gameplay runs at a fixed 60 ticks per second and is deterministic for a seed; rendering interpolates.
5. All rendering goes through the `Renderer` abstract class. Gameplay never calls the GPU.
6. OOP where it fits naturally (cold paths), never in hot paths.
7. Every shader compiles to both SPIR-V (Vulkan) and MSL (Metal).
8. A fresh clone runs with one command.

---

## 2. Running it

| Command | What it does |
|---|---|
| `./run.sh` / `run.bat` | installs uv if missing, then `uv run game` |
| `uv run game` | incremental asset build, then the title screen |
| `uv run game --stage stage1\|stage2\|stage3` | skip the title, start a level |
| `uv run game --dev` | hot-reload of shaders and `.vox` models, dev overlay (F3 overlay, F2 CRT, F4 glitch, F5 bloom) |
| `uv run game --no crt,shake,...` | switch effects off: `bloom, blur, aberration, shake, crt, rumble` |
| `uv run game --mute`, `--size 1920x1080`, `--render-scale 0.5`, `--driver vulkan`, `--seed N` | as named |
| `uv run game --frames 1200 --no-vsync --stage stress` | rendering benchmark at the reference load, prints frame stats |
| `uv run game --frames N --capture out.png` | saves the last frame by GPU readback (macOS blocks screen capture for tools) |
| `uv run pytest` | 190 tests, under 2 s |
| `uv run ruff check src tests` / `uv run ruff format src tests` | lint / format |
| `uv run python tests/bench_pools.py` | gameplay cost per tick at the reference load |
| `uv run python tests/bench_objects.py` | objects vs arrays, the evidence for the write-up |
| `uv run python -m bullethell.tools.playtest --level 1 --skill player` | a bot plays a level and reports where it got hit |
| `uv run build-assets [--force]` | rebuild shaders and meshes only |
| `uv run python -m bullethell.tools.export_audio` | write every synthesized sound and song as a WAV to listen to |
| `tools/gen_uml.sh` | regenerate the class diagrams in `docs/uml/` |

The first run downloads the pinned SDL libraries (internet needed once). Compiled shaders and meshes are committed in `build/`, so playing never needs a compiler.

---

## 3. How it runs

### Start-up
[`main.py`](../src/bullethell/main.py) parses the command line, runs the incremental asset build (only what changed, and only a warning if the shader compilers are missing), creates [`Game`](../src/bullethell/game.py) and pushes the first scene.

`Game` builds the services and hands them to every scene as one `Services` object: the renderer, mesh library, input, clock, gameplay RNG, scene stack, post chain, settings, high scores, preferences, audio, gamepads. That object is the only shared state; there are no globals.

### One frame (`Game.run`)
1. **Poll events** ([`core/events.py`](../src/bullethell/core/events.py)): keys and gamepads update the `InputState`; window close and focus loss are noted.
2. **Fixed-step update**: the clock turns real time into 0..n ticks of 1/60 s ([`core/clock.py`](../src/bullethell/core/clock.py)). For each tick the scene stack updates, then the input forgets its one-tick "pressed" edges.
3. **Render** with `alpha`, how far real time is between the last two ticks. Everything that moves keeps its previous tick's state and is drawn at `prev + (curr - prev) * alpha`, so motion is smooth at any refresh rate while gameplay stays at exactly 60 Hz.

### One gameplay tick (`World.step`, [`gameplay/world.py`](../src/bullethell/gameplay/world.py))
1. the player moves and fires;
2. enemies move (`Enemy.step`);
3. scripts resume: level scripts, enemy fire loops, patterns (the scheduler);
4. the enemy bullet pool moves, then the player's shots (homing shots steer here);
5. items move;
6. collisions: bullets against the player (with grazes), shots against enemies (damage, kills, drops);
7. items are collected; destroyed and departed enemies are removed and their scripts cancelled;
8. the world flies on (distance scrolled, warp).

What happened is written into `world.events` (`TickEvents`: hits, grazes, kills, the player hit, a boss phase broken...). Effects, sounds, screen shake and rumble read those events afterwards, so presentation never runs inside gameplay code.

### One rendered frame
`GameScene.render` → [`WorldView`](../src/bullethell/scenes/world_view.py) sets the camera, lights and sky, then submits one instanced draw per mesh type: the field's border, the enemy bullets, the shots, the items, the enemies (outlined), the player, the particles. The HUD is drawn as text. The renderer ([`render/sdl3/renderer.py`](../src/bullethell/render/sdl3/renderer.py)) then encodes the whole frame into one GPU command buffer:
1. one copy pass uploads every instance stream drawn this frame;
2. the nebula renders at a quarter of the resolution;
3. the scene pass: sky, outlines, lit meshes, particles, into a 16-bit float (HDR) target;
4. the post chain: warp blur → hit blur → chromatic aberration → bloom → tonemap → CRT, skipping effects that are idle this frame;
5. the dev overlay, if on, then present.

---

## 4. Code map

```
src/bullethell/
  main.py, game.py        entry point; Game (services, main loop)
  paths.py                repository folders
  core/                   clock, input (actions), events (SDL pump), gamepads, matrices,
                          interpolation, frame stats, scores and preferences (JSON), storage
  gameplay/               everything that decides the game (no rendering, no SDL)
    world.py              World: one run's state and the tick
    playfield.py          the field's size, the visible area, despawn bounds
    emitters.py           Scheduler, wait/until, Emitter (ring, fan, aimed, line)
    pools.py              Pool ABC, BulletPool (+ homing), ParticlePool
    styles.py             bullet looks and hitboxes (PINK_ORB, GOLD_NEEDLE, ...)
    patterns/             Pattern ABC + Ring, Spiral, AimedBurst, Converge, Petals, Wave
    enemies/              Enemy ABC + Grunt, Turret, Boss (Phase, Movement), EnemyGroup
    turns.py              Turns: a group of enemies taking turns to fire
    waves.py              the level scripts (what spawns when)
    bosses.py             the three bosses' phases
    levels.py             Level (script, sky, song), the campaign, STAGES
    player.py, power.py   the ship; shot levels and homing
    items.py              ItemPool (power and score items)
    collision.py          vectorized circle and capsule tests
    warp.py               the warp between levels (a pure function of the tick)
  render/                 everything that draws (only render/sdl3 calls the GPU)
    renderer.py           Renderer ABC, Sky, Lighting, BackgroundParams
    camera.py, shake.py   tilted perspective camera, Camera.fit; screen shake
    instance.py           the 12-float instance row layout
    particles.py          the 20-float particle record layout
    text.py               8x8 bitmap font, UI pixels
    post/                 PostEffect ABC, PostChain, the six effects
    sdl3/                 SDL3GPURenderer, pipelines, buffers, targets, shaders, sdl.py
  assets/                 mesh library, build manifest, file watcher (hot reload)
  scenes/                 Scene ABC + SceneManager (a stack); game, menus, pause, game over;
                          world_view (draws a World), effects (particles from events), skies
  ui/                     Widget ABC + widgets, HUD, dev overlay
  audio/                  Audio ABC, SDL3_mixer backend, synthesis, sounds, songs
  tools/                  build_assets, vox parser, mesher, placeholders, playtest, export_audio
assets/                   sources: shaders/*.hlsl, models/*.vox, audio/ (optional overrides)
build/                    compiled shaders and meshes (committed on purpose)
tests/                    pytest + the two benchmarks
docs/                     PLAN.md, report/, uml/, screenshots/
```

Good first files to read, in order: `gameplay/emitters.py`, `gameplay/patterns/ring.py`, `gameplay/enemies/turret.py`, `gameplay/waves.py` (`level_one`), `gameplay/world.py` (`step`), `gameplay/pools.py` (`BulletPool.spawn` and `update`).

---

## 5. The subsystems

### 5.1 Units, the field and the camera
- **World units** on the gameplay plane (z = 0), x to the right, y up the screen. Bullet speeds are units per second; times are ticks (60 per second).
- [`Playfield`](../src/bullethell/gameplay/playfield.py): the field is 143 x 92 units (`half_width` 71.4, `half_height` 46.2), where the player can fly. `view` is the wider area a 16:9 or 16:10 screen shows (the tilted camera sees a trapezoid); bullets and enemies despawn 3 units beyond it, enemies enter from above it, and enemies can only be hit inside it. These are fixed numbers, not the window size, so a run plays the same at any resolution.
- Level layouts are written as fractions of the field (`0.45 * hw`), so they follow its size.
- [`Camera.fit`](../src/bullethell/render/camera.py) places a perspective camera, tilted 25° and with a 30° field of view, so the field fills the screen under the HUD strip. A bigger field moves the camera back, which zooms everything out.

### 5.2 Scripts: the scheduler
[`gameplay/emitters.py`](../src/bullethell/gameplay/emitters.py). Everything that happens over time is a Python generator: level scripts, an enemy's fire loop, every bullet pattern. A generator `yield`s what it waits for:
- `yield wait(n)`: resume exactly n ticks later (n ≥ 1);
- `yield until(lambda: cond)`: resume on the first later tick where the condition holds;
- `yield` (bare): next tick.

`Scheduler.start` runs a script's first step immediately (a pattern started on tick t fires on tick t). Tasks run in start order, which keeps runs deterministic. Each task has an owner (an enemy, or none); when an enemy is destroyed or leaves, `cancel_owned` closes every script it started. Bullets it already fired keep flying.

`yield from` composes scripts: a level script does `yield from _swoop(...)`, then `yield until(no_enemies(w))`, then `yield from boss_fight(w, warden)`. This is why a level reads like a story.

### 5.3 Bullets: the pool
[`gameplay/pools.py`](../src/bullethell/gameplay/pools.py). `Pool` is the abstract base: fixed capacity, an `alive` mask, a stack of free slots that hands out low indices first, and a high-water mark `high`, so per-tick work runs over `[:high]` only. `BulletPool` adds one float32 array per field: position and angle (with their previous tick, for interpolation), speed, acceleration, turn rate, hitbox radius and half-length, damage, age, lifetime, mesh id, kind.

A bullet's motion is **data, not code**. Every tick, for all bullets at once:
```
speed += accel * dt;  angle += ang_vel * dt;  x += cos(angle) * speed * dt;  y += sin(angle) * speed * dt
```
Plus one optional **scheduled change**: on tick `change_at` of its life a bullet gets `new_speed`, `new_accel`, `new_ang_vel`, and with `aim=True` turns towards the player. That one mechanism expresses braking, aiming after a pause, curving, and curving then flying straight (`straighten()` in `patterns/pattern.py`). Speed never goes below zero.

Two kinds exist: `KIND_PLAIN`, and `KIND_HOMING` (the player's homing shots), which steer at a limited turn rate using one shots x enemies cost matrix per tick (no loop per shot).

How a bullet looks and how big its hitbox is comes from a [`BulletStyle`](../src/bullethell/gameplay/styles.py): mesh name, radius, scale per voxel, colour, emission, spin, half-length (needles are capsules), height, damage. `styles.py` defines the palette: `PINK_ORB`, `GOLD_ORB`, `CYAN_ORB`, `VIOLET_ORB`, `GOLD_NEEDLE`, `CYAN_NEEDLE`, `PINK_NEEDLE`, `PLAYER_SHOT`.

Capacities: 8,192 enemy bullets, 1,024 shots, 512 items, 32,768 particles, 128 enemies. A full pool spawns fewer bullets and carries on; more than 128 enemies at once raises an error.

### 5.4 Patterns
[`gameplay/patterns/`](../src/bullethell/gameplay/patterns/). `Pattern` is an abstract class with one method, `run(e: Emitter)`, a generator. Concrete patterns are small dataclasses of parameters; the state of a run lives in the generator, so one pattern object can be shared by many enemies.

The `Emitter` fires from an anchor (an enemy, or a fixed `Point`) with vectorized helpers: `ring(count, speed, style, angle)`, `fan(count, speed, style, angle, spread)`, `aimed(count, speed, style, spread, rows=, row_speed=)`, `line(count, speed, max_speed, style, angle)`, and `fire(angles, speeds, style)` for anything else. Extra keywords (`accel`, `ang_vel`, `lifetime`, `change_at`, `new_speed`, `new_accel`, `new_ang_vel`, `aim`) pass through to the pool. `e.rng` is the seeded gameplay RNG; `e.angle_to_player()` aims; `e.start(pattern)` runs a child pattern from the same anchor.

| Pattern | What it does | Main parameters |
|---|---|---|
| `Ring` | bursts of evenly spaced bullets, each burst turned part of a gap | count, speed, bursts, interval, turn, aimed |
| `Spiral` | rotating arms, a small ring every few ticks | arms, speed, turn, interval, volleys, curve, bend, counter |
| `AimedBurst` | fans aimed at the player, stacked in rows | count, spread, speed, rows, row_speed, bursts, interval |
| `Converge` | a ring bursts out, brakes, hangs, then every bullet dashes at the player | count, speed, brake, hold, dash, dash_accel |
| `Petals` | rings whose bullets curve alternately, crossing into petals, then straighten | count, speed, curve, bend, rings, interval, second |
| `Wave` | streams swaying side to side, optionally mirrored | count, spread, speed, amplitude, period, volleys, interval, mirror |

### 5.5 Enemies, turns and bosses
[`gameplay/enemies/`](../src/bullethell/gameplay/enemies/). `Enemy` is an abstract class: class attributes `mesh`, `max_hp`, `radius` (hitbox), `points`, `drops` (power, big power, score items) and `scale` (world units per voxel). `step(world)` is a template method: it saves last tick's pose, ages the enemy and fades its hit flash, then calls the subclass's abstract `update(world)`, which moves it and starts patterns.
- `Grunt`: flies a quadratic Bézier curve, fires a pattern at given ticks of each pass, and keeps coming back until shot down. 2 hit points.
- `Turret`: glides in, holds, and fires its patterns in turn with a rest between; 80 hit points. Turrets sharing a [`Turns`](../src/bullethell/gameplay/turns.py) take turns: at most `at_once` of them fire together (one by default), with a gap between turns. A fairness rule from playtesting.
- `Boss` ([`boss.py`](../src/bullethell/gameplay/enemies/boss.py)): glides in untouchable, then fights `Phase`s. A phase has hit points, `patterns` fired in turn, optional `under` patterns repeating beside them, a `Movement` (`Hover`, `Patrol`, `Still`), a rest and a bonus. Breaking a phase cancels its scripts, clears the screen and scores the bonus. The three bosses are data in [`bosses.py`](../src/bullethell/gameplay/bosses.py), not subclasses.
- `EnemyGroup` keeps the live enemies and copies their hitboxes into arrays once per tick, so collision stays vectorized; enemies outside the view are parked far away so they cannot be hit.

Destroyed enemies get score, item drops, a voxel shatter, sparks, sound, shake and rumble automatically, from `world.events`. An enemy class does nothing for that.

### 5.6 Player, power and items
- [`player.py`](../src/bullethell/gameplay/player.py): speed 59 units/s, focus 20, with momentum: 0.15 s from standing still to full speed, 0.10 s from full speed to a stop (`ACCEL_TIME`, `DECEL_TIME`; 0 makes it instant; `steer()` does the maths, and the playtest bot uses it to predict its own path); hitbox radius 0.5, 1.1 units behind the ship's centre (the glowing core shows it); graze radius 2.0; fires every 4 ticks. A hit costs a ship, clears every bullet and gives 2.5 s of invulnerability.
- [`power.py`](../src/bullethell/gameplay/power.py): power 0–80 with shot levels at 8, 24, 48 and 80: more streams, then homing shots. Homing shots go first for enemies outside the main shot's column on their own side, then the other side, then the one in front.
- [`items.py`](../src/bullethell/gameplay/items.py): `ItemPool`, another array pool. Items pop up, settle, fall; within 6 units, or while the ship is in the top third of the field, they fly to it.

### 5.7 Collision
[`collision.py`](../src/bullethell/gameplay/collision.py): squared-distance tests over whole arrays. Bullets against the player is one array operation (needles are capsules along their heading); grazes come from the same distances. Shots against enemies is one shots x enemies broadcast matrix; Python then loops only over the few enemies hit that tick.

### 5.8 Rendering
- [`Renderer`](../src/bullethell/render/renderer.py) is the abstract interface; [`SDL3GPURenderer`](../src/bullethell/render/sdl3/renderer.py) the only implementation (SDL's GPU API, Metal on macOS, Vulkan elsewhere). Bulk data reaches it as **instance streams**: a NumPy array registered once (`create_instance_stream`), drawn with `draw_instances(mesh, stream, count, first=, outline=)`. The renderer uploads each drawn stream once per frame.
- **Instance rows** ([`instance.py`](../src/bullethell/render/instance.py)): 12 floats `[x, y, z, scale, yaw, pitch, roll, flash, r, g, b, emission]`, shared by every lit mesh. `lit.vert.hlsl` reads the same layout.
- **Meshes**: `.vox` files meshed offline into `build/meshes/<name>.npz`, looked up by name in the [`MeshLibrary`](../src/bullethell/assets/meshes.py) (`meshes.get("grunt")`). One lit pipeline draws them all (sun, ambient, baked AO, rim light, up to 4 point lights, emission, hit flash). Emission above 1.2 turns white-hot, which is why bullets read as a white core in a coloured ring. Enemies get an outline (an inverted hull).
- **Sky** ([`background.frag.hlsl`](../assets/shaders/background.frag.hlsl), [`nebula.frag.hlsl`](../assets/shaders/nebula.frag.hlsl)): fully procedural. Each pixel's view ray is intersected with planes below the play plane (four star layers, a galaxy plane, a nebula plane); all planes scroll the same distance, so parallax comes from depth alone. A level's colours are a `Sky` in [`scenes/skies.py`](../src/bullethell/scenes/skies.py).
- **Particles** ([`particle.vert.hlsl`](../assets/shaders/particle.vert.hlsl)): analytic. The CPU writes a 20-float record once at spawn; the vertex shader computes position, size and glow at any time from it. [`scenes/effects.py`](../src/bullethell/scenes/effects.py) spawns sparks, glints, fireballs and voxel shatters from `world.events`, with its own RNG, so gameplay stays deterministic.
- **Post chain** ([`render/post/`](../src/bullethell/render/post/)): `PostEffect` is an abstract class made of one or more full-screen passes with a uniform block each. Gameplay drives effects only through `PostSignals` (warp, flash, hit pulse, the ship's screen position). An idle effect costs nothing. The HUD is drawn into bloom's input, so bloom, tonemap and CRT apply to it but the blurs never smear it.
- **CRT** ([`crt.py`](../src/bullethell/render/post/crt.py)): the image is box-filtered into a 240-line signal, then rebuilt with brightness-dependent beams, misconvergence, an aperture grille, halation, curvature and occasional glitches.
- **Text and UI**: an 8x8 bitmap font laid out in "UI pixels" of a 240-line screen, so one glyph row spans 8 scanlines at any resolution.

### 5.9 Scenes and UI
[`scenes/scene.py`](../src/bullethell/scenes/scene.py): `Scene` is abstract (`update`, `render`); `SceneManager` is a stack (`push`, `pop`, `replace`). A scene that `draws_below` (pause, options) draws over the one under it; one that `blocks_update` freezes it. `MenuScene` adds widgets and a menu; title, options, scores, pause and game over derive from it.

[`ui/widget.py`](../src/bullethell/ui/widget.py): `Widget` is abstract (`draw`, `handle`); `Label` (and `Hint`, the controls line), `Button` (and `Choice`), `Menu`, `ScoreBoard`, `HealthBar`, `NameField`; the HUD's `BossBar`, `PowerLevel`, `StageLabel`, `Banner` are in [`ui/hud.py`](../src/bullethell/ui/hud.py).

### 5.10 Input and gamepads
[`core/input.py`](../src/bullethell/core/input.py): keys and gamepad buttons map to `Action`s (LEFT, SHOOT, FOCUS, PAUSE, CONFIRM, BACK, ...); scenes only ever ask about actions. An action is held while any of its sources is down. `pressed` is true for exactly one tick, even if the key was tapped between ticks.

[`core/gamepads.py`](../src/bullethell/core/gamepads.py): opens pads as they connect, feeds buttons, triggers and the left stick into the input, names the pad's face buttons for the on-screen hints, and rumbles. The stick steers at full speed past a dead zone (the ship keeps exactly two speeds). Start sends both PAUSE and CONFIRM; menus treat a press that confirms as "select", never "back".

### 5.11 Audio
[`audio/`](../src/bullethell/audio/): `Audio` is abstract (`SDLMixerAudio`, or `NullAudio` when muted or for benchmarks). There are no sound files: 17 chip effects and 5 songs are synthesized with NumPy at start-up (songs on a background thread, by a small vectorized tracker in [`music.py`](../src/bullethell/audio/music.py)). Any of them can be replaced by a file (section 8.2).

### 5.12 Saved data
High scores (best ten) and options are JSON files in the user's data folder (macOS `~/Library/Application Support/bullet_hell_py/`, Windows `%APPDATA%\bullet_hell_py\`, Linux `~/.local/share/bullet_hell_py/`; `$BULLETHELL_DATA` overrides). They are written atomically and read forgivingly. Benchmark runs (`--frames`) touch neither.

### 5.13 Tooling
- **Asset build** ([`tools/build_assets.py`](../src/bullethell/tools/build_assets.py)): hashes every source (shader plus includes, `.vox`, and the mesher's own code) into `build/manifest.json` and rebuilds only what changed. Shaders: HLSL → DXC → SPIR-V → SPIRV-Cross → MSL plus a reflection `.json` (resource counts SDL needs). Meshes: `.vox` → parser → mesher (hidden-face culling, greedy merging, baked ambient occlusion) → `.npz`.
- **Playtest bot** ([`tools/playtest.py`](../src/bullethell/tools/playtest.py)): plays a level headless. Every few ticks it predicts the nearby bullets half a second ahead and picks the safest of 17 inputs, with human-like limits (reaction time, decision rate, straight-line guesses). It reports hits per stretch of the level, "trapped" hits (no safe input existed), peak bullets, time spent under the target, and boss phase durations. It is a fairness check, not the final word.
- **Benchmarks**: `tests/bench_pools.py` (the reference load) and `tests/bench_objects.py` (objects vs arrays).
- **Tests** (`tests/`): the vox parser and mesher, pools, collision, scheduler timing, patterns, enemies, bosses, power, items, menus, the HUD, input, saved data, the playtest bot.

---

## 6. Changes from the initial spec

The plan's first version (PLAN.md §1–9, written before any code) was followed in its architecture; the details below changed, each for a recorded reason. The left column is the original plan or, where the plan said nothing, what an earlier milestone built. Dates and full reasons are in the decisions log.

### Platform and toolchain
| Plan | Built | Why |
|---|---|---|
| Compile HLSL with PySDL3's bundled shadercross | DXC (HLSL → SPIR-V) + SPIRV-Cross (SPIR-V → MSL), from the LunarG Vulkan SDK; outputs committed | M0 found PySDL3 ships no shadercross at all. Only shader authors need the SDK |
| PySDL3 downloads SDL itself | `render/sdl3/sdl.py` fetches one pinned, SHA-256-checked SDL 3.4.16 release into `.sdl3-bin/`, loading only SDL3, SDL3_image, SDL3_mixer | PySDL3's own download is unpinned, and its macOS SDL_ttf crashes without Homebrew |
| Text with SDL_ttf (or an atlas) | An 8x8 bitmap font for everything | No dependency, suits the CRT, every pixel lands on a scanline |
| Fallback renderer (pygame-ce + ModernGL) if the lecturer rejects PySDL3 | **Not built.** Only the seam exists: the `Renderer` abstract class | Not needed so far. If it is ever needed, it is a second `Renderer` subclass plus GLSL versions of every shader: a big job |

### Layout and camera
| Plan | Built | Why |
|---|---|---|
| Vertical ~3:4 field, HUD in side panels | A wide field under a two-row HUD strip at the top | Playtest: "not a mobile game" |
| Field size | 40 x 52 → 68 x 44 → 102 x 66 → **143 x 92** | Each playtest wanted more on screen and more time to read bullets. Ships, bullets and bullet speeds kept their world sizes each time; the player's speeds, the sky and the shake scaled with the field |
| M3: field of view 45° | 30° | Much less keystone (45° made the top edge 30% narrower) |
| M3: things clipped at the field's edge | Nothing clipped; the field only holds the player in, drawn as dotted lines | Enemies sliding out from behind a frame looked wrong; `Renderer.set_clip_rect` still exists but is unused |
| M3: a small invisible hitbox (0.22) | Hitboxes match what is drawn: the player's is the glowing core (0.5), orbs are circles of their visible size, needles capsules | Playtest: an invisible 0.22 hitbox was confusing |

### Rendering
| Plan | Built | Why |
|---|---|---|
| Post order: bloom, then blurs | warp blur → hit blur → aberration → bloom → tonemap → CRT | Bloom must see the final image; the HUD is drawn into bloom's input so the blurs never smear it |
| M1: UI drawn after the chain, crisp | Game UI goes through bloom, tonemap and CRT; only the dev overlay is crisp | Playtest: the HUD should look like it is on the same screen |
| M0/M1: CRT as a scanline overlay | A low-res tube emulation (240-line signal, beams, grille, halation, glitches) | Feedback: an overlay looked fake |
| Background layers scrolled in 2D | Every layer is a plane under the play plane, hit by each pixel's view ray | Parallax and perspective then match the tilted 3D camera exactly |
| Voxel debris layer (optional) | Not built | Optional |
| Compute-shader particles (stretch goal) | Analytic particles in the vertex shader | Enough: 17,000 particles cost the CPU 0.024 ms per tick |
| — | Enemies outlined; emission above 1.2 turns white-hot; the player's shots dim and cool | Playtest: readability. Enemy bullets first, then enemies, then your shots, then the sky |

### Gameplay
| Plan | Built | Why |
|---|---|---|
| Pool fields `pos(N,2)`, `color(N,4)`, kinds "homing, bounce" | One 1-D array per field, position/angle as `(3, N)` rows plus last tick's copy; integer ticks for ages; kinds plain and homing only | Lerping component rows is about 9x faster than `(N, 3)` views; bounce was never needed |
| Renderer `draw_particles(pool)`, `draw_ui` | Instance streams for everything (`draw_particles(mesh, stream, count, time)`), `draw_text` | One uniform way to hand bulk data to the GPU |
| M3: grunts flew one pass and left; turrets withdrew | Grunts loop back until shot down; turrets hold until destroyed | Playtest: a wave should be over only when cleared |
| — (not in the plan) | Player power: items, shot levels, homing shots (M7) | User request |
| Boss phases fire patterns in turn | Plus `under` patterns repeating beside them (M8) | Playtest: the Warden's second phase was too easy |
| — | Fairness rules: `Turns` (groups take turns), `bend`/`straighten` (curving bullets fly off), slow swaying streams (M8) | Playtest: "too hard", unavoidable hits; the playtest bot found and measured them |
| M3: grunts took 10 hits | 4, then 2 (one starting volley) | Playtest |
| Bomb (`Action.BOMB`) | Never built; the gamepad's B uses that action as "back" in menus | Out of scope |

### Content and experience
| Plan | Built | Why |
|---|---|---|
| 8-bit sound and music | All synthesized with NumPy at start-up as placeholders; a WAV/OGG replaces any | There were no audio files |
| — | Gamepad support with prompts and rumble (M8) | User request |
| — | A headless playtest bot (M8) | Balancing needed a measurement, not guesses |
| Final check on Mac + Linux/Windows | Mac with Metal and with Vulkan (MoltenVK) only | No Windows or Linux machine was available: **still to do** |

---

## 7. Things to be aware of

**Rules that bite if forgotten**
- Import SDL only through `bullethell.render.sdl3.sdl`, never `import sdl3` directly: that module points PySDL3 at the pinned binaries before it loads, and a direct import can bypass that and start PySDL3's own unpinned download.
- Gameplay randomness must come from `world.rng` (`e.rng` in a pattern). Never `random`, `time`, or the frame rate. Visual effects use their own RNGs. Otherwise runs stop being repeatable and tests become flaky.
- Time in gameplay is ticks. `wait(0)` raises; use at least 1.
- A pattern object is shared: keep run state in local variables of `run`, never on `self`.
- Bulk work stays vectorized: no `for` over bullets, no per-bullet objects, no array allocation per frame (preallocate, use `out=`). Run `tests/bench_pools.py` after touching pools, collision or emitters.
- Scripts owned by an enemy stop when it dies. A level script should own nothing (it runs for the whole level).

**Assets and build**
- Committed `build/` outputs are what players run. After changing a shader or model, run the build and **commit `build/` too**.
- Editing a `.hlsl` without the Vulkan SDK installed: `game` only warns and keeps running the old compiled shader. Your edit silently does nothing until you install the SDK.
- `uv run python -m bullethell.tools.placeholders` **overwrites** every model it knows (player, grunt, turret, boss, bullets, items) in `assets/models/`. Do not run it after hand-editing those `.vox` files in MagicaVoxel.
- A `.vox` file: only its first model is used; nose towards +y, z up; it is centred on its bounding box.
- Shader resource registers must follow SDL's spaces (section 8.4). A wrong space compiles fine and binds nothing: the effect silently reads zeros.
- Uniform blocks are whole float4 rows on both sides (`render/uniforms.py`).
- Storage buffers are not supported by the MSL build step yet (they would collide with uniform buffers on Metal).

**Coupled numbers**
- The sky's plane depths and cell sizes in `background.frag.hlsl` and `nebula.frag.hlsl`, `Sky.nebula_scale`, `World.CRUISE`, the shake amounts and the item attraction speed were scaled with the camera distance (about 176 units). If the field size changes again, scale them by the same factor, as the M4 and M8 zooms did.
- The stress stage must keep about 5,000 enemy bullets (PLAN §7 reference load). Changing the field or bullet lifetimes changes it; retune the stress turrets' `rest` in `waves.py`.
- Instance and particle layouts are mirrored between Python (`render/instance.py`, `render/particles.py`) and HLSL (`lit.vert`, `particle.vert`). Change both together.

**Measuring**
- On the dev Mac, fps follows the compositor and the display, not the game. Compare the CPU columns of the frame stats (update, render CPU, CPU busy) and the headless benchmarks.
- Tools cannot screenshot the Mac: use `--capture`.

**Known gaps**
- Windows (`run.bat`, Vulkan) and Linux have never been run. The SDL binaries for them are pinned, but test on real hardware before relying on it.
- The README screenshots were taken before the last zoom-out.
- Models and audio are placeholders made in code.
- The UML in `docs/uml/` is generated and untidied; the draw.io tidy-up is still to do.
- The project skills in `.claude/skills/` (instructions for the AI assistant) predate the code in places: the pattern skill's example omits the bullet style, the enemy skill says `update(dt)` and "call the shatter helper". The code and this document are right.

---

## 8. How to …

### 8.1 Change or add a model
1. Open or create `assets/models/<name>.vox` in [MagicaVoxel](https://ephtracy.github.io/). Conventions: nose towards +y (up the screen), z up, one model per file.
2. Glowing parts: give those palette colours an **emissive** material in MagicaVoxel (`_emit` strength, `_flux` power); glow = emit x 2^flux x 2.
3. Readability rule from playtesting: light upper surfaces, dark undersides, one hot emissive "eye". Keep enemies lighter than any sky.
4. Run `uv run game --dev` and save in MagicaVoxel: the model is re-meshed and swapped in live. Or run `uv run build-assets`.
5. Size in the world is set in code, not in the file: `Enemy.scale` (0.3 units per voxel; the boss 0.45), `BulletStyle.scale` for bullets. The hitbox is separate (`radius`).
6. Commit `assets/models/<name>.vox` and `build/meshes/<name>.npz`.

### 8.2 Change sounds or music
- Drop `<name>.wav` or `<name>.ogg` into `assets/audio/`; it replaces the synthesized one of that name. Names: `SOUNDS` in [`audio/sounds.py`](../src/bullethell/audio/sounds.py) (`shot`, `hit`, `graze`, `explode`, `explode_big`, `death`, `warp`, `pickup`, `power_up`, `menu_move`, `menu_select`, `menu_back`, `pause`, `alarm`, `game_over`, `clear`, `extend`) and `SONGS` in [`audio/music.py`](../src/bullethell/audio/music.py) (`title`, `violet`, `ember`, `aurora`, `boss`). Songs loop.
- `uv run python -m bullethell.tools.export_audio` writes the current synthesized versions to `build/audio_preview/` to listen to.
- To change a synthesized one instead, edit its function in `sounds.py` or its chords and melody in `music.py`.

### 8.3 Change a level's look
Edit or add a `Sky` in [`scenes/skies.py`](../src/bullethell/scenes/skies.py): deep-space colour, three nebula colours and strength, star tint, galaxy tint and chance, and a seed (a different seed gives different stars and clouds). Keep skies darker than every bullet colour, and avoid sky hues that match the level's bullets. A `Level` names its sky by key.

### 8.4 Edit a shader
Shaders are HLSL in `assets/shaders/<name>.<stage>.hlsl` (`stage` is `vert`, `frag` or `comp`); shared code is in `assets/shaders/include/*.hlsli`.

1. Install the [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home) once (it provides `dxc` and `spirv-cross`; the build also looks in `$VULKAN_SDK/bin`).
2. Run `uv run game --dev`, edit, save: the shader recompiles and reloads live. A compile error is printed and the old shader stays.
3. Registers must follow SDL GPU's spaces:

   | Stage | Textures and samplers | Uniform buffers |
   |---|---|---|
   | vertex | `space0` | `register(b0, space1)` |
   | fragment | `register(t0, space2)`, `register(s0, space2)` | `register(b0, space3)` |
   | compute | read-only `space0`, read-write `space1` | `space2` |

4. Check both backends compiled: `build/shaders/<name>.<stage>.spv`, `.msl` and `.json` all updated. Optionally run once with `--driver vulkan` (MoltenVK) to see the SPIR-V path.
5. Commit the `.hlsl` and the `build/shaders/` outputs (plus `build/manifest.json`).

### 8.5 Add a post effect
No renderer changes are needed: post pipelines are created on demand from the shader name.
1. `assets/shaders/<name>.frag.hlsl`:
   ```hlsl
   #include "common.hlsli"
   Texture2D<float4> src_tex : register(t0, space2);
   SamplerState src_smp : register(s0, space2);
   cbuffer Params : register(b0, space3) { float4 params; };
   float4 main(PSInput input) : SV_Target0
   {
       float3 c = src_tex.SampleLevel(src_smp, input.uv, 0.0).rgb;
       return float4(c * params.x, 1.0);
   }
   ```
2. `src/bullethell/render/post/<name>.py`, modelled on [`aberration.py`](../src/bullethell/render/post/aberration.py):
   ```python
   class FadeEffect(PostEffect):
       option = "fade"  # optional: lets the player switch it off
       passes = (PostPass("fade", "fade.frag"),)

       def __init__(self) -> None:
           super().__init__()
           self._block = uniform_block(("params", 4))

       def idle(self) -> bool:  # skipped (free) when it would change nothing
           return False

       def uniforms(self, name: str, width: int, height: int, time: float) -> np.ndarray:
           self._block["params"][:] = 0.8, 0.0, 0.0, 0.0
           return self._block
   ```
3. Add an instance to the chain list in `Game.__init__` ([`game.py`](../src/bullethell/game.py)) at the right place in the order.
4. If it has an `option`: add the name to `EFFECT_OPTIONS` ([`post/effect.py`](../src/bullethell/render/post/effect.py)) and a label to `OptionsScene.NAMES` ([`scenes/menus.py`](../src/bullethell/scenes/menus.py)).
5. If gameplay should drive it: add a field to `PostSignals` and set it in `GameScene.render`; the effect reads `self.signals`.
6. Multi-pass effects list several `PostPass`es (each can read earlier passes by name) and can shrink intermediate targets with `pass_size` (see `bloom.py`).

A new **mesh** pipeline (a new vertex layout) is different: it needs a pipeline in `render/sdl3/renderer.py` and a method on the `Renderer` interface. Prefer reusing `lit` with instance rows.

### 8.6 Add a bullet pattern
1. Create `src/bullethell/gameplay/patterns/cross.py`:
   ```python
   from __future__ import annotations

   from dataclasses import dataclass

   from bullethell.gameplay.emitters import TAU, Emitter, Script, wait
   from bullethell.gameplay.patterns.pattern import Pattern
   from bullethell.gameplay.pools import BulletStyle
   from bullethell.gameplay.styles import GOLD_NEEDLE


   @dataclass(slots=True)
   class Cross(Pattern):
       """Four streams in a cross that turns a little with every volley."""

       speed: float = 12.0
       turn: float = 0.05  # radians per volley
       volleys: int = 40
       interval: int = 8  # ticks between volleys
       style: BulletStyle = GOLD_NEEDLE

       def run(self, e: Emitter) -> Script:
           angle = float(e.rng.uniform(0.0, TAU))  # seeded: runs stay repeatable
           for i in range(self.volleys):
               if i:
                   yield wait(self.interval)
               e.ring(4, self.speed, self.style, angle + i * self.turn)
   ```
2. Export it from `patterns/__init__.py`.
3. Motion goes into spawn keywords, not code: `accel=`, `ang_vel=` (curving), `change_at=` with `new_speed=`/`new_ang_vel=`/`aim=True` (brake, turn, aim later), `**straighten(bend, speed)` (curve, then fly straight). Only if none of that can express it, add a bullet `kind` with a masked, vectorized update in `BulletPool.update`.
4. Test it headless: `tests/test_patterns.py` has `spawns_per_tick(pattern, ticks)`, which fires a pattern from above an immortal player and returns the bullets spawned each tick. Check counts and timing.
5. Use it in a wave or a boss phase, then check fairness with the playtest bot. The fairness rules from playtesting:
   - a curving bullet must straighten (`bend`), or it circles on screen;
   - a swaying stream must sweep sideways slower than the ship: about distance x amplitude x 2π / period stays under ~30 units/s;
   - mirrored streams need gaps of about 3 units to cross;
   - two enemies firing at once should share a `Turns`.

### 8.7 Add an enemy type
1. Model: `assets/models/sweeper.vox` (section 8.1) → `build/meshes/sweeper.npz`.
2. Class, `src/bullethell/gameplay/enemies/sweeper.py`:
   ```python
   from __future__ import annotations

   from typing import TYPE_CHECKING

   from bullethell.core.clock import TICK_DT
   from bullethell.gameplay.enemies.enemy import Enemy

   if TYPE_CHECKING:
       from bullethell.gameplay.patterns import Pattern
       from bullethell.gameplay.world import World


   class Sweeper(Enemy):
       """Crosses the screen sideways, firing once on the way."""

       mesh = "sweeper"  # build/meshes/sweeper.npz
       max_hp = 30.0
       radius = 2.0  # hitbox, world units
       points = 500  # 500 or more: the big explosion
       drops = (1, 1, 2)  # power, big power, score items

       def __init__(self, y: float, pattern: Pattern, *, start_x: float, speed: float = 20.0):
           super().__init__(start_x, y)
           self.pattern, self.speed = pattern, speed

       def update(self, world: World) -> None:
           self.x += self.speed * TICK_DT
           if self.age == 30:
               world.fire(self, self.pattern)  # owned by self: stops when it dies or leaves
           if self.x > world.field.view[2] + 5.0:
               self.escaped = True  # gone: removed, no score
   ```
3. Export it from `enemies/__init__.py`.
4. Spawn it from a wave script: `w.spawn(Sweeper(0.3 * hh, Ring(count=10), start_x=w.field.view[0] - 5.0))`.
5. Nothing else is needed for score, drops, shatter, sparks, sound, shake or rumble: they come from `world.events`. The view groups enemies by `mesh`, so a new mesh gets its own instanced draw automatically.
6. Add a test (see `tests/test_enemies.py`), run the playtest bot, and regenerate the UML (`tools/gen_uml.sh`): it is a new class.

To fire several patterns in turn with rests, or to take turns with other enemies, copy `Turret._fire`.

### 8.8 Add a boss or a phase
Bosses are data. In [`bosses.py`](../src/bullethell/gameplay/bosses.py), a factory returns `_boss(w, "NAME", phases, tint)`:
```python
Phase(
    "PHASE NAME",          # shown under the health bar
    1300.0,                # hit points
    (Wave(...), AimedBurst(...)),  # fired in turn, round and round
    Patrol(20.0, 3.0, 600),        # movement: Hover, Patrol or Still
    rest=30,               # ticks between patterns
    under=(Ring(...),),    # optional: repeating beside them all phase long
)
```
Hand the factory to `boss_fight(w, factory)` at the end of a level script. Measure phase lengths with `--boss` on the playtest bot (`--power` sets the player's power) and compare with the figures in the decisions log.

### 8.9 Add or change a level
1. Write a script in [`waves.py`](../src/bullethell/gameplay/waves.py): a generator taking the world. Spawn with `w.spawn(...)`, pace with `yield wait(n)` and `yield until(no_enemies(w))`, finish with `yield from boss_fight(w, ...)`. Place things as fractions of `w.field.half_width`/`half_height`; enter from `w.field.entry_y`.
2. Add a `Level(name, sky_key, script, song_key)` to `LEVELS` in [`levels.py`](../src/bullethell/gameplay/levels.py). The campaign plays them in order with warps between and loops. Add a `STAGES` entry to start there with `--stage`.
3. Playtest: `uv run python -m bullethell.tools.playtest --level N --seeds 3 --skill player` (and `novice`). Aim for zero "trapped" hits.

### 8.10 Where the balance numbers live
| What | Where |
|---|---|
| Ship speed, momentum (`ACCEL_TIME`, `DECEL_TIME`), hitbox, graze, fire rate | `gameplay/player.py` |
| Shot levels, damage, homing | `gameplay/power.py` |
| Enemy hit points, hitbox, points, drops | the class attributes in `gameplay/enemies/` |
| Boss phases | `gameplay/bosses.py` |
| Waves, grunt shots per level, turret layouts | `gameplay/waves.py` |
| Bullet looks and hitboxes | `gameplay/styles.py` |
| Items | `gameplay/items.py` |
| Field size | `gameplay/playfield.py` (and section 7, "coupled numbers") |

### 8.11 Before committing
- `uv run ruff check src tests` and `uv run ruff format src tests`
- `uv run pytest`
- gameplay changes: the playtest bot on the affected levels;
- pools, collision, emitters or rendering: `tests/bench_pools.py`, and `uv run game --frames 1200 --no-vsync --stage stress` (compare the CPU columns);
- visuals: `--capture` a frame and look at it;
- shaders and models: both `.spv` and `.msl` built; `build/` committed;
- new classes: `tools/gen_uml.sh`;
- a decision made or changed: a line in PLAN.md's decisions log.

---

## 9. Explaining it

A walkthrough that builds up in a sensible order:
1. **The constraint.** 60 frames per second, thousands of bullets, Python is slow at loops.
2. **The rule.** Objects for logic, arrays for bulk data. Show the benchmark table in `report/design.md` (12x for bullets, 71x for shots against enemies).
3. **The object side.** The abstract classes and their families (`Scene`, `Enemy`, `Pattern`, `Pool`, `Renderer`, `PostEffect`, `Widget`, `Audio`, `Movement`), with one example each of polymorphism (`enemy.step(world)` for every enemy), a template method (`Enemy.step` → `update`; `Audio.play` → backend), composition (a `Boss` is `Phase`s of `Pattern`s and a `Movement`) and coroutines (a level script reads like a story).
4. **A bullet's life.** A pattern yields; the emitter writes a volley into the pool with one call; the pool moves every bullet in a few NumPy operations; collision is one distance test over all of them; the same arrays become the GPU's instance rows; one draw call per bullet mesh.
5. **A tick and a frame** (section 3): fixed 60 Hz gameplay, interpolated rendering, determinism.
6. **The picture.** Voxel models meshed offline, one lit instanced pipeline, a sky made of planes under the camera, analytic particles, the post chain and the CRT.
7. **Tools and evidence.** The asset build, the tests, the benchmarks, the playtest bot (and how it found the unfair patterns).

Questions likely to come up, with short answers:
- *Why not pygame?* Pygame is built for 2D sprites and has no shader or instanced 3D pipeline of its own (the fallback plan pairs it with ModernGL for that). This game needs instanced 3D meshes and shader post effects; PySDL3 gives SDL3's GPU API from Python.
- *Why not an entity-component system?* Python ECS libraries store Python objects per entity, which is exactly the cost to avoid. Arrays are the faster "components".
- *Why generators for patterns?* A pattern is a sequence over time ("fire, wait 8 ticks, fire turned a little"). A generator keeps its place between ticks, so it reads as straight-line code, without a state machine. One resume per pattern per tick, never per bullet.
- *Is it deterministic?* Yes, for a seed and an input sequence: fixed ticks, one seeded RNG for gameplay, scripts resumed in start order. Visual effects have their own RNGs. The tests and the playtest bot rely on it.
- *How do you know it is fast enough?* `tests/bench_pools.py`: 0.46 ms per tick at 5,200 bullets, 500 shots and 50 enemies, against a 6 ms budget.
- *How are hitboxes fair?* They match what is drawn: the player's is the glowing core; needles are capsules; bullets fly level with the core so what overlaps on screen is what collides.
- *Why HLSL if it runs on Metal?* Written once, compiled to SPIR-V for Vulkan and translated to Metal's language; SDL picks the right one per platform.

---

## 10. Open items
- Run on Windows and Linux (Vulkan) and fix whatever turns up.
- Retake the README screenshots after the zoom-out.
- Tidy the generated UML in draw.io.
- Replace placeholder models and audio with real assets (sections 8.1, 8.2).
- Optional: a bomb, a fallback renderer, the voxel debris layer.
