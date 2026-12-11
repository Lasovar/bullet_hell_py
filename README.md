# bullet_hell_py

A top-down space shooter of the "bullet hell" kind, written in Python. Fly through three levels of enemy waves and phased boss fights, and weave through thousands of bullets. The voxel ships are real 3D models on a tilted camera, over a procedural nebula sky. The picture goes through GPU post effects: bloom, motion blur, chromatic aberration and a CRT screen.

![Level 1: a turret's spiral, homing shots curving away to the side](docs/screenshots/level1.jpg)

## Play

```sh
./run.sh          # macOS and Linux
run.bat           # Windows
```

That is the only step. The script installs [uv](https://docs.astral.sh/uv/) if it is missing, and uv fetches the dependencies. It uses any installed Python 3.13 or newer, and downloads one if none is installed (unless your uv is set not to download Python, as the Fedora package is; then install `python3.13` or newer yourself). The pinned SDL libraries download on the first start, so the first run needs internet. The compiled shaders and models are in the repository, so nothing needs to be built.

The game renders with Metal on macOS and with Vulkan on Windows and Linux (any GPU driver with Vulkan support). It was developed and tested on macOS with Apple silicon.

### Controls

Keyboard or gamepad (Xbox, PlayStation, Switch and most others; plug one in at any time). The hints at the bottom of each screen follow whichever you used last.

| Action | Keyboard | Gamepad |
|---|---|---|
| move | Arrows or WASD | left stick or d-pad |
| shoot (hold) | Z, J or Space | A / cross, or right trigger |
| focus: move slowly, tighter shot, your hitbox glows | Shift | X / square, either shoulder, or left trigger |
| pause (again to resume) | Esc or P | Start |
| select in menus | Enter or Z | A / cross, or Start |
| back in menus | Backspace or Esc | B / circle, or Back |
| quit (title, pause or game-over screen) | Q | the title menu's QUIT |

The stick moves the ship at full speed wherever it points; focus is the slow mode. The gamepad rumbles on hits and big explosions (switch it off under OPTIONS).

### How it plays

- **Dodge.** Only the glowing core of your ship can be hit, and it is much smaller than the ship. Passing close to a bullet scores a graze.
- **Power up.** Destroyed enemies drop P items (power) and star items (score). Power adds shot streams, then teal homing shots. Homing shots go for enemies off to the side, which your main shot cannot reach. Losing a ship costs some power.
- **Collect.** Fly up into the top third of the field and every item on screen flies to you. Score items are worth more the higher you catch them.
- **Bosses.** Each level ends with a boss fought in phases. Breaking a phase clears the screen and scores a bonus.
- **Lives.** You start with three ships. Score earns more: at 30,000, 80,000 and 150,000 points, then every 100,000 (up to eight ships). The best ten scores are kept with a three-letter name.

High scores and options are saved per user:
- macOS: `~/Library/Application Support/bullet_hell_py/`
- Windows: `%APPDATA%\bullet_hell_py\`
- Linux: `~/.local/share/bullet_hell_py/`

### Options

The options menu switches effects on and off (bloom, blur, chromatic aberration, screen shake, CRT, gamepad rumble) and sets the music and sound volume. From the command line (`./run.sh` passes everything on to `uv run game`):

```sh
uv run game --stage stage2        # skip the title, start at level 2 (stage1, stage2, stage3)
uv run game --no crt,shake        # switch effects off for this run (also bloom, blur, aberration, rumble)
uv run game --mute                # no sound
uv run game --render-scale 0.5    # render the 3D scene at half resolution (slower GPUs)
uv run game --size 1920x1080      # initial window size
```

## Screenshots

| | |
|---|---|
| ![Title screen](docs/screenshots/title.jpg) | ![The Warden's last phase](docs/screenshots/boss.jpg) |
| Title screen | Level 1 boss, "Crown of Thorns" |
| ![Level 3](docs/screenshots/level3.jpg) | ![Level 1](docs/screenshots/level1.jpg) |
| Level 3: a line of petal turrets | Level 1 |

## How it is built

Python cannot loop over thousands of bullets 60 times a second, so the game splits its work in two:
- **Logic as objects.** Scenes, enemies, bosses, bullet patterns, menus, effects and audio are classes in abstract-base-class hierarchies.
- **Bulk data as arrays.** Bullets, shots, items and particles live in NumPy arrays, updated with vectorized operations. The same arrays are uploaded to the GPU as instance buffers.

For 5,000 bullets the arrays are about 12x faster than one object per bullet. Testing 500 shots against 50 enemies, every pair, they are about 70x faster. A whole gameplay tick at that load takes 0.5 ms.

- [`docs/report/design.md`](docs/report/design.md): the design write-up, with the measurements.
- [`docs/PLAN.md`](docs/PLAN.md): every design decision and the reason for it.
- [`docs/ONBOARDING.md`](docs/ONBOARDING.md): a technical tour for developers: how it runs, what changed from the plan, and how to add models, shaders, patterns and enemies.
- [`docs/uml/`](docs/uml/): class diagrams generated from the code.

Stack:
- Python 3.13 or newer, with uv.
- [PySDL3](https://github.com/Aermoss/PySDL3) for the window, input and audio (SDL3_mixer), and for rendering through the SDL GPU API.
- NumPy.
- HLSL shaders, compiled to SPIR-V and Metal Shading Language.
- Models drawn in MagicaVoxel (`.vox`) and meshed offline. The current models are placeholders.

### For developers

```sh
uv run game --dev                 # hot-reload shaders and .vox models, dev overlay (F3)
uv run pytest                     # tests
uv run build-assets --force       # recompile shaders (needs the LunarG Vulkan SDK) and meshes
uv run python tests/bench_pools.py                     # gameplay cost per tick, reference load
uv run python tests/bench_objects.py                   # objects vs arrays
uv run python -m bullethell.tools.playtest --level 1   # a bot plays a level: where it gets hit
uv run game --frames 1200 --no-vsync --stage stress    # rendering benchmark
tools/gen_uml.sh                  # regenerate the class diagrams
```

Only shader authors need the Vulkan SDK (DXC and SPIRV-Cross); players never build shaders.

## Credits

- 8x8 bitmap font: font8x8 (public domain).
- Sound effects and music are synthesized in code with NumPy, as placeholders. A `.wav` or `.ogg` with the same name in `assets/audio/` replaces any of them.
- Built on SDL 3, PySDL3 and NumPy.

## Note

This project was AI-generated: the code, shaders, documentation and placeholder assets were written by an AI coding assistant, under the author's direction and playtesting.
