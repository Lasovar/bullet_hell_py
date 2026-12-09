# bullet_hell_py: design write-up

*Objects for logic, arrays for bulk data.*

bullet_hell_py is a top-down space shooter of the "bullet hell" kind. The player dodges thousands of enemy bullets while shooting back. It is written in Python 3.13. Voxel-art ships are drawn as real 3D meshes on a tilted camera, over a procedural sky, through a chain of GPU post effects. The code is about 11,000 lines in 100 modules, with 22 shaders and about 180 tests.

The game has to run at 60 frames per second. That gives every frame 16.7 ms, and the plan reserves at most 6 ms of it for gameplay logic. At the busiest moments that logic covers about 5,000 enemy bullets, 500 player shots and 50 enemies. Python runs plain loops about a hundred times slower than C. This document explains how the design fits inside that budget and still uses the object-oriented techniques the course asks for.

## 1. The rule

There are two kinds of things in the game:

| | Logic | Bulk data |
|---|---|---|
| Examples | player, enemies, bosses and their phases, bullet patterns, scenes, menus, post effects, audio | enemy bullets, player shots, items, particles |
| How many | one to dozens | hundreds to tens of thousands |
| Per tick | a few method calls each | the same arithmetic for every element |
| Written as | classes, inheritance, abstract base classes | NumPy arrays, one array per field (struct of arrays) |

Logic is written as ordinary objects. Each object has a clear job, behaviour is shared through inheritance, and the rest of the game uses it through an abstract base class. Bulk data is never an object per element. A bullet is one slot in a set of parallel arrays (x, y, angle, speed, ...), and all bullets move together in a few vectorized NumPy operations, whose loops run in C. The project's hard rules say so (`CLAUDE.md`): no Python object per bullet or particle, no Python loop over them, and no Python loop or method call in a per-frame path that grows with their number.

The two sides never conflict, because they meet only at a few narrow places (section 4).

## 2. The evidence

`tests/bench_objects.py` does the same per-tick bullet work both ways. It moves the bullets (speed, acceleration, turning), removes those that left the field, tests them against the player's hitbox and packs the survivors into float32 rows for the GPU. The object version keeps a list of `Bullet` objects (with `__slots__`, the fast kind). The array version is the game's own `BulletPool` and collision code. It also tests the player's shots against the enemies, every pair, as nested loops or as one broadcast matrix.

Median time per tick, measured on an Apple M5 Pro with Python 3.13.15 and NumPy 2.5.5:

| Work per tick | Objects | Arrays | Faster by |
|---|---:|---:|---:|
| 1,000 bullets | 0.35 ms | 0.05 ms | 7x |
| 5,000 bullets | 1.81 ms | 0.16 ms | 12x |
| 20,000 bullets | 6.72 ms | 0.57 ms | 12x |
| 500 shots x 50 enemies, every pair | 2.19 ms | 0.03 ms | 71x |

The array version also does more than the object version: it writes 12 interpolated columns per bullet, where the object version packs only 5.

With objects, these two jobs alone take about 4 ms of the 6 ms budget at the reference load. Nothing else would fit: patterns, scheduled bullet changes, grazes, homing shots, items, enemies. With arrays the whole gameplay tick takes 0.46 ms at that load (`tests/bench_pools.py`: 5,204 enemy bullets, 500 shots, 50 enemies; p99 0.69 ms).

A second reason not to use objects: the GPU wants bullets as one contiguous float32 array. With objects, every frame would rebuild that array from thousands of attributes (the `np.array([...])` line in the benchmark). With arrays, the pool is already in that form: `BulletPool.write_instances` gathers the live bullets with `np.take` into an array the renderer uploads in one copy.

## 3. The object side

### Hierarchies and abstract base classes

Every family of game parts has an abstract base class (`abc.ABC` with `@abstractmethod`). The rest of the game uses each family only through its base type:

```mermaid
classDiagram
    class Scene {
        <<abstract>>
        update()
        render()
    }
    Scene <|-- GameScene
    Scene <|-- MenuScene
    MenuScene <|-- TitleScene
    MenuScene <|-- OptionsScene
    MenuScene <|-- PauseScene
    MenuScene <|-- GameOverScene
    MenuScene <|-- ScoresScene
    class Enemy {
        <<abstract>>
        step()
        update()
        hit()
    }
    Enemy <|-- Grunt
    Enemy <|-- Turret
    Enemy <|-- Boss
    Boss o-- Phase
    Phase o-- Movement
    class Movement {
        <<abstract>>
        offset()
    }
    Movement <|-- Hover
    Movement <|-- Patrol
    Movement <|-- Still
    class Pattern {
        <<abstract>>
        run()
    }
    Pattern <|-- Ring
    Pattern <|-- Spiral
    Pattern <|-- AimedBurst
    Pattern <|-- Converge
    Pattern <|-- Petals
    Pattern <|-- Wave
    class Pool {
        <<abstract>>
        update()
    }
    Pool <|-- BulletPool
    Pool <|-- ItemPool
    Pool <|-- ParticlePool
```

The diagram shows only the gameplay and scene families. The other base classes are:

| Base class | Concrete classes | Used through the base by |
|---|---|---|
| `Renderer` | `SDL3GPURenderer` | every scene: gameplay code never calls the GPU directly |
| `PostEffect` | bloom, tonemap, CRT, chromatic aberration, two motion blurs | `PostChain`, which runs any list of effects |
| `Widget` | `Label` → `Hint`, `Button` → `Choice`, `Menu`, `ScoreBoard`, `HealthBar`, `NameField`, `BossBar`, `PowerLevel`, `Banner` | menus and the HUD, which only call `draw` and `handle` |
| `Audio` | `SDLMixerAudio`, `NullAudio` | scenes, which play sounds by name and do not know whether a sound device exists |

The full diagram is generated from the code by `tools/gen_uml.sh` (pyreverse, Mermaid output in `docs/uml/`).

### Techniques used

**Polymorphism.** The world steps every enemy the same way: `enemy.step(world)`. A grunt flies a curve, a turret glides in and holds, a boss runs its phases. The scene manager calls `update` and `render` on whichever scene is on top. The pause menu is drawn over the game because the game scene is still below it on the stack.

**Template methods.** `Enemy.step` does the work every enemy shares: it keeps last tick's pose for interpolation, ages the enemy and fades its hit flash. Then it calls the abstract `update`, which each subclass writes. `Audio.play` handles throttling and volume, then calls the backend's `_start_sound`.

**Composition and strategy.** A `Boss` holds `Phase`s, and each phase holds its `Pattern`s and a `Movement`. The three bosses are data built from these parts, not three subclasses. `Game` passes one `Services` object (renderer, input, audio, scores, ...) to every scene. That is the only shared state; there are no globals.

**Coroutines.** A pattern's `run` is a Python generator that fires a volley, then `yield wait(n)`. A scheduler resumes every generator once per tick, in a fixed order. A level script reads like a story: spawn five grunts, wait until they are gone, warn, bring in the boss. Each generator is resumed once per pattern per tick, never once per bullet.

**Encapsulation.** A pool keeps its arrays, free-slot stack and scratch buffers behind `spawn`, `kill`, `update` and `write_instances`. Nothing outside the pool resizes or reorders them.

## 4. The array side, and where the two meet

**Pools.** `Pool` holds fixed-capacity slots with an `alive` mask, a stack of free slots that hands out low indices first, and a high-water mark. Updates therefore run over `[:high]` only, and the live slots stay packed at the start. Every array has an explicit dtype, is allocated once, and is updated in place (`np.multiply(a, b, out=c)`), so a tick allocates nothing that grows with the bullet count.

**Bullet motion is data, not code.** A bullet has a speed, acceleration and turn rate, plus one scheduled change: on tick `change_at` it gets a new speed, acceleration and turn rate, and may turn towards the player. That covers braking, aiming, curving, and curving for a while then flying straight. So no pattern needs Python code per bullet. Homing shots are the one extra "kind". Each tick they form one shots x enemies cost matrix and take an argmin per row.

**Where logic meets data.**
- An `Emitter` turns one volley into one `BulletPool.spawn` call. A ring of 24 bullets is one `np.arange`, not 24 objects.
- Collisions are broadcasts: bullets against the player's hitbox, and shots against enemies as a matrix. Python then loops only over the handful of enemies hit that tick.
- The world reports what happened in a tick (`TickEvents`: hits, kills, grazes, as small arrays). Effects and sound read those reports, so presentation stays out of the gameplay code.
- Particles are computed on the GPU. The CPU writes a particle's starting values once, when it is spawned, and the vertex shader works out its position at any time from those values. Updating 17,000 particles costs the CPU 0.024 ms per tick.

**Rendering.** There is one upload per pool per frame and one instanced draw per mesh type, whatever the bullet count.

## 5. Fixed timestep and determinism

Gameplay advances in fixed 1/60 s ticks, and rendering interpolates between the last two. All gameplay randomness comes from one seeded generator (visual effects have their own), and the scheduler runs scripts in start order. A run is therefore exactly repeatable for a seed and an input sequence. The tests and the playtest bot both rely on this.

## 6. Measurements

All figures are from an M5 Pro (macOS, Metal), using the commands named.

| What | Result | Command |
|---|---|---|
| Gameplay tick at the reference load | 0.46 ms average, 0.69 ms p99 (budget 6 ms) | `uv run python tests/bench_pools.py` |
| Building the bullet instance rows | 0.22 ms per frame | same |
| Objects vs arrays | 7–71x (section 2) | `uv run python tests/bench_objects.py` |
| Stress stage at 3456 x 2112, uncapped | CPU per frame 0.39 ms (render 0.33 ms); about 250 fps | `uv run game --frames 1200 --no-vsync --stage stress --size 1728x1056` |
| Particles, 17,000 alive | update 0.024 ms, spawning 0.074 ms per tick | `tests/bench_pools.py` |

At the stress load, the CPU work is a small fraction of the frame. The rest of each frame is the GPU and the display's own pacing.

## 7. Testing and balancing

About 180 unit tests (pytest, under 2 s) cover:
- the voxel file parser and mesher;
- pool invariants, collision maths and scheduler timing;
- patterns, enemies, bosses, items and power;
- menus, the HUD and saved data.

Two benchmarks track performance. `tests/bench_pools.py` measures the gameplay tick at the reference load. `tests/bench_objects.py` gives the comparison in section 2.

Balancing uses a headless playtest bot (`bullethell.tools.playtest`). Every tick it predicts the nearby bullets for half a second ahead, then picks the safest of 17 inputs. It has human-like limits: a reaction time, a limited decision rate and straight-line guesses of where bullets go. The bot is just more gameplay code, so it reuses the arrays.

The bot found the patterns that left no way out:
- swaying needle streams that sweep sideways faster than the ship can fly;
- curving bullets that circled on screen for seconds.

After the fixes, its hits went from dozens per level to at most one.

## 8. Summary

Objects hold the logic, so the code stays readable and extensible: there are several hierarchies, each used through an abstract base. NumPy arrays hold everything numerous, so the expensive work runs in C, and the same arrays are what the GPU draws. The objects never touch individual bullets, so neither side slows the other down. Measured on this machine, the result fits in under a tenth of the 6 ms gameplay budget.
