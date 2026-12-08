---
name: add-bullet-pattern
description: Use when creating or changing a bullet pattern, emitter behaviour, or bullet motion kind in bullet_hell_py.
---

# Adding a bullet pattern

Patterns are Python coroutines; bullets are rows in a NumPy pool. Never create a Python object per bullet.

1. Subclass `Pattern` in `src/bullethell/gameplay/patterns/<name>.py`. Its `run(emitter)` is a generator:
   ```python
   class Spiral(Pattern):
       arms: int = 6
       def run(self, e: Emitter):
           angle = 0.0
           for _ in range(120):
               e.ring(count=self.arms, speed=90, angle=angle, ang_vel=0.4)
               angle += 0.25
               yield wait(3)
   ```
2. Use the emitter helpers (`ring`, `fan`, `aimed`, `line`). They batch-write into the pool with one slice assignment. If you need a new shape, add a vectorized helper to `Emitter`, not a loop of single spawns.
3. Express motion with the per-bullet parameters: `speed`, `accel`, `angle`, `ang_vel`, `lifetime`, and the scheduled change (`change_at`, `new_speed`, `new_ang_vel`, `aim_flag`).
4. Only if those cannot express it: add a new `kind` value with a masked vectorized update in `BulletPool.update`. Document the kind in the pool module.
5. Timing is in fixed ticks (60/s), never wall-clock seconds.
6. Add a test that runs the pattern headless for N ticks and checks spawn count and timing.
7. Run the pool benchmark if the pattern spawns heavily.
