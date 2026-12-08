---
name: hot-path-review
description: Use before finishing any change that touches the frame loop, pools, collision, emitters, rendering or instance upload, or when frame time regresses in bullet_hell_py.
---

# Hot-path review

Check the change against these rules:

1. No Python `for`/`while` loop whose length scales with bullet or particle count.
2. No per-bullet or per-particle Python objects, method calls or dict lookups.
3. No array allocation inside the frame loop. Preallocate and use `out=` or in-place ops (`+=`, `np.multiply(a, b, out=c)`).
4. float32 for everything uploaded to the GPU; no implicit float64 upcasts (watch Python float scalars combined with arrays of other dtypes).
5. Masks: compute once per tick, reuse. Prefer `np.flatnonzero(alive)` once per pool per tick.
6. One GPU upload per pool per frame; one instanced draw per mesh type per pass.
7. ctypes calls into SDL are not free: no per-entity SDL calls.

Then measure:
- `uv run python tests/bench_pools.py`: compare update time per tick against the previous run.
- `uv run game --dev`: read tick time, render time and draw calls from the overlay.

Report the numbers alongside the change. If tick time exceeds 6 ms at the reference load (5k enemy bullets, 500 player bullets, 50 enemies), fix it before moving on.
