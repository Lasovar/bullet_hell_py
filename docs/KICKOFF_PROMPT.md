# Kickoff prompt for Claude Code

Paste the text below into Claude Code as the first message. Starting in plan mode is recommended.

---

Read `CLAUDE.md` and `docs/PLAN.md` fully before doing anything. They hold every design decision for this project; treat them as settled unless you hit a concrete technical blocker, and if you do, stop and tell me instead of working around it.

Your task now is **Milestone M0 (the spike)** from PLAN.md §8, and nothing beyond it. The goal is to prove the stack works on my Mac before we build on it.

Deliver:
1. A uv project: `pyproject.toml` (Python 3.13 pinned in `.python-version`, PySDL3 pinned to an exact version, numpy, pytest, ruff), `uv.lock`, the `game` and `build-assets` entry points, and `run.sh` + `run.bat` that install uv if missing and then run `uv run game`.
2. The folder layout from PLAN.md §5 (create only what M0 needs, plus empty packages where useful).
3. A minimal `build-assets` that compiles every `assets/shaders/*.hlsl` to `.spv` and `.msl` in `build/shaders/` using the shadercross bundled with PySDL3, with the hash-based incremental manifest.
4. An SDL3 window with a GPU device created for **SPIRV | MSL only** (no DXIL/DXBC).
5. 5,000 instanced cubes drawn from a float32 NumPy instance array that is updated each frame with vectorized math (e.g. orbiting), on a tilted perspective camera with depth.
6. Render to an offscreen RGBA16F target, then one full-screen post pass (simple CRT: scanlines + vignette + slight curvature) to the swapchain.
7. A frame-time readout (console is fine for M0).

Then stop and report:
- Whether HLSL → SPIR-V/MSL compiled through PySDL3's bundled shadercross on macOS. If it didn't, say exactly what failed and propose the fallback from PLAN.md §3 (Open questions); don't implement it without asking.
- Average and worst frame time, and Python time per frame spent updating the instance array.
- Any PySDL3 problems (missing bindings, ctypes friction, crashes) and how you handled them.
- Anything in PLAN.md you think should change as a result.

Rules: follow the hard rules in CLAUDE.md, commit in small logical steps on a branch named `m0-spike`, and don't start M1.
