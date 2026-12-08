---
name: add-shader
description: Use when adding or changing an HLSL shader or render pipeline (post effect, background, mesh, particle shader) in bullet_hell_py.
---

# Adding or changing a shader

1. Write HLSL in `assets/shaders/<name>.<stage>.hlsl` (`stage` = `vert`, `frag` or `comp`). Shared code goes in `assets/shaders/include/*.hlsli`.
2. Follow SDL GPU register conventions for SPIR-V/MSL output:
   - Vertex: textures/samplers `space0`, storage `space0`, uniforms `register(b*, space1)`.
   - Fragment: textures/samplers `space2`, uniforms `register(b*, space3)`.
   - Compute: read-only `space0`, read-write `space1`, uniforms `space2`.
   Check the SDL_CreateGPUShader docs if unsure; a wrong space compiles but binds nothing.
3. Keep uniform structs 16-byte aligned; mirror them in Python as a NumPy structured dtype (float32) next to the pipeline code.
4. Run `uv run build-assets`. It must produce both `build/shaders/<name>.<stage>.spv` and `.msl`. A change is not done until both compile.
5. Register the pipeline in `render/sdl3/` (or the effect in `render/post/` as a `PostEffect` subclass). Never call SDL GPU from gameplay code.
6. Run `uv run game --dev`, check the result on Mac (Metal), report frame time from the overlay.
7. Commit the source and the compiled outputs in `build/`.

Effects driven by gameplay events (hit blur, aberration pulse, warp) read a single scalar uniform that gameplay sets through the `Renderer`/`PostChain` API, not through direct shader access.
