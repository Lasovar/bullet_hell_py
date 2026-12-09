---
name: add-enemy
description: Use when adding a new enemy, boss, boss phase, or voxel model to bullet_hell_py.
---

# Adding an enemy

1. Model: put the MagicaVoxel file in `assets/models/<name>.vox`. Mark emissive voxels with an emissive material (or the palette convention in `tools/mesher.py`). Run `uv run build-assets` to produce `build/meshes/<name>.npz`.
2. Class: subclass `Enemy` (or `Boss`) in `src/bullethell/gameplay/enemies/<name>.py`.
   - Override `update(dt)` for movement, and attach `Pattern`s for firing.
   - Bosses hold `list[Phase]`; each phase has HP, patterns fired in turn, optional `under` patterns (each repeating beside them for the whole phase), a movement and a break.
3. Enemies are ordinary Python objects (there are only dozens). Their render data still goes through instanced draws grouped by mesh.
4. On death, call the shatter helper so the mesh's voxels spawn as particles, plus score, SFX and a hit-blur pulse.
5. Hitbox: circle radius in gameplay units on the 2D plane, independent of the mesh.
6. Add it to a wave script in `gameplay/waves.py` and playtest.
7. If the class adds a new hierarchy level, regenerate the UML (`tools/gen_uml.sh`).
