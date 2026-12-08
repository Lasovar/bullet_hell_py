"""The particle record shared by ``ParticlePool`` and particle.vert.hlsl (which mirrors it).

Particles are analytic: a record holds how a particle was spawned, and the vertex shader computes
where it is at any moment from that alone, so the CPU never updates a particle after spawning it.
20 float32 = 80 bytes, five float4 rows::

    x  y  z  size        spawn position (world units), cube edge at birth
    vx vy vz drag        spawn velocity (units/s); drag k (1/s): velocity decays as exp(-k t)
    ax ay az spin        constant acceleration (units/s²); tumble rate (rad/s)
    birth life stretch emission
    r  g  b  seed

* ``birth`` and ``life`` are in ticks (the pool's clock); the particle is drawn while
  ``0 <= now - birth < life`` and shrinks to nothing at the end of its life.
* ``stretch`` > 0 makes a spark: the cube points along its velocity, lengthened by
  ``1 + stretch * speed``, and does not tumble. Otherwise it tumbles about an axis picked by
  ``seed``.
* ``emission`` is an unlit glow of the colour that fades out over the particle's life (hot
  sparks and embers cool down); ``r, g, b`` is the linear colour, lit like any voxel.
"""

from __future__ import annotations

PARTICLE_FLOATS = 20
(
    PX, PY, PZ, SIZE,
    VX, VY, VZ, DRAG,
    AX, AY, AZ, SPIN,
    BIRTH, LIFE, STRETCH, GLOW,
    PR, PG, PB, SEED,
) = range(PARTICLE_FLOATS)  # fmt: skip
