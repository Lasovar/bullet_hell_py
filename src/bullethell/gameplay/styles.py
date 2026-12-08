"""Bullet looks and hitboxes. Enemy bullets glow white-hot at the core with a coloured rim (their
emission is past lit.frag's heat threshold) and fly above the ships (``BULLET_Z``), so they
outshine every backdrop; the player's own shots are dim, thin and cool, so they never compete
with what can hit you. Hitboxes match what you see: round bullets are circles of about their
visible radius, needles are capsules along their length."""

from __future__ import annotations

from bullethell.gameplay.pools import BulletStyle

BULLET_Z = 1.0  # enemy bullets float above the ships (level with the player's hitbox core)
SHOT_Z = 0.3


def orb(color: tuple[float, float, float]) -> BulletStyle:
    """Round bullet (5-voxel ball, 0.9 units across), tumbling so its band shows."""
    return BulletStyle(
        "orb", radius=0.4, scale=0.18, color=color, emission=1.6, spin=5.0, z=BULLET_Z
    )


def needle(color: tuple[float, float, float]) -> BulletStyle:
    """Long thin bullet (1.1 x 0.45 units), pointing where it flies; a capsule hitbox."""
    return BulletStyle(
        "needle",
        radius=0.21,
        half_length=0.33,
        scale=0.155,
        color=color,
        emission=1.8,
        z=BULLET_Z,
    )


PINK_ORB = orb((1.0, 0.16, 0.45))
GOLD_ORB = orb((1.0, 0.62, 0.08))
CYAN_ORB = orb((0.1, 0.75, 1.0))
VIOLET_ORB = orb((0.62, 0.25, 1.0))
GOLD_NEEDLE = needle((1.0, 0.7, 0.1))
CYAN_NEEDLE = needle((0.15, 0.85, 1.0))
PINK_NEEDLE = needle((1.0, 0.2, 0.55))

#: Dim and thin (no emission of its own: the model's glow alone, below the white-hot threshold).
PLAYER_SHOT = BulletStyle(
    "shot", radius=0.6, scale=0.15, color=(0.13, 0.26, 0.5), emission=0.0, z=SHOT_Z, damage=1.0
)
