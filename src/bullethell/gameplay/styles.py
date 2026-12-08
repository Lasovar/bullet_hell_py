"""Bullet looks and hitboxes. Enemy bullets are bright, saturated and drawn above the ships
(``BULLET_Z``) so they stay readable over everything; hitboxes are smaller than the visuals."""

from __future__ import annotations

from bullethell.gameplay.pools import BulletStyle

BULLET_Z = 1.0  # enemy bullets float above the ships (and level with the player's hitbox dot)
SHOT_Z = 0.3


def orb(color: tuple[float, float, float]) -> BulletStyle:
    """Round bullet (5-voxel ball, about 0.85 units across), tumbling so its band shows."""
    return BulletStyle(
        "orb", radius=0.3, scale=0.17, color=color, emission=0.5, spin=5.0, z=BULLET_Z
    )


def needle(color: tuple[float, float, float]) -> BulletStyle:
    """Long thin bullet (about 1 unit), pointing where it flies."""
    return BulletStyle("needle", radius=0.2, scale=0.15, color=color, emission=0.6, z=BULLET_Z)


PINK_ORB = orb((1.0, 0.16, 0.45))
GOLD_ORB = orb((1.0, 0.62, 0.08))
CYAN_ORB = orb((0.1, 0.75, 1.0))
VIOLET_ORB = orb((0.62, 0.25, 1.0))
GOLD_NEEDLE = needle((1.0, 0.7, 0.1))
CYAN_NEEDLE = needle((0.15, 0.85, 1.0))
PINK_NEEDLE = needle((1.0, 0.2, 0.55))

PLAYER_SHOT = BulletStyle(
    "shot", radius=0.6, scale=0.18, color=(0.45, 0.9, 1.0), emission=0.6, z=SHOT_Z, damage=1.0
)
