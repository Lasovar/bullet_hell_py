"""Generate the placeholder voxel models in ``assets/models/`` (replace them with real art).

``uv run python -m bullethell.tools.placeholders`` rewrites every model listed in ``MODELS``.
Models face +y (nose forward), z up. Emissive palette entries carry MagicaVoxel ``_emit``
materials, so they open and edit normally in MagicaVoxel.
"""

from __future__ import annotations

import numpy as np

from bullethell import paths
from bullethell.tools.vox import write_vox

HULL, HULL_DARK, ACCENT, COCKPIT, ENGINE = 1, 2, 3, 4, 5
ENEMY, ENEMY_DARK, ENEMY_EYE, ORB, ORB_BAND, ENEMY_ARMOR = 6, 7, 8, 9, 10, 11
TURRET, TURRET_DARK, TURRET_CORE, SHOT = 12, 13, 14, 15
ITEM_RED, ITEM_BLUE, ITEM_GOLD, ITEM_MARK = 16, 17, 18, 19
BOSS_HULL, BOSS_DARK, BOSS_PLATE, BOSS_CORE, BOSS_GLOW = 20, 21, 22, 23, 24

PALETTE = np.zeros((256, 4), dtype=np.uint8)
PALETTE[:, 3] = 255
PALETTE[HULL] = (205, 215, 232, 255)
PALETTE[HULL_DARK] = (58, 66, 96, 255)
PALETTE[ACCENT] = (30, 190, 255, 255)
PALETTE[COCKPIT] = (130, 240, 255, 255)
PALETTE[ENGINE] = (255, 120, 30, 255)
PALETTE[ENEMY] = (228, 36, 132, 255)
PALETTE[ENEMY_DARK] = (82, 16, 58, 255)
PALETTE[ENEMY_EYE] = (255, 226, 50, 255)
PALETTE[ORB] = (255, 255, 255, 255)
PALETTE[ORB_BAND] = (150, 150, 175, 255)
PALETTE[ENEMY_ARMOR] = (255, 214, 232, 255)  # pale top plates: catch the light
PALETTE[TURRET] = (196, 184, 160, 255)  # ivory armour: lighter than any sky
PALETTE[TURRET_DARK] = (52, 40, 70, 255)
PALETTE[TURRET_CORE] = (255, 70, 40, 255)
PALETTE[SHOT] = (255, 255, 255, 255)
PALETTE[ITEM_RED] = (235, 40, 48, 255)
PALETTE[ITEM_BLUE] = (40, 105, 255, 255)
PALETTE[ITEM_GOLD] = (255, 196, 40, 255)
PALETTE[ITEM_MARK] = (255, 255, 255, 255)
# Boss colours are near-neutral: each boss tints the model its own colour.
PALETTE[BOSS_HULL] = (128, 120, 150, 255)
PALETTE[BOSS_DARK] = (40, 36, 54, 255)
PALETTE[BOSS_PLATE] = (178, 172, 192, 255)
PALETTE[BOSS_CORE] = (255, 236, 200, 255)
PALETTE[BOSS_GLOW] = (255, 150, 70, 255)


def _emit(strength: float, flux: int = 0) -> dict[str, str]:
    return {"_type": "_emit", "_emit": str(strength), "_flux": str(flux)}


MATERIALS = {
    COCKPIT: _emit(0.6),
    ENGINE: _emit(1.0, 1),
    ENEMY_EYE: _emit(1.0, 1),
    ORB: _emit(0.8),
    TURRET_CORE: _emit(1.0, 1),
    SHOT: _emit(0.5, 1),  # player shots stay dim (the flames add their own glow)
    BOSS_CORE: _emit(1.0, 1),
    BOSS_GLOW: _emit(0.8, 1),
}


def player() -> np.ndarray:
    """Delta-wing fighter, 15 x 17 x 3."""
    g = np.zeros((15, 17, 3), dtype=np.uint8)
    g[6:9, 1:14, 0:2] = HULL  # fuselage
    g[7, 14:16, 0:2] = HULL  # nose
    g[7, 16, 1] = ACCENT
    for y in range(2, 10):  # delta wing, tapering towards the nose
        half = 7 - max(0, y - 3)
        row = g[7 - half : 8 + half, y, 0]
        row[row == 0] = HULL
    g[7 - 7 : 8 + 7, 2, 0] = HULL_DARK  # trailing edge
    g[0:2, 2:5, 0:2] = ACCENT  # wingtip fins
    g[13:15, 2:5, 0:2] = ACCENT
    g[7, 3:8, 2] = HULL_DARK  # spine
    g[7, 8:11, 2] = COCKPIT
    g[5, 0:3, 0:2] = HULL_DARK  # engine pods with glowing exhausts
    g[9, 0:3, 0:2] = HULL_DARK
    g[5, 0, 0:2] = ENGINE
    g[9, 0, 0:2] = ENGINE
    return g


def grunt() -> np.ndarray:
    """Pincer drone, 13 x 11 x 5: rounded body, two forward claws, one glowing eye."""
    x, y, z = np.indices((13, 11, 5))
    body = ((x - 6) / 4.2) ** 2 + ((y - 4.5) / 3.8) ** 2 + ((z - 2) / 2.2) ** 2 <= 1.0
    g = np.zeros((13, 11, 5), dtype=np.uint8)
    g[body] = ENEMY
    g[body & (z <= 0)] = ENEMY_DARK
    g[body & (z >= 4)] = ENEMY_ARMOR
    for cx in (1, 11):  # claws
        g[cx : cx + 1, 4:10, 1:3] = ENEMY_DARK
        g[cx : cx + 1, 10, 1:3] = ENEMY_ARMOR
    g[2, 4:6, 1:3] = ENEMY_DARK  # claw roots into the body
    g[10, 4:6, 1:3] = ENEMY_DARK
    g[5:8, 8, 2:4] = ENEMY_EYE
    return g


def orb() -> np.ndarray:
    """Bullet orb, 5 x 5 x 5: glowing sphere with a darker equator band (shows spin)."""
    x, y, z = np.indices((5, 5, 5))
    ball = (x - 2) ** 2 + (y - 2) ** 2 + (z - 2) ** 2 <= 2.45**2
    g = np.where(ball, ORB, 0).astype(np.uint8)
    g[ball & (z == 2) & ((x == 0) | (x == 4) | (y == 0) | (y == 4))] = ORB_BAND
    return g


def turret() -> np.ndarray:
    """Gun platform, 15 x 15 x 7: round armoured hull, four barrels, glowing core ring."""
    x, y, z = np.indices((15, 15, 7))
    r = np.hypot(x - 7, y - 7)
    g = np.zeros((15, 15, 7), dtype=np.uint8)
    g[(r <= 6.6) & (z <= 1)] = TURRET_DARK  # skirt
    g[(r <= 6.0) & (z >= 1) & (z <= 3)] = TURRET
    g[(r <= 3.6) & (z >= 4) & (z <= 5)] = TURRET
    g[(r > 2.4) & (r <= 3.6) & (z == 4)] = TURRET_CORE  # core ring under the dome
    g[(r <= 1.5) & (z == 6)] = TURRET_CORE  # eye on top
    g[6:9, 12:15, 2:4] = TURRET_DARK  # main barrel (forward, +y)
    g[7, 14, 2:4] = TURRET_CORE
    for sl in (
        (slice(6, 9), slice(0, 2)),
        (slice(0, 2), slice(6, 9)),
        (slice(13, 15), slice(6, 9)),
    ):
        g[sl[0], sl[1], 2:4] = TURRET_DARK  # side and rear barrels
    for angle in (0.785, 2.356, 3.927, 5.498):  # armour notches between the barrels
        nx, ny = 7 + 5.4 * np.cos(angle), 7 + 5.4 * np.sin(angle)
        g[(np.hypot(x - nx, y - ny) <= 1.1) & (z == 3)] = TURRET_DARK
    return g


def _bolt(length: int, arms: slice, core: int, rim: int) -> np.ndarray:
    """3 x ``length`` x 3 bolt along +y: a core column with a plus-shaped rim over ``arms``."""
    g = np.zeros((3, length, 3), dtype=np.uint8)
    g[1, :, 1] = core
    g[0, arms, 1] = g[2, arms, 1] = g[1, arms, 0] = g[1, arms, 2] = rim
    return g


def shot() -> np.ndarray:
    """Player shot, 3 x 9 x 3: a long glowing bolt."""
    return _bolt(9, slice(2, 6), SHOT, SHOT)


def needle() -> np.ndarray:
    """Needle bullet, 3 x 7 x 3: a glowing core showing along its top (white-hot from above),
    darker sides (tinted per bullet)."""
    g = _bolt(7, slice(1, 6), ORB, ORB_BAND)
    g[1, 1:6, 2] = ORB
    return g


def boss() -> np.ndarray:
    """Mothership, 29 x 23 x 8: a broad armoured hull, two forward prongs, gun pods on the
    flanks, a glowing core under a ring of plates, and an engine bank at the back."""
    x, y, z = np.indices((29, 23, 8))
    g = np.zeros((29, 23, 8), dtype=np.uint8)
    body = ((x - 14) / 12.5) ** 2 + ((y - 11) / 8.5) ** 2 <= 1.0
    g[body & (z >= 1) & (z <= 3)] = BOSS_HULL
    g[(((x - 14) / 11.0) ** 2 + ((y - 11) / 7.0) ** 2 <= 1.0) & (z == 0)] = BOSS_DARK
    deck = ((x - 14) / 7.5) ** 2 + ((y - 11) / 5.5) ** 2 <= 1.0
    g[deck & (z >= 4) & (z <= 5)] = BOSS_PLATE
    r = np.hypot(x - 14, y - 12)
    g[(r <= 3.2) & (z == 6)] = BOSS_DARK  # the core's housing
    g[(r <= 2.0) & (z >= 6) & (z <= 7)] = BOSS_CORE
    for px in (6, 20):  # forward prongs, glowing at the tips
        g[px : px + 3, 17:23, 1:4] = BOSS_DARK
        g[px + 1, 21:23, 2] = BOSS_GLOW
    for cx in (2, 26):  # flank gun pods
        pod = (np.hypot(x - cx, y - 9) <= 2.6) & (z >= 1) & (z <= 4)
        g[pod] = BOSS_PLATE
        g[(np.hypot(x - cx, y - 9) <= 1.2) & (z == 4)] = BOSS_GLOW
    g[9:20, 0:2, 1:4] = BOSS_DARK  # engine bank
    g[10:19:2, 0, 2] = BOSS_GLOW
    for angle in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):  # plates round the deck
        nx, ny = 14 + 9.5 * np.cos(angle), 11 + 6.8 * np.sin(angle)
        g[(np.hypot(x - nx, y - ny) <= 1.3) & (z == 4)] = BOSS_DARK
    return g


P_MARK = ("####.", "#...#", "####.", "#....", "#....")
STAR_MARK = ("..#..", ".###.", "#####", ".###.", "..#..")


def _tile(size: int, body: int, mark: tuple[str, ...], rim: int | None = None) -> np.ndarray:
    """An item: a ``size`` square tile, 3 voxels thick, corners cut, with a glowing 5 x 5
    ``mark`` (rows top to bottom, ``#`` lit) set into its top face."""
    g = np.zeros((size, size, 3), dtype=np.uint8)
    g[:, :, :] = body
    if rim is not None:
        g[[0, -1], :, 1:] = rim
        g[:, [0, -1], 1:] = rim
    for cx in (0, size - 1):
        for cy in (0, size - 1):
            g[cx, cy, :] = 0
    off = (size - 5) // 2
    for row, line in enumerate(mark):
        for col, c in enumerate(line):
            if c == "#":
                g[off + col, off + 4 - row, 2] = ITEM_MARK
    return g


def item_power() -> np.ndarray:
    """Power item, 7 x 7 x 3: a red tile marked P."""
    return _tile(7, ITEM_RED, P_MARK)


def item_big() -> np.ndarray:
    """Big power item, 9 x 9 x 3: a larger red tile with a gold rim, marked P."""
    return _tile(9, ITEM_RED, P_MARK, rim=ITEM_GOLD)


def item_point() -> np.ndarray:
    """Score item, 7 x 7 x 3: a blue tile marked with a star."""
    return _tile(7, ITEM_BLUE, STAR_MARK)


MODELS = {
    "player": player,
    "grunt": grunt,
    "orb": orb,
    "turret": turret,
    "shot": shot,
    "needle": needle,
    "item_power": item_power,
    "item_big": item_big,
    "item_point": item_point,
    "boss": boss,
}


def main() -> None:
    paths.MODEL_SRC.mkdir(parents=True, exist_ok=True)
    for name, make in MODELS.items():
        path = paths.MODEL_SRC / f"{name}.vox"
        path.write_bytes(write_vox(make(), PALETTE, MATERIALS))
        print(f"wrote {path.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
