"""Each level's sky (``Level.sky`` names one). Linear HDR colours; kept dim and darker than every
bullet so the backdrop never competes with what can hit you."""

from __future__ import annotations

from bullethell.render.renderer import Sky

SKIES: dict[str, Sky] = {
    # Cold violet and blue clouds with magenta highlights; blue-white stars.
    "violet": Sky(
        space=(0.004, 0.0015, 0.02),
        nebula=((0.09, 0.02, 0.2), (0.015, 0.05, 0.17), (0.45, 0.1, 0.38)),
        nebula_strength=0.5,
        star_tint=(0.75, 0.8, 1.0),
        star_tint_amount=0.2,
        galaxy_tint=(0.55, 0.62, 1.0),
        seed=1.0,
    ),
    # Warm rust and deep red clouds with orange highlights (kept off the gold bullets); warmer
    # stars.
    "ember": Sky(
        space=(0.012, 0.003, 0.004),
        nebula=((0.2, 0.04, 0.02), (0.07, 0.01, 0.06), (0.5, 0.15, 0.06)),
        nebula_strength=0.45,
        star_tint=(1.0, 0.85, 0.7),
        star_tint_amount=0.25,
        galaxy_tint=(1.0, 0.6, 0.4),
        seed=2.0,
    ),
    # Deep teal and sea-green clouds with pale green highlights (no cyan bullets fly here);
    # cool green-white stars.
    "aurora": Sky(
        space=(0.002, 0.008, 0.01),
        nebula=((0.02, 0.11, 0.08), (0.01, 0.035, 0.11), (0.1, 0.32, 0.22)),
        nebula_strength=0.45,
        star_tint=(0.8, 1.0, 0.9),
        star_tint_amount=0.2,
        galaxy_tint=(0.5, 1.0, 0.8),
        seed=3.0,
    ),
}
