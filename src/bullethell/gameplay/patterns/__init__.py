"""Bullet patterns: ``Pattern`` subclasses whose ``run`` coroutine fires through an emitter."""

from bullethell.gameplay.patterns.aimed import AimedBurst
from bullethell.gameplay.patterns.converge import Converge
from bullethell.gameplay.patterns.pattern import Pattern
from bullethell.gameplay.patterns.petals import Petals
from bullethell.gameplay.patterns.ring import Ring
from bullethell.gameplay.patterns.spiral import Spiral
from bullethell.gameplay.patterns.wave import Wave

__all__ = ["AimedBurst", "Converge", "Pattern", "Petals", "Ring", "Spiral", "Wave"]
