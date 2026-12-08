"""Enemies: ``Enemy`` subclasses (dozens of objects); their bullets live in the pools."""

from bullethell.gameplay.enemies.boss import Boss, Hover, Movement, Patrol, Phase, Still
from bullethell.gameplay.enemies.enemy import Enemy
from bullethell.gameplay.enemies.group import EnemyGroup
from bullethell.gameplay.enemies.grunt import Grunt
from bullethell.gameplay.enemies.turret import Turret

__all__ = [
    "Boss",
    "Enemy",
    "EnemyGroup",
    "Grunt",
    "Hover",
    "Movement",
    "Patrol",
    "Phase",
    "Still",
    "Turret",
]
