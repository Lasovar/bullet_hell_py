"""``World``: all gameplay state of one run, advanced one fixed tick at a time.

Tick order (PLAN §6): player → enemies move → scripts resume (patterns fire) → pools move →
collisions → remove the destroyed and departed → fly on (distance, warp). Deterministic for a seed
and an input sequence.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from bullethell.core.clock import TICK_DT
from bullethell.core.input import InputState
from bullethell.gameplay import collision
from bullethell.gameplay import power as P
from bullethell.gameplay.emitters import Anchor, Emitter, Scheduler, Script, Task, until
from bullethell.gameplay.enemies import Boss, Enemy, EnemyGroup
from bullethell.gameplay.items import BIG_POWER, POINT, POWER, ItemPool, scatter
from bullethell.gameplay.patterns import Pattern
from bullethell.gameplay.player import Player
from bullethell.gameplay.playfield import Playfield
from bullethell.gameplay.pools import BulletPool
from bullethell.gameplay.warp import Warp

Stage = Callable[["World"], Script]


_NO_POINTS = np.empty((2, 0), np.float32)


@dataclass(slots=True)
class TickEvents:
    """What happened during the last tick (for effects, sound and the HUD).

    ``hits`` and ``graze_points`` are ``(2, k)`` x/y rows: views into the world's buffers,
    valid until the next tick."""

    player_hit: bool = False
    kills: int = 0
    grazes: int = 0
    destroyed: list[Enemy] = field(default_factory=list)  # enemies killed this tick
    hits: np.ndarray = field(default_factory=lambda: _NO_POINTS)  # shots that struck enemies
    graze_points: np.ndarray = field(default_factory=lambda: _NO_POINTS)  # bullets grazed
    #: The ship's pose (x, y, roll, pitch, lean, thrust) when it was hit, before the respawn.
    player_pose: tuple[float, ...] | None = None
    cleared: np.ndarray = field(default_factory=lambda: _NO_POINTS)  # bullets wiped, x/y rows
    boss_break: bool = False  # a boss phase was broken
    fired: bool = False  # the player fired a volley
    items: int = 0  # items collected
    power_up: bool = False  # the shot went up a level
    extend: bool = False  # the score earned an extra ship
    warp_started: bool = False
    banner: str | None = None  # a banner went up ("STAGE CLEAR", ...)

    def reset(self) -> None:
        self.player_hit, self.kills, self.grazes = False, 0, 0
        self.destroyed.clear()
        self.hits = self.graze_points = _NO_POINTS
        self.player_pose = None
        self.fired = self.warp_started = self.power_up = self.boss_break = False
        self.extend = False
        self.items = 0
        self.cleared = _NO_POINTS
        self.banner = None


class World:
    BULLETS = 8192  # enemy bullet capacity
    SHOTS = 1024  # player shot capacity
    ENEMIES = 128
    ITEMS = 512
    #: Above this fraction of the field's half height, every item flies to the ship.
    COLLECT_LINE = 0.35
    POINT_LOW, POINT_HIGH = 100, 500  # score item value: at the bottom .. at the line
    DROP_POP = 16.0  # units/s: how hard drops are thrown up
    BONUS_POINT_CHANCE = 0.35  # a grunt also drops a score item this often
    GRAZE_POINTS = 20
    DEATH_DELAY = 60  # ticks the world plays on after the last ship is lost, before game over
    CRUISE = 16.8  # world units per second the ship flies forward (the background scroll)
    #: Scores that earn an extra ship (an "extend"), then one every ``EXTEND_EVERY`` points past
    #: the last. A clean run passes them around the bosses of levels 1, 2 and 3 (40k, 100k
    #: and 180k by each stage clear); later loops of the campaign earn about two a loop.
    EXTENDS = (30_000, 80_000, 150_000)
    EXTEND_EVERY = 100_000

    def __init__(self, seed: int, stage: Stage | None = None, field: Playfield | None = None):
        self.field = field or Playfield()
        self.rng = np.random.default_rng(seed)
        self.tick = 0
        self.scheduler = Scheduler()
        bounds = self.field.despawn_bounds
        self.bullets = BulletPool(self.BULLETS, bounds)
        self.shots = BulletPool(self.SHOTS, bounds, max_targets=self.ENEMIES)
        self.items = ItemPool(self.ITEMS, bounds)
        self.power = 0.0  # 0..power.MAX_POWER: the shot's level (``power_level``)
        self.player = Player(self.field)
        self.enemies = EnemyGroup(self.ENEMIES)
        self.events = TickEvents()
        self.score = 0
        self.grazes = 0
        self.kills = 0
        self.loop = 0  # times the campaign has wrapped round
        self.level = 0  # index into ``levels.LEVELS``; switches mid-warp
        self.warp = Warp()
        self.distance = self.prev_distance = 0.0  # flown so far (world units)
        self.banner: tuple[str, int] | None = None  # (text, last tick shown)
        self.died_at: int | None = None  # tick the last ship was lost
        self.extends = 0  # extend scores passed so far
        self.extended_at: int | None = None  # tick of the last extra ship (the HUD shows it)
        self._n_enemies = 0  # enemies at the last hitbox sync (homing targets)

        # Collision scratch, preallocated (hot-path rule: no allocation per tick).
        n, s, e = self.BULLETS, self.SHOTS, self.ENEMIES
        self._d2, self._tmp = np.empty(n, np.float32), np.empty(n, np.float32)
        self._hit, self._graze = np.empty(n, bool), np.empty(n, bool)
        self._fresh = np.empty(n, bool)
        self._capsule = np.empty((5, n), np.float32)
        self._shot_xyr = np.empty((3, s), np.float32)
        # Flat, so a (k, m) view of the first k*m elements is contiguous (reductions over a
        # strided view would copy it first).
        self._pair = np.empty(s * e, bool)
        self._pair_d2, self._pair_tmp = np.empty(s * e, np.float32), np.empty(s * e, np.float32)
        self._shot_hits = np.empty(s, bool)
        self._cleared = np.empty((2, n), np.float32)
        self._shot_target = np.empty(s, np.intp)
        self._hit_points = np.empty((2, s), np.float32)  # TickEvents.hits
        self._graze_points = np.empty((2, n), np.float32)  # TickEvents.graze_points

        self.stage_task = self.run(stage(self)) if stage is not None else None

    # -- used by stage scripts, enemies and patterns -------------------------------------------

    def spawn(self, enemy: Enemy) -> Enemy:
        return self.enemies.add(enemy)

    def run(self, script: Script, owner: object | None = None) -> Task:
        """Start a script now (first step this tick)."""
        return self.scheduler.start(script, owner)

    def emitter(
        self, anchor: Anchor, *, pool: BulletPool | None = None, owner: object | None = None
    ) -> Emitter:
        return Emitter(self, anchor, pool=pool, owner=owner if owner is not None else anchor)

    def fire(
        self,
        anchor: Anchor,
        pattern: Pattern,
        *,
        pool: BulletPool | None = None,
        owner: object | None = None,
    ) -> Task:
        """Start ``pattern`` from ``anchor``. It is owned by ``owner`` (default: the anchor), so
        it stops when that enemy is destroyed or leaves."""
        e = self.emitter(anchor, pool=pool, owner=owner)
        return self.run(pattern.run(e), owner=e.owner)

    def show_banner(self, text: str, ticks: int = 150) -> None:
        self.banner = (text, self.tick + ticks)
        self.events.banner = text

    def warp_to(self, level: int, loop: int | None = None) -> Script:
        """Script step: warp to ``level`` (and campaign ``loop``, default the current one), both
        entered at the warp's peak; resumes once the warp is over. Clears every bullet and shot
        first."""
        self.bullets.clear()
        self.shots.clear()
        self.warp.begin(self.tick, level, self.loop if loop is None else loop)
        self.events.warp_started = True
        yield until(lambda: not self.warp.active)

    def speed(self, tick: float) -> float:
        """Forward speed (world units per second) at a fractional tick: cruise, or warping."""
        return self.CRUISE * self.warp.speed_factor(tick)

    @classmethod
    def extend_score(cls, n: int) -> int:
        """The score that earns extra ship ``n`` (from 0)."""
        if n < len(cls.EXTENDS):
            return cls.EXTENDS[n]
        return cls.EXTENDS[-1] + (n - len(cls.EXTENDS) + 1) * cls.EXTEND_EVERY

    @property
    def game_over(self) -> bool:
        """The run is over: the last ship was lost ``DEATH_DELAY`` ticks ago (the world plays on
        until then, so the death can be seen; it then stops stepping)."""
        return self.died_at is not None and self.tick - self.died_at >= self.DEATH_DELAY

    # -- the tick --------------------------------------------------------------------------------

    def step(self, input: InputState) -> None:  # noqa: A002
        if self.game_over:
            return
        self.tick += 1
        self.events.reset()
        self.scheduler.advance()
        self.player.update(input, self)
        self.enemies.update(self)
        self.scheduler.run()
        self.bullets.target = (self.player.x, self.player.hit_y)  # aimed bullets: the hitbox
        self.bullets.update()
        n, e = self._n_enemies, self.enemies  # homing shots steer at last tick's hitboxes
        self.shots.targets = (e.x[:n], e.y[:n])
        self.shots.lane = (self.player.x, P.HOMING_LANE)
        self.shots.update()
        p = self.player
        line = p.y > self.COLLECT_LINE * self.field.half_height
        self.items.update(p.x, p.y, attract_all=p.alive and (line or self.warp.active))
        self._collide()
        self._collect_items()
        self._award_extends()
        for enemy in self.enemies.remove_gone():
            self.scheduler.cancel_owned(enemy)
        if self.banner is not None and self.tick > self.banner[1]:
            self.banner = None
        self._fly()

    def _fly(self) -> None:
        self.prev_distance = self.distance
        self.distance += self.speed(self.tick) * TICK_DT
        warp = self.warp
        if warp.start is not None:
            elapsed = self.tick - warp.start
            if elapsed == Warp.PEAK:
                self.level, self.loop = warp.target, warp.target_loop
            if elapsed >= Warp.DURATION:
                warp.end()

    @property
    def boss(self) -> Boss | None:
        """The boss on the field, if any (a scan of the dozens of enemies)."""
        for enemy in self.enemies:
            if isinstance(enemy, Boss) and enemy.alive:
                return enemy
        return None

    def clear_bullets(self) -> None:
        """Wipe every enemy bullet, reporting where they were (``events.cleared``: the view
        turns them into glints)."""
        pool = self.bullets
        live = pool.live
        k = live.size
        if k:
            points = self.events.cleared = self._cleared[:, :k]
            np.take(pool.x, live, out=points[0], mode="clip")
            np.take(pool.y, live, out=points[1], mode="clip")
        pool.clear()

    @property
    def power_level(self) -> int:
        return P.level_of(self.power)

    def _collide(self) -> None:
        n_enemies = self._n_enemies = self.enemies.sync_hitboxes(self.field)
        self._shots_vs_enemies(n_enemies)
        self._player_vs_bullets(n_enemies)

    def _player_vs_bullets(self, n_enemies: int) -> None:
        player, pool = self.player, self.bullets
        if not player.alive or self.warp.active:
            return
        hit = False
        n = pool.high
        if n:
            d2 = collision.capsule_distance_sq(
                pool.x[:n],
                pool.y[:n],
                pool.angle[:n],
                pool.half_length[:n],
                player.x,
                player.hit_y,
                self._d2[:n],
                self._capsule[:, :n],
            )
            if not (player.invulnerable or player.immortal):
                touching = collision.within(
                    d2, pool.radius[:n], player.HITBOX, self._hit[:n], self._tmp[:n]
                )
                touching &= pool.alive[:n]
                hit = bool(touching.any())
                graze = collision.within(
                    d2, pool.radius[:n], player.GRAZE, self._graze[:n], self._tmp[:n]
                )
                graze &= pool.alive[:n]
                graze &= np.invert(pool.grazed[:n], out=self._fresh[:n])
                grazes = int(np.count_nonzero(graze))
                if grazes:
                    pool.grazed[:n] |= graze
                    self.grazes += grazes
                    self.events.grazes = grazes
                    self.score += grazes * self.GRAZE_POINTS
                    grazed = np.flatnonzero(graze)  # small: only this tick's grazes
                    points = self.events.graze_points = self._graze_points[:, :grazes]
                    np.take(pool.x, grazed, out=points[0])
                    np.take(pool.y, grazed, out=points[1])
        if n_enemies and not hit:
            e = self.enemies
            d2 = collision.distance_sq(
                e.x[:n_enemies],
                e.y[:n_enemies],
                player.x,
                player.hit_y,
                self._d2[:n_enemies],
                self._tmp[:n_enemies],
            )
            body = collision.within(
                d2,
                e.radius[:n_enemies],
                player.HITBOX,
                self._hit[:n_enemies],
                self._tmp[:n_enemies],
            )
            hit = bool(body.any())
        if hit:
            pose = player.pose(1.0)  # where it was hit: ``hit`` respawns the ship
            if player.hit():
                self.events.player_hit = True
                self.events.player_pose = pose
                self.clear_bullets()  # a fresh start after losing a ship
                self._lose_power(pose[0], pose[1])
                if not player.alive:
                    self.died_at = self.tick

    def _shots_vs_enemies(self, m: int) -> None:
        shots = self.shots
        live = shots.live
        k = live.size
        if not (k and m):
            return
        sx, sy, sr = self._shot_xyr[:, :k]
        np.take(shots.x, live, out=sx, mode="clip")
        np.take(shots.y, live, out=sy, mode="clip")
        np.take(shots.radius, live, out=sr, mode="clip")
        e = self.enemies
        pair = collision.pairwise_overlap(
            sx,
            sy,
            sr,
            e.x[:m],
            e.y[:m],
            e.radius[:m],
            self._pair[: k * m].reshape(k, m),
            self._pair_d2[: k * m].reshape(k, m),
            self._pair_tmp[: k * m].reshape(k, m),
        )
        hits = np.any(pair, axis=1, out=self._shot_hits[:k])
        if not hits.any():
            return
        target = np.argmax(pair, axis=1, out=self._shot_target[:k])  # first enemy each shot hits
        slots, victims = live[hits], target[hits]  # small: only shots that hit this tick
        points = self.events.hits = self._hit_points[:, : slots.size]
        np.take(shots.x, slots, out=points[0])
        np.take(shots.y, slots, out=points[1])
        damage = np.bincount(victims, weights=shots.damage[slots], minlength=m)
        shots.kill(slots)
        members = self.enemies.members
        for i in np.flatnonzero(damage):  # per enemy hit this tick (a handful)
            enemy = members[i]
            if enemy.alive and enemy.hit(float(damage[i])):
                enemy.alive = False
                self.kills += 1
                self.events.kills += 1
                self.events.destroyed.append(enemy)
                self.score += enemy.points
                self._drop(enemy)

    def _award_extends(self) -> None:
        """An extra ship for each extend score passed this tick (all the points are in by now:
        kills, bonuses, items, grazes). A score passed with no room for the ship is spent."""
        while self.score >= self.extend_score(self.extends):
            self.extends += 1
            if self.player.extend():
                self.events.extend = True
                self.extended_at = self.tick

    # -- items and power -------------------------------------------------------------------------

    def _drop(self, enemy: Enemy) -> None:
        """Throw out the items a destroyed enemy carries (per kill: a handful per tick)."""
        small, big, point = enemy.drops
        if small == 1 and big == 0 and self.rng.random() < self.BONUS_POINT_CHANCE:
            point += 1
        kinds = np.repeat(np.array([POWER, BIG_POWER, POINT], np.uint8), (small, big, point))
        if kinds.size:
            vx, vy = scatter(self.rng, kinds.size, self.DROP_POP)
            self.items.spawn(enemy.x, enemy.y, kinds, vx, vy)

    def _lose_power(self, x: float, y: float) -> None:
        """A lost ship costs power; some of it is thrown back out as items to win back."""
        lost = min(self.power, P.DEATH_LOSS)
        self.power -= lost
        n = min(5, int(lost / P.SMALL_POWER))
        if n:
            vx, vy = scatter(self.rng, n, self.DROP_POP * 1.5)
            self.items.spawn(x, y, POWER, vx, vy)

    def _collect_items(self) -> None:
        p = self.player
        if not p.alive or not self.items.high:
            return
        picked = self.items.collect(p.x, p.y)
        if not picked.size:
            return
        small, big, points = self.items.collected_kinds(picked).tolist()
        self.events.items = picked.size
        level = self.power_level
        gain = small * P.SMALL_POWER + big * P.BIG_POWER
        taken = min(gain, P.MAX_POWER - self.power)
        self.power += taken
        self.score += int(round(gain - taken)) * P.OVERFLOW_POINTS  # full power: points instead
        if points:
            line = self.COLLECT_LINE * self.field.half_height
            height = (p.y + self.field.half_height) / (line + self.field.half_height)
            value = self.POINT_LOW + (self.POINT_HIGH - self.POINT_LOW) * min(max(height, 0.0), 1.0)
            self.score += points * int(round(value, -1))
        self.events.power_up = self.power_level > level
