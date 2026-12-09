"""Headless playtest: a dodging bot plays a level and reports where it was hit (balancing aid).

    uv run python -m bullethell.tools.playtest [--level 1] [--seeds 3] [--power P] [--boss]

The bot looks ahead ``Bot.HORIZON`` ticks. For each of 17 inputs (8 directions at full and at
focus speed, or still) it predicts the path of its hitbox (the ship's momentum included) and of
every bullet near it (the
pool's own motion rules, scheduled changes included) and takes the input with the most room,
preferring to sit under its target, and to fly up and collect items between waves. It is no
expert, but a hit it takes means no steady input would have kept it safe for the next moment:
usually a wall with no gap or attacks closing in from two sides, the moments players call
unfair. Hits are reported per stretch of the level (what was on the field), with the boss's
phases and how long each lasted.

Gameplay only (no window, no SDL), and deterministic for a seed: compare runs before and after a
change. The player has 99 ships, so the run goes on to the end; hits still cost power and clear
the screen as in a real game.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from bullethell.core.clock import TICK_DT
from bullethell.core.input import Action
from bullethell.gameplay.bosses import boss_fight, furnace, leviathan, warden
from bullethell.gameplay.enemies import Turret
from bullethell.gameplay.levels import LEVELS
from bullethell.gameplay.player import Player, steer
from bullethell.gameplay.world import World

BOSSES = (warden, furnace, leviathan)


class BotInput:
    """What ``Player.update`` reads from an ``InputState``, set by the bot each tick."""

    def __init__(self) -> None:
        self.move = (0.0, 0.0)
        self.focus = False

    def movement(self) -> tuple[float, float]:
        return self.move

    def is_held(self, action: Action) -> bool:
        return action == Action.SHOOT or (action == Action.FOCUS and self.focus)


@dataclass(slots=True, frozen=True)
class Skill:
    """How well the bot plays. ``EXPERT`` sees everything at once and predicts every curve
    exactly (a hit means nothing could be done); ``PLAYER`` is closer to a person: it notices a
    new bullet only after ``react`` ticks, changes its input every ``every`` ticks, reads where
    bullets go as straight lines, and keeps ``margin`` units of extra room; ``NOVICE`` is
    slower still and keeps more room."""

    react: int
    every: int
    margin: float
    exact: bool


EXPERT = Skill(react=0, every=1, margin=0.0, exact=True)
PLAYER = Skill(react=12, every=5, margin=0.4, exact=False)
NOVICE = Skill(react=18, every=8, margin=0.8, exact=False)
SKILLS = {"expert": EXPERT, "player": PLAYER, "novice": NOVICE}


class Bot:
    HORIZON = 30  # ticks looked ahead
    NEAR = 40.0  # bullets farther than this cannot reach the ship within the horizon
    SAFE = 2.0  # world units of room that count as safe; beyond it, position decides
    HOME = -0.6  # preferred height, a fraction of the field's half height

    def __init__(self, skill: Skill = PLAYER) -> None:
        self.skill = skill
        dirs = [(0.0, 0.0)] + [
            (math.cos(k * math.pi / 4.0), math.sin(k * math.pi / 4.0)) for k in range(8)
        ]
        moves = [(dx, dy, False) for dx, dy in dirs] + [(dx, dy, True) for dx, dy in dirs[1:]]
        self.moves = moves
        speed = np.array([Player.FOCUS_SPEED if f else Player.SPEED for *_, f in moves])
        self.steps = np.arange(1, self.HORIZON + 1) * TICK_DT
        self.goal_x = np.array([m[0] for m in moves]) * speed  # velocity each input asks for
        self.goal_y = np.array([m[1] for m in moves]) * speed
        self.last = 0
        self.ticks = 0
        self.trapped = False  # no input was safe over the horizon at the last decision
        self.target_x: float | None = None  # x of the enemy it wants to sit under

    def _paths(self, w: World) -> tuple[np.ndarray, np.ndarray]:
        """Where the ship would be over the horizon (inputs, HORIZON) holding each input:
        stepped as ``Player.update`` moves it, from its current velocity (momentum)."""
        p, f = w.player, w.field
        bx, by = f.half_width - p.BODY, f.half_height - p.BODY
        up, down = p.rates()
        n = len(self.moves)
        x, y = np.full(n, p.x), np.full(n, p.y)
        vx, vy = np.full(n, p.vx), np.full(n, p.vy)
        px, py = np.empty((n, self.HORIZON)), np.empty((n, self.HORIZON))
        for j in range(self.HORIZON):
            vx, vy = steer(vx, vy, self.goal_x, self.goal_y, up, down)
            nx, ny = x + vx * TICK_DT, y + vy * TICK_DT
            x, y = np.clip(nx, -bx, bx), np.clip(ny, -by, by)
            vx, vy = np.where(x != nx, 0.0, vx), np.where(y != ny, 0.0, vy)
            px[:, j], py[:, j] = x, y
        return px, py

    def _predict(self, w: World) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Positions (HORIZON, k) of the bullets near the ship over the horizon, and radii."""
        pool, p, skill = w.bullets, w.player, self.skill
        live = pool.live
        near = (pool.x[live] - p.x) ** 2 + (pool.y[live] - p.hit_y) ** 2 < self.NEAR**2
        near &= pool.age[live] >= skill.react
        sel = live[near]
        x, y = pool.x[sel].astype(np.float64), pool.y[sel].astype(np.float64)
        a, v = pool.angle[sel].astype(np.float64), pool.speed[sel].astype(np.float64)
        if not skill.exact:  # straight on at the current velocity
            xs = x + (v * np.cos(a))[None] * self.steps[:, None]
            ys = y + (v * np.sin(a))[None] * self.steps[:, None]
        else:
            acc, av = pool.accel[sel].astype(np.float64), pool.ang_vel[sel].astype(np.float64)
            age, change = pool.age[sel].copy(), pool.change_at[sel]
            aim = pool.aim[sel]
            xs = np.empty((self.HORIZON, sel.size))
            ys = np.empty((self.HORIZON, sel.size))
            for j in range(self.HORIZON):
                age += 1
                due = age == change
                if due.any():
                    v[due], acc[due] = pool.new_speed[sel][due], pool.new_accel[sel][due]
                    av[due] = pool.new_ang_vel[sel][due]
                    turn = due & aim
                    a[turn] = np.arctan2(p.hit_y - y[turn], p.x - x[turn])
                v = np.maximum(v + acc * TICK_DT, 0.0)
                a = a + av * TICK_DT
                x = x + v * np.cos(a) * TICK_DT
                y = y + v * np.sin(a) * TICK_DT
                xs[j], ys[j] = x, y
        radius = (pool.radius[sel] + pool.half_length[sel]).astype(np.float64) + skill.margin
        # Enemy bodies are obstacles too (taken as standing still).
        n = len(w.enemies)
        ex, ey, er = w.enemies.x[:n], w.enemies.y[:n], w.enemies.radius[:n]
        xs = np.concatenate([xs, np.broadcast_to(ex, (self.HORIZON, n))], axis=1)
        ys = np.concatenate([ys, np.broadcast_to(ey, (self.HORIZON, n))], axis=1)
        return xs, ys, np.concatenate([radius, er + skill.margin])

    def _target(self, w: World) -> tuple[float, float, bool]:
        """Where the bot would like to be: under the boss or the nearest enemy above it; up
        at the collection line while the field is empty and items are falling."""
        p, f = w.player, w.field
        home = self.HOME * f.half_height
        boss = w.boss
        if boss is not None:
            return boss.x, home, True
        above = [e for e in w.enemies if f.in_view(e.x, e.y) and e.y > p.y + 4.0]
        if above:
            nearest = min(above, key=lambda e: abs(e.x - p.x) + 0.3 * abs(e.y - p.y))
            return nearest.x, home, True
        if w.items.count and not len(w.enemies):
            return p.x, (w.COLLECT_LINE + 0.1) * f.half_height, False
        return 0.0, home, False

    def decide(self, w: World, inp: BotInput) -> None:
        self.ticks += 1
        if (self.ticks - 1) % self.skill.every:
            return  # still on the last decision
        p = w.player
        px, py = self._paths(w)
        xs, ys, radius = self._predict(w)
        if xs.shape[1]:
            dx = px[:, :, None] - xs[None]
            dy = (py + p.HITBOX_Y)[:, :, None] - ys[None]
            room = np.sqrt(dx * dx + dy * dy) - radius - p.HITBOX
            room_t = room.min(axis=2)  # (inputs, horizon)
        else:
            room_t = np.full(px.shape, 99.0)
        room_min = room_t.min(axis=1)
        unsafe = room_t < 0.0
        first_hit = np.where(unsafe.any(axis=1), unsafe.argmax(axis=1), self.HORIZON)
        tx, ty, aiming = self._target(w)
        self.target_x = tx if aiming else None
        end_x, end_y = px[:, -1], py[:, -1]
        prefer = -np.abs(end_x - tx) / 10.0 - np.abs(end_y - ty) / 10.0
        prefer[self.last] += 0.2  # keep going: no jitter between near-equal inputs
        score = first_hit * 100.0 + np.minimum(room_min, self.SAFE) * 10.0 + prefer
        best = int(np.argmax(score))
        self.trapped = bool(first_hit[best] < self.HORIZON) and not p.invulnerable
        self.last = best
        dx_, dy_, focus = self.moves[best]
        inp.move, inp.focus = (dx_, dy_), focus


@dataclass(slots=True)
class Stretch:
    ticks: int = 0
    hits: int = 0
    trapped: int = 0  # hits taken with no safe input at the decision before
    aiming: int = 0  # ticks with an enemy to shoot at
    under: int = 0  # ... and spent right under it (within 3 units across)
    peak: int = 0


@dataclass(slots=True)
class Report:
    stretches: dict[str, Stretch] = field(default_factory=lambda: defaultdict(Stretch))
    phases: list[tuple[str, float]] = field(default_factory=list)
    ticks: int = 0
    power_at_boss: float | None = None
    cleared: bool = False

    def merge(self, other: Report) -> None:
        for name, s in other.stretches.items():
            mine = self.stretches[name]
            mine.ticks += s.ticks
            mine.hits += s.hits
            mine.trapped += s.trapped
            mine.aiming += s.aiming
            mine.under += s.under
            mine.peak = max(mine.peak, s.peak)


def stretch_name(w: World) -> str:
    boss = w.boss
    if boss is not None:
        return f"{boss.name} {boss.phase.name}" if boss.state == "fight" else "boss (no fire)"
    kinds = {type(e).__name__.lower() for e in w.enemies if w.field.in_view(e.x, e.y)}
    if not kinds:
        return "(clear)"
    return " + ".join(sorted(kinds, key=lambda k: k != "turret"))


def play(
    level: int, seed: int, *, power: float | None, boss_only: bool, limit: int, skill: Skill
) -> Report:
    if boss_only:

        def stage(w: World):
            yield from boss_fight(w, BOSSES[level])
            w.show_banner("STAGE CLEAR")

    else:

        def stage(w: World):
            w.level = level
            yield from LEVELS[level].script(w)
            w.show_banner("STAGE CLEAR")

    w = World(seed, stage)
    if power is not None:
        w.power = power
    w.player.lives = 99
    bot, inp, report = Bot(skill), BotInput(), Report()
    phase, phase_start = None, 0
    for tick in range(limit):
        bot.decide(w, inp)
        trapped = bot.trapped
        w.step(inp)  # type: ignore[arg-type]
        name = stretch_name(w)
        s = report.stretches[name]
        s.ticks += 1
        s.peak = max(s.peak, w.bullets.count)
        if bot.target_x is not None:
            s.aiming += 1
            s.under += abs(w.player.x - bot.target_x) < 3.0
        if w.events.player_hit:
            s.hits += 1
            s.trapped += trapped
        boss = w.boss
        if boss is not None and report.power_at_boss is None:
            report.power_at_boss = w.power
        current = boss.phase.name if boss is not None and boss.state == "fight" else None
        if current != phase:
            if phase is not None:
                report.phases.append((phase, (tick - phase_start) / 60.0))
            phase, phase_start = current, tick
        if w.events.banner == "STAGE CLEAR":
            report.cleared = True
            break
    report.ticks = tick + 1
    return report


def clock(ticks: int) -> str:
    s = ticks // 60
    return f"{s // 60}:{s % 60:02d}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--level", type=int, default=1, help="1-3")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--power", type=float, help="start with this power (0-80)")
    parser.add_argument("--boss", action="store_true", help="the level's boss alone")
    parser.add_argument("--skill", choices=sorted(SKILLS), default="player")
    parser.add_argument("--minutes", type=float, default=8.0, help="give up after this long")
    args = parser.parse_args(argv)
    level = args.level - 1
    total = Report()
    skill = SKILLS[args.skill]
    turret_hp = Turret.max_hp
    print(f"level {args.level} {'boss' if args.boss else LEVELS[level].name}"
          f" (turret hp {turret_hp:g}), {args.seeds} seeds, {args.skill} bot")  # fmt: skip
    for seed in range(1, args.seeds + 1):
        limit = int(args.minutes * 3600)
        r = play(level, seed, power=args.power, boss_only=args.boss, limit=limit, skill=skill)
        total.merge(r)
        hits = sum(s.hits for s in r.stretches.values())
        power = "-" if r.power_at_boss is None else f"{r.power_at_boss:.0f}"
        phases = ", ".join(f"{n} {d:.0f}s" for n, d in r.phases)
        state = "cleared" if r.cleared else "NOT CLEARED"
        print(f"  seed {seed}: {clock(r.ticks)} {state}, {hits} hits, power at boss {power}")
        print(f"    phases: {phases}")
    heads = ("time", 6), ("hits", 5), ("trapped", 8), ("/min", 6), ("peak", 6), ("under", 6)
    print(f"  {'stretch':34s} " + " ".join(f"{h:>{n}s}" for h, n in heads))
    for name, s in sorted(total.stretches.items(), key=lambda kv: -kv[1].ticks):
        per_min = s.hits / (s.ticks / 3600) if s.ticks else 0.0
        under = f"{100 * s.under / s.aiming:5.0f}%" if s.aiming else "     -"
        print(f"  {name:34s} {clock(s.ticks):>6s} {s.hits:5d} {s.trapped:8d}"
              f" {per_min:6.1f} {s.peak:6d} {under}")  # fmt: skip


if __name__ == "__main__":
    main()
