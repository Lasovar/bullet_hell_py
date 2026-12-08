from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from bullethell.assets.meshes import MeshLibrary
from bullethell.core.clock import FixedStepClock
from bullethell.core.input import Action, InputState
from bullethell.game import Services, Settings
from bullethell.gameplay.emitters import Point
from bullethell.gameplay.enemies.grunt import Grunt
from bullethell.gameplay.enemies.turret import Turret
from bullethell.gameplay.patterns import Ring
from bullethell.gameplay.styles import PINK_ORB
from bullethell.gameplay.warp import Warp
from bullethell.gameplay.world import World
from bullethell.render.post.effect import PostChain
from bullethell.render.renderer import InstanceStream, MeshHandle, Renderer, RenderStats
from bullethell.scenes.game import GameScene
from bullethell.scenes.game_over import GameOverScene
from bullethell.scenes.scene import SceneManager
from bullethell.scenes.skies import SKIES


class FakeRenderer(Renderer):
    """Records draws; implements the whole ``Renderer`` interface without a GPU."""

    def __init__(self) -> None:
        self.stats = RenderStats()
        self.streams: dict[int, np.ndarray] = {}
        self.released: list[int] = []
        self.meshes = 0
        self.draws: list[tuple[int, int, int, int, bool]] = []
        self.clip: tuple | None = None
        self.text: list[str] = []
        self.backgrounds: list[tuple] = []
        self.particle_draws: list[tuple[int, int, int, float]] = []
        self.outlines: dict[int, float] = {}  # stream id: outline width of its last draw

    def create_mesh(self, vertices, indices) -> MeshHandle:
        self.meshes += 1
        return MeshHandle(self.meshes - 1)

    def update_mesh(self, mesh, vertices, indices) -> None: ...

    def create_instance_stream(self, array: np.ndarray) -> InstanceStream:
        sid = len(self.streams) + len(self.released)
        self.streams[sid] = array
        return InstanceStream(sid, array.shape[0])

    def create_particle_stream(self, array: np.ndarray) -> InstanceStream:
        return self.create_instance_stream(array)

    def release_instance_stream(self, stream: InstanceStream) -> None:
        del self.streams[stream.id]
        self.released.append(stream.id)

    def begin_frame(self) -> bool:
        self.draws.clear()
        self.particle_draws.clear()
        self.text.clear()
        self.clip = None
        return True

    def set_camera(self, camera) -> None: ...
    def draw_background(self, params) -> None:
        self.backgrounds.append((params.sky, params.scroll, params.trail, params.warp))

    def set_lighting(self, lighting) -> None: ...

    def set_clip_rect(self, rect) -> None:
        self.clip = rect

    def draw_instances(self, mesh, stream, count, *, first=0, clip=True, outline=0.0) -> None:
        assert stream.id in self.streams and first + count <= stream.capacity
        self.draws.append((mesh.id, stream.id, first, count, clip))
        self.outlines[stream.id] = outline

    def draw_particles(self, mesh, stream, count, time) -> None:
        assert stream.id in self.streams and count <= stream.capacity
        self.particle_draws.append((mesh.id, stream.id, count, time))

    def post_process(self, chain) -> None: ...

    def draw_text(
        self, text, x, y, *, size=16.0, color=(1.0, 1.0, 1.0, 1.0), overlay=False
    ) -> None:
        self.text.append(text)

    def end_frame(self) -> None: ...

    @property
    def size(self) -> tuple[int, int]:
        return (1280, 720)

    def describe(self) -> str:
        return "fake"

    def reload_shaders(self, names) -> None: ...
    def capture_next_frame(self, path: Path) -> None: ...
    def close(self) -> None: ...


def make_services(
    renderer: FakeRenderer, post: PostChain | None = None, settings: Settings | None = None
) -> Services:
    return Services(
        renderer=renderer,
        meshes=MeshLibrary(renderer),
        input=InputState({}),
        clock=FixedStepClock(),
        rng=np.random.default_rng(0),
        scenes=SceneManager(),
        post=post or PostChain([]),
        settings=settings or Settings(),
    )


def test_game_scene_draws_pools_by_mesh_with_offsets_unclipped() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stress")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    for _ in range(400):
        services.scenes.update(services.input)
    renderer.begin_frame()
    services.scenes.render(renderer, 0.5)

    world = scene.world
    assert renderer.clip is None  # bullets and enemies fly on past the field's edge
    bullet_draws = [d for d in renderer.draws if d[1] == scene.view.bullet_stream.id]
    assert sum(d[3] for d in bullet_draws) == world.bullets.count > 0
    starts = [d[2] for d in bullet_draws]
    assert starts == sorted(starts) and starts[0] == 0  # contiguous groups, one per mesh
    rails = [d for d in renderer.draws if d[1] == scene.view.rail_stream.id]
    assert len(rails) == 1
    assert any(t.startswith("SCORE") for t in renderer.text)
    assert scene.debug_counts()["enemies"] == 50


def test_game_over_then_retry_starts_a_fresh_run_and_frees_old_streams() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services)
    scenes = services.scenes
    scenes.push(scene)
    scenes.apply_pending()
    old_streams = set(renderer.streams)
    world = scene.world
    while world.player.alive:  # sit still and get hit, through invulnerability
        world.player.invulnerable = 0
        world.bullets.spawn(world.player.x, world.player.hit_y, 0.0, 0.0, PINK_ORB)
        scenes.update(services.input)
    for _ in range(World.DEATH_DELAY):
        assert scenes.top is scene  # the death plays out first
        scenes.update(services.input)
    scenes.update(services.input)
    assert isinstance(scenes.top, GameOverScene)

    confirm = InputState({1: Action.CONFIRM})
    confirm.key_event(1, True)
    scenes.update(confirm)
    assert scenes.top is scene and scene.world is not world and scene.world.tick == 0
    assert old_streams.isdisjoint(renderer.streams) and old_streams <= set(renderer.released)


def test_the_sky_scrolls_streaks_and_switches_under_the_warp_flash() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    signals = services.post.signals
    scene = GameScene(services, "warp")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    frames = []
    for _ in range(150 + Warp.DURATION + 5):  # cruise, then a whole warp to level 2
        services.scenes.update(services.input)
        renderer.begin_frame()
        signals.reset()
        services.scenes.render(renderer, 0.5)
        view = scene.view
        jolt = float(np.abs(view.camera.target - view._target).max())
        frames.append((*renderer.backgrounds[-1], signals.flash, signals.warp, jolt))
    scrolls = [f[1] for f in frames]
    assert scrolls == sorted(scrolls) and scrolls[-1] > scrolls[0]
    assert frames[0][0] == SKIES["violet"] and frames[-1][0] == SKIES["ember"]
    switch = next(i for i, f in enumerate(frames) if f[0] == SKIES["ember"])
    assert frames[switch][4] > 0.9  # hidden by the flash
    assert max(f[2] for f in frames) > 20 * frames[0][2]  # trails stretch into streaks
    assert max(f[3] for f in frames) == 1.0 and frames[-1][3] == 0.0
    assert [f[5] for f in frames] == [f[3] for f in frames]  # post effects see the same warp
    assert frames[0][6] == 0.0 and frames[-1][6] == 0.0 and max(f[6] for f in frames) > 0.1


def hit_player(services: Services, scene: GameScene) -> None:
    """Step until the player has been hit once (an orb parked on the hitbox)."""
    world = scene.world
    lives = world.player.lives
    for _ in range(600):
        p = world.player
        if p.lives < lives:
            return
        world.fire(Point(p.x, p.hit_y), Ring(count=1, bursts=1, speed=0.0))
        services.scenes.update(services.input)
    raise AssertionError("the player was never hit")


def test_a_hit_shakes_the_camera_and_pulses_the_post_effects() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    signals = services.post.signals
    scene = GameScene(services, "stage1")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    services.scenes.render(renderer, 1.0)
    assert signals.hit == 0.0 and scene.view.shake.trauma == 0.0
    assert signals.focus == scene.view.player_uv
    x, y = signals.focus
    p = scene.world.player
    ndc = scene.view.camera.project(np.array([[p.x, p.y, 0.0]]), 1280 / 720)[0]
    assert (x, y) == pytest.approx((0.5 + 0.5 * ndc[0], 0.5 - 0.5 * ndc[1]), abs=1e-5)
    assert 0.3 < x < 0.7 and 0.6 < y < 1.0  # the ship sits low and centred on screen
    hit_player(services, scene)
    assert scene.view.shake.trauma > 0.5
    signals.reset()
    services.scenes.render(renderer, 1.0)
    pulse = signals.hit
    assert pulse > 0.8
    base = scene.view._target
    assert scene.view.camera.target[:2].tolist() != base[:2].tolist()  # jolted
    for _ in range(90):  # 1.5 s later the pulse and the shake are gone
        scene.world.step(InputState({}))
        scene._react(scene.world)
    signals.reset()
    services.scenes.render(renderer, 1.0)
    assert signals.hit == 0.0 and scene.view.shake.trauma == 0.0
    assert scene.view.camera.target.tolist() == base.tolist()


def press(action: Action) -> InputState:
    state = InputState({1: action})
    state.key_event(1, True)
    return state


def jolt(scene: GameScene) -> float:
    view = scene.view
    return float(np.abs(view.camera.target - view._target).max())


def test_the_last_hit_shakes_hardest_and_game_over_waits_unless_paused() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scenes, signals = services.scenes, services.post.signals
    scene = GameScene(services, "stage1")
    scenes.push(scene)
    scenes.apply_pending()
    scene.world.player.lives = 1
    hit_player(services, scene)
    world = scene.world
    assert not world.player.alive and scene.view.shake.trauma == 1.0
    for _ in range(10):
        scenes.update(services.input)
    scenes.render(renderer, 0.5)
    assert jolt(scene) > 0.5 and signals.hit > 0.2  # still live: shaking and pulsing
    scenes.update(press(Action.PAUSE))
    tick = world.tick
    for _ in range(2 * World.DEATH_DELAY):  # paused: the death waits
        scenes.update(services.input)
        signals.reset()
        scenes.render(renderer, 0.5)
        assert jolt(scene) == 0.0 and signals.hit == 0.0  # a still picture under the menu
    assert world.tick == tick and not isinstance(scenes.top, GameOverScene)
    scenes.update(press(Action.PAUSE))  # resume
    assert scenes.top is scene
    while not isinstance(scenes.top, GameOverScene):
        scenes.update(services.input)
    assert world.tick - world.died_at == World.DEATH_DELAY
    signals.reset()
    scenes.render(renderer, 0.5)
    assert jolt(scene) == 0.0 and signals.hit == 0.0


def test_kills_jolt_the_view_and_never_stack() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stage1")
    world, shake = scene.world, scene.view.shake
    grunt_ship = Grunt((0.0, 10.0), (0.0, 10.0), (0.0, 10.0), fire_at=())
    world.events.destroyed.append(grunt_ship)
    scene._react(world)
    now = world.tick / 60.0
    jolt = math.hypot(*shake.offset(now))
    assert jolt > 0.28 * 1.5  # the punch: over a CRT line and a half
    world.events.destroyed[:] = [grunt_ship] * 5  # a burst
    scene._react(world)
    assert math.hypot(*shake.offset(now)) == pytest.approx(jolt)  # five at once: no bigger
    world.tick += 30  # once the first jolt has settled, a turret jolts harder
    world.events.destroyed[:] = [Turret(0.0, 10.0, [])]
    scene._react(world)
    assert jolt < math.hypot(*shake.offset(world.tick / 60.0)) < 1.5


def test_explosions_light_the_ships_around_them_briefly() -> None:
    from bullethell.scenes.effects import FLASH_LIFE

    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stage1")
    world, effects = scene.world, scene.view.effects
    lights = np.zeros((3, 8), np.float32)
    assert effects.write_lights(lights, 0.5) == 0
    turret = Turret(-6.0, 10.0, [])
    world.events.destroyed.append(turret)
    scene._react(world)
    assert effects.write_lights(lights, 1.0) == 1
    assert lights[0, :2].tolist() == [turret.x, turret.y] and lights[0, 7] > 4.0
    for _ in range(FLASH_LIFE):
        world.events.destroyed.clear()
        scene._react(world)
    assert effects.write_lights(lights, 1.0) == 0


def test_enemies_are_outlined_and_bullets_are_not() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer)
    scene = GameScene(services, "stage1")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    world = scene.world
    world.spawn(Turret(0.0, 10.0, []))
    world.bullets.spawn(np.array([0.0]), 0.0, 0.0, 0.0, PINK_ORB)
    services.scenes.update(services.input)
    renderer.begin_frame()
    services.scenes.render(renderer, 0.5)
    view = scene.view
    assert renderer.outlines[view.enemy_rows["turret"][1].id] > 0.0
    assert renderer.outlines[view.bullet_stream.id] == 0.0


def test_shake_can_be_switched_off() -> None:
    renderer = FakeRenderer()
    services = make_services(renderer, settings=Settings(effects_off=frozenset({"shake"})))
    scene = GameScene(services, "stage1")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    hit_player(services, scene)
    services.scenes.render(renderer, 1.0)
    assert scene.view.shake.trauma == 0.0
    assert scene.view.camera.target.tolist() == scene.view._target.tolist()
