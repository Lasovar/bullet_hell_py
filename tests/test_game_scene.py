from __future__ import annotations

from pathlib import Path

import numpy as np

from bullethell.assets.meshes import MeshLibrary
from bullethell.core.clock import FixedStepClock
from bullethell.core.input import Action, InputState
from bullethell.game import Services, Settings
from bullethell.gameplay.styles import PINK_ORB
from bullethell.gameplay.warp import Warp
from bullethell.render.post.effect import PostChain
from bullethell.render.post.tonemap import TonemapEffect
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

    def create_mesh(self, vertices, indices) -> MeshHandle:
        self.meshes += 1
        return MeshHandle(self.meshes - 1)

    def update_mesh(self, mesh, vertices, indices) -> None: ...

    def create_instance_stream(self, array: np.ndarray) -> InstanceStream:
        sid = len(self.streams) + len(self.released)
        self.streams[sid] = array
        return InstanceStream(sid, array.shape[0])

    def release_instance_stream(self, stream: InstanceStream) -> None:
        del self.streams[stream.id]
        self.released.append(stream.id)

    def begin_frame(self) -> bool:
        self.draws.clear()
        self.text.clear()
        self.clip = None
        return True

    def set_camera(self, camera) -> None: ...
    def draw_background(self, params) -> None:
        self.backgrounds.append((params.sky, params.scroll, params.trail, params.warp))

    def set_lighting(self, lighting) -> None: ...

    def set_clip_rect(self, rect) -> None:
        self.clip = rect

    def draw_instances(self, mesh, stream, count, *, first=0, clip=True) -> None:
        assert stream.id in self.streams and first + count <= stream.capacity
        self.draws.append((mesh.id, stream.id, first, count, clip))

    def draw_particles(self, pool) -> None: ...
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


def make_services(renderer: FakeRenderer, post: PostChain | None = None) -> Services:
    return Services(
        renderer=renderer,
        meshes=MeshLibrary(renderer),
        input=InputState({}),
        clock=FixedStepClock(),
        rng=np.random.default_rng(0),
        scenes=SceneManager(),
        post=post or PostChain([]),
        settings=Settings(),
    )


def test_game_scene_draws_pools_by_mesh_with_offsets_and_clips_to_the_field() -> None:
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
    assert renderer.clip == world.field.rect
    bullet_draws = [d for d in renderer.draws if d[1] == scene.view.bullet_stream.id]
    assert sum(d[3] for d in bullet_draws) == world.bullets.count > 0
    starts = [d[2] for d in bullet_draws]
    assert starts == sorted(starts) and starts[0] == 0  # contiguous groups, one per mesh
    rails = [d for d in renderer.draws if d[1] == scene.view.rail_stream.id]
    assert len(rails) == 1 and rails[0][4] is False  # the frame itself is not clipped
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
    while not world.game_over:  # sit still and get hit, through invulnerability
        world.player.invulnerable = 0
        world.bullets.spawn(world.player.x, world.player.y, 0.0, 0.0, PINK_ORB)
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
    tonemap = TonemapEffect()
    services = make_services(renderer, PostChain([tonemap]))
    scene = GameScene(services, "warp")
    services.scenes.push(scene)
    services.scenes.apply_pending()
    frames = []
    for _ in range(150 + Warp.DURATION + 5):  # cruise, then a whole warp to level 2
        services.scenes.update(services.input)
        renderer.begin_frame()
        services.scenes.render(renderer, 0.5)
        frames.append((*renderer.backgrounds[-1], tonemap.flash))
    scrolls = [f[1] for f in frames]
    assert scrolls == sorted(scrolls) and scrolls[-1] > scrolls[0]
    assert frames[0][0] == SKIES["violet"] and frames[-1][0] == SKIES["ember"]
    switch = next(i for i, f in enumerate(frames) if f[0] == SKIES["ember"])
    assert frames[switch][4] > 0.9  # hidden by the flash
    assert max(f[2] for f in frames) > 20 * frames[0][2]  # trails stretch into streaks
    assert max(f[3] for f in frames) == 1.0 and frames[-1][3] == 0.0
