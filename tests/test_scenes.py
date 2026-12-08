from __future__ import annotations

from bullethell.scenes.scene import Scene, SceneManager


class Recorder(Scene):
    def __init__(self, name: str, log: list[str], *, blocks: bool = True, below: bool = False):
        super().__init__(services=None)  # type: ignore[arg-type]
        self.name, self.log = name, log
        self.blocks_update, self.draws_below = blocks, below

    def enter(self) -> None:
        self.log.append(f"enter {self.name}")

    def exit(self) -> None:
        self.log.append(f"exit {self.name}")

    def update(self, input) -> None:  # noqa: A002
        self.log.append(f"update {self.name}")

    def render(self, renderer, alpha: float) -> None:
        self.log.append(f"render {self.name}")


def test_pause_overlay_blocks_updates_but_draws_below() -> None:
    log: list[str] = []
    scenes = SceneManager()
    game = Recorder("game", log)
    scenes.push(game)
    scenes.push(Recorder("pause", log, below=True))
    scenes.update(None)  # type: ignore[arg-type]
    scenes.render(None, 0.0)  # type: ignore[arg-type]
    assert log == ["enter game", "enter pause", "update pause", "render game", "render pause"]


def test_non_blocking_overlay_lets_lower_scene_update() -> None:
    log: list[str] = []
    scenes = SceneManager()
    scenes.push(Recorder("game", log))
    scenes.push(Recorder("hud", log, blocks=False))
    scenes.update(None)  # type: ignore[arg-type]
    assert log[-2:] == ["update hud", "update game"]


def test_changes_during_update_apply_after_it() -> None:
    log: list[str] = []
    scenes = SceneManager()

    class Pusher(Recorder):
        def update(self, input) -> None:  # noqa: A002
            super().update(input)
            scenes.replace(Recorder("next", log))

    scenes.push(Pusher("first", log))
    scenes.update(None)  # type: ignore[arg-type]
    assert log == ["enter first", "update first", "exit first", "enter next"]
    assert isinstance(scenes.top, Recorder) and scenes.top.name == "next"
