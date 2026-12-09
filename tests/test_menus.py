from __future__ import annotations

import json
from pathlib import Path

from bullethell.core.input import Action, InputState
from bullethell.core.preferences import Preferences
from bullethell.core.scores import DEFAULT_SCORES, HighScores
from bullethell.game import Services, Settings
from bullethell.render.post.bloom import BloomEffect
from bullethell.render.post.effect import EFFECT_OPTIONS, PostChain
from bullethell.render.text import BAR_PARTS, BLOCK
from bullethell.scenes.game import GameScene
from bullethell.scenes.game_over import GameOverScene
from bullethell.scenes.menus import OptionsScene, ScoresScene, TitleScene
from bullethell.scenes.pause import PauseScene
from bullethell.ui.widget import Button, Canvas, Choice, Hint, Menu, NameField
from test_game_scene import FakeRenderer, make_services

IDLE = InputState({})


def press(*actions: Action) -> InputState:
    state = InputState({int(a): a for a in Action})
    for a in actions:
        state.key_event(int(a), True)
    return state


# --- data -------------------------------------------------------------------------------------


def test_a_fresh_table_has_defaults_and_ties_rank_below(tmp_path: Path) -> None:
    scores = HighScores(tmp_path / "scores.json")
    assert scores.entries == list(DEFAULT_SCORES) and scores.best == 50000
    assert scores.rank_of(60000) == 0
    assert scores.rank_of(50000) == 1  # a tie goes below the score already there
    assert scores.rank_of(2500) is None and scores.rank_of(0) is None
    assert scores.add("NEW", 45000, "1-2") == 1
    assert len(scores.entries) == HighScores.SIZE and scores.entries[-1].name == "HEX"
    again = HighScores(tmp_path / "scores.json")
    assert again.entries == scores.entries and again.entries[1].stage == "1-2"


def test_a_damaged_score_file_falls_back_to_the_defaults(tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    path.write_text("{not json")
    assert HighScores(path).entries == list(DEFAULT_SCORES)
    path.write_text(json.dumps({"scores": [{"name": "X"}]}))
    assert HighScores(path).entries == list(DEFAULT_SCORES)


def test_preferences_round_trip_and_ignore_what_they_do_not_know(tmp_path: Path) -> None:
    path = tmp_path / "options.json"
    prefs = Preferences.load(path, EFFECT_OPTIONS)
    assert prefs == Preferences()  # nothing saved yet: the defaults
    prefs.effects_off, prefs.music = frozenset({"crt", "shake"}), 3
    assert prefs.save()
    assert Preferences.load(path, EFFECT_OPTIONS) == prefs
    path.write_text(json.dumps({"effects_off": ["crt", "lasers"], "music": 99, "sound": 2}))
    odd = Preferences.load(path, EFFECT_OPTIONS)
    assert odd.effects_off == {"crt"} and odd.music == Preferences().music and odd.sound == 2


# --- widgets ----------------------------------------------------------------------------------


def test_a_menu_wraps_selects_and_adjusts_settings() -> None:
    chosen: list[str] = []
    level = [0]
    menu = Menu(
        [
            Button("A", lambda: chosen.append("A")),
            Choice(
                "LEVEL", ("LOW", "MID", "HIGH"), lambda: level[0], lambda v: level.__setitem__(0, v)
            ),
        ]
    )
    assert menu.handle(press(Action.UP)) == "move" and menu.index == 1  # wraps to the bottom
    assert menu.handle(press(Action.RIGHT)) == "adjust" and level[0] == 1
    assert menu.handle(press(Action.LEFT)) == "adjust" and level[0] == 0
    assert menu.handle(press(Action.LEFT)) == "adjust" and level[0] == 2  # wraps too
    assert "< HIGH >" in menu.current.caption()
    assert menu.handle(press(Action.DOWN)) == "move" and menu.index == 0
    assert menu.handle(press(Action.RIGHT)) is None  # a plain button ignores left/right
    assert menu.handle(press(Action.CONFIRM)) == "select" and chosen == ["A"]
    assert menu.handle(IDLE) is None


def test_name_entry_cycles_letters_and_finishes_on_the_last() -> None:
    field = NameField("AAA")
    field.handle(press(Action.DOWN))  # A wraps back to the last letter
    field.handle(press(Action.SHOOT))  # next letter
    field.handle(press(Action.UP))
    field.handle(press(Action.UP))  # C
    field.handle(press(Action.RIGHT))
    assert not field.done and field.cursor == 2
    assert field.handle(press(Action.SHOOT)) == "select" and field.done
    assert field.name == "!CA"
    assert field.handle(press(Action.UP)) is None and field.name == "!CA"


def test_panels_are_whole_cells_then_a_partial_one() -> None:
    renderer = FakeRenderer()
    canvas = Canvas(renderer)
    canvas.panel(0.0, 0.0, 10.0 * 8 + 3.0, 8.0, (0.0, 0.0, 0.0, 0.5))
    assert renderer.text == [BLOCK * 10 + BAR_PARTS[2]]


# --- screens ----------------------------------------------------------------------------------


def started(scene_type, settings: Settings | None = None) -> tuple[Services, FakeRenderer]:
    renderer = FakeRenderer()
    services = make_services(renderer, PostChain([BloomEffect()]), settings)
    services.scenes.push(scene_type(services))
    services.scenes.apply_pending()
    return services, renderer


def drawn(services: Services, renderer: FakeRenderer) -> list[str]:
    renderer.begin_frame()
    services.scenes.render(renderer, 0.5)
    return list(renderer.text)


def test_the_title_starts_a_run() -> None:
    services, renderer = started(TitleScene)
    text = drawn(services, renderer)
    assert "BULLET HELL" in text and any(t.startswith("HI-SCORE 000050000") for t in text)
    assert renderer.backgrounds  # the sky behind it
    services.scenes.update(press(Action.CONFIRM))
    assert isinstance(services.scenes.top, GameScene) and len(services.scenes.scenes) == 1


def test_options_switch_effects_live_and_save_them(tmp_path: Path) -> None:
    services, renderer = started(TitleScene)
    services.preferences.path = tmp_path / "options.json"
    scenes = services.scenes
    scenes.update(press(Action.DOWN))
    scenes.update(press(Action.DOWN))
    scenes.update(press(Action.CONFIRM))  # OPTIONS
    options = scenes.top
    assert isinstance(options, OptionsScene)
    text = drawn(services, renderer)
    assert "BULLET HELL" not in text and any(t.startswith("BLOOM") for t in text)
    bloom = services.post.get(BloomEffect)
    scenes.update(press(Action.RIGHT))  # BLOOM: OFF
    assert services.settings.effects_off == {"bloom"} and not bloom.enabled
    assert json.loads((tmp_path / "options.json").read_text())["effects_off"] == ["bloom"]
    scenes.update(press(Action.LEFT))  # and back on
    assert not services.settings.effects_off and bloom.enabled
    scenes.update(press(Action.BACK))
    assert isinstance(scenes.top, TitleScene)


def test_pause_resumes_or_goes_back_to_the_title() -> None:
    services, renderer = started(lambda s: GameScene(s, "stage1"))
    scenes = services.scenes
    game = scenes.top
    scenes.update(press(Action.PAUSE))
    assert isinstance(scenes.top, PauseScene)
    tick = game.world.tick
    scenes.update(IDLE)
    assert game.world.tick == tick  # frozen
    text = drawn(services, renderer)
    assert "PAUSED" in text and any(t.startswith("SCORE") for t in text)  # over the game
    scenes.update(press(Action.PAUSE))
    assert scenes.top is game
    scenes.update(press(Action.PAUSE))
    scenes.update(press(Action.UP))  # QUIT TO TITLE (the menu wraps)
    scenes.update(press(Action.CONFIRM))
    assert [type(s) for s in scenes.scenes] == [TitleScene]


def test_a_high_score_is_named_entered_and_shown() -> None:
    services, renderer = started(lambda s: GameScene(s, "stage1"))
    scenes = services.scenes
    game = scenes.top
    game.world.score = 47000
    scenes.push(GameOverScene(services, game))
    scenes.apply_pending()
    over = scenes.top
    assert over.naming
    assert "RETRY" not in drawn(services, renderer)
    scenes.update(press(Action.QUIT))  # Q is not a letter here: no quitting mid-name
    assert not services.quit_requested
    scenes.update(press(Action.UP))  # B
    scenes.update(press(Action.CONFIRM))
    assert not over.naming and over.rank == 1
    assert services.scores.entries[1].name == "BAA" and services.settings.last_name == "BAA"
    text = drawn(services, renderer)
    assert "RETRY" in text and "RANK 2 IN THE HIGH SCORES" in text
    scenes.update(press(Action.DOWN))
    scenes.update(press(Action.CONFIRM))  # HIGH SCORES, the new entry highlighted
    board = scenes.top
    assert isinstance(board, ScoresScene) and board.widgets[1].highlight == 1
    scenes.update(press(Action.CONFIRM))
    assert scenes.top is over
    scenes.update(press(Action.DOWN))
    scenes.update(press(Action.CONFIRM))  # TITLE
    assert [type(s) for s in scenes.scenes] == [TitleScene]


def test_a_run_below_the_table_goes_straight_to_the_menu() -> None:
    services, _ = started(lambda s: GameScene(s, "stage1"))
    game = services.scenes.top
    over = GameOverScene(services, game)
    assert not over.naming and over.name is None
    services.scenes.push(over)
    services.scenes.apply_pending()
    services.scenes.update(press(Action.QUIT))
    assert services.quit_requested


def test_hints_follow_the_device_and_name_the_pad_buttons() -> None:
    state = InputState({1: Action.SHOOT}, {2: (Action.SHOOT,)})
    hint = Hint(state, "Z SELECT", "{south} SELECT    {east} BACK")
    assert hint.text() == "Z SELECT"
    state.pad_button(0, 2, True)
    assert hint.text() == "A SELECT    B BACK"
    state.faces = {"south": "CROSS", "east": "CIRCLE", "west": "SQUARE", "north": "TRIANGLE"}
    assert hint.text() == "CROSS SELECT    CIRCLE BACK"
    state.key_event(1, True)
    assert hint.text() == "Z SELECT"


def test_every_screen_has_a_hint_for_the_gamepad() -> None:
    services = make_services(FakeRenderer())
    title = TitleScene(services)
    services.scenes.push(title)
    services.scenes.apply_pending()
    screens = [title, OptionsScene(services), ScoresScene(services), PauseScene(services)]
    for screen in screens:
        hints = [w for w in screen.widgets if isinstance(w, Hint)]
        assert len(hints) == 1 and "{" not in hints[0].pad.format(**services.input.faces)


def test_a_gamepad_start_pauses_resumes_and_selects_but_never_backs_out() -> None:
    services, _ = started(lambda s: GameScene(s, "stage1"))
    scenes = services.scenes
    game = scenes.top
    start = press(Action.PAUSE, Action.CONFIRM)  # what a pad's Start sends
    scenes.update(start)
    assert isinstance(scenes.top, PauseScene)
    scenes.update(press(Action.PAUSE, Action.CONFIRM))
    assert scenes.top is game  # Start again resumes
    scenes.update(press(Action.PAUSE, Action.CONFIRM))
    scenes.update(press(Action.DOWN))  # OPTIONS
    scenes.update(press(Action.SHOOT))
    options = scenes.top
    assert isinstance(options, OptionsScene)
    scenes.update(press(Action.PAUSE, Action.CONFIRM))  # selects the row: not back
    assert scenes.top is options
    scenes.update(press(Action.BOMB))  # B goes back
    assert isinstance(scenes.top, PauseScene)
