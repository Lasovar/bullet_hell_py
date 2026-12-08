"""Entry point for `uv run game`: incremental asset build, then launch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bullethell.gameplay.levels import STAGES
from bullethell.render.post.effect import EFFECT_OPTIONS
from bullethell.tools.build_assets import AssetBuildError, build_all


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="game", description="bullet_hell_py")
    parser.add_argument("--dev", action="store_true", help="shader hot-reload + dev overlay")
    parser.add_argument("--seed", type=int, default=1234, help="gameplay RNG seed")
    parser.add_argument(
        "--render-scale", type=float, default=1.0, help="3D scene resolution (0.25-1.0)"
    )
    parser.add_argument("--no-vsync", action="store_true", help="uncapped present mode")
    parser.add_argument("--size", default="1280x720", help="initial window size, WxH")
    parser.add_argument("--driver", choices=["metal", "vulkan"], help="force a GPU driver")
    parser.add_argument("--frames", type=int, default=0, help="quit after N frames (benchmark)")
    parser.add_argument(
        "--stage",
        choices=sorted(STAGES),
        help="start this stage, skipping the title (stress: benchmark, warp: warp test)",
    )
    parser.add_argument(
        "--no",
        metavar="EFFECTS",
        default="",
        help=f"switch effects off, comma-separated: {','.join(EFFECT_OPTIONS)}",
    )
    parser.add_argument("--mute", action="store_true", help="no sound (benchmarks always)")
    parser.add_argument("--sandbox", action="store_true", help="the M2 model sandbox instead")
    parser.add_argument("--count", type=int, default=5000, help="sandbox orb count")
    parser.add_argument("--capture", metavar="PNG", help="save a frame (the last of --frames)")
    return parser.parse_args(argv)


def window_size(text: str) -> tuple[int, int]:
    width, _, height = text.lower().partition("x")
    try:
        return max(int(width), 320), max(int(height), 180)
    except ValueError:
        sys.exit(f"error: --size wants WxH, e.g. 1920x1080 (got {text!r})")


def effects_off(text: str) -> frozenset[str]:
    names = frozenset(n.strip().lower() for n in text.split(",") if n.strip())
    unknown = names - set(EFFECT_OPTIONS)
    if unknown:
        known, got = ", ".join(EFFECT_OPTIONS), ", ".join(sorted(unknown))
        sys.exit(f"error: --no knows {known} (got {got})")
    return names


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    print("build-assets:")
    try:
        build_all(require_tools=False)
    except AssetBuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Imports SDL; keep the build step above SDL-free.
    from bullethell.game import Game, Settings
    from bullethell.paths import user_data_dir
    from bullethell.scenes.game import GameScene
    from bullethell.scenes.menus import TitleScene
    from bullethell.scenes.sandbox import SandboxScene

    game = Game(
        Settings(
            dev=args.dev,
            vsync=not args.no_vsync,
            render_scale=args.render_scale,
            seed=args.seed,
            sandbox_count=args.count,
            driver=args.driver,
            window=window_size(args.size),
            effects_off=effects_off(args.no),
            # Benchmarks run the same every time: no saved options, nothing written.
            data_dir=None if args.frames else user_data_dir(),
            mute=args.mute or bool(args.frames),
        )
    )
    if args.frames:
        game.stats.print_every_second = True
    try:
        if args.sandbox:
            first = SandboxScene
        elif args.stage or args.frames:
            first = lambda s: GameScene(s, args.stage or "stage1")  # noqa: E731
        else:
            first = TitleScene
        game.start(first)
        game.run(frames=args.frames, capture=Path(args.capture) if args.capture else None)
    finally:
        game.close()


if __name__ == "__main__":
    main()
