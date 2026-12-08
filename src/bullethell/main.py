"""Entry point for `uv run game`: incremental asset build, then launch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bullethell.tools.build_assets import ShaderBuildError, build_shaders, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="game", description="bullet_hell_py")
    parser.add_argument("--dev", action="store_true", help="shader hot-reload + dev overlay")
    parser.add_argument("--seed", type=int, default=1234, help="gameplay RNG seed")
    parser.add_argument(
        "--render-scale", type=float, default=1.0, help="3D scene resolution (0.25-1.0)"
    )
    parser.add_argument("--no-vsync", action="store_true", help="uncapped present mode")
    parser.add_argument("--driver", choices=["metal", "vulkan"], help="force a GPU driver")
    parser.add_argument("--frames", type=int, default=0, help="quit after N frames (benchmark)")
    parser.add_argument("--count", type=int, default=5000, help="sandbox cube count")
    parser.add_argument("--capture", metavar="PNG", help="save a frame (the last of --frames)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    print("build-assets:")
    try:
        report(build_shaders(require_tools=False))
    except ShaderBuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Imports SDL; keep the build step above SDL-free.
    from bullethell.game import Game, Settings
    from bullethell.scenes.sandbox import SandboxScene

    game = Game(
        Settings(
            dev=args.dev,
            vsync=not args.no_vsync,
            render_scale=args.render_scale,
            seed=args.seed,
            sandbox_count=args.count,
            driver=args.driver,
        )
    )
    if args.frames:
        game.stats.print_every_second = True
    try:
        game.start(SandboxScene)
        game.run(frames=args.frames, capture=Path(args.capture) if args.capture else None)
    finally:
        game.close()


if __name__ == "__main__":
    main()
