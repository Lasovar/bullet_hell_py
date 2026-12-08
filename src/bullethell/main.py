"""Entry point for `uv run game`: incremental asset build, then launch."""

from __future__ import annotations

import argparse
import sys

from bullethell.tools.build_assets import ShaderBuildError, build_shaders, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="game", description="bullet_hell_py (M0 spike)")
    parser.add_argument("--frames", type=int, default=0, help="quit after N frames (benchmark)")
    parser.add_argument("--no-vsync", action="store_true", help="uncapped present mode")
    parser.add_argument("--driver", choices=["metal", "vulkan"], help="force a GPU driver")
    parser.add_argument("--count", type=int, default=5000, help="number of instanced cubes")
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

    from bullethell.spike import run_spike  # imports SDL; keep the build step SDL-free

    run_spike(args)


if __name__ == "__main__":
    main()
