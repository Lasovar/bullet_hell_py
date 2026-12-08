#!/usr/bin/env sh
# One-command launcher: installs uv if missing, then runs the game.
set -eu
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found, installing it (https://docs.astral.sh/uv/)..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    else
        wget -qO- https://astral.sh/uv/install.sh | sh
    fi
    # The installer puts uv in ~/.local/bin by default; make it visible to this shell.
    PATH="$HOME/.local/bin:$PATH"
    export PATH
fi

exec uv run game "$@"
