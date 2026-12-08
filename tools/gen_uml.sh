#!/usr/bin/env sh
# Class diagram (Mermaid) generated from the code: docs/uml/classes_bullethell.mmd (+ packages).
# Import the .mmd into draw.io (Arrange > Insert > Advanced > Mermaid) to tidy the layout.
set -eu
cd "$(dirname "$0")/.."
mkdir -p docs/uml
uv run pyreverse -o mmd -p bullethell --colorized --source-roots src -d docs/uml src/bullethell
echo "wrote docs/uml/classes_bullethell.mmd and docs/uml/packages_bullethell.mmd"
