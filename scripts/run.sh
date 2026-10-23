#!/bin/sh
set -eu
koumori_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$koumori_root"
export UV_CACHE_DIR="$koumori_root/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$koumori_root/.tools/python"
export TMPDIR="$koumori_root/.cache/tmp"
export TORCH_HOME="$koumori_root/.cache/torch"
export XDG_CACHE_HOME="$koumori_root/.cache"
mkdir -p "$TMPDIR"
exec uv run "$@"
