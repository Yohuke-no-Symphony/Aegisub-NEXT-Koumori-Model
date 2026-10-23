#!/bin/sh
set -eu
koumori_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec "$koumori_root/scripts/run.sh" koumori ml pipeline "$@"
