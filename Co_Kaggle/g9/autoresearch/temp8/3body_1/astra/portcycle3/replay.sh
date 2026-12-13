#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}local_replay";export PYTHONPATH
python "$h/replay.py" "$tmp" > "$tmp/receipt.json"
for f in "$h"/*.csv "$h/receipt.json"; do cmp "$tmp/${f##*/}" "$f"; done
(cd "$h" && sha256sum --check SHA256SUMS)
