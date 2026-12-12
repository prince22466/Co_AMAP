#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}local_replay";export PYTHONPATH
python "$h/replay.py" s13.csv "$tmp" > "$tmp/receipt.json"
for f in receipt.json original9.csv inverted9.csv; do cmp "$tmp/$f" "$h/$f"; done
echo 'Verified 2,092 rejected real masks and three-route original/inverted nine-square controls.'
