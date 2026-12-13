#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$h");base=$(dirname "$par");out=$2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact:$par/support332"
mkdir -p "$out";python "$h/selection.py" "$1" "$out";python "$h/escape.py" "$1" "$out"
python "$h/change.py" "$1" "$out" 0 >"$out/target.log" & a=$!
python "$h/change.py" "$1" "$out" 1 >"$out/decoy.log" & b=$!
wait "$a";wait "$b";python "$h/audit.py" "$1" "$out";python "$h/margins.py" "$1" "$out"
