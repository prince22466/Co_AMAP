#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact"
mkdir -p "$2";w=$(CDPATH= cd "$2"&&pwd)
g++ -O3 -std=c++17 -shared -fPIC "$h/lift.cpp" -o "$w/lift.so";python "$h/lab.py" "$w";python "$h/coldrun.py" "$w" 0 & pa=$!;python "$h/coldrun.py" "$w" 1 & pb=$!;wait "$pa";wait "$pb";python "$h/check.py" "$1" "$w"
