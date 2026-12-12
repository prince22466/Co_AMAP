#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact:$par/replicas"
w=$(CDPATH= cd "$2"&&pwd)
g++ -O3 -std=c++17 -shared -fPIC "$par/replicas/tile.cpp" -o "$w/tile.so";python "$h/coldcheck.py" "$w" "$w" 0 & pa=$!;python "$h/coldcheck.py" "$w" "$w" 1 & pb=$!;wait "$pa";wait "$pb";python "$h/coldcheck.py" "$w" "$w" 2;python "$h/final.py" "$1" "$w"
