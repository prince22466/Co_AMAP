#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact"
mkdir -p "$2";w=$(CDPATH= cd "$2"&&pwd)
g++ -O3 -std=c++17 -shared -fPIC "$h/tile.cpp" -o "$w/tile.so"
python "$h/projection.py" "$w";python "$h/timing.py" "$w"
two(){ python "$h/$1.py" "$w" 0 & pa=$!;python "$h/$1.py" "$w" 1 & pb=$!;wait "$pa";wait "$pb"; }
two cold;two holdout;two race;python "$h/race.py" "$w" 2;two pressure;python "$h/check.py" "$1" "$w"
