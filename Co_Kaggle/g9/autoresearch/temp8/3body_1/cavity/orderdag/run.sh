#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact"
mkdir -p "$2";w=$(CDPATH= cd "$2"&&pwd)
g++ -O3 -std=c++17 -shared -fPIC "$h/order.cpp" -o "$w/order.so";python "$h/trial.py" "$w";python "$h/trial.py" "$w" 0 & pa=$!;python "$h/trial.py" "$w" 1 & pb=$!;wait "$pa";wait "$pb";python "$h/trial.py" "$w" 2;python "$h/check.py" "$1" "$w"
