#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact:$par/orbits"
mkdir -p "$2";python "$h/export.py" "$1" "$2";c++ -O3 -shared -fPIC "$par/corner456/bevel.cpp" -o "$2/loss.so"
python "$h/fit.py" "$2" 1 & a=$!;python "$h/fit.py" "$2" 0;wait "$a"
python "$h/finish.py" "$2" 1 & a=$!;python "$h/finish.py" "$2" 0;wait "$a"
python "$h/check.py" "$1" "$2"
